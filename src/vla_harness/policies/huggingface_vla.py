"""Adapters for open VLA checkpoints.

These are the only modules in the package that import ``torch``. Everything
else runs without it, which is what keeps the test suite fast and lets the
analysis half of the harness run on a laptop.

Two adapters are provided:

``openvla``
    7B autoregressive model. Discretizes each action dimension into 256 bins and
    predicts them as language tokens. One action per forward pass, so its
    control rate is exactly ``1000 / latency_ms``. This is the model that shows
    the inference-speed problem most clearly.

``smolvla``
    450M chunking model. Emits a block of future actions per call, so one
    forward pass amortizes over many control steps. Small enough to run on a
    consumer GPU, which is why it is the default for a first pass.

Checkpoint APIs move quickly. Both adapters isolate the model call in a single
method so that an upstream signature change is a one-line fix rather than a
rewrite, and :meth:`_load` is where a version mismatch will surface first.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from vla_harness.core import Action, Observation
from vla_harness.policies.base import ChunkingPolicy, Policy
from vla_harness.policies.registry import register_policy


def _require_torch() -> Any:
    """Import torch with an error message that says what to install."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "This policy needs PyTorch. Install the GPU extra:\n"
            "    pip install -e '.[models]'"
        ) from exc
    return torch


@register_policy("openvla")
class OpenVLAPolicy(Policy):
    """OpenVLA, loaded through ``transformers``.

    Emits one action per forward pass. On a single consumer GPU this typically
    lands in the tens of milliseconds at best, against the 10 to 100 Hz that
    contact-rich manipulation wants. The harness measures that gap rather than
    assuming it.
    """

    name = "openvla"

    def __init__(
        self,
        checkpoint: str = "openvla/openvla-7b",
        unnorm_key: str = "bridge_orig",
        device: str = "cuda",
        dtype: str = "bfloat16",
        camera: str = "primary",
        **kwargs: object,
    ):
        """
        Args:
            checkpoint: Hugging Face model id or a local path.
            unnorm_key: Dataset statistics used to un-normalize predicted
                actions. This must match the embodiment being evaluated. Getting
                it wrong produces actions of plausible shape and wrong scale,
                which reads as a policy failure rather than a configuration bug,
                so the adapter records it in :meth:`describe`.
            device: Torch device string.
            dtype: Compute dtype. bfloat16 is the usual choice on Ampere and
                newer. Use float32 on older cards.
            camera: Which observation camera feeds the model.
        """
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.checkpoint = checkpoint
        self.unnorm_key = unnorm_key
        self.device = device
        self.dtype = dtype
        self.camera = camera
        self._model: Any = None
        self._processor: Any = None

    def _load(self) -> None:
        """Load weights on first use so construction stays cheap."""
        if self._model is not None:
            return
        torch = _require_torch()
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.checkpoint, trust_remote_code=True
        )
        self._model = AutoModelForVision2Seq.from_pretrained(
            self.checkpoint,
            torch_dtype=getattr(torch, self.dtype),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)
        self._model.eval()

    def predict(self, observation: Observation) -> Action:
        self._load()
        torch = _require_torch()
        from PIL import Image as PILImage

        frame = observation.images.get(self.camera)
        if frame is None:
            frame = observation.primary_image()

        prompt = f"In: What action should the robot take to {observation.instruction}?\nOut:"
        inputs = self._processor(prompt, PILImage.fromarray(frame)).to(
            self.device, dtype=getattr(torch, self.dtype)
        )

        with torch.inference_mode():
            action = self._model.predict_action(
                **inputs, unnorm_key=self.unnorm_key, do_sample=False
            )
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def describe(self) -> dict[str, Any]:
        meta = super().describe()
        meta.update(
            {
                "checkpoint": self.checkpoint,
                "unnorm_key": self.unnorm_key,
                "dtype": self.dtype,
                "action_decoder": "autoregressive_tokens",
            }
        )
        return meta


@register_policy("smolvla")
class SmolVLAPolicy(ChunkingPolicy):
    """SmolVLA, loaded through LeRobot.

    Chunking changes the latency story. One forward pass covers ``replan_every``
    control steps, so the sustainable rate is that much higher. It also changes
    the failure story: a chunk committed before the scene shifted keeps
    executing against a world that moved, which is the mechanism behind most of
    the mid-chunk failures this harness is built to surface.
    """

    name = "smolvla"

    def __init__(
        self,
        checkpoint: str = "lerobot/smolvla_base",
        device: str = "cuda",
        horizon: int = 50,
        replan_every: int | None = None,
        camera: str = "primary",
        **kwargs: object,
    ):
        super().__init__(
            horizon=horizon, replan_every=replan_every, **kwargs  # type: ignore[arg-type]
        )
        self.checkpoint = checkpoint
        self.device = device
        self.camera = camera
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        _require_torch()
        from lerobot.common.policies.smolvla.modeling_smolvla import (
            SmolVLAPolicy as LeRobotSmolVLA,
        )

        self._model = LeRobotSmolVLA.from_pretrained(self.checkpoint).to(self.device)
        self._model.eval()

    def predict_chunk(self, observation: Observation) -> Action:
        self._load()
        torch = _require_torch()

        frame = observation.images.get(self.camera)
        if frame is None:
            frame = observation.primary_image()

        # LeRobot expects channel-first float images in [0, 1] and a batch axis.
        image = (
            torch.from_numpy(frame.copy())
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        batch: dict[str, Any] = {
            "observation.images.top": image,
            "task": [observation.instruction],
        }
        if observation.state is not None:
            batch["observation.state"] = (
                torch.from_numpy(observation.state.copy())
                .float()
                .unsqueeze(0)
                .to(self.device)
            )

        with torch.inference_mode():
            chunk = self._model.select_action(batch)

        actions = chunk.detach().float().cpu().numpy()
        if actions.ndim == 1:
            actions = actions[None, :]
        elif actions.ndim == 3:
            actions = actions[0]
        return cast(Action, actions.astype(np.float32))

    def describe(self) -> dict[str, Any]:
        meta = super().describe()
        meta.update(
            {
                "checkpoint": self.checkpoint,
                "action_decoder": "flow_matching_chunk",
            }
        )
        return meta
