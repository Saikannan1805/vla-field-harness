"""Visual corruptions that stand in for outdoor field conditions.

Every perturbation here is chosen because it happens on an outdoor construction
site, not because it is a standard image-corruption benchmark. The whole point
is to ask what a VLA trained on clean indoor teleoperation data does when the
sun comes out, the dust kicks up, or the robot hits uneven ground.

Implemented in NumPy only. No OpenCV, no SciPy. That keeps the suite installable
anywhere, testable in CI without a GPU, and auditable line by line.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

from vla_harness.core import Image, Observation
from vla_harness.perturbations.base import Perturbation, register_perturbation


def _map_images(
    observation: Observation, fn
) -> Observation:
    """Apply ``fn`` to every camera frame, preserving the rest of the observation."""
    from dataclasses import replace

    return replace(
        observation,
        images={name: fn(img) for name, img in observation.images.items()},
    )


def _gaussian_kernel(sigma: float) -> NDArray[np.float32]:
    """Build a 1-D Gaussian kernel wide enough to cover three sigma."""
    radius = max(1, int(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x**2) / (2.0 * sigma**2))
    return cast(NDArray[np.float32], kernel / kernel.sum())


def _separable_blur(image: Image, sigma: float) -> Image:
    """Gaussian blur via two 1-D passes.

    Separable convolution is O(k) per pixel instead of O(k^2), which matters
    because this runs on every frame of every episode of every condition.
    """
    if sigma <= 0:
        return image
    kernel = _gaussian_kernel(sigma)
    pad = len(kernel) // 2
    out = image.astype(np.float32)

    padded = np.pad(out, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    rows = np.zeros_like(out)
    for i, weight in enumerate(kernel):
        rows += weight * padded[:, i : i + out.shape[1], :]

    padded = np.pad(rows, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    cols = np.zeros_like(out)
    for i, weight in enumerate(kernel):
        cols += weight * padded[i : i + out.shape[0], :, :]

    return np.clip(cols, 0, 255).astype(np.uint8)


@register_perturbation
class Brightness(Perturbation):
    """Darken or brighten the whole frame.

    Stands in for dawn, dusk and heavy overcast. Teleoperation datasets are
    collected under even indoor lighting, so this is usually the first axis
    where a vision-conditioned policy starts to slip.
    """

    name = "brightness"
    rationale = "Dawn, dusk and overcast light on an outdoor site."

    def __init__(self, direction: str = "dark", max_shift: float = 0.75, **params):
        """
        Args:
            direction: "dark" or "bright".
            max_shift: Fraction of full scale applied at severity 1.0.
        """
        super().__init__(direction=direction, max_shift=max_shift, **params)
        if direction not in ("dark", "bright"):
            raise ValueError(f"direction must be 'dark' or 'bright', got {direction}")
        self.direction = direction
        self.max_shift = float(max_shift)
        # Distinct names per direction. Both variants in one suite would
        # otherwise collide on the name, and the runner would silently
        # evaluate one of them twice under the other's label.
        self.name = f"brightness_{direction}"
        self.rationale = (
            "Dawn, dusk and overcast light on an outdoor site."
            if direction == "dark"
            else "Direct midday sun washing out the sensor."
        )

    def apply(self, observation, severity, rng):
        shift = self.max_shift * severity
        factor = (1.0 - shift) if self.direction == "dark" else (1.0 + shift)

        def adjust(img: Image) -> Image:
            return cast(Image, np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8))

        return _map_images(observation, adjust)


@register_perturbation
class Glare(Perturbation):
    """A blown-out highlight region, as from sun reflecting off a panel.

    This is the solar-specific one. Panels are mirrors. A robot driving a row at
    the wrong hour gets a saturated patch across part of its view, and unlike
    uniform brightness it destroys local detail rather than shifting it.
    """

    name = "glare"
    rationale = "Specular sun reflection off panel glass saturating part of the view."

    def __init__(self, max_radius_frac: float = 0.45, **params):
        super().__init__(max_radius_frac=max_radius_frac, **params)
        self.max_radius_frac = float(max_radius_frac)

    def apply(self, observation, severity, rng):
        h, w = observation.primary_image().shape[:2]
        cx = rng.uniform(0.2, 0.8) * w
        cy = rng.uniform(0.1, 0.6) * h
        radius = self.max_radius_frac * severity * min(h, w)

        yy, xx = np.mgrid[0:h, 0:w]
        distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        # Smooth falloff so the edge does not read as a pasted circle.
        mask = np.clip(1.0 - distance / max(radius, 1e-6), 0.0, 1.0) ** 2
        mask = (mask * severity)[..., None]

        def adjust(img: Image) -> Image:
            out = img.astype(np.float32)
            out = out * (1.0 - mask) + 255.0 * mask
            return cast(Image, np.clip(out, 0, 255).astype(np.uint8))

        return _map_images(observation, adjust)


@register_perturbation
class Dust(Perturbation):
    """Airborne dust: contrast washout plus speckle.

    Modeled as a blend toward a warm haze color, which lowers contrast globally,
    combined with bright speckle for particles near the lens. Construction sites
    generate this constantly, and it is not in any indoor training set.
    """

    name = "dust"
    rationale = "Airborne dust from site traffic washing out contrast."

    def __init__(
        self,
        haze_color: tuple[int, int, int] = (194, 178, 150),
        max_density: float = 0.6,
        speckle_frac: float = 0.02,
        **params,
    ):
        super().__init__(
            haze_color=haze_color,
            max_density=max_density,
            speckle_frac=speckle_frac,
            **params,
        )
        self.haze = np.array(haze_color, dtype=np.float32)
        self.max_density = float(max_density)
        self.speckle_frac = float(speckle_frac)

    def apply(self, observation, severity, rng):
        density = self.max_density * severity
        h, w = observation.primary_image().shape[:2]
        speckle = rng.random((h, w)) < (self.speckle_frac * severity)

        def adjust(img: Image) -> Image:
            out = img.astype(np.float32)
            out = out * (1.0 - density) + self.haze * density
            out[speckle] = 255.0
            return cast(Image, np.clip(out, 0, 255).astype(np.uint8))

        return _map_images(observation, adjust)


@register_perturbation
class MotionBlur(Perturbation):
    """Directional blur from robot motion over uneven ground.

    A wheeled platform crossing graded dirt pitches and yaws between frames. The
    camera integrates over that motion, and the result is directional smear
    rather than the symmetric blur of a defocused lens.
    """

    name = "motion_blur"
    rationale = "Camera smear from chassis motion on uneven terrain."

    def __init__(self, max_sigma: float = 4.0, **params):
        super().__init__(max_sigma=max_sigma, **params)
        self.max_sigma = float(max_sigma)

    def apply(self, observation, severity, rng):
        sigma = self.max_sigma * severity
        horizontal = rng.random() < 0.5
        kernel = _gaussian_kernel(max(sigma, 0.3))
        pad = len(kernel) // 2

        def adjust(img: Image) -> Image:
            out = img.astype(np.float32)
            if horizontal:
                padded = np.pad(out, ((0, 0), (pad, pad), (0, 0)), mode="edge")
                acc = np.zeros_like(out)
                for i, weight in enumerate(kernel):
                    acc += weight * padded[:, i : i + out.shape[1], :]
            else:
                padded = np.pad(out, ((pad, pad), (0, 0), (0, 0)), mode="edge")
                acc = np.zeros_like(out)
                for i, weight in enumerate(kernel):
                    acc += weight * padded[i : i + out.shape[0], :, :]
            return np.clip(acc, 0, 255).astype(np.uint8)

        return _map_images(observation, adjust)


@register_perturbation
class Occlusion(Perturbation):
    """Opaque patches covering part of the view.

    Crew, parked equipment and cast shadows. Severity controls both how much of
    the frame is covered and how many separate patches appear, because one large
    block and several small ones break a policy in different ways.
    """

    name = "occlusion"
    rationale = "Site crew, equipment and hard shadows blocking the camera."

    def __init__(self, max_area_frac: float = 0.35, max_patches: int = 4, **params):
        super().__init__(
            max_area_frac=max_area_frac, max_patches=max_patches, **params
        )
        self.max_area_frac = float(max_area_frac)
        self.max_patches = int(max_patches)

    def apply(self, observation, severity, rng):
        h, w = observation.primary_image().shape[:2]
        n_patches = max(1, int(round(self.max_patches * severity)))
        total_area = self.max_area_frac * severity * h * w
        patch_area = total_area / n_patches
        side = int(np.sqrt(max(patch_area, 1.0)))

        boxes = []
        for _ in range(n_patches):
            y0 = int(rng.integers(0, max(1, h - side)))
            x0 = int(rng.integers(0, max(1, w - side)))
            boxes.append((y0, x0, min(y0 + side, h), min(x0 + side, w)))
        shade = int(rng.integers(0, 60))

        def adjust(img: Image) -> Image:
            out = img.copy()
            for y0, x0, y1, x1 in boxes:
                out[y0:y1, x0:x1] = shade
            return cast(Image, out)

        return _map_images(observation, adjust)


@register_perturbation
class CameraShift(Perturbation):
    """Translate and crop the frame, as from a knocked or drifting mount.

    Field robots get bumped. A mount that shifts a few degrees changes the
    relationship between pixels and the robot frame that the policy learned, and
    a policy that memorized that relationship rather than grounding in the scene
    fails here while one that generalizes does not.
    """

    name = "camera_shift"
    rationale = "Camera mount knocked or drifted out of calibration."

    def __init__(self, max_shift_frac: float = 0.15, **params):
        super().__init__(max_shift_frac=max_shift_frac, **params)
        self.max_shift_frac = float(max_shift_frac)

    def apply(self, observation, severity, rng):
        h, w = observation.primary_image().shape[:2]
        max_dy = int(self.max_shift_frac * severity * h)
        max_dx = int(self.max_shift_frac * severity * w)
        dy = int(rng.integers(-max_dy, max_dy + 1)) if max_dy > 0 else 0
        dx = int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else 0

        def adjust(img: Image) -> Image:
            shifted = np.roll(img, shift=(dy, dx), axis=(0, 1))
            # Edge-replicate the wrapped band so the model does not see a seam,
            # which would be an artifact of the implementation and not of a
            # real misaligned camera.
            if dy > 0:
                shifted[:dy] = shifted[dy : dy + 1]
            elif dy < 0:
                shifted[dy:] = shifted[dy - 1 : dy]
            if dx > 0:
                shifted[:, :dx] = shifted[:, dx : dx + 1]
            elif dx < 0:
                shifted[:, dx:] = shifted[:, dx - 1 : dx]
            return shifted

        return _map_images(observation, adjust)


@register_perturbation
class SensorNoise(Perturbation):
    """Additive Gaussian noise, as from a hot sensor at high gain.

    Low light forces gain up, and gain brings noise. Pairs naturally with
    :class:`Brightness` in a composed dusk condition.
    """

    name = "sensor_noise"
    rationale = "Sensor noise at high gain in low light."

    def __init__(self, max_std: float = 40.0, **params):
        super().__init__(max_std=max_std, **params)
        self.max_std = float(max_std)

    def apply(self, observation, severity, rng):
        std = self.max_std * severity
        h, w = observation.primary_image().shape[:2]
        noise = rng.normal(0.0, std, size=(h, w, 3)).astype(np.float32)

        def adjust(img: Image) -> Image:
            return cast(Image, np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8))

        return _map_images(observation, adjust)
