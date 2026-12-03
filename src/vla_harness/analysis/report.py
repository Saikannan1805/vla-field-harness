"""Build a single self-contained HTML report from a results file.

Plots are hand-generated SVG rather than matplotlib output. Three reasons: the
report stays one file with no image assets, it needs no plotting dependency to
regenerate, and the output is text that diffs cleanly in version control.

The report is written to be read by someone who was not in the room. Every
table states its sample size, every claimed difference is checked against the
confidence intervals first, and the limitations section is not optional.
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from vla_harness.analysis.failures import classify_all, failure_shift
from vla_harness.core import Trajectory
from vla_harness.metrics.degradation import DegradationCurve, rank_by_brittleness
from vla_harness.metrics.latency import (
    CONTROL_RATE_TARGETS,
    compute_latency,
    deployment_verdict,
)
from vla_harness.metrics.smoothness import compute_smoothness
from vla_harness.metrics.success import compute_success

#: Colour-blind safe qualitative palette.
PALETTE: tuple[str, ...] = (
    "#4C78A8", "#F58518", "#54A24B", "#E45756",
    "#72B7B2", "#B279A2", "#EECA3B", "#9D755D",
)


def group_by_condition(
    trajectories: list[Trajectory],
) -> dict[tuple[str, str, float], list[Trajectory]]:
    """Bucket episodes by policy, perturbation and severity."""
    grouped: dict[tuple[str, str, float], list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        grouped[(t.policy_name, t.perturbation_name, t.severity)].append(t)
    return dict(grouped)


def build_curves(trajectories: list[Trajectory]) -> list[DegradationCurve]:
    """Assemble degradation curves, attaching the clean baseline to each axis.

    The baseline is stored once per policy under the ``clean`` name, so it is
    spliced in as the severity-0 point of every axis. Without that the curves
    would have no anchor and retention would be undefined.
    """
    grouped = group_by_condition(trajectories)

    baselines = {
        policy: compute_success(episodes)
        for (policy, pert, sev), episodes in grouped.items()
        if pert == "clean" or sev == 0.0
    }

    by_axis: dict[tuple[str, str], list[tuple[float, list[Trajectory]]]] = (
        defaultdict(list)
    )
    for (policy, pert, sev), episodes in grouped.items():
        if pert == "clean":
            continue
        by_axis[(policy, pert)].append((sev, episodes))

    curves: list[DegradationCurve] = []
    for (policy, pert), points in sorted(by_axis.items()):
        points.sort(key=lambda p: p[0])
        severities = [0.0] + [sev for sev, _ in points]
        stats = [baselines.get(policy)] + [
            compute_success(eps) for _, eps in points
        ]
        if stats[0] is None:
            continue
        curves.append(
            DegradationCurve(
                policy_name=policy,
                perturbation_name=pert,
                severities=tuple(severities),
                stats=tuple(stats),  # type: ignore[arg-type]
            )
        )
    return curves


def _svg_line_chart(
    curves: list[DegradationCurve],
    title: str,
    width: int = 560,
    height: int = 300,
) -> str:
    """Render degradation curves as an SVG line chart with error bands."""
    if not curves:
        return "<p class='muted'>No data.</p>"

    pad_l, pad_r, pad_t, pad_b = 52, 16, 32, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(severity: float) -> float:
        return pad_l + severity * plot_w

    def sy(rate: float) -> float:
        return pad_t + (1.0 - rate) * plot_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(title)}" class="chart">'
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = sy(frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" '
            f'y2="{y:.1f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" class="tick end">'
            f"{frac:.0%}</text>"
        )
    for severity in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = sx(severity)
        parts.append(
            f'<text x="{x:.1f}" y="{height - pad_b + 18}" class="tick mid">'
            f"{severity:.2f}</text>"
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 6}" '
        f'class="axis mid">perturbation severity</text>'
    )
    parts.append(
        f'<text transform="translate(14,{pad_t + plot_h / 2:.0f}) rotate(-90)" '
        f'class="axis mid">success rate</text>'
    )

    for i, curve in enumerate(curves):
        color = PALETTE[i % len(PALETTE)]
        band = " ".join(
            f"{sx(s):.1f},{sy(st.ci_high):.1f}"
            for s, st in zip(curve.severities, curve.stats, strict=True)
        )
        band += " " + " ".join(
            f"{sx(s):.1f},{sy(st.ci_low):.1f}"
            for s, st in reversed(list(zip(curve.severities, curve.stats, strict=True)))
        )
        parts.append(
            f'<polygon points="{band}" fill="{color}" opacity="0.13"/>'
        )

        line = " ".join(
            f"{sx(s):.1f},{sy(st.rate):.1f}"
            for s, st in zip(curve.severities, curve.stats, strict=True)
        )
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="{color}" '
            f'stroke-width="2.2" stroke-linejoin="round"/>'
        )
        for s, st in zip(curve.severities, curve.stats, strict=True):
            parts.append(
                f'<circle cx="{sx(s):.1f}" cy="{sy(st.rate):.1f}" r="3.2" '
                f'fill="{color}"><title>{html.escape(curve.policy_name)} '
                f"@ {s:.2f}: {st.summary()}</title></circle>"
            )

    parts.append("</svg>")

    legend = "".join(
        f'<span class="key"><i style="background:{PALETTE[i % len(PALETTE)]}">'
        f"</i>{html.escape(c.policy_name)}</span>"
        for i, c in enumerate(curves)
    )
    return (
        f'<figure><figcaption>{html.escape(title)}</figcaption>'
        f'{"".join(parts)}<div class="legend">{legend}</div></figure>'
    )


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Render an HTML table, escaping every cell."""
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_report(
    trajectories: list[Trajectory],
    output_path: Path | str,
    run_metadata: dict | None = None,
) -> Path:
    """Write the full HTML report.

    Args:
        trajectories: All episodes from a run.
        output_path: Where to write the .html file.
        run_metadata: Optional provenance such as policy configs and git SHA.

    Returns:
        The path written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    classify_all(trajectories)
    curves = build_curves(trajectories)
    grouped = group_by_condition(trajectories)
    policies = sorted({t.policy_name for t in trajectories})

    sections: list[str] = []

    # Headline: clean baseline per policy.
    baseline_rows = []
    for policy in policies:
        episodes = [
            e
            for (p, pert, sev), eps in grouped.items()
            if p == policy and (pert == "clean" or sev == 0.0)
            for e in eps
        ]
        if not episodes:
            continue
        stats = compute_success(episodes)
        latency = compute_latency(episodes)
        baseline_rows.append(
            [policy, stats.summary(), latency.summary()]
        )
    sections.append(
        "<h2>Clean baseline</h2>"
        "<p>Unperturbed performance. Everything below is measured relative to "
        "these numbers, so a policy with a weak baseline has little room to "
        "degrade and its retention figures should be read with that in mind.</p>"
        + _table(
            ["policy", "success rate (95% CI)", "latency"], baseline_rows
        )
    )

    # Brittleness ranking.
    ranked = rank_by_brittleness(curves)
    brittle_rows = []
    for curve in ranked[:12]:
        bp = curve.breaking_point()
        brittle_rows.append(
            [
                curve.policy_name,
                curve.perturbation_name,
                f"{curve.robustness_area:.3f}",
                f"{curve.retention:.1%}",
                f"{bp:.2f}" if bp is not None else "never",
                "yes" if curve.is_significant() else "no",
            ]
        )
    sections.append(
        "<h2>Where policies break first</h2>"
        "<p>Ordered worst-first by robustness area, which is the normalized "
        "area under the degradation curve. Rows marked not significant have "
        "overlapping confidence intervals between the clean baseline and full "
        "severity, so the apparent drop is within sampling noise and should "
        "not be acted on without more episodes.</p>"
        + _table(
            [
                "policy",
                "perturbation",
                "robustness area",
                "retention",
                "breaks at",
                "significant",
            ],
            brittle_rows,
        )
    )

    # Degradation curves, grouped by perturbation.
    by_pert: dict[str, list[DegradationCurve]] = defaultdict(list)
    for curve in curves:
        by_pert[curve.perturbation_name].append(curve)
    charts = "".join(
        _svg_line_chart(sorted(cs, key=lambda c: c.policy_name), name)
        for name, cs in sorted(by_pert.items())
    )
    sections.append(
        "<h2>Degradation curves</h2>"
        "<p>Shaded bands are 95 percent Wilson intervals. A flat line is a "
        "policy that does not depend on the information the perturbation "
        "destroys.</p>"
        f'<div class="grid-2">{charts}</div>'
    )

    # Latency against deployment targets.
    latency_rows = []
    for policy in policies:
        episodes = [t for t in trajectories if t.policy_name == policy]
        lat_stats = compute_latency(episodes)
        verdict = deployment_verdict(lat_stats)
        latency_rows.append(
            [
                policy,
                f"{lat_stats.median_ms:.2f}",
                f"{lat_stats.p95_ms:.2f}",
                f"{lat_stats.sustainable_hz:.1f}",
                ", ".join(k for k, ok in verdict.items() if ok) or "none",
            ]
        )
    sections.append(
        "<h2>Inference latency against control-rate targets</h2>"
        "<p>Sustainable rate accounts for action chunking, where one forward "
        "pass covers several control steps. Targets are judged on p95 rather "
        "than the median, because a controller that misses its deadline one "
        "step in twenty is not running at that rate. Reference rates: "
        + ", ".join(f"{k} {v:.0f} Hz" for k, v in CONTROL_RATE_TARGETS.items())
        + ".</p>"
        + _table(
            [
                "policy",
                "median ms",
                "p95 ms",
                "sustainable Hz",
                "targets met",
            ],
            latency_rows,
        )
    )

    # Motion quality.
    smooth_rows = []
    for policy in policies:
        episodes = [t for t in trajectories if t.policy_name == policy]
        smooth_stats = compute_smoothness(episodes)
        smooth_rows.append(
            [
                policy,
                f"{smooth_stats.mean_step_delta:.4f}",
                f"{smooth_stats.mean_jerk:.4f}",
                f"{smooth_stats.saturation_rate:.1%}",
            ]
        )
    sections.append(
        "<h2>Motion quality</h2>"
        "<p>Jagged actions are hard on hardware. High saturation means the "
        "policy is pinning its action space at the limits, which usually "
        "indicates the controller is fighting the task rather than solving "
        "it.</p>"
        + _table(
            ["policy", "mean step delta", "mean jerk", "saturation"],
            smooth_rows,
        )
    )

    # Failure mode shift.
    shift_sections: list[str] = []
    for policy in policies:
        clean = [
            e
            for (p, pert, sev), eps in grouped.items()
            if p == policy and (pert == "clean" or sev == 0.0)
            for e in eps
        ]
        worst = [
            e
            for (p, pert, sev), eps in grouped.items()
            if p == policy and sev >= 0.99
            for e in eps
        ]
        if not clean or not worst:
            continue
        shift = failure_shift(clean, worst)
        rows = [
            [mode, f"{before:.1%}", f"{after:.1%}", f"{delta:+.1%}"]
            for mode, (before, after, delta) in sorted(
                shift.items(), key=lambda kv: -abs(kv[1][2])
            )
        ]
        shift_sections.append(
            f"<h3>{html.escape(policy)}</h3>"
            + _table(["mode", "clean", "severity 1.0", "change"], rows)
        )
    sections.append(
        "<h2>How failures change under stress</h2>"
        "<p>A falling success rate says a policy got worse. This says how. "
        "A shift into <em>stalled</em> means the policy stopped commanding "
        "motion, which points at perception losing the scene. A shift into "
        "<em>divergent</em> means it acted confidently in the wrong direction, "
        "which points at the action head. Those have different fixes.</p>"
        + "".join(shift_sections)
    )

    total_episodes = len(trajectories)
    per_condition = (
        min(len(v) for v in grouped.values()) if grouped else 0
    )
    meta_json = json.dumps(run_metadata or {}, indent=2, default=str)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    document = _HTML_TEMPLATE.format(
        generated=generated,
        total_episodes=total_episodes,
        n_conditions=len(grouped),
        per_condition=per_condition,
        n_policies=len(policies),
        sections="".join(sections),
        metadata=html.escape(meta_json),
    )
    output_path.write_text(document, encoding="utf-8")
    return output_path


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLA Field Readiness Report</title>
<style>
  :root {{
    --bg: #ffffff; --fg: #1a1d21; --muted: #5c6670;
    --line: #e2e6ea; --accent: #4C78A8; --card: #f7f9fb;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --bg: #14171a; --fg: #e8eaed; --muted: #9aa4ad;
      --line: #2a2f35; --accent: #7aa6d2; --card: #1b1f23;
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #14171a; --fg: #e8eaed; --muted: #9aa4ad;
    --line: #2a2f35; --accent: #7aa6d2; --card: #1b1f23;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--fg);
    font: 15px/1.6 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 48px 16px 96px; }}
  h1 {{ font-size: 1.9rem; margin: 0 0 4px; letter-spacing: -0.02em; }}
  h2 {{
    font-size: 1.2rem; margin: 48px 0 8px; padding-top: 20px;
    border-top: 1px solid var(--line);
  }}
  h3 {{ font-size: 1rem; margin: 24px 0 8px; color: var(--muted); }}
  p {{ max-width: 68ch; color: var(--fg); }}
  .muted {{ color: var(--muted); }}
  .summary {{
    display: flex; flex-wrap: wrap; gap: 10px; margin: 20px 0 8px;
  }}
  .stat {{
    background: var(--card); border: 1px solid var(--line);
    border-radius: 8px; padding: 10px 14px; min-width: 120px;
  }}
  .stat b {{ display: block; font-size: 1.35rem; letter-spacing: -0.01em; }}
  .stat span {{ color: var(--muted); font-size: 0.8rem; }}
  table {{
    border-collapse: collapse; width: 100%; margin: 14px 0 8px;
    font-variant-numeric: tabular-nums; font-size: 0.9rem;
  }}
  th, td {{
    text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line);
  }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem;
        text-transform: uppercase; letter-spacing: 0.04em; }}
  .grid-2 {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 20px; margin-top: 16px;
  }}
  figure {{ margin: 0; background: var(--card); border: 1px solid var(--line);
            border-radius: 10px; padding: 12px; }}
  figcaption {{ font-weight: 600; font-size: 0.9rem; margin-bottom: 4px; }}
  .chart {{ width: 100%; height: auto; }}
  .grid {{ stroke: var(--line); stroke-width: 1; }}
  .tick {{ fill: var(--muted); font-size: 10px; }}
  .axis {{ fill: var(--muted); font-size: 11px; }}
  .end {{ text-anchor: end; }}
  .mid {{ text-anchor: middle; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 6px; }}
  .key {{ font-size: 0.8rem; color: var(--muted);
          display: inline-flex; align-items: center; gap: 5px; }}
  .key i {{ width: 11px; height: 11px; border-radius: 2px; display: inline-block; }}
  details {{ margin-top: 12px; }}
  pre {{ background: var(--card); border: 1px solid var(--line);
         border-radius: 8px; padding: 12px; overflow-x: auto;
         font-size: 0.8rem; }}
  .caveat {{ border-left: 3px solid var(--accent); padding-left: 14px;
             margin: 20px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>VLA Field Readiness Report</h1>
  <p class="muted">Generated {generated}</p>

  <div class="summary">
    <div class="stat"><b>{total_episodes}</b><span>episodes</span></div>
    <div class="stat"><b>{n_conditions}</b><span>conditions</span></div>
    <div class="stat"><b>{per_condition}</b><span>min per condition</span></div>
    <div class="stat"><b>{n_policies}</b><span>policies</span></div>
  </div>

  {sections}

  <h2>Limitations</h2>
  <div class="caveat">
  <p>Read these before quoting any number above.</p>
  <ul>
    <li><b>Simulation only.</b> Nothing here was measured on a physical robot.
      Sim-to-real gaps on contact dynamics and lighting are large and are not
      captured by any metric in this report.</li>
    <li><b>Perturbations are synthetic.</b> Rendered glare, dust and blur are
      approximations of field conditions, calibrated by eye rather than against
      photometric measurements from an actual site.</li>
    <li><b>Sample size bounds what can be claimed.</b> Any row marked not
      significant has overlapping confidence intervals. Treat those point
      estimates as a direction to investigate, not a result.</li>
    <li><b>Latency is host-specific.</b> Figures reflect the machine this ran
      on. On-robot compute will differ, usually for the worse.</li>
    <li><b>The reference policy is not a VLA.</b> Where a colour-tracking
      baseline appears, it shares a VLA's dependency on pixels and instruction
      text and nothing else. Its curves validate that the perturbation axes
      destroy real information; they predict nothing about a learned model.</li>
  </ul>
  </div>

  <details>
    <summary class="muted">Run metadata</summary>
    <pre>{metadata}</pre>
  </details>
</div>
</body>
</html>
"""
