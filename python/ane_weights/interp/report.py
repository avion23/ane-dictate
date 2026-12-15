"""Self-contained Markdown and zero-JS SVG HTML reports for ASR mechanistic traces and checkpoint diffs."""

from __future__ import annotations

import html
from collections.abc import Sequence

import numpy as np

from ane_weights.interp.attribution import (
    CausalPatchResult,
    CheckpointDiffResult,
    MelOcclusionResult,
    StepTrace,
    TranscriptionTrace,
)
from ane_weights.interp.jacobian import JacobianLens

_BASE_CSS = """
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #1a1f29; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.45;
}
.container { max-width: 1120px; margin: 0 auto; }
h1 { font-size: 1.5rem; margin: 0 0 8px 0; }
h2 { font-size: 1.15rem; margin: 24px 0 10px 0; border-bottom: 1px solid #d8dee9; padding-bottom: 4px; }
.meta { color: #4c566a; font-size: 0.9rem; margin-bottom: 16px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 14px 0; }
.card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; }
.card .label { font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }
.card .value { font-size: 1.25rem; font-weight: 600; margin-top: 4px; }
.panel {
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;
  padding: 14px; margin: 14px 0; overflow-x: auto;
}
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }
th { background: #f1f5f9; font-weight: 600; }
code { background: #eef2f7; padding: 1px 4px; border-radius: 4px; font-size: 0.85em; }
.pos { color: #b91c1c; font-weight: 600; }
.neg { color: #1d4ed8; font-weight: 600; }
svg { display: block; max-width: 100%; height: auto; }
"""


def _diverging_color(val: float, vmax: float) -> str:
    """Maps signed scalar `val` in `[-vmax, +vmax]` to an accessible blue-white-red RGB hex color."""
    if vmax <= 1e-12:
        return "#f8fafc"
    t = max(-1.0, min(1.0, float(val) / vmax))
    if t >= 0.0:
        r = 255
        g = int(round(255 - 175 * t))
        b = int(round(255 - 185 * t))
    else:
        u = -t
        r = int(round(255 - 195 * u))
        g = int(round(255 - 135 * u))
        b = 255
    return f"#{r:02x}{g:02x}{b:02x}"


def _svg_jdla_heatmap(step: StepTrace) -> str:
    """Renders an inline SVG Head x Layer J-DLA heatmap covering self heads, cross heads, and FFN."""
    layers = sorted({a.layer for a in step.attributions if a.kind != "embed"})
    if not layers:
        return ""
    self_heads = sorted({a.head for a in step.attributions if a.kind == "self_head"})
    cross_heads = sorted({a.head for a in step.attributions if a.kind == "cross_head"})

    cols: list[tuple[str, str, int]] = []
    for h in self_heads:
        cols.append((f"S{h}", "self_head", h))
    for h in cross_heads:
        cols.append((f"C{h}", "cross_head", h))
    cols.append(("FFN", "ffn", -1))

    lookup = {(a.kind, a.layer, a.head): a.jdla for a in step.attributions}
    vals = [lookup.get((kind, l_idx, h_idx), 0.0) for l_idx in layers for _, kind, h_idx in cols]
    vmax = max((abs(v) for v in vals), default=1.0)

    cell_w = max(24, min(44, 720 // max(1, len(cols))))
    cell_h = 24
    left_pad = 48
    top_pad = 30
    width = left_pad + len(cols) * cell_w + 20
    height = top_pad + len(layers) * cell_h + 24

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Head by layer J-DLA heatmap">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for c_idx, (label, _, _) in enumerate(cols):
        cx = left_pad + c_idx * cell_w + cell_w / 2.0
        parts.append(
            f'<text x="{cx:.1f}" y="18" font-size="10" text-anchor="middle" fill="#334155">'
            f"{html.escape(label)}</text>"
        )
    for r_idx, l_idx in enumerate(layers):
        ry = top_pad + r_idx * cell_h
        parts.append(
            f'<text x="{left_pad - 6}" y="{ry + cell_h * 0.68:.1f}" font-size="10" '
            f'text-anchor="end" fill="#334155">L{l_idx}</text>'
        )
        for c_idx, (label, kind, h_idx) in enumerate(cols):
            val = lookup.get((kind, l_idx, h_idx), 0.0)
            cx = left_pad + c_idx * cell_w
            fill = _diverging_color(val, vmax)
            title = html.escape(f"L{l_idx} {label}: J-DLA={val:+.4f}")
            parts.append(
                f'<rect x="{cx}" y="{ry}" width="{cell_w - 2}" height="{cell_h - 2}" rx="2" '
                f'fill="{fill}" stroke="#e2e8f0"><title>{title}</title></rect>'
            )
    parts.append(
        f'<text x="{left_pad}" y="{height - 6}" font-size="10" fill="#64748b">'
        f"Scale: blue = -{vmax:.3f} (suppress), red = +{vmax:.3f} (promote) | mode={html.escape(step.jdla_mode)}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_layer_trajectory(step: StepTrace) -> str:
    """Renders an inline SVG line chart comparing Logit Lens and Jacobian Lens margin trajectories."""
    ll = step.logit_lens
    jl = step.jacobian_lens
    if not ll:
        return ""
    all_vals = [r.margin for r in ll] + ([] if jl is None else [r.margin for r in jl])
    y_min = min(all_vals + [0.0])
    y_max = max(all_vals + [0.0])
    span = max(y_max - y_min, 1e-6)
    y_lo = y_min - 0.1 * span
    y_hi = y_max + 0.1 * span

    width, height = 640, 210
    pad_l, pad_r, pad_t, pad_b = 54, 20, 20, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n_pts = len(ll)

    def _xy(idx: int, val: float) -> tuple[float, float]:
        x = pad_l + (plot_w * idx / max(1, n_pts - 1))
        y = pad_t + plot_h * (1.0 - (val - y_lo) / max(y_hi - y_lo, 1e-9))
        return x, y

    zero_y = _xy(0, 0.0)[1]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Layer margin trajectory">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{width - pad_r}" y2="{zero_y:.1f}" '
        f'stroke="#94a3b8" stroke-dasharray="4,3"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#cbd5e1"/>',
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#cbd5e1"/>',
    ]

    ll_pts = " ".join(f"{_xy(i, r.margin)[0]:.1f},{_xy(i, r.margin)[1]:.1f}" for i, r in enumerate(ll))
    parts.append(f'<polyline fill="none" stroke="#64748b" stroke-width="2" points="{ll_pts}"/>')
    if jl is not None:
        jl_pts = " ".join(f"{_xy(i, r.margin)[0]:.1f},{_xy(i, r.margin)[1]:.1f}" for i, r in enumerate(jl))
        parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{jl_pts}"/>')

    for i, r in enumerate(ll):
        x, y = _xy(i, r.margin)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#64748b"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" font-size="10" text-anchor="middle" fill="#475569">L{r.layer}</text>'
        )
    if jl is not None:
        for i, r in enumerate(jl):
            x, y = _xy(i, r.margin)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#2563eb"/>')

    parts.append(
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" font-size="10" text-anchor="end" fill="#475569">{y_hi:.2f}</text>'
    )
    parts.append(
        f'<text x="{pad_l - 6}" y="{height - pad_b}" font-size="10" text-anchor="end" fill="#475569">{y_lo:.2f}</text>'
    )
    legend = "Gray: Logit Lens" + (" | Blue: Jacobian Lens" if jl is not None else "")
    parts.append(f'<text x="{pad_l + 6}" y="{pad_t + 12}" font-size="10" fill="#334155">{legend}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    signed: bool = True,
    width: int = 640,
    height: int = 180,
) -> str:
    if not values:
        return ""
    vals = [float(v) for v in values]
    pad_l, pad_r, pad_t, pad_b = 46, 16, 24, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = len(vals)
    bar_w = max(2.0, plot_w / max(1, n))

    if signed:
        vmax = max((abs(v) for v in vals), default=1.0)
        vmax = max(vmax, 1e-9)
        y_zero = pad_t + plot_h / 2.0
    else:
        vmax = max(max(vals), 1e-9)
        y_zero = pad_t + plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="15" font-size="11" font-weight="600" fill="#1e293b">{html.escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{y_zero:.1f}" x2="{width - pad_r}" y2="{y_zero:.1f}" stroke="#94a3b8"/>',
    ]
    step_label = max(1, n // 12)
    for i, v in enumerate(vals):
        x = pad_l + i * bar_w
        if signed:
            h = (abs(v) / vmax) * (plot_h / 2.0)
            y = y_zero - h if v >= 0.0 else y_zero
            fill = "#dc2626" if v >= 0.0 else "#2563eb"
        else:
            h = (max(0.0, v) / vmax) * plot_h
            y = y_zero - h
            fill = "#0f766e"
        tip = html.escape(f"{labels[i]}: {v:+.4f}" if signed else f"{labels[i]}: {v:.4f}")
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bar_w - 1.0):.1f}" height="{max(0.5, h):.1f}" '
            f'fill="{fill}"><title>{tip}</title></rect>'
        )
        if i % step_label == 0:
            parts.append(
                f'<text x="{x + bar_w / 2.0:.1f}" y="{height - 10}" font-size="9" '
                f'text-anchor="middle" fill="#475569">{html.escape(labels[i])}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def render_trace_markdown(
    trace: TranscriptionTrace,
    *,
    lens: JacobianLens | None = None,
    patch_result: CausalPatchResult | None = None,
    mel_result: MelOcclusionResult | None = None,
) -> str:
    """Renders a structured Markdown report for a `TranscriptionTrace` and optional lens/patch/mel analyses."""
    eff_mel = mel_result if mel_result is not None else trace.mel_occlusion
    lines: list[str] = [
        f"# ASR Mechanistic Trace (`{trace.model_family}`)",
        "",
        f"- **Transcript:** `{trace.text}`",
        f"- **Generated tokens:** {len(trace.generated_ids)} (`prompt_len={trace.prompt_len}`)",
        f"- **Telescoping max |err|:** `{trace.telescoping_max_abs_err:.3e}`",
        f"- **Steps traced:** {len(trace.steps)}",
    ]
    if trace.mean_boundary_prob is not None:
        lines.append(f"- **Mean word-boundary prob:** `{trace.mean_boundary_prob:.4f}`")

    lines.extend(["", "## Per-Step Decode Summary", ""])
    lines.append("| Step | Pos | Token | Prob | Contrast Prob | Margin | xAttn H | Centroid | Mode | Top J-DLA |")
    lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for step in trace.steps:
        top3 = sorted(step.attributions, key=lambda a: abs(a.jdla), reverse=True)[:3]
        top_str = ", ".join(
            f"{a.kind}:L{a.layer}" + (f"H{a.head}" if a.head >= 0 else "") + f"({a.jdla:+.3f})" for a in top3
        )
        tok_clean = step.predicted_token.replace("|", "\\|")
        lines.append(
            f"| {step.step_idx} | {step.pos} | `{tok_clean}` | {step.predicted_prob:.3f} | "
            f"{step.contrast_prob:.3f} | {step.margin:+.3f} | {step.cross_attn_entropy:.2f} | "
            f"{step.cross_attn_centroid_frame:.1f} | `{step.jdla_mode}` | {top_str} |"
        )

    if trace.steps:
        s0 = trace.steps[0]
        lines.extend(["", f"## Step {s0.step_idx} Top Component Attributions", ""])
        lines.append("| Component | Layer | Head | DLA | J-DLA |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for a in sorted(s0.attributions, key=lambda x: abs(x.jdla), reverse=True)[:12]:
            lines.append(f"| `{a.kind}` | {a.layer} | {a.head} | {a.dla:+.4f} | {a.jdla:+.4f} |")

        if s0.encoder_frame_vjp_norm:
            peak_f = int(np.argmax(s0.encoder_frame_vjp_norm))
            signed_peak = s0.encoder_frame_vjp_signed[peak_f] if s0.encoder_frame_vjp_signed else 0.0
            lines.extend(
                [
                    "",
                    "## Encoder Frame VJP (Step 0)",
                    "",
                    f"- Frames: {len(s0.encoder_frame_vjp_norm)} | "
                    f"Peak L2 frame: `f{peak_f}` (`norm={s0.encoder_frame_vjp_norm[peak_f]:.4f}`, "
                    f"`signed={signed_peak:+.4f}`)",
                ]
            )

    if lens is not None:
        stats = lens.layer_spectral_stats()
        lines.extend(["", "## Jacobian Lens Spectral Profile", ""])
        lines.append("| Layer | Frob | Top SV | Cond | Eff Rank | Rank90 | Id Cos | Non-Norm |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for st in stats:
            lines.append(
                f"| {int(st['layer'])} | {st['frob_norm']:.3f} | {st['top_singular_value']:.3f} | "
                f"{st['condition_number']:.2f} | {st['effective_rank']:.2f} | {int(st['rank_90'])} | "
                f"{st['identity_cosine']:.3f} | {st['non_normality']:.3f} |"
            )

    if patch_result is not None:
        lines.extend(["", "## Causal Activation Patching Verification", ""])
        pr = "n/a" if patch_result.pearson_r is None else f"{patch_result.pearson_r:.4f}"
        sr = "n/a" if patch_result.spearman_r is None else f"{patch_result.spearman_r:.4f}"
        lines.append(
            f"- Clean margin: `{patch_result.clean_margin:+.3f}` | "
            f"Corrupt margin: `{patch_result.corrupt_margin:+.3f}` | "
            f"Gap: `{patch_result.margin_gap:+.3f}` | Pearson r: `{pr}` | Spearman r: `{sr}`"
        )
        lines.append("")
        lines.append("| Component | Layer | Head | Predicted J-DLA | Actual Restoration | Restoration Frac |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for e in patch_result.entries:
            lines.append(
                f"| `{e['kind']}` | {e['layer']} | {e['head']} | {e['predicted_jdla']:+.4f} | "
                f"{e['actual_restoration']:+.4f} | {e['restoration_fraction']:+.3f} |"
            )

    if eff_mel is not None:
        lines.extend(["", "## Mel-Band & Time-Bin Causal Occlusion", ""])
        lines.append(f"- Baseline margin (step {eff_mel.step_idx}): `{eff_mel.baseline_margin:+.3f}`")
        lines.append("")
        lines.append("| Freq Band (Hz) | Margin Delta |")
        lines.append("| --- | ---: |")
        for (f0, f1), dm in zip(eff_mel.freq_band_edges_hz, eff_mel.freq_margin_deltas, strict=True):
            lines.append(f"| {f0:.0f}–{f1:.0f} | {dm:+.4f} |")

    return "\n".join(lines) + "\n"


def render_trace_html(
    trace: TranscriptionTrace,
    *,
    lens: JacobianLens | None = None,
    patch_result: CausalPatchResult | None = None,
    mel_result: MelOcclusionResult | None = None,
) -> str:
    """Renders a self-contained zero-JS HTML report with inline SVG heatmaps and trajectories."""
    eff_mel = mel_result if mel_result is not None else trace.mel_occlusion
    step0 = trace.steps[0] if trace.steps else None

    step_rows: list[str] = []
    for s in trace.steps:
        top3 = sorted(s.attributions, key=lambda a: abs(a.jdla), reverse=True)[:3]
        top_txt = ", ".join(
            f"{a.kind}:L{a.layer}" + (f"H{a.head}" if a.head >= 0 else "") + f"({a.jdla:+.3f})" for a in top3
        )
        cls = "pos" if s.margin > 0 else "neg"
        step_rows.append(
            "<tr>"
            f"<td>{s.step_idx}</td><td>{s.pos}</td>"
            f"<td><code>{html.escape(s.predicted_token)}</code></td>"
            f"<td>{s.predicted_prob:.3f}</td><td>{s.contrast_prob:.3f}</td>"
            f'<td class="{cls}">{s.margin:+.3f}</td>'
            f"<td>{s.cross_attn_entropy:.2f}</td><td>{s.cross_attn_centroid_frame:.1f}</td>"
            f"<td><code>{html.escape(s.jdla_mode)}</code></td>"
            f"<td>{html.escape(top_txt)}</td>"
            "</tr>"
        )

    sections: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>ASR Mechanistic Trace ({html.escape(trace.model_family)})</title>",
        f"<style>{_BASE_CSS}</style></head><body><div class=\"container\">",
        f"<h1>ASR Mechanistic Trace &mdash; <code>{html.escape(trace.model_family)}</code></h1>",
        f'<div class="meta">Transcript: <code>{html.escape(trace.text)}</code></div>',
        '<div class="cards">',
        f'<div class="card"><div class="label">Generated Tokens</div>'
        f'<div class="value">{len(trace.generated_ids)}</div></div>',
        f'<div class="card"><div class="label">Steps Traced</div><div class="value">{len(trace.steps)}</div></div>',
        f'<div class="card"><div class="label">Telescoping Err</div>'
        f'<div class="value">{trace.telescoping_max_abs_err:.2e}</div></div>',
        f'<div class="card"><div class="label">Step-0 Margin</div>'
        f'<div class="value">{(step0.margin if step0 else 0.0):+.3f}</div></div>',
        "</div>",
        '<h2>Decode Steps</h2><div class="panel"><table><thead><tr>'
        "<th>Step</th><th>Pos</th><th>Token</th><th>Prob</th><th>Contrast</th><th>Margin</th>"
        "<th>xAttn H</th><th>Centroid</th><th>J-DLA Mode</th><th>Top Components</th>"
        f"</tr></thead><tbody>{''.join(step_rows)}</tbody></table></div>",
    ]

    if step0 is not None:
        sections.append(f'<h2>Head &times; Layer J-DLA Heatmap (Step {step0.step_idx})</h2>')
        sections.append(f'<div class="panel">{_svg_jdla_heatmap(step0)}</div>')
        sections.append(f'<h2>Layer Margin Trajectory (Step {step0.step_idx})</h2>')
        sections.append(f'<div class="panel">{_svg_layer_trajectory(step0)}</div>')

        if step0.encoder_frame_vjp_norm:
            f_labels = [f"f{i}" for i in range(len(step0.encoder_frame_vjp_norm))]
            sections.append("<h2>Encoder Frame VJP Attribution (Step 0)</h2>")
            sections.append(
                '<div class="panel">'
                + _svg_bar_chart(
                    f_labels,
                    step0.encoder_frame_vjp_norm,
                    title="Unsigned L2 Frame VJP Norm",
                    signed=False,
                )
                + (
                    _svg_bar_chart(
                        f_labels,
                        step0.encoder_frame_vjp_signed,
                        title="Signed Directional Frame VJP (grad . enc)",
                        signed=True,
                    )
                    if step0.encoder_frame_vjp_signed
                    else ""
                )
                + "</div>"
            )

    if lens is not None:
        stats = lens.layer_spectral_stats()
        rows_html = "".join(
            f"<tr><td>L{int(st['layer'])}</td><td>{st['frob_norm']:.3f}</td><td>{st['top_singular_value']:.3f}</td>"
            f"<td>{st['condition_number']:.2f}</td><td>{st['effective_rank']:.2f}</td><td>{int(st['rank_90'])}</td>"
            f"<td>{st['identity_cosine']:.3f}</td><td>{st['non_normality']:.3f}</td></tr>"
            for st in stats
        )
        sections.append("<h2>Jacobian Lens Spectral Profile</h2>")
        sections.append(
            '<div class="panel"><table><thead><tr>'
            "<th>Layer</th><th>Frob</th><th>Top SV</th><th>Cond</th><th>Eff Rank</th><th>Rank 90</th>"
            f"<th>Id Cosine</th><th>Non-Normality</th></tr></thead><tbody>{rows_html}</tbody></table></div>"
        )

    if patch_result is not None:
        p_rows = "".join(
            f"<tr><td><code>{html.escape(str(e['kind']))}</code></td><td>{e['layer']}</td><td>{e['head']}</td>"
            f"<td>{e['predicted_jdla']:+.4f}</td><td>{e['actual_restoration']:+.4f}</td>"
            f"<td>{e['restoration_fraction']:+.3f}</td></tr>"
            for e in patch_result.entries
        )
        pr = "n/a" if patch_result.pearson_r is None else f"{patch_result.pearson_r:.4f}"
        sr = "n/a" if patch_result.spearman_r is None else f"{patch_result.spearman_r:.4f}"
        sections.append("<h2>Causal Patching Verification</h2>")
        sections.append(
            f'<div class="panel"><div class="meta">Clean={patch_result.clean_margin:+.3f}, '
            f"Corrupt={patch_result.corrupt_margin:+.3f}, Pearson r={pr}, Spearman r={sr}</div>"
            "<table><thead><tr><th>Component</th><th>Layer</th><th>Head</th><th>Predicted J-DLA</th>"
            f"<th>Actual Restoration</th><th>Frac</th></tr></thead><tbody>{p_rows}</tbody></table></div>"
        )

    if eff_mel is not None:
        fb_labels = [f"{int(lo)}-{int(hi)}" for lo, hi in eff_mel.freq_band_edges_hz]
        tb_labels = [f"{lo:.2f}s" for lo, _ in eff_mel.time_bin_edges_sec]
        sections.append("<h2>Mel-Band &amp; Time-Bin Causal Occlusion</h2>")
        sections.append(
            '<div class="panel">'
            + _svg_bar_chart(fb_labels, eff_mel.freq_margin_deltas, title="Frequency-Band Margin Delta", signed=True)
            + _svg_bar_chart(tb_labels, eff_mel.time_margin_deltas, title="Time-Bin Margin Delta", signed=True)
            + "</div>"
        )

    sections.append("</div></body></html>\n")
    return "\n".join(sections)


def render_diff_markdown(diff: CheckpointDiffResult) -> str:
    """Renders a Markdown checkpoint comparison report covering text diffs, margins, KL, and lens CKA."""
    lines: list[str] = [
        "# ASR Checkpoint Comparison Report",
        "",
        f"- **Clips evaluated:** {diff.n_clips}",
        f"- **Transcript changes:** {diff.n_text_diffs} / {diff.n_clips}",
        f"- **Mean step-0 margin delta (B - A):** `{diff.mean_step0_margin_delta:+.4f}`",
        f"- **Mean full-transcript KL:** `{diff.mean_kl:.6f}` | **Max KL:** `{diff.max_kl:.6f}`",
        "",
        "## Per-Clip Comparison",
        "",
        "| Clip | Changed | Text A | Text B | Margin A | Margin B | Delta | Mean KL | Max KL | Top Shift |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for c in diff.clips:
        ts = c["top_attribution_shift"]
        head_tag = f"H{ts['head']}" if ts["head"] >= 0 else ""
        ts_str = f"{ts['kind']}:L{ts['layer']}{head_tag}({ts['delta']:+.3f})"
        ta = str(c["text_a"]).replace("|", "\\|")
        tb = str(c["text_b"]).replace("|", "\\|")
        lines.append(
            f"| `{c['name']}` | {'YES' if c['text_changed'] else 'no'} | `{ta}` | `{tb}` | "
            f"{c['step0_margin_a']:+.3f} | {c['step0_margin_b']:+.3f} | {c['step0_margin_delta']:+.3f} | "
            f"{c['mean_kl']:.5f} | {c['max_kl']:.5f} | {ts_str} |"
        )

    if diff.lens_comparison is not None:
        lc = diff.lens_comparison
        lines.extend(
            [
                "",
                "## Jacobian Lens Comparison",
                "",
                f"- **Mean linear CKA:** `{lc['mean_linear_cka']:.5f}` | **Min CKA:** `{lc['min_linear_cka']:.5f}`",
                f"- **Mean rel Frob diff:** `{lc['mean_rel_frob_diff']:.5f}` | "
                f"**Mean cosine alignment:** `{lc['mean_cosine_alignment']:.5f}`",
                "",
                "| Layer | Rel Frob Diff | Cosine | Linear CKA | Top SV Delta | Eff Rank Delta |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in lc["layers"]:
            lines.append(
                f"| {int(row['layer'])} | {row['rel_frob_diff']:.5f} | {row['cosine_alignment']:.5f} | "
                f"{row['linear_cka']:.5f} | {row['top_sv_delta']:+.4f} | {row['effective_rank_delta']:+.4f} |"
            )

    return "\n".join(lines) + "\n"


def render_diff_html(diff: CheckpointDiffResult) -> str:
    """Renders a self-contained zero-JS HTML checkpoint comparison report with inline SVG charts."""
    rows_html: list[str] = []
    clip_names = [str(c["name"]) for c in diff.clips]
    margin_deltas = [float(c["step0_margin_delta"]) for c in diff.clips]
    mean_kls = [float(c["mean_kl"]) for c in diff.clips]

    for c in diff.clips:
        ts = c["top_attribution_shift"]
        head_tag = f"H{ts['head']}" if ts["head"] >= 0 else ""
        ts_str = f"{ts['kind']}:L{ts['layer']}{head_tag}({ts['delta']:+.3f})"
        cls = "pos" if c["step0_margin_delta"] > 0 else "neg"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(c['name']))}</code></td>"
            f"<td>{'YES' if c['text_changed'] else 'no'}</td>"
            f"<td><code>{html.escape(str(c['text_a']))}</code></td>"
            f"<td><code>{html.escape(str(c['text_b']))}</code></td>"
            f"<td>{c['step0_margin_a']:+.3f}</td><td>{c['step0_margin_b']:+.3f}</td>"
            f'<td class="{cls}">{c["step0_margin_delta"]:+.3f}</td>'
            f"<td>{c['mean_kl']:.5f}</td><td>{c['max_kl']:.5f}</td>"
            f"<td>{html.escape(ts_str)}</td>"
            "</tr>"
        )

    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<title>ASR Checkpoint Diff Report</title>",
        f"<style>{_BASE_CSS}</style></head><body><div class=\"container\">",
        "<h1>ASR Checkpoint Comparison Report</h1>",
        '<div class="cards">',
        f'<div class="card"><div class="label">Clips</div><div class="value">{diff.n_clips}</div></div>',
        f'<div class="card"><div class="label">Text Diffs</div><div class="value">{diff.n_text_diffs}</div></div>',
        f'<div class="card"><div class="label">Mean Margin Delta</div>'
        f'<div class="value">{diff.mean_step0_margin_delta:+.3f}</div></div>',
        f'<div class="card"><div class="label">Mean / Max KL</div>'
        f'<div class="value">{diff.mean_kl:.4f} / {diff.max_kl:.4f}</div></div>',
        "</div>",
        '<h2>Per-Clip Metrics</h2><div class="panel">'
        + _svg_bar_chart(clip_names, margin_deltas, title="Step-0 Margin Delta (B - A)", signed=True)
        + _svg_bar_chart(clip_names, mean_kls, title="Full-Transcript Mean KL Divergence", signed=False)
        + "</div>",
        '<h2>Clip Table</h2><div class="panel"><table><thead><tr>'
        "<th>Clip</th><th>Changed</th><th>Text A</th><th>Text B</th><th>Margin A</th><th>Margin B</th>"
        f"<th>Delta</th><th>Mean KL</th><th>Max KL</th><th>Top Shift</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>",
    ]

    if diff.lens_comparison is not None:
        lc = diff.lens_comparison
        l_labels = [f"L{int(r['layer'])}" for r in lc["layers"]]
        l_ckas = [float(r["linear_cka"]) for r in lc["layers"]]
        parts.append("<h2>Jacobian Lens Linear CKA</h2>")
        parts.append(
            '<div class="panel">'
            + _svg_bar_chart(l_labels, l_ckas, title="Layer-by-Layer Jacobian Linear CKA", signed=False)
            + "</div>"
        )

    parts.append("</div></body></html>\n")
    return "\n".join(parts)


__all__ = [
    "render_diff_html",
    "render_diff_markdown",
    "render_trace_html",
    "render_trace_markdown",
]
