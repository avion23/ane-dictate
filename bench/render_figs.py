# /// script
# requires-python = '>=3.11'
# dependencies = ['matplotlib>=3.9', 'numpy>=2.0']
# ///
"""Render the README performance figures from ``bench/results/v2_m4_max.json``.

Usage, from the repository root::

    python3.13 bench/render_figs.py          # regenerate assets/perf-{latency,accuracy}-{light,dark}.svg
    python3.13 bench/render_figs.py --check  # exit 1 when a committed SVG differs from a fresh render

Output is byte-reproducible: text is written as glyph paths (``svg.fonttype = "path"``) in
matplotlib's bundled DejaVu Sans, clip-path ids are salted (``svg.hashsalt``) and the ``Date``
metadata is dropped, so the bytes depend only on the JSON, this script and the matplotlib/numpy
versions. Every text is audited after layout: nothing smaller than 10 pt, no two labels
overlapping, nothing spilling out of its card.
"""

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "bench" / "results" / "v2_m4_max.json"
ASSET_DIR = ROOT / "assets"
HASHSALT = "ane-dictate-figs-v1"
FONT_FAMILY = "DejaVu Sans"  # bundled in matplotlib's mpl-data, so glyph outlines never depend on the OS
MIN_FONT_PT = 10.0
Z_95 = 1.959963984540054  # two-sided 95% normal quantile, scipy.stats.norm.ppf(0.975)
STAGE_ROUNDING_TOL_MS = 0.02  # stages and totals are reported to 10 us; absorb exactly that much rounding

RC = {"font.family": FONT_FAMILY, "svg.fonttype": "path", "svg.hashsalt": HASHSALT, "figure.dpi": 100}


class LayoutError(RuntimeError):
    """A rendered label is too small, overlaps another, or leaves its card."""


@dataclass(frozen=True)
class Theme:
    key: str
    canvas: str
    panel: str
    border: str
    text: str
    muted: str
    grid: str
    baseline: str
    neutral: str
    frontend: str
    frontend_text: str
    ane: str
    on_ane: str
    cpu: str
    on_cpu: str
    stock: str
    q4: str


THEMES = (
    Theme(
        key="light",
        canvas="#FFFFFF",
        panel="#F8FAFC",
        border="#E2E8F0",
        text="#0F172A",
        muted="#475569",
        grid="#E2E8F0",
        baseline="#CBD5E1",
        neutral="#94A3B8",
        frontend="#D97706",
        frontend_text="#B45309",
        ane="#059669",
        on_ane="#FFFFFF",
        cpu="#2563EB",
        on_cpu="#FFFFFF",
        stock="#E11D48",
        q4="#64748B",
    ),
    Theme(
        key="dark",
        canvas="#0D1117",
        panel="#161B22",
        border="#30363D",
        text="#F0F6FC",
        muted="#8B949E",
        grid="#21262D",
        baseline="#30363D",
        neutral="#6E7681",
        frontend="#F59E0B",
        frontend_text="#F59E0B",
        ane="#34D399",
        on_ane="#0D1117",
        cpu="#60A5FA",
        on_cpu="#0D1117",
        stock="#FB7185",
        q4="#94A3B8",
    ),
)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def load_results(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc


def wilson_pct(errors: np.ndarray, n: int, z: float = Z_95) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wilson score interval, in percent, for ``errors`` out of ``n`` trials."""
    p = errors / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return 100 * (centre - half), 100 * (centre + half)


def stage_shares(workload: dict) -> list[tuple[str, float]]:
    """Stage shares in percent of total latency, summing to exactly 100.

    A residual beyond reporting rounding (total minus the three stages) is kept as an explicit
    ``other`` share instead of being folded into a stage; a residual within rounding is absorbed.
    """
    total = workload["total_ms"]
    stages = workload["stages_ms"]
    residual = total - sum(stages.values())
    if residual < -STAGE_ROUNDING_TOL_MS:
        raise ValueError(f"{workload['id']}: stages exceed total latency by {-residual:.2f} ms")
    if residual <= STAGE_ROUNDING_TOL_MS:
        scale = 100 / sum(stages.values())
        return [(key, value * scale) for key, value in stages.items()]
    shares = [(key, 100 * value / total) for key, value in stages.items()]
    return shares + [("other", 100 * residual / total)]


def validate(data: dict) -> None:
    """Refuse to plot numbers that are internally inconsistent."""
    problems: list[str] = []
    for workload in data["latency"]["workloads"]:
        recomputed = workload["audio_s"] * 1000 / workload["total_ms"]
        if abs(recomputed - workload["rtfx"]) > 0.6:
            problems.append(f"{workload['id']}: rtfx {workload['rtfx']} != audio / latency {recomputed:.2f}")
        if "stages_ms" in workload:
            try:
                stage_shares(workload)
            except ValueError as exc:
                problems.append(str(exc))
    sweep = data["snr_sweep"]
    n = sweep["n_words_per_level"]
    for key, series in sweep["series"].items():
        if len(series["errors"]) != len(sweep["levels_db"]) or len(series["wer_pct"]) != len(sweep["levels_db"]):
            problems.append(f"snr_sweep.{key}: length mismatch with levels_db")
            continue
        recomputed = 100 * np.array(series["errors"]) / n
        if not np.allclose(recomputed, series["wer_pct"], atol=0.0051):
            problems.append(f"snr_sweep.{key}: wer_pct {series['wer_pct']} != errors / {n} {recomputed.round(2)}")
    for key, result in data["corpus_6lang"]["results"].items():
        low, high = result["ci95"]
        if not low <= result["wer_pct"] <= high:
            problems.append(f"corpus_6lang.{key}: {result['wer_pct']} outside its CI {result['ci95']}")
    for suite in data["hallucination_repair"]["suites"]:
        if not 0 <= suite["repaired"] <= suite["stock"] <= suite["n"]:
            problems.append(f"hallucination_repair.{suite['id']}: need 0 <= repaired <= stock <= n")
    if problems:
        raise SystemExit(f"{RESULTS_JSON.name} is inconsistent:\n  " + "\n  ".join(problems))


def workloads_by_id(data: dict, *ids: str) -> list[dict]:
    index = {workload["id"]: workload for workload in data["latency"]["workloads"]}
    missing = [key for key in ids if key not in index]
    if missing:
        raise SystemExit(f"unknown workload ids {missing}; have {sorted(index)}")
    return [index[key] for key in ids]


# --------------------------------------------------------------------------------------------
# Layout primitives (all coordinates in inches, origin bottom-left)
# --------------------------------------------------------------------------------------------


class Canvas:
    """A figure whose layout is expressed in inches from the bottom-left corner."""

    def __init__(self, width: float, height: float, theme: Theme) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.fig = Figure(figsize=(width, height))
        self.fig.patch.set_facecolor("none")
        FigureCanvasAgg(self.fig)
        self.cards: list[tuple[float, float, float, float]] = []

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str,
        edge: str,
        radius: float = 0.16,
        lw: float = 1.0,
    ) -> None:
        self.fig.add_artist(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                transform=self.fig.dpi_scale_trans,
                facecolor=fill,
                edgecolor=edge,
                linewidth=lw,
                zorder=-10,
            )
        )

    def panel(self, x: float, y: float, w: float, h: float) -> None:
        self.cards.append((x, y, x + w, y + h))
        self.card(x, y, w, h, fill=self.theme.panel, edge=self.theme.border, radius=0.14)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float,
        color: str,
        weight: str = "normal",
        ha: str = "left",
    ) -> Text:
        return self.fig.text(
            x / self.width,
            y / self.height,
            s,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=ha,
            va="baseline",
        )

    def axes(self, x: float, y: float, w: float, h: float) -> Axes:
        return self.fig.add_axes([x / self.width, y / self.height, w / self.width, h / self.height])


def strip_axes(ax: Axes, theme: Theme) -> None:
    ax.set_facecolor("none")  # let the panel colour show through in both themes
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=10.5, colors=theme.muted, pad=3)
    ax.set_axisbelow(True)


def two_line_row_label(ax: Axes, y: float, first: str, second: str, theme: Theme) -> None:
    """Row label to the left of the axes: a crisp first line and a muted second line."""
    for line, offset, color in ((first, 6.5, theme.text), (second, -6.5, theme.muted)):
        ax.annotate(
            line,
            (0, y),
            xycoords=("axes fraction", "data"),
            xytext=(-9, offset),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10.5,
            color=color,
            annotation_clip=False,
        )


# --------------------------------------------------------------------------------------------
# Figure 1: latency
# --------------------------------------------------------------------------------------------

THROUGHPUT_ROWS = (
    "m4max_q8_long_en",
    "m4max_q4_long_en",
    "m4max_q4_short_en",
    "m4max_q8_short_en",
    "a16_q4_ios",
)
STAGE_ROWS = ("m4max_q8_short_en", "m4max_q4_short_en", "a16_q4_ios")
STAGE_LEGEND = {
    "frontend": "Frontend",
    "ane_encoder": "ANE Encoder",
    "cpu_decoder": "NEON CPU Decoder",
    "other": "Other",
}
# matplotlib fills legend columns top-to-bottom; this order reads across in the bars' left-to-right order
STAGE_LEGEND_ORDER = ("frontend", "cpu_decoder", "ane_encoder", "other")


def throughput_label(workload: dict) -> tuple[str, str]:
    audio = f"{workload['audio_s']:.1f} s"
    if workload["platform"] == "M4 Max":
        overlap = f" · {workload['overlap'].replace('||', '‖')}" if "overlap" in workload else ""
        return f"M4 Max · {workload['precision'].upper()}", f"{audio}{overlap}"
    return "iPhone 14 Pro Max", f"A16 · {workload['precision'].upper()} · {audio}*"


def stage_colors(theme: Theme) -> dict[str, tuple[str, str]]:
    return {
        "frontend": (theme.frontend, theme.frontend_text),
        "ane_encoder": (theme.ane, theme.on_ane),
        "cpu_decoder": (theme.cpu, theme.on_cpu),
        "other": (theme.neutral, theme.text),
    }


def latency_throughput_panel(cv: Canvas, data: dict, *, x: float, y: float, w: float, h: float) -> None:
    theme = cv.theme
    cv.panel(x, y, w, h)
    cv.text(x + 0.18, y + h - 0.30, "Real-time throughput", size=12.5, color=theme.text, weight="bold")
    rows = workloads_by_id(data, *THROUGHPUT_ROWS)

    label_column = 1.70
    ax = cv.axes(x + 0.18 + label_column, y + 0.30, w - 0.18 - label_column - 0.20, h - 0.30 - 0.16 - 0.30)
    strip_axes(ax, theme)
    positions = np.arange(len(rows))
    ax.set_ylim(len(rows) - 0.5, -0.5)  # first row on top
    ax.set_xlim(0, 250)  # headroom keeps every value label inside the plot area
    ax.set_yticks(positions, [""] * len(rows))
    ax.set_xticks([50, 100, 150, 200])
    ax.xaxis.grid(True, color=theme.grid, linewidth=0.8)
    ax.axvline(0, color=theme.baseline, linewidth=1.0, zorder=2)
    for row, workload in enumerate(rows):
        bar_color = theme.ane if workload["platform"] == "M4 Max" else theme.neutral
        ax.barh(row, workload["rtfx"], height=0.36, color=bar_color, zorder=3)
        ax.annotate(
            f"{workload['rtfx']:.0f}×  ({workload['total_ms']:.0f} ms)",
            (workload["rtfx"], row),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=theme.text,
            annotation_clip=False,
        )
        first, second = throughput_label(workload)
        two_line_row_label(ax, row, first, second, theme)


def latency_stages_panel(cv: Canvas, data: dict, *, x: float, y: float, w: float, h: float) -> None:
    theme = cv.theme
    cv.panel(x, y, w, h)
    cv.text(x + 0.18, y + h - 0.30, "Single-chunk stage composition", size=12.5, color=theme.text, weight="bold")
    cv.text(
        x + 0.18,
        y + h - 0.52,
        "Latency share · M4 Max ANE-bound, A16 decoder-bound",
        size=10.5,
        color=theme.muted,
    )
    rows = workloads_by_id(data, *STAGE_ROWS)
    colors = stage_colors(theme)

    label_column = 1.70
    ax = cv.axes(x + 0.18 + label_column, y + 0.20, w - 0.18 - label_column - 0.18, h - 0.52 - 0.17 - 0.52 - 0.20)
    strip_axes(ax, theme)
    positions = np.arange(len(rows))
    ax.set_ylim(len(rows) - 0.5, -0.9)  # extra headroom for the label above the narrow frontend segment
    ax.set_xlim(0, 100)
    ax.set_yticks(positions, [""] * len(rows))
    ax.set_xticks([])
    for row, workload in enumerate(rows):
        left = 0.0
        for key, share in stage_shares(workload):
            fill, on_fill = colors[key]
            ax.barh(row, share, left=left, height=0.52, color=fill, edgecolor=theme.panel, linewidth=1.2, zorder=3)
            if share >= 12:
                ax.annotate(
                    f"{share:.0f}%",
                    (left + share / 2, row),
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color=on_fill,
                    zorder=4,
                )
            elif key == "frontend":  # too narrow to hold its label: print it just above the bar's start
                ax.annotate(
                    f"{share:.0f}%",
                    (0, row),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                    color=theme.frontend_text,
                    zorder=4,
                )
            left += share
        first, second = throughput_label(workload)
        if workload["platform"] == "M4 Max":
            second = f"{workload['precision'].upper()} · {second}"
        two_line_row_label(ax, row, first, second, theme)
    ax.legend(
        handles=[
            Patch(facecolor=colors[key][0], edgecolor="none", label=STAGE_LEGEND[key]) for key in STAGE_LEGEND_ORDER
        ],
        loc="lower left",  # sits on top of the plot area, starting at the panel's left padding
        bbox_to_anchor=(-(0.18 + label_column) / (w - 0.18 - label_column - 0.18), 1.0),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        labelcolor=theme.muted,
        handlelength=1.1,
        handleheight=1.0,
        handletextpad=0.5,
        columnspacing=1.6,
        borderaxespad=0.25,
    )


def build_latency_figure(data: dict, theme: Theme) -> Canvas:
    cv = Canvas(11.2, 4.4, theme)
    cv.card(0.03, 0.03, 11.14, 4.34, fill=theme.canvas, edge=theme.border, radius=0.18)
    cv.text(
        0.45,
        4.00,
        "119–136× real-time transcription on M4 Max — with 0% GPU",
        size=16,
        color=theme.text,
        weight="bold",
    )
    cv.text(
        0.45,
        3.75,
        "Cohere Transcribe 2.0 v2 · RTFx = clip audio seconds ÷ wall-clock seconds · "
        "warm-daemon medians, prefix cache active · 0% GPU",
        size=11,
        color=theme.muted,
    )
    cv.text(
        0.45,
        0.33,
        "*A16 pre-pw2 capture · Daemon footprint 62–73 MB (weights hosted in aned) · "
        "Warm medians (prefix cache active).",
        size=10.5,
        color=theme.muted,
    )
    latency_throughput_panel(cv, data, x=0.42, y=0.60, w=5.50, h=2.96)
    latency_stages_panel(cv, data, x=6.22, y=0.60, w=4.56, h=2.96)
    return cv


# --------------------------------------------------------------------------------------------
# Figure 2: accuracy
# --------------------------------------------------------------------------------------------


def accuracy_noise_panel(cv: Canvas, data: dict, *, x: float, y: float, w: float, h: float) -> None:
    theme = cv.theme
    cv.panel(x, y, w, h)
    cv.text(x + 0.18, y + h - 0.30, "Noise robustness", size=12.5, color=theme.text, weight="bold")
    cv.text(
        x + 0.18,
        y + h - 0.52,
        "Norm WER (%) · lower is better · 131 words per level, --lang auto",
        size=10.5,
        color=theme.muted,
    )
    sweep = data["snr_sweep"]
    levels = np.array(sweep["levels_db"], dtype=float)
    n = sweep["n_words_per_level"]
    series = {}
    for key, style in (("q8_v2", "q8"), ("q4_v2", "q4")):
        entry = sweep["series"][key]
        errors = np.array(entry["errors"], dtype=float)
        low, high = wilson_pct(errors, n)
        series[style] = (errors, np.array(entry["wer_pct"], dtype=float), low, high)

    ax = cv.axes(x + 0.18 + 0.52, y + 0.60, w - 0.18 - 0.52 - 0.18, h - 0.52 - 0.16 - 0.60)
    strip_axes(ax, theme)
    ax.set_xlim(levels[0], levels[-1])  # inverted: cleanest on the left, noisiest on the right
    ax.set_ylim(-1.5, 50)
    ax.set_xticks([25, 20, 15, 10, 5, 0, -5], ["+25", "+20", "+15", "+10", "+5", "0", "−5"])
    ax.set_yticks([0, 10, 20, 30, 40], ["0%", "10%", "20%", "30%", "40%"])
    ax.yaxis.grid(True, color=theme.grid, linewidth=0.8)
    ax.axhline(0, color=theme.baseline, linewidth=1.0, zorder=2)
    ax.set_xlabel("SNR (dB) · cleaner on the left, noisier on the right", fontsize=10.5, color=theme.muted, labelpad=6)

    q4_errors, q4_y, q4_low, q4_high = series["q4"]
    q8_errors, q8_y, q8_low, q8_high = series["q8"]
    ax.fill_between(levels, q8_low, q8_high, color=theme.ane, alpha=0.16, linewidth=0, zorder=2)
    q8_line, = ax.plot(
        levels, q8_y, color=theme.ane, linewidth=2.6, marker="o", markersize=7.5,
        markeredgecolor=theme.panel, markeredgewidth=1.2, solid_capstyle="round", clip_on=False, zorder=5,
    )
    ax.errorbar(levels, q8_y, yerr=np.vstack([q8_y - q8_low, q8_high - q8_y]), fmt="none", ecolor=theme.ane,
                elinewidth=1.3, capsize=3.5, capthick=1.3, clip_on=False, zorder=4)
    ax.fill_between(levels, q4_low, q4_high, color=theme.q4, alpha=0.10, linewidth=0, zorder=1)
    q4_line, = ax.plot(
        levels, q4_y, color=theme.q4, linewidth=1.5, linestyle=(0, (4, 2.5)), marker="s", markersize=5.5,
        markerfacecolor=theme.panel, markeredgecolor=theme.q4, markeredgewidth=1.5, clip_on=False, zorder=6,
    )
    ax.errorbar(levels, q4_y, yerr=np.vstack([q4_y - q4_low, q4_high - q4_y]), fmt="none", ecolor=theme.q4,
                elinewidth=1.0, capsize=2.5, capthick=1.0, clip_on=False, zorder=6)

    # Exact counts and Wilson intervals for the three regimes, in the empty region above the data.
    q8_range = f"{int(q8_errors[:3].min())}–{int(q8_errors[:3].max())}"
    q4_range = f"{int(q4_errors[:3].min())}–{int(q4_errors[:3].max())}"
    notes = (
        f"+25…+5 dB: Q8 {q8_range} of {n} words · Q4 {q4_range} of {n}",
        f"0 dB: Q8 {q8_y[3]:.1f}% [{q8_low[3]:.1f}–{q8_high[3]:.1f}] · "
        f"Q4 {q4_y[3]:.1f}% [{q4_low[3]:.1f}–{q4_high[3]:.1f}]",
        f"−5 dB: Q8 {q8_y[4]:.1f}% [{q8_low[4]:.1f}–{q8_high[4]:.1f}] · "
        f"Q4 {q4_y[4]:.1f}% [{q4_low[4]:.1f}–{q4_high[4]:.1f}]",
    )
    for note, note_y in zip(notes, (45.0, 40.0, 35.0), strict=True):
        ax.annotate(note, (24.2, note_y), ha="left", va="center", fontsize=10.5, color=theme.text)
    ax.legend(
        handles=[q8_line, q4_line],
        labels=["Q8 · default", "Q4 · compact"],
        loc="center right",  # in the panel header, opposite the title
        bbox_to_anchor=(x + w - 0.18, y + h - 0.30 + 0.065),
        bbox_transform=cv.fig.dpi_scale_trans,
        ncol=2,
        frameon=False,
        fontsize=10.5,
        labelcolor=theme.muted,
        handlelength=2.2,
        handletextpad=0.6,
        columnspacing=1.6,
        borderaxespad=0.0,
    )


def accuracy_repair_panel(cv: Canvas, data: dict, *, x: float, y: float, w: float, h: float) -> None:
    theme = cv.theme
    cv.panel(x, y, w, h)
    cv.text(x + 0.18, y + h - 0.30, "Non-speech hallucination rate", size=12.5, color=theme.text, weight="bold")
    cv.text(
        x + 0.18,
        y + h - 0.52,
        "Stock → repaired v2 · % of evals, lower is better",
        size=10.5,
        color=theme.muted,
    )
    suites = data["hallucination_repair"]["suites"]

    label_column = 1.80
    axes_width = w - 0.18 - label_column - 0.18
    ax = cv.axes(x + 0.18 + label_column, y + 0.30, axes_width, h - 0.52 - 0.17 - 0.38 - 0.30)
    strip_axes(ax, theme)
    positions = np.arange(len(suites))
    ax.set_ylim(len(suites) - 0.5, -0.5)
    ax.set_xlim(-0.4, 8.4)
    ax.set_yticks(positions, [""] * len(suites))
    ax.set_xticks([0, 2, 4, 6, 8], ["0%", "2%", "4%", "6%", "8%"])
    ax.xaxis.grid(True, color=theme.grid, linewidth=0.8)
    ax.axvline(0, color=theme.baseline, linewidth=1.0, zorder=2)

    def dot(value: float, row: int, color: str, size: float, zorder: int) -> None:
        ax.plot(
            value,
            row,
            "o",
            markersize=size,
            color=color,
            markeredgecolor=theme.panel,
            markeredgewidth=1.2,
            zorder=zorder,
        )

    for row, suite in enumerate(suites):
        n = suite["n"]
        stock = 100 * suite["stock"] / n
        repaired = 100 * suite["repaired"] / n
        ax.annotate(
            "",
            xy=(repaired, row),
            xytext=(stock, row),
            arrowprops=dict(
                arrowstyle="-|>", color=theme.muted, linewidth=1.5, shrinkA=8, shrinkB=8, mutation_scale=10
            ),
        )
        dot(stock, row, theme.stock, 10.5, 4)
        dot(repaired, row, theme.ane, 12, 5)
        ax.annotate(
            f"{stock:.1f}% ({suite['stock']})",
            (stock, row),
            xytext=(0, 8),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=theme.stock,
        )
        label = f"{repaired:.1f}% ({suite['repaired']})"
        if suite["repaired"] == 0:  # zero events: quote the exact one-sided Wilson upper bound instead
            label += f" · 95% ub {wilson_pct(np.array([0]), n)[1][0]:.1f}%"
        ax.annotate(
            label,
            (repaired, row),
            xytext=(10, -8),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color=theme.text,
        )
        two_line_row_label(ax, row, suite["label"], f"(n={n:,})", theme)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=theme.stock, markersize=9, label="Stock 2.0B"),
            Line2D([], [], marker="o", linestyle="none", color=theme.ane, markersize=9, label="Repaired v2 (L5–L7)"),
        ],
        loc="lower left",  # sits on top of the plot area, starting at the panel's left padding
        bbox_to_anchor=(-(0.18 + label_column) / axes_width, 1.0),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        labelcolor=theme.muted,
        handletextpad=0.4,
        columnspacing=1.6,
        borderaxespad=0.3,
    )


def build_accuracy_figure(data: dict, theme: Theme) -> Canvas:
    cv = Canvas(11.2, 4.6, theme)
    cv.card(0.03, 0.03, 11.14, 4.54, fill=theme.canvas, edge=theme.border, radius=0.18)
    cv.text(
        0.45,
        4.20,
        "≤ 0.8% WER down to +5 dB (Q8) · 90–100% fewer non-speech hallucinations",
        size=16,
        color=theme.text,
        weight="bold",
    )
    cv.text(
        0.45,
        3.95,
        "Cohere Transcribe 2.0 (2.0B) v2 on M4 Max ANE · bands = exact Wilson 95% CIs · "
        "repair = L5–L7 exact-VJP weight edit",
        size=11,
        color=theme.muted,
    )
    corpus = data["corpus_6lang"]["results"]
    q8_corpus, q4_corpus = corpus["q8_v2_corpus"], corpus["q4_v2_corpus"]
    speech = data["hallucination_repair"]["speech_preservation"]
    delta_low, delta_high = speech["ci95_pp"]
    cv.text(
        0.45,
        0.50,
        f"Speech preservation: {speech['clips_tied']}/{speech['clips_total']} {speech['suite']} clips "
        f"with unchanged error counts — Δ {speech['delta_pp']:.2f} pp [{delta_low:.2f}–{delta_high:.2f}] "
        f"(N = {speech['n_ref_words']:,}).",
        size=10.5,
        color=theme.muted,
    )
    cv.text(
        0.45,
        0.29,
        f"6-language locked_strat600 OpenASR WER (N = {data['corpus_6lang']['n_open_asr']:,}): "
        f"Q8 {q8_corpus['wer_pct']:.2f}% [{q8_corpus['ci95'][0]:.2f}–{q8_corpus['ci95'][1]:.2f}] · "
        f"Q4 {q4_corpus['wer_pct']:.2f}% [{q4_corpus['ci95'][0]:.2f}–{q4_corpus['ci95'][1]:.2f}].",
        size=10.5,
        color=theme.muted,
    )
    accuracy_noise_panel(cv, data, x=0.36, y=0.76, w=5.52, h=3.00)
    accuracy_repair_panel(cv, data, x=6.14, y=0.76, w=4.70, h=3.00)
    return cv


# --------------------------------------------------------------------------------------------
# Audit, render, CLI
# --------------------------------------------------------------------------------------------


def visible_texts(artist: Artist) -> list[Text]:
    """Every non-empty, visible Text that the artist tree will actually draw."""
    if not artist.get_visible():
        return []
    if isinstance(artist, Text):
        return [artist] if artist.get_text().strip() else []
    found: list[Text] = []
    for child in artist.get_children():
        found.extend(visible_texts(child))
    return found


Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def _bbox(box: Bbox) -> Box:
    return box.x0, box.y0, box.x1, box.y1


def _fmt(box: Box) -> tuple[float, ...]:
    return tuple(float(round(v, 2)) for v in box)


def _inside(inner: Box, outer: Box, tol: float) -> bool:
    return (
        inner[0] >= outer[0] - tol
        and inner[1] >= outer[1] - tol
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _overlap(a: Box, b: Box, tol: float) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol


def load_glyphs() -> FT2Font:
    """Resolve the font matplotlib will embed, refusing anything outside its bundled mpl-data."""
    path = font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY))
    if not path.startswith(matplotlib.get_data_path()):
        raise LayoutError(f"{FONT_FAMILY} resolved to {path}, outside matplotlib's bundled fonts")
    return FT2Font(path)


def audit_layout(cv: Canvas, glyphs: FT2Font) -> None:
    """Fail loudly on any text that is too small, unreadable, overlapping, or out of its card."""
    cv.fig.canvas.draw()
    renderer = cv.fig.canvas.get_renderer()
    dpi = cv.fig.dpi
    outer = (0.03, 0.03, cv.width - 0.03, cv.height - 0.03)
    extents = [(text, text.get_window_extent(renderer)) for text in visible_texts(cv.fig)]
    boxes = [(text, _bbox(extent)) for text, extent in extents]
    problems: list[str] = []

    for text, extent in extents:
        for ax in cv.fig.axes:
            if text not in ax.texts:
                continue
            for band in (c for c in ax.collections if isinstance(c, PolyCollection)):
                touched = band.get_transform()
                if any(touched.transform_path(path).intersects_bbox(extent, filled=True) for path in band.get_paths()):
                    problems.append(f"{text.get_text()!r} overlaps a shaded band")

    for text, bbox in boxes:
        label = text.get_text().replace("\n", " / ")
        if text.get_fontsize() < MIN_FONT_PT:
            problems.append(f"{label!r}: {text.get_fontsize()} pt is below {MIN_FONT_PT} pt")
        for char in set(text.get_text()) - {" ", "\n"}:
            if ord(char) > 126 and glyphs.get_char_index(ord(char)) == 0:
                problems.append(f"{label!r}: glyph U+{ord(char):04X} missing from {FONT_FAMILY}")
        inch_box = (bbox[0] / dpi, bbox[1] / dpi, bbox[2] / dpi, bbox[3] / dpi)
        if not _inside(inch_box, outer, 0.0):
            problems.append(f"{label!r}: leaves the canvas {_fmt(inch_box)}")
        cx, cy = (bbox[0] + bbox[2]) / 2 / dpi, (bbox[1] + bbox[3]) / 2 / dpi
        for card in cv.cards:
            if card[0] <= cx <= card[2] and card[1] <= cy <= card[3] and not _inside(inch_box, card, -3 / 72):
                problems.append(f"{label!r}: leaves its panel {_fmt(inch_box)}")
        for ax in cv.fig.axes:
            plot_area = _bbox(ax.bbox)
            if text in ax.texts and _overlap(bbox, plot_area, 0) and not _inside(bbox, plot_area, 1.0):
                problems.append(f"{label!r}: leaves its plot area {_fmt(inch_box)} vs axes {_fmt(plot_area)}")

    for i, (text_a, box_a) in enumerate(boxes):
        for text_b, box_b in boxes[i + 1 :]:
            if _overlap(box_a, box_b, 1.5):
                problems.append(f"{text_a.get_text()!r} overlaps {text_b.get_text()!r}")

    if problems:
        raise LayoutError("layout audit failed:\n  " + "\n  ".join(problems))


def render_svg(fig: Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    return buffer.getvalue()


TARGETS = (("perf-latency", build_latency_figure), ("perf-accuracy", build_accuracy_figure))


def render_all(data: dict) -> dict[Path, bytes]:
    rendered: dict[Path, bytes] = {}
    glyphs = load_glyphs()
    with matplotlib.rc_context(RC):
        for name, build in TARGETS:
            for theme in THEMES:
                cv = build(data, theme)
                audit_layout(cv, glyphs)
                rendered[ASSET_DIR / f"{name}-{theme.key}.svg"] = render_svg(cv.fig)
    return rendered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="compare the committed SVGs against a fresh render; exit 1 on drift"
    )
    args = parser.parse_args(argv)

    data = load_results(RESULTS_JSON)
    validate(data)
    try:
        rendered = render_all(data)
    except LayoutError as exc:
        raise SystemExit(exc) from exc

    stale = []
    for path, svg in rendered.items():
        relative = path.relative_to(ROOT)
        on_disk = path.read_bytes() if path.exists() else None
        if on_disk == svg:
            print(f"{'ok      ' if args.check else 'unchanged'} {relative} ({len(svg):,} bytes)")
            continue
        stale.append(relative)
        if args.check:
            size = f"{len(on_disk):,} bytes" if on_disk is not None else "missing"
            print(f"STALE    {relative}: {size} on disk, {len(svg):,} bytes rendered")
            continue
        path.write_bytes(svg)
        print(f"wrote    {relative} ({len(svg):,} bytes)")

    if args.check and stale:
        names = ", ".join(str(path) for path in stale)
        print(f"\n{len(stale)} of {len(rendered)} SVGs differ from {RESULTS_JSON.relative_to(ROOT)}: {names}")
        print("Run: python3.13 bench/render_figs.py")
        return 1
    if args.check:
        print(f"\nAll {len(rendered)} SVGs match {RESULTS_JSON.relative_to(ROOT)} exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
