"""The paper's dot-and-interval (forest) figures: one style for the Results sections that plot paired differences
(Section 5.1's constructions against their plain detectors, Section 5.2's models against each other).

A figure is one or more panels side by side, sharing their rows. Rows come in groups: a bold header, then one row per
point. Each point is drawn as

* a dot at the difference and a horizontal line over its 95% interval, both in the one accent colour;
* a filled dot where the interval excludes zero, a hollow dot where it includes zero;
* a light grey band around zero, on that row only, of ± the comparison's run-to-run SD of the difference
  (left out where the comparison has none);
* "not run yet" in grey where the comparison has no number.

A thin vertical line marks zero; each panel names, under its axis, which side means what. A single-panel figure may
carry a right-hand column of "difference [interval]": it is drawn only if it fits inside the figure's width at the
smallest text size used (``VALUE_PT``, 7 pt), and left out otherwise (``draw`` reports which).

Colours, fonts and sizes are constants here, so every figure that uses this module looks the same. Writes nothing by
itself: ``save`` writes a figure as PNG (300 dpi) and SVG.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

__all__ = ["ACCENT", "BAND", "Group", "Panel", "Point", "WIDTH_IN", "draw", "excludes_zero", "fmt_signed", "save"]

# ── the style (shared by every figure drawn with this module) ─────────────────────────────────────────────────
INK: Final[str] = "#0b0b0b"
INK2: Final[str] = "#52514e"
MUTED: Final[str] = "#8a8984"
GRID: Final[str] = "#e4e3df"
ACCENT: Final[str] = "#2a78d6"
BAND: Final[str] = "#e4e3df"
FONT: Final[str] = "DejaVu Sans"
MONO: Final[str] = "DejaVu Sans Mono"
LABEL_PT: Final[float] = 8.0
HEADER_PT: Final[float] = 8.0
TICK_PT: Final[float] = 7.5
AXIS_PT: Final[float] = 8.0
CAPTION_PT: Final[float] = 7.5
LEGEND_PT: Final[float] = 7.5
VALUE_PT: Final[float] = 7.0
MIN_PT: Final[float] = 7.0
#: the paper's text width
WIDTH_IN: Final[float] = 6.5
ROW_IN: Final[float] = 0.2
DPI: Final[int] = 300
MINUS: Final[str] = "−"

assert min(LABEL_PT, HEADER_PT, TICK_PT, AXIS_PT, CAPTION_PT, LEGEND_PT, VALUE_PT) >= MIN_PT


@dataclass(frozen=True)
class Point:
    """One comparison: its difference and 95% interval (None = not run yet), on the panel's own scale."""

    label: str
    diff: float | None
    lo: float | None = None
    hi: float | None = None
    #: ± this around zero, on this row only: the run-to-run SD of the difference (None = none)
    band: float | None = None
    #: the right-hand column's text (single-panel figures only)
    value: str = ""

    @property
    def has_number(self) -> bool:
        return all(x is not None and math.isfinite(x) for x in (self.diff, self.lo, self.hi))


@dataclass(frozen=True)
class Group:
    header: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class Panel:
    """One panel: its groups (every panel of a figure must have the same headers and labels), its axis label, the
    words under each end of its axis, and how its ticks are written."""

    groups: tuple[Group, ...]
    xlabel: str
    left_caption: str = ""
    right_caption: str = ""
    title: str = ""
    #: tick labels: decimals (a balanced accuracy: 2; percentage points: 0)
    tick_decimals: int = 2
    #: the axis' limits; None = from the panel's own intervals and bands
    xlim: tuple[float, float] | None = None

    def rows(self) -> list[tuple[str, str, Point | None]]:
        out: list[tuple[str, str, Point | None]] = []
        for g in self.groups:
            out.append(("header", g.header, None))
            out += [("point", p.label, p) for p in g.points]
        return out


def excludes_zero(p: Point) -> bool:
    """Does the point's 95% interval exclude zero?"""
    return p.has_number and (p.lo > 0 or p.hi < 0)  # type: ignore[operator]


def fmt_signed(x: float, decimals: int = 3) -> str:
    """A signed number with a true minus sign: ``+0.012``, ``−0.034``; exactly zero is ``0.000``. A value that only
    rounds to zero keeps its sign (``+0.000``), so an interval end still says which side of zero it lies on."""
    if x == 0:
        return f"{0:.{decimals}f}"
    return f"{x:+.{decimals}f}".replace("-", MINUS)


def limits(panel: Panel) -> tuple[float, float]:
    """The panel's x limits: every interval and band inside, zero inside, a margin on each side."""
    if panel.xlim is not None:
        return panel.xlim
    values = [0.0]
    for _, _, p in panel.rows():
        if p is None:
            continue
        if p.has_number:
            values += [p.lo, p.hi]  # type: ignore[list-item]
        if p.band:
            values += [-p.band, p.band]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    return lo - 0.08 * span, hi + 0.08 * span


def _text_width_in(fig: Figure, text: str, size: float, *, bold: bool = False, family: str = FONT) -> float:
    renderer = fig.canvas.get_renderer()
    t = fig.text(0, 0, text, fontsize=size, fontweight="bold" if bold else "normal", family=family)
    width = t.get_window_extent(renderer=renderer).width / fig.dpi
    t.remove()
    return width


def _check_panels(panels: Sequence[Panel]) -> list[tuple[str, str, Point | None]]:
    if not panels:
        raise ValueError("a figure needs at least one panel")
    shape = [(kind, label) for kind, label, _ in panels[0].rows()]
    for panel in panels[1:]:
        if [(kind, label) for kind, label, _ in panel.rows()] != shape:
            raise ValueError("every panel of a figure must have the same headers and labels in the same order")
    return panels[0].rows()


def draw(panels: Sequence[Panel], *, values: bool = True, width_in: float = WIDTH_IN
         ) -> tuple[Figure, bool]:
    """The figure, and whether the right-hand values column was drawn (single panel only, and only if it fits)."""
    rows = _check_panels(panels)
    n = len(rows)
    fig = plt.figure(figsize=(width_in, 1.0), dpi=100, facecolor="white")
    pad, indent, gap = 0.04, 0.14, 0.12
    header_w = max(_text_width_in(fig, label, HEADER_PT, bold=True) for kind, label, _ in rows if kind == "header")
    label_w = max((_text_width_in(fig, label, LABEL_PT) for kind, label, _ in rows if kind == "point"), default=0.0)
    min_axes_in = 1.6
    panel_gap = 0.45
    right_in = 0.2
    left_in = pad + max(header_w, indent + label_w) + gap
    # headers in the label column, unless that leaves the panels too narrow: then each header sits on its own (empty)
    # row over the plot area, on a white ground, and the label column holds the point labels only
    headers_over = (width_in - left_in - right_in - panel_gap * (len(panels) - 1)) / len(panels) < 2.3
    if headers_over:
        left_in = pad + indent + label_w + gap
    value_w = 0.0
    show_values = values and len(panels) == 1 and any(p.value for _, _, p in rows if p is not None)
    if show_values:
        value_w = max(_text_width_in(fig, p.value, VALUE_PT, family=MONO) for _, _, p in rows if p is not None)
        head_w = _text_width_in(fig, "difference [95% interval]", VALUE_PT)
        value_w = max(value_w, head_w) + 0.12
    avail = width_in - left_in - right_in - panel_gap * (len(panels) - 1)
    if show_values and avail - value_w < min_axes_in * len(panels):
        show_values = False          # it does not fit at VALUE_PT inside the width: leave it out
    if show_values:
        avail -= value_w
    axes_w = avail / len(panels)
    if axes_w < min_axes_in:
        raise ValueError(f"the labels leave {axes_w:.2f} in per panel at {width_in} in wide: too little to draw")

    top_in = 0.12 + (0.22 if any(p.title for p in panels) else 0.0) + (0.2 if show_values else 0.0)
    bottom_in = 0.95
    plot_h = n * ROW_IN
    height = top_in + plot_h + bottom_in
    fig.set_size_inches(width_in, height)

    axes = []
    for i, panel in enumerate(panels):
        x0 = left_in + i * (axes_w + panel_gap)
        ax = fig.add_axes((x0 / width_in, bottom_in / height, axes_w / width_in, plot_h / height))
        axes.append(ax)
        _draw_panel(fig, ax, panel)
        if panel.title:
            ax.set_title(panel.title, loc="left", fontsize=AXIS_PT, color=INK, fontweight="bold", pad=6,
                         family=FONT)

    ax0 = axes[0]
    for y, (kind, label, _) in enumerate(rows):
        if kind == "header":
            t = fig.text(pad / width_in, 0, label, fontsize=HEADER_PT, fontweight="bold", color=INK, family=FONT,
                         va="center", ha="left", transform=_blend(fig, ax0, y=y), zorder=5)
            if headers_over:
                t.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.0})
            if y:      # a thin rule above every group but the first
                fig.add_artist(Line2D([pad / width_in, 1 - right_in / width_in], [0, 0], color=GRID, lw=0.6,
                                      transform=_blend(fig, ax0, y=y - 0.5)))
        else:
            fig.text((left_in - gap) / width_in, 0, label, fontsize=LABEL_PT, color=INK, family=FONT,
                     va="center", ha="right", transform=_blend(fig, ax0, y=y))

    if show_values:
        x_val = (left_in + axes_w + 0.12) / width_in
        fig.text(x_val, 0, "difference [95% interval]", fontsize=VALUE_PT, color=MUTED, family=FONT, va="center",
                 ha="left", transform=_blend(fig, ax0, y=-0.9))
        for y, (kind, _, p) in enumerate(rows):
            if kind == "point" and p is not None and p.value:
                fig.text(x_val, 0, p.value, fontsize=VALUE_PT, color=INK2, family=MONO, va="center", ha="left",
                         transform=_blend(fig, ax0, y=y))

    handles = [Line2D([], [], marker="o", ls="", ms=5.5, mfc=ACCENT, mec=ACCENT, mew=1.3,
                      label="interval excludes zero"),
               Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec=ACCENT, mew=1.3,
                      label="interval includes zero"),
               Patch(facecolor=BAND, edgecolor="none", label="± run-to-run SD of the difference")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(pad / width_in, 0.02 / height), ncol=3,
               frameon=False, fontsize=LEGEND_PT, labelcolor=INK2, handletextpad=0.4, columnspacing=1.4,
               prop={"family": FONT, "size": LEGEND_PT})
    return fig, show_values


def _blend(fig: Figure, ax, *, y: float = 0.0):
    """x in figure fractions, y in the axes' data rows (offset by ``y``)."""
    from matplotlib.transforms import Affine2D, blended_transform_factory

    return blended_transform_factory(fig.transFigure, Affine2D().translate(0, y) + ax.transData)


def _draw_panel(fig: Figure, ax, panel: Panel) -> None:
    rows = panel.rows()
    n = len(rows)
    lo, hi = limits(panel)
    ax.set_xlim(lo, hi)
    ax.set_ylim(n - 0.5, -0.5)
    ax.axvline(0, color=MUTED, lw=0.9, zorder=2)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-12 else fmt_signed(v, panel.tick_decimals)))
    ax.tick_params(axis="x", colors=INK2, labelsize=TICK_PT, length=0, pad=3)
    for lab in ax.get_xticklabels():
        lab.set_family(FONT)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    for y, (kind, _, p) in enumerate(rows):
        if kind != "point" or p is None:
            continue
        if p.band:
            ax.add_patch(Rectangle((-p.band, y - 0.34), 2 * p.band, 0.68, facecolor=BAND, edgecolor="none",
                                   zorder=1))
        if not p.has_number:
            from matplotlib.transforms import blended_transform_factory

            ax.text(0.5, y, "not run yet", fontsize=LABEL_PT, color=MUTED, style="italic", va="center",
                    ha="center", family=FONT, zorder=3, transform=blended_transform_factory(ax.transAxes, ax.transData),
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
            continue
        filled = excludes_zero(p)
        ax.plot([p.lo, p.hi], [y, y], color=ACCENT, lw=1.4, solid_capstyle="butt", zorder=3)
        ax.plot([p.diff], [y], "o", ms=5.5, mfc=ACCENT if filled else "white", mec=ACCENT, mew=1.3, zorder=4)
    ax.set_xlabel(panel.xlabel, fontsize=AXIS_PT, color=INK2, labelpad=CAPTION_PT * 1.4 + 6, family=FONT)
    # the captions sit under the tick labels, above the axis label (offsets in points, so they hold at any height)
    below = -(3 + TICK_PT * 1.25 + 2)
    if panel.left_caption:
        ax.annotate("◀ " + panel.left_caption, (0.0, 0.0), xycoords="axes fraction", xytext=(0, below),
                    textcoords="offset points", fontsize=CAPTION_PT, color=MUTED, ha="left", va="top", family=FONT)
    if panel.right_caption:
        ax.annotate(panel.right_caption + " ▶", (1.0, 0.0), xycoords="axes fraction", xytext=(0, below),
                    textcoords="offset points", fontsize=CAPTION_PT, color=MUTED, ha="right", va="top", family=FONT)


def overlaps(fig: Figure) -> list[str]:
    """Pairs of the figure's texts whose boxes overlap (the axis labels, captions, row labels, values, legend):
    [] when nothing overlaps. Used by the callers' checks after drawing."""
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.texts:
        if t.get_text().strip():
            boxes.append((t.get_text(), t.get_window_extent(renderer=renderer)))
    for ax in fig.axes:
        lo, hi = sorted(ax.get_xlim())
        drawn = [lab for loc, lab in zip(ax.xaxis.get_majorticklocs(), ax.get_xticklabels())
                 if lo - 1e-12 <= loc <= hi + 1e-12]       # a tick outside the axis' range is never drawn
        for t in [*ax.texts, ax.xaxis.label, *drawn, ax.title]:
            if t.get_text().strip() and t.get_visible():
                boxes.append((t.get_text(), t.get_window_extent(renderer=renderer)))
    for leg in fig.legends:
        boxes.append(("legend", leg.get_window_extent(renderer=renderer)))
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5:
                out.append(f"{boxes[i][0]!r} overlaps {boxes[j][0]!r}")
    for name, box in boxes:
        if box.x1 > fig.bbox.x1 + 0.5 or box.x0 < -0.5:
            out.append(f"{name!r} runs outside the figure's width")
    return out


def save(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    """Write the figure as ``<stem>.png`` (300 dpi) and ``<stem>.svg``; returns both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, svg = out_dir / f"{stem}.png", out_dir / f"{stem}.svg"
    fig.savefig(png, dpi=DPI, facecolor="white", metadata={"Software": None})
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    return [png, svg]
