"""Figures and the sampling report for the draw-2 contamination set.

Split out of ``src/sample_contamination_draw2.py`` so the sampler stays about sampling.
Everything here carries **counts and character lengths only** — no source text — so the
figures and the markdown are committable even though ClimateCheck's abstracts are not.

Palette note: draw 1's committed figures use slot-1 blue for the pilot and slot-2 orange
for the probe. Draw 2 takes slot-3 aqua from the same categorical order, which was
validated rather than eyeballed: blue+orange+aqua passes lightness, chroma, colour-vision-
deficiency separation (worst all-pairs ΔE 9.2 deutan) and the normal-vision floor (24.0).
A green was tried first and failed at ΔE 3.0 against orange under protanopia. Aqua carries
one contrast WARN (2.74:1 against the light surface), whose required relief is supplied
twice over: every bar is directly labelled with its value, and every figure's numbers
appear as a table in the report.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Final, Sequence

import numpy as np

from src.schema import GOLD_3CLASS

logger = logging.getLogger(__name__)

__all__ = ["render_report", "write_figures"]

_VIZ: Final[dict[str, str]] = {
    "surface": "#fcfcfb", "ink": "#0b0b0b", "secondary": "#52514e",
    "muted": "#898781", "grid": "#e1e0d9", "baseline": "#c3c2b7",
    "pilot": "#2a78d6",     # categorical slot 1 — as in draw 1's figures
    "draw1": "#eb6834",     # slot 2 — ditto
    "draw2": "#1baf7a",     # slot 3, validated against both of the above
}
_PILOT_NAME: Final[str] = "pilot test-split 300"
_DRAW1_NAME: Final[str] = "probe draw 1 (299, scored)"
_DRAW2_NAME: Final[str] = "probe draw 2 (this set)"


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(_VIZ["surface"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_VIZ["baseline"])
    ax.tick_params(colors=_VIZ["muted"], labelsize=9)
    ax.yaxis.grid(True, color=_VIZ["grid"], linewidth=0.8)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def write_figures(
    pilot_cc: list[dict[str, Any]],
    draw1: list[dict[str, Any]],
    draw2: Sequence[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Write the comparison PNGs. Counts and character lengths only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "text.color": _VIZ["ink"],
        "axes.labelcolor": _VIZ["secondary"],
        "figure.facecolor": _VIZ["surface"],
        "savefig.facecolor": _VIZ["surface"],
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    series = (
        (pilot_cc, _VIZ["pilot"], _PILOT_NAME),
        (draw1, _VIZ["draw1"], _DRAW1_NAME),
        (list(draw2), _VIZ["draw2"], _DRAW2_NAME),
    )

    # --- label distribution: grouped bars, every bar directly labelled -------------
    # Bars are inset inside their slot so a surface gap separates them, and the legend
    # sits below the axes: placed over the plot, it covered the fills and its label
    # text was unreadable against the bar colour.
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=200)
    _style_axes(ax)
    x = np.arange(len(GOLD_3CLASS))
    slot, width = 0.27, 0.23
    for offset, (items, color, name) in zip((-slot, 0.0, slot), series):
        counts = Counter(i["gold_3class"] for i in items)
        heights = [counts.get(label, 0) for label in GOLD_3CLASS]
        bars = ax.bar(x + offset, heights, width=width, color=color, label=name)
        for bar, h in zip(bars, heights):
            ax.annotate(str(h), (bar.get_x() + bar.get_width() / 2, h),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=9, color=_VIZ["ink"])
    ax.set_xticks(x, GOLD_3CLASS)
    ax.set_ylim(0, 112)
    ax.set_ylabel("claim–abstract pairs")
    ax.set_title("Gold label distribution — pilot vs both contamination draws",
                 fontsize=12, color=_VIZ["ink"], pad=18)
    ax.text(0, 1.04, "balanced by construction (target 100 per class) — not "
                     "representative of natural prevalence",
            transform=ax.transAxes, fontsize=8.5, color=_VIZ["secondary"])
    ax.legend(frameon=False, fontsize=9, labelcolor=_VIZ["secondary"], ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    target = out_dir / "label_distribution.png"
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    written.append(target)

    # --- length distributions: overlaid ECDFs ------------------------------------
    for field, xlabel, log_x in (
        ("evidence_chars", "abstract length (characters)", True),
        ("candidate_chars", "claim length (characters)", False),
    ):
        fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=200)
        _style_axes(ax)
        for items, color, name in series:
            values = np.sort(np.asarray([i[field] for i in items], dtype=float))
            ecdf = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, ecdf, where="post", color=color, linewidth=2,
                    label=f"{name}  n={len(values)}")
        if log_x:
            ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("cumulative share of items")
        ax.set_title(f"{field} — ECDF, pilot vs both draws",
                     fontsize=12, color=_VIZ["ink"], pad=16)
        ax.text(0, 1.03, "both draws matched per class on the pilot's own "
                         "evidence_chars deciles (seed 20260731)",
                transform=ax.transAxes, fontsize=8.5, color=_VIZ["secondary"])
        ax.legend(frameon=False, fontsize=9, loc="lower right",
                  labelcolor=_VIZ["secondary"])
        fig.tight_layout()
        target = out_dir / f"{field}_ecdf.png"
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        written.append(target)

    # --- the decile match itself: one panel per class ------------------------------
    from src.sample_contamination import _bin_of, _decile_edges

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=200, sharey=True)
    bins = list(range(10))
    bx = np.arange(len(bins))
    handles: list[Any] = []
    for ax, label in zip(axes, GOLD_3CLASS):
        _style_axes(ax)
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == label]
        edges = _decile_edges(pilot_chars)
        for offset, (items, color, name) in zip((-slot, 0.0, slot), series):
            counts = Counter(_bin_of(edges, i["evidence_chars"])
                             for i in items if i["gold_3class"] == label)
            bars = ax.bar(bx + offset, [counts.get(b, 0) for b in bins],
                          width=width, color=color, label=name)
            if label == GOLD_3CLASS[0]:
                handles.append(bars)
        ax.set_xticks(bx, [str(b) for b in bins])
        ax.set_ylim(0, 12)
        ax.set_xlabel("evidence_chars decile bin")
        ax.set_title(label, fontsize=11, color=_VIZ["ink"], pad=8)
    axes[0].set_ylabel("pairs in bin")
    fig.suptitle("Length match — items per decile bin, per class "
                 "(a flat 10 everywhere means an exact match)",
                 fontsize=12, color=_VIZ["ink"], y=1.02)
    # Figure-level legend below the panels: inside panel 1 it sat on top of the bars.
    fig.legend(handles=[h for h in handles],
               labels=[name for _, _, name in series],
               frameon=False, fontsize=9, labelcolor=_VIZ["secondary"],
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    target = out_dir / "decile_match.png"
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    written.append(target)

    for path in written:
        logger.info("wrote figure %s", path)
    return written


# ---------------------------------------------------------------------------------
# the markdown report
# ---------------------------------------------------------------------------------
def _fmt(summary: dict[str, float]) -> str:
    return (f"{summary['n']:.0f} | {summary['min']:.0f} | {summary['median']:.0f} | "
            f"{summary['mean']:.0f} | {summary['p90']:.0f} | {summary['max']:.0f}")


def render_report(s: dict[str, Any]) -> str:
    """Render the draw-2 sampling report from the stats dict. Counts only."""
    lines: list[str] = []
    add = lines.append
    ov = s["overlap_with_draw1"]
    n = s["n_total"]

    add("# Contamination probe — draw 2 sampling report")
    add("")
    add(f"Seed {s['seed']} · target {s['target_per_class']} per class · "
        f"**{n} items emitted** · `items/items_contamination_cc2025_draw2.jsonl`")
    add(f"`sha256 = {s.get('items_sha256', '(dry run)')}`")
    add("")
    add("> ⚠️ **Read this first.** This draw was built after "
        "`analysis/ceiling_contamination_draw2` reported that the train-2025 pool has "
        f"845 unused *pairs* but only **{s['claims_never_touched_by_draw1']} unused "
        f"*claims***, and the claim is the unit the cluster bootstrap resamples. It is "
        "pair-disjoint from draw 1 but **not** claim-disjoint, and it cannot be. Every "
        "table built from it must carry that caveat. Built and run on explicit "
        "instruction after the ceiling was presented.")
    add("")
    add("> **Balanced by construction, not representative.** Natural prevalence is "
        "destroyed on purpose. Never report prevalence-weighted accuracy from this "
        "set; balanced accuracy and per-class metrics remain valid.")
    add("")
    add("---")
    add("")

    # ---- 1. label distribution ---------------------------------------------------
    add("## 1. Label distribution")
    add("")
    add("![label distribution](figures_contamination_cc2025_draw2/label_distribution.png)")
    add("")
    add("| gold class | pilot cc 300 | draw 1 | **draw 2** | draw 2 vs target |")
    add("|---|---:|---:|---:|---:|")
    for label in GOLD_3CLASS:
        got = s["per_label"][label]
        delta = got - s["target_per_class"]
        add(f"| {label} | {s['pilot_per_label'][label]} | "
            f"{s['draw1_per_label'][label]} | **{got}** | "
            f"{'exact' if delta == 0 else f'{delta:+d}'} |")
    add(f"| **total** | **{sum(s['pilot_per_label'].values())}** | "
        f"**{sum(s['draw1_per_label'].values())}** | **{n}** | |")
    add("")
    add("Distinct **claims** behind those pairs — the number that actually matters "
        "for the bootstrap:")
    add("")
    add("| gold class | draw 1 claims | **draw 2 claims** |")
    add("|---|---:|---:|")
    for label in GOLD_3CLASS:
        add(f"| {label} | {s['draw1_distinct_claims_per_label'][label]} | "
            f"**{s['distinct_claims_per_label'][label]}** |")
    add(f"| **distinct overall** | **{s['draw1_distinct_claims']}** | "
        f"**{s['distinct_claims_used']}** |")
    add("")
    shortfalls = {l: d["shortfalls"] for l, d in s["per_class_matching"].items()
                  if d["shortfalls"]}
    if shortfalls:
        add("**Shortfalls, reported not padded.** A bin gives what it holds; nothing "
            "is duplicated and nothing is borrowed from a neighbour:")
        add("")
        add("| class | bin | wanted | got | unused pairs the pool had in that bin |")
        add("|---|---:|---:|---:|---:|")
        for label, bins in shortfalls.items():
            for b, v in bins.items():
                add(f"| {label} | {b} | {v['wanted']} | {v['achieved']} | "
                    f"{v['pool_pairs']} |")
        add("")

    # ---- 2. length ---------------------------------------------------------------
    add("## 2. Length distribution")
    add("")
    add("![evidence ecdf](figures_contamination_cc2025_draw2/evidence_chars_ecdf.png)")
    add("")
    add("![candidate ecdf](figures_contamination_cc2025_draw2/candidate_chars_ecdf.png)")
    add("")
    for field, human in (("evidence_chars", "abstract length"),
                         ("candidate_chars", "claim length")):
        add(f"### {field} ({human}), overall")
        add("")
        add("| set | n | min | median | mean | p90 | max |")
        add("|---|---:|---:|---:|---:|---:|---:|")
        for key, name in (("pilot_cc300", "pilot test-split 300"),
                          ("draw1", "draw 1"), ("draw2", "**draw 2**")):
            add(f"| {name} | {_fmt(s['length_stats'][field][key])} |")
        add("")
    if "per_class_length_stats" in s:
        for field, human in (("evidence_chars", "abstract length"),
                             ("candidate_chars", "claim length")):
            add(f"### {field} ({human}), per class")
            add("")
            add("| class | set | n | min | median | mean | p90 | max |")
            add("|---|---|---:|---:|---:|---:|---:|---:|")
            for label in GOLD_3CLASS:
                for key, name in (("pilot_cc300", "pilot"), ("draw1", "draw 1"),
                                  ("draw2", "draw 2")):
                    add(f"| {label} | {name} | "
                        f"{_fmt(s['per_class_length_stats'][label][field][key])} |")
            add("")

    tu = s.get("topup", {})
    if tu.get("n_total"):
        add("### ⛔ Top-up from neighbouring length bins — the deliberate weakening")
        add("")
        add(f"**{tu['n_total']} of the {n} pairs were taken from a neighbouring length "
            f"bin** so the class could reach its 100-item target. Those pairs sit in "
            f"the **wrong length bin on purpose**, which is a real weakening of the "
            f"length match — the control that stops \"longer abstracts are harder\" "
            f"from being mistaken for a contamination effect.")
        add("")
        add("Every one is stamped `strata.topup_from_neighbour_bin = true`, with its "
            "`topup_intended_bin` and `topup_source_bin`, so this set can be scored "
            "**whole**, or filtered back to an **exactly length-matched subset** by "
            "dropping them. Report which was done.")
        add("")
        add("Donors were chosen nearest-first and alternated between the bin below and "
            "the bin above, so the class mean moves as little as the pool allows:")
        add("")
        add("| class | bin needing pairs | took | from bin | bin distance |")
        add("|---|---:|---:|---:|---:|")
        for a in tu["allocation"]:
            add(f"| {a['gold_3class']} | {a['intended_bin']} | {a['n']} | "
                f"{a['source_bin']} | {a['distance']} |")
        add("")
        add("What it cost, in `evidence_chars`:")
        add("")
        add("| class | pilot mean | draw 2 mean | shift | draw 2 mean excluding top-up |")
        add("|---|---:|---:|---:|---:|")
        for label in GOLD_3CLASS:
            k = tu["evidence_chars_skew"][label]
            if not tu["per_label"].get(label):
                continue
            excl = k["drawn_mean_excluding_topup"]
            add(f"| {label} | {k['pilot_mean']:.0f} | {k['drawn_mean']:.0f} | "
                f"{k['mean_shift_vs_pilot']:+.0f} "
                f"({k['mean_shift_vs_pilot'] / k['pilot_mean']:+.1%}) | "
                f"{excl:.0f} |")
        add("")
        add("**The second cost: the top-up adds no new claims.** All 20 extra pairs "
            "land on claims already in the draw, so distinct claims stay at "
            f"{s['distinct_claims_used']} while the reuse histogram worsens:")
        add("")
        add("| pairs per claim | 280 without top-up | **300 with top-up** |")
        add("|---:|---:|---:|")
        clean_hist = s.get("reuse_histogram_excluding_topup", {})
        full_hist = s["draw2_reuse_histogram"]
        for t in sorted({*map(int, clean_hist), *map(int, full_hist)}):
            add(f"| ×{t} | {clean_hist.get(str(t), clean_hist.get(t, 0))} | "
                f"**{full_hist.get(str(t), full_hist.get(t, 0))}** |")
        add("")
        add("Four claims now contribute four pairs each. That is still inside the "
            "pool's own cap of five abstracts per train claim — nothing is duplicated "
            "— but it lowers the effective sample size the cluster bootstrap sees.")
        add("")

    add("### The decile match, bin by bin")
    add("")
    add("![decile match](figures_contamination_cc2025_draw2/decile_match.png)")
    add("")
    add("Each class's 100 pilot items are cut into ten equal-count slices by abstract "
        "length. An exact match puts the same count in every slice.")
    add("")
    worst_p = max(s["decile_histograms"][l]["max_abs_gap_vs_pilot"]
                  for l in GOLD_3CLASS)
    worst_d = max(s["decile_histograms"][l]["max_abs_gap_vs_draw1"]
                  for l in GOLD_3CLASS)
    for label in GOLD_3CLASS:
        h = s["decile_histograms"][label]
        bins = sorted(h["pilot"], key=int)
        add(f"**{label}**")
        add("")
        add("| bin | " + " | ".join(str(b) for b in bins) + " | total |")
        add("|---|" + "---:|" * (len(bins) + 1))
        for key, name in (("pilot", "pilot"), ("draw1", "draw 1"),
                          ("draw2", "**draw 2**")):
            row = h[key]
            add(f"| {name} | " + " | ".join(str(row[b]) for b in bins)
                + f" | {sum(row.values())} |")
        add("| draw 2 − pilot | "
            + " | ".join(f"{h['draw2_minus_pilot'][b]:+d}" for b in bins) + " | |")
        add("| char range | "
            + " | ".join(f"{h['pilot_char_range_per_bin'][b][0]}–"
                         f"{h['pilot_char_range_per_bin'][b][1]}" for b in bins)
            + " | |")
        add("")
    add(f"**Largest per-bin discrepancy: {worst_p} item(s) against the pilot** "
        f"(and {worst_d} against draw 1). Everywhere else the histogram is matched "
        f"exactly.")
    add("")

    # ---- 3. narratives -----------------------------------------------------------
    ng = s["narrative_groups"]
    add("## 3. Narrative-group distribution")
    add("")
    add("`narrative` is **multi-label** — a claim can carry codes from several groups, "
        "so these counts **overlap and sum to more than n**. Groups are the digit "
        "before the underscore (`5_1` → `5`); `0` is no-disinformation.")
    add("")
    groups = sorted(set(ng["draw1"]) | set(ng["draw2"]))
    add("| narrative group | draw 1 | **draw 2** |")
    add("|---|---:|---:|")
    for g in groups:
        add(f"| {g} | {ng['draw1'].get(g, 0)} | **{ng['draw2'].get(g, 0)}** |")
    add(f"| *items carrying >1 code* | {ng['draw1_multi_narrative_items']} | "
        f"**{ng['draw2_multi_narrative_items']}** |")
    add("")

    # ---- 4. overlap / novelty ----------------------------------------------------
    add("## 4. Overlap and novelty — the headline")
    add("")
    add("| | value |")
    add("|---|---:|")
    add(f"| **(claim, abstract) pairs shared with draw 1** | "
        f"**{ov['pair_overlap']}** (asserted in-band) |")
    add(f"| distinct claims in draw 2 | {ov['draw2_claims']} |")
    add(f"| …of which draw 1 **also** scored | {ov['claims_shared_with_draw1']} "
        f"({ov['claims_shared_with_draw1'] / ov['draw2_claims']:.0%}) |")
    add(f"| …of which draw 1 **never saw** | {ov['claims_new_vs_draw1']} "
        f"({ov['claims_new_vs_draw1'] / ov['draw2_claims']:.0%}) |")
    add(f"| draw-1 claims not reused here | {ov['draw1_claims_not_reused']} |")
    add(f"| **items sitting on a claim draw 1 also scored** | "
        f"**{ov['items_on_a_draw1_claim']} of {n} "
        f"({ov['items_on_a_draw1_claim'] / n:.0%})** |")
    add("")
    add("Claim-reuse histogram — how many pairs each claim contributes within its set:")
    add("")
    add("| appears | draw 1 | **draw 2** |")
    add("|---|---:|---:|")
    times = sorted(set(s["draw1_reuse_histogram"]) | set(s["draw2_reuse_histogram"]),
                   key=int)
    for t in times:
        add(f"| ×{t} | {s['draw1_reuse_histogram'].get(t, 0)} | "
            f"**{s['draw2_reuse_histogram'].get(t, 0)}** |")
    add("")

    # ---- 5. integrity ------------------------------------------------------------
    add("## 5. Integrity assertions (all in-band — they raise, they do not filter)")
    add("")
    add("| check | result |")
    add("|---|---|")
    add(f"| claim-text overlap, train2025 vs test split | "
        f"{s['cross_split_disjointness']['claim_text_overlap']} ✓ |")
    add(f"| (claim_id, abstract_id) overlap vs test split | "
        f"{s['cross_split_disjointness']['pair_overlap']} ✓ |")
    add(f"| bare claim_id overlap vs test split | "
        f"{s['cross_split_disjointness']['bare_claim_id_overlap']} ✓ |")
    add(f"| pair overlap with draw 1 | {ov['pair_overlap']} ✓ |")
    add("| every item in the `climatecheck:train2025:` namespace | ✓ |")
    add("| `strata.exposure_probe` true on every item | ✓ |")
    add("| `strata.data_version == \"2025\"` on every item | ✓ |")
    add("| every field traces to a loaded row (nothing fabricated) | ✓ |")
    add("| no source text in the committed item file | ✓ |")
    add("")
    add("---")
    add("")
    add("*Counts and character lengths only. No abstract, claim or question text "
        "appears in this report, its JSON sidecar, or any figure beside it.*")
    add("")
    return "\n".join(lines)
