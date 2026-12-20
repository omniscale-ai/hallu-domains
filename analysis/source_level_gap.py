"""The plain detectors' domain gap by part of the scientific half, and CovidQA against the rest of TRIVIA+ (post hoc).

The domain gap pools four scientific sources, and ClimateCheck supplies most of them. This asks how the gap depends on
which sources are pooled. Score: two-label balanced accuracy (supported against contradicted + not mentioned), the
paper's primary score, on the three-class version of the evaluation subset (449 scientific, 460 general statements).

* For each part S of the scientific half, the general half (TRIVIA+) is reweighted so that its mix of gold label x
  length band (``strata.arm_band``, six bands) equals S's; S keeps its own counts. A cell of TRIVIA+ with no statement
  lends its weight to the nearest band with the same label.
* Intervals: 95% percentile, cluster bootstrap with 10,000 redraws, seed 20260731. Whole groups are redrawn
  (``src.post_stratified_bootstrap.group_key``: ClimateCheck claims, MSumBench articles, TRIVIA+ and CovidQA
  documents), each side on its own; in every redraw both sides are post-stratified to S's real cell counts.
  p: two-sided bootstrap p-value.
* Check: with no part and no weights, the scores equal the domain-gap table's (``analysis.domain_gap_section``); with
  the reweighting on the whole half, the gaps move by at most 0.003.
* Part 2: the full-paper part (MSumBench and CovidQA) on the three-class version of the whole matched evaluation set,
  for the plain detectors run on it (Claude Sonnet 5.5, Claude Opus 5.5, and GPT-6 Luna in a separate run). If a copy
  holds a run cut to the evaluation subset, it says so instead of computing.
* Part 3: CovidQA against the rest of TRIVIA+ on the complete version of the matched evaluation set, the same method,
  for plain Claude Sonnet 5.5 and GPT-6 Luna; plain Claude Opus 5.5 leaves a quarter of CovidQA unanswered.

Reads committed item files and predictions only; makes no API call and writes nothing.

    python -m analysis.source_level_gap
    python -m analysis.source_level_gap --resamples 1000     # a quick look
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import numpy as np

from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB

BANDS = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", ">=20K")
NB = len(BANDS)
LABEL = {"supported": 0, "contradicted": 1, "not_mentioned": 2}
#: the plain detectors (lenient prompt, effort high): each model's two runs together cover the evaluation subset
RUNS = {
    "Claude Opus 5.5": ("20261013T235118Z_condAN_effort_high", "20261014T040201Z_condAN_effort_high"),
    "Claude Sonnet 5.5": ("20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high"),
    "GPT-6 Luna": ("20261030T000738Z_condAN_effort_high", "20261030T000851Z_condAN_effort_high"),
}
#: GPT-6 Luna's plain detector on the whole matched set, a separate run made for the full-paper analysis
LUNA_MATCHED = ("20261219T220722Z_condAN_effort_high", "20261219T220833Z_condAN_effort_high")
PARTS = (
    ("All scientific statements", {"climatecheck_test", "climatecheck_train2026", "msumbench_medical", "covidqa"}),
    ("ClimateCheck, 2026 training portion", {"climatecheck_train2026"}),
    ("All but that portion", {"climatecheck_test", "msumbench_medical", "covidqa"}),
    ("ClimateCheck, test split", {"climatecheck_test"}),
    ("Full papers (MSumBench, CovidQA)", {"msumbench_medical", "covidqa"}),
)
SEED = 20260731


def verdicts(run_ids: Sequence[str]) -> dict[str, int | None]:
    """item_id -> predicted label index (None: no verdict)."""
    out: dict[str, int | None] = {}
    for rid in run_ids:
        with open(f"results/predictions/predictions_{rid}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    p = row.get("pred_3class")
                    out[row["item_id"]] = LABEL.get(p) if p else None
    return out


def side(rows: Sequence[dict], pred: dict[str, int | None]) -> np.ndarray:
    """Counts [group, cell = gold label x band, predicted supported / unsupported], answered statements only."""
    index: dict[str, int] = {}
    recs = []
    for r in rows:
        p = pred.get(r["item_id"])
        if p is None:
            continue
        g = index.setdefault(SB.group_key(r), len(index))
        recs.append((g, LABEL[r["gold_3class"]] * NB + BANDS.index(r["strata"]["arm_band"]), 0 if p == 0 else 1))
    counts = np.zeros((len(index), 3 * NB, 2))
    for g, cell, p2 in recs:
        counts[g, cell, p2] += 1
    return counts


def weights(totals: np.ndarray, target: np.ndarray) -> np.ndarray:
    """target / totals per cell; a cell with a target but no statement passes its target to the nearest band with the
    same label (the nearer band first, the longer one on a tie)."""
    tot = np.atleast_2d(totals).astype(float)
    tg = np.broadcast_to(target, tot.shape).astype(float).copy()
    for lab in range(3):
        for b in range(NB):
            c = lab * NB + b
            empty = (tot[:, c] == 0) & (tg[:, c] > 0)
            for d in sorted((x for x in range(NB) if x != b), key=lambda x: (abs(x - b), -x)):
                if not empty.any():
                    break
                cd = lab * NB + d
                ok = empty & (tot[:, cd] > 0)
                tg[ok, cd] += tg[ok, c]
                tg[ok, c] = 0
                empty &= ~ok
    w = np.divide(tg, tot, out=np.zeros_like(tg), where=tot > 0)
    return w if np.ndim(totals) > 1 else w[0]


def recalls(conf: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recall of supported and of unsupported statements from weighted per-cell counts."""
    wc = conf * w[..., None]
    sup, uns = wc[..., :NB, :].sum(-2), wc[..., NB:, :].sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sup[..., 0] / sup.sum(-1), uns[..., 1] / uns.sum(-1)


def two_label_ba(conf: np.ndarray, w: np.ndarray) -> np.ndarray:
    rs, ru = recalls(conf, w)
    return 0.5 * (rs + ru)


def compare(sci_rows: Sequence[dict], gen_rows: Sequence[dict], pred: dict[str, int | None], seed: int,
            resamples: int) -> dict:
    """Scientific part minus the general side reweighted to the part's mix, with its bootstrap interval."""
    S, G = side(sci_rows, pred), side(gen_rows, pred)
    target = S.sum((0, 2))
    wS, wG = weights(target, target), weights(G.sum((0, 2)), target)
    rng = np.random.default_rng(seed)
    mS = rng.multinomial(S.shape[0], np.full(S.shape[0], 1 / S.shape[0]), size=resamples)
    mG = rng.multinomial(G.shape[0], np.full(G.shape[0], 1 / G.shape[0]), size=resamples)
    cS, cG = np.einsum("rk,kcp->rcp", mS, S), np.einsum("rk,kcp->rcp", mG, G)
    gap = two_label_ba(cS, weights(cS.sum(-1), target)) - two_label_ba(cG, weights(cG.sum(-1), target))
    ok = np.isfinite(gap)
    lo, hi = np.percentile(gap[ok], [2.5, 97.5])
    p = min(1.0, 2 * min((gap[ok] <= 0).mean(), (gap[ok] >= 0).mean()))
    sci, gen = two_label_ba(S.sum(0), wS), two_label_ba(G.sum(0), wG)
    return dict(n=int(target.sum()), sup=int(target[:NB].sum()), uns=int(target[NB:].sum()), sci=sci, gen=gen,
                gap=sci - gen, lo=lo, hi=hi, p=p, skipped=int((~ok).sum()),
                recall_sci=recalls(S.sum(0), wS), recall_gen=recalls(G.sum(0), wG))


def signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "\u2212")


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args(argv)

    three = FB.three_class_ids()
    subset = {}
    for half in ("scientific", "general"):
        with open(f"items/items_final_bigpilot_{half}.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        subset[half] = SB.attach_documents([r for r in rows if r["item_id"] in three and r["gold_3class"] is not None])
    print(f"Three-class version of the evaluation subset: {len(subset['scientific'])} scientific, "
          f"{len(subset['general'])} general statements\n")

    for model, run_ids in RUNS.items():
        pred = verdicts(run_ids)
        one = np.ones(3 * NB)
        a = two_label_ba(side(subset["scientific"], pred).sum(0), one)
        b = two_label_ba(side(subset["general"], pred).sum(0), one)
        print(f"## {model}   (check, no reweighting: {a:.3f} against {b:.3f}, gap {signed(a - b)})")
        print(f"  {'scientific part':38s} {'statements':>16s}  {'part':>5s}  {'TRIVIA+':>7s}  "
              f"{'gap [95% interval]':>26s}  {'p':>4s}  unsupported recall")
        for i, (name, sources) in enumerate(PARTS):
            rows = [r for r in subset["scientific"] if r["strata"]["arm_source"] in sources]
            r = compare(rows, subset["general"], pred, SEED + i, args.resamples)
            print(f"  {name:38s} {r['n']:4d} ({r['sup']:3d} / {r['uns']:3d})  {r['sci']:.3f}  {r['gen']:7.3f}  "
                  f"{signed(r['gap'])} [{signed(r['lo'])}, {signed(r['hi'])}]  {r['p']:.2f}  "
                  f"{r['recall_sci'][1]:.3f} against {r['recall_gen'][1]:.3f}"
                  + (f"  ({r['skipped']} redraws without a score)" if r["skipped"] else ""))
        print()

    full = FB.complete_items()
    sci = SB.attach_documents([r for r in full["scientific"] if r["item_id"] in three and r["gold_3class"]])
    gen = SB.attach_documents([r for r in full["general"] if r["item_id"] in three and r["gold_3class"]])
    papers = [r for r in sci if r["strata"]["arm_source"] in ("msumbench_medical", "covidqa")]
    uns = [r for r in papers if r["gold_3class"] != "supported"]
    print(f"## Full papers (MSumBench, CovidQA), three-class version of the whole matched set: {len(papers)} statements,"
          f" {len(uns)} unsupported from {len({SB.group_key(r) for r in uns})} documents")
    matched = {"Claude Sonnet 5.5": RUNS["Claude Sonnet 5.5"], "Claude Opus 5.5": RUNS["Claude Opus 5.5"],
               "GPT-6 Luna": LUNA_MATCHED}
    for model, run_ids in matched.items():
        pred = verdicts(run_ids)
        answered = sum(pred.get(r["item_id"]) is not None for r in papers)
        if answered < 0.5 * len(papers):
            print(f"  {model}: this copy holds its answers to {answered} of the {len(papers)} statements only (the "
                  f"published run is cut to the evaluation subset); the paper's numbers need the whole run")
            continue
        r = compare(papers, gen, pred, SEED + 4, args.resamples)
        print(f"  {model}: answered {answered} of {len(papers)}; gap {signed(r['gap'])} [{signed(r['lo'])}, "
              f"{signed(r['hi'])}], p = {r['p']:.2f}; unsupported recall {r['recall_sci'][1]:.3f} against "
              f"{r['recall_gen'][1]:.3f}" + ("  (void: more than 5% unanswered)" if answered < 0.95 * len(papers) else ""))
    print()
    cov = SB.attach_documents([r for r in full["scientific"] if r["strata"]["arm_source"] == "covidqa"])
    rest = SB.attach_documents([r for r in full["general"]
                                if r["strata"]["arm_source"] == "triviaplus_general" and r["gold_3class"]])
    print(f"## CovidQA ({len(cov)} statements) against the rest of TRIVIA+ ({len(rest)}), complete version of the "
          f"matched evaluation set")
    for model, run_ids in (("Claude Sonnet 5.5", RUNS["Claude Sonnet 5.5"]), ("GPT-6 Luna", LUNA_MATCHED)):
        pred = verdicts(run_ids)
        answered = sum(pred.get(r["item_id"]) is not None for r in cov)
        r = compare(cov, rest, pred, SEED + 100, args.resamples)
        print(f"  {model}: answered {answered} of {len(cov)}; two-label balanced accuracy {r['sci']:.3f} against "
              f"{r['gen']:.3f}, difference {signed(r['gap'])} [{signed(r['lo'])}, {signed(r['hi'])}], p = {r['p']:.2f}; "
              f"recall of unsupported {r['recall_sci'][1]:.3f} against {r['recall_gen'][1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
