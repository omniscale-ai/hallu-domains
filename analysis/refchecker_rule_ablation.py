"""RefChecker's aggregation rule, ablated on the saved runs (post hoc; no API call).

RefChecker turns per-triplet labels into a verdict with a strict rule: any contradiction -> contradicted, else any
neutral triplet -> not mentioned, else supported. This keeps every run's extracted triplets and per-triplet labels
(``triplet_label_counts`` in the predictions) and changes only that rule, to separate the rule from decomposition,
extraction and checking:

* strict (as run): reproduces every saved verdict (checked);
* majority: the most frequent triplet label (ties: contradiction, then neutral, then entailment);
* neutral tolerated: any contradiction -> contradicted, else any entailment -> supported, else not mentioned.

Each variant is compared with the same model's plain detector in two-label balanced accuracy on the complete version
of the evaluation subset, with ``analysis.final_benchmark_stats.paired_delta`` (post-stratified cluster bootstrap,
10,000 redraws, seed 20260731), as Section 5.3's other comparisons.

    python -m analysis.refchecker_rule_ablation
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

import analysis.final_benchmark_main as FM
import analysis.final_benchmark_stats as FS

LABEL = {"Contradiction": "contradicted", "Neutral": "not_mentioned", "Entailment": "supported"}


def rule_strict(c: dict) -> str:
    return "contradicted" if c.get("Contradiction") else ("not_mentioned" if c.get("Neutral") else "supported")


def rule_majority(c: dict) -> str:
    order = ["Contradiction", "Neutral", "Entailment"]
    return LABEL[max(order, key=lambda k: (c.get(k, 0), -order.index(k)))]


def rule_tolerant(c: dict) -> str:
    return "contradicted" if c.get("Contradiction") else ("supported" if c.get("Entailment") else "not_mentioned")


RULES = {"strict (as run)": rule_strict, "majority": rule_majority, "neutral tolerated": rule_tolerant}


def triplet_rows(run_ids) -> dict[str, dict]:
    out = {}
    for rid in run_ids:
        with open(f"results/predictions/predictions_{rid}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    out[row["item_id"]] = row
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    for model in ("sonnet55", "luna"):
        plain = FM._load(f"{model}:plain", FM.BIGPILOT_RUNS)
        for cfg in ("wrapper", "wrapper_claim_fix"):
            run = FM._load(f"{model}:{cfg}", FM.BIGPILOT_RUNS)
            rows = triplet_rows(FM.BIGPILOT_RUNS[f"{model}:{cfg}"]["run_ids"])
            answered = [i for i, v in run.verdicts.items() if v is not None]
            same = sum(rule_strict(rows[i].get("triplet_label_counts") or {}) == run.verdicts[i]
                       for i in answered if i in rows)
            print(f"## {model} {cfg}: the strict rule reproduces {same} of {len(answered)} saved verdicts")
            for name, fn in RULES.items():
                new = {i: (fn(rows[i]["triplet_label_counts"]) if v is not None and i in rows
                           and rows[i].get("triplet_label_counts") else v) for i, v in run.verdicts.items()}
                alt = dataclasses.replace(run, verdicts=new, name=f"{run.name} [{name}]")
                d = FS.paired_delta(plain, alt, version="complete", grading="two_class", resamples=args.resamples)
                print(f"  {name:18s} {d['point_b']:.3f} against plain {d['point_a']:.3f}: {d['delta']:+.3f} "
                      f"[{d['lo']:+.3f}, {d['hi']:+.3f}], n = {d['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
