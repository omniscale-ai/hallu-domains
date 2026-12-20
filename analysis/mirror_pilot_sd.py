"""Run-to-run SD on the mirrored pilot, per configuration, shown beside the final benchmark's intervals.

The final matched benchmark is run once per configuration (it is too large to run three times). Its
cluster-bootstrap intervals answer the sampling question; how far a configuration's score moves between
two runs of the same statements is a second source of variation the bootstrap cannot see. The mirrored
pilot (300 + 300 statements drawn from the matched arms) already holds three runs of most
configurations, so their sample SD is shown once per table set, labelled as the pilot's, beside the
interval and never inside it.

Three things to say every time it is shown:
* it comes from the pilot (300 statements per arm), not from the benchmark; on ~2,000 statements per arm it
  should shrink to roughly 0.4x (sqrt(300 / 2,000));
* the pilot holds no MSumBench and no CAP statement;
* it is a three-run SD, itself uncertain by about half its size (SD / sqrt(2(n-1)) at n = 3).

The configuration list and its run ids are analysis/sd_three_runs.py's (``MIRROR``, the source of
standard-deviation-3-runs-og-pilot.md Part 2), ported here so a committed report
can read them. Scores are on the statements each run answered. Reads committed predictions, manifests and
summary-graph records only; makes no API call.

    python -m analysis.mirror_pilot_sd            # print every configuration's SDs
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Mapping

from src.artifacts import read_items, sha256_file
from src.schema import GOLD_3CLASS
from src.score import _balanced_accuracy, _confusion, _macro_f1, _prf, select_scope

__all__ = ["MIRROR", "SCORES", "configuration_for", "results", "sd_lines"]

MIRROR_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_mirror_pilot_scientific.jsonl"),
    "general": Path("items/items_mirror_pilot_general.jsonl"),
}
HALVES: Final[tuple[str, str]] = ("scientific", "general")
GROUPS: Final[tuple[str, str, str]] = ("scientific", "general", "both")

#: score key -> (what it measures, in words; the scope projection; the metric).
#: No supported-vs-contradicted score (it left the silent statements out); the three-class
#: version's headline is three-class balanced accuracy (``ba3``).
#: The paper's three scores on each grading plus binary F1, as in the SD document
#: (analysis/sd_three_runs.py). No weighted F1.
SCORES: Final[dict[str, tuple[str, str, str]]] = {
    "ba3": ("three-class balanced accuracy (supported / contradicted / not mentioned)", "S3", "ba"),
    "macro3": ("three-class macro-F1 (supported / contradicted / not mentioned)", "S3", "f1"),
    "acc3": ("three-class accuracy", "S3", "acc"),
    "two_class": ("balanced accuracy, supported vs. unsupported, every statement", "S1", "ba"),
    "macro2": ("two-class macro-F1 (supported vs. unsupported)", "S1", "f1"),
    "acc2": ("two-class accuracy (supported vs. unsupported)", "S1", "acc"),
    "binary_f1": ("binary F1 (F1 of the unsupported class, supported vs. unsupported)", "S1", "bf1"),
}
#: the metrics written as a percentage, with their SD in pp; balanced accuracy and every F1 are numbers
#: between 0 and 1, and so are their SDs (as the paper writes them)
_PERCENT_METRICS: Final[frozenset[str]] = frozenset({"acc"})

#: Every configuration run three times on the mirrored pilot: (scientific, general) run ids per run.
#: Ported from analysis/sd_three_runs.py's MIRROR, with the same pairings of halves into runs. It includes
#: the lenient + list prompt's runs (the plain detector's prompt on the final benchmark) and raw Opus 5.5's
#: three runs (condition A, so no final-benchmark run, all on AN, maps to it). An optional "note" is
#: printed under the SD table.
MIRROR: Final[list[dict[str, Any]]] = [
    {"name": "Raw Sonnet 5.5, lenient + list prompt", "model_key": "claude-sonnet-5-5-cc", "cond": "AN",
     "sub": "effort_high",
     "note": ("These three pilot runs used this prompt's first wording; on 2026-10-13 one guidance line (on "
              "framing and named speakers) was rewritten and a rule on whose point the statement is was added."),
     "runs": [
        ("20261005T151908Z_condAN_effort_high", "20261005T152243Z_condAN_effort_high"),
        ("20261013T145602Z_condAN_effort_high", "20261013T145932Z_condAN_effort_high"),
        ("20261013T150257Z_condAN_effort_high", "20261013T150623Z_condAN_effort_high")]},
    {"name": "Raw Opus 5.5", "model_key": "claude-opus-5-5-cc", "cond": "A", "sub": "effort_high", "runs": [
        ("20261001T164435Z_condA_effort_high", "20261001T163149Z_condA_effort_high"),
        ("20261018T154729Z_condA_effort_high", "20261018T155345Z_condA_effort_high"),
        ("20261018T225420Z_condA_effort_high", "20261018T225620Z_condA_effort_high")]},
    {"name": "Sonnet 5.5 + rationale", "model_key": "claude-sonnet-5-5-cc", "cond": "AR", "sub": "effort_xhigh", "runs": [
        ("20260930T234450Z_condAR_effort_xhigh", "20260930T234626Z_condAR_effort_xhigh"),
        ("20261001T001353Z_condAR_effort_xhigh", "20261001T002456Z_condAR_effort_xhigh"),
        ("20261001T003357Z_condAR_effort_xhigh", "20261001T004454Z_condAR_effort_xhigh")]},
    {"name": "Sonnet 5.5 + critic", "model_key": "claude-sonnet-5-5-cc", "cond": "AC", "sub": "effort_xhigh", "runs": [
        ("20261001T005428Z_condAC_effort_xhigh", "20261001T005845Z_condAC_effort_xhigh"),
        ("20261001T010254Z_condAC_effort_xhigh", "20261001T010720Z_condAC_effort_xhigh"),
        ("20261001T011125Z_condAC_effort_xhigh", "20261001T113526Z_condAC_effort_xhigh")]},
    {"name": "Sonnet 5.5 + RefChecker wrapper", "model_key": "claude-sonnet-5-5-cc", "cond": "RC",
     "sub": "effort_high", "claim_context": False, "runs": [
         ("20261001T151531Z_condRC_effort_high", "20261001T151118Z_condRC_effort_high"),
         ("20261001T152614Z_condRC_effort_high", "20261001T153236Z_condRC_effort_high"),
         ("20261001T153850Z_condRC_effort_high", "20261001T154518Z_condRC_effort_high")]},
    {"name": "Sonnet 5.5 + RefChecker wrapper + claim fix", "model_key": "claude-sonnet-5-5-cc", "cond": "RC",
     "sub": "effort_high", "claim_context": True, "runs": [
         ("20261002T123710Z_condRC_effort_high", "20261001T195327Z_condRC_effort_high"),
         ("20261002T123932Z_condRC_effort_high", "20261002T124642Z_condRC_effort_high"),
         ("20261002T180223Z_condRC_effort_high", "20261002T180943Z_condRC_effort_high")]},
    {"name": "Sonnet 5.5 + summary graph", "summary_graph": "claude_sonnet_5_5_cc_effort_medium", "judge": "SGD",
     "runs": [
         ("20261003T151138Z_condSGD_effort_high", "20261003T185500Z_condSGD_effort_high"),
         ("20261003T224200Z_condSGD_effort_high", "20261004T111518Z_condSGD_effort_high"),
         ("20261004T160923Z_condSGD_effort_high", "20261006T143714Z_condSGD_effort_high")]},
]
_SG_FIELD: Final[dict[str, str]] = {"SGD": "judge_graph_doc", "SGO": "judge_graph_only"}


def configuration_for(manifest: Mapping[str, Any]) -> str | None:
    """The mirrored-pilot configuration a run's manifest describes, or None when the pilot has no three
    runs of it. A summary-graph run has no manifest: pass ``{"summary_graph": <tag>, "judge": "SGD"}``."""
    if manifest.get("summary_graph"):
        return next((c["name"] for c in MIRROR if c.get("summary_graph") == manifest["summary_graph"]
                     and c.get("judge", "SGD") == manifest.get("judge", "SGD")), None)
    if manifest.get("check_aids") or manifest.get("briefs") or manifest.get("graphs"):
        return None   # no three-run mirror series of the reading-aids, briefs or graph configurations
    for c in MIRROR:
        if "summary_graph" in c:
            continue
        if (c["model_key"], c["cond"], c["sub"]) != (manifest.get("model_key"), manifest.get("prompt_condition"),
                                                     manifest.get("sub_condition")):
            continue
        if c["cond"] == "RC" and bool(manifest.get("claim_context")) != c["claim_context"]:
            continue
        return c["name"]
    return None


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["item_id"]] = row
    return out


def _score(pairs: list[tuple[str, str]], key: str) -> float:
    _, scope, metric = SCORES[key]
    gold, pred, labels = select_scope(pairs, scope)
    matrix = _confusion(gold, pred, labels)
    if metric == "ba":
        return _balanced_accuracy(matrix)
    if metric == "f1":
        return _macro_f1(matrix)
    if metric == "bf1":
        # the unsupported class ("1") as the positive class: score._metrics' `binary_f1`
        return _prf(matrix, labels.index("1"))[2]
    if metric == "acc":
        return float(matrix.trace() / matrix.sum())
    raise ValueError(f"unknown metric {metric!r}")


def results() -> dict[str, dict[str, Any]]:
    """name -> {score -> {group -> [three run scores]}, "unscored": per run and half}, for every configuration."""
    return {cfg["name"]: result(cfg["name"]) for cfg in MIRROR}


@lru_cache(maxsize=1)
def _mirror_gold() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    items = {h: read_items(p) for h, p in MIRROR_ITEMS.items()}
    shas = {h: sha256_file(p) for h, p in MIRROR_ITEMS.items()}
    return shas, {h: {i["item_id"]: i["gold_3class"] for i in items[h]} for h in HALVES}


@lru_cache(maxsize=None)
def result(name: str) -> dict[str, Any]:
    """One configuration's {score -> {group -> [three run scores]}, "unscored": per run and half}."""
    shas, gold = _mirror_gold()
    cfg = next((c for c in MIRROR if c["name"] == name), None)
    if cfg is None:
        raise KeyError(f"no mirrored-pilot configuration named {name!r}")
    runs = []
    for k, run in enumerate(cfg["runs"]):
        per_half = {}
        for h, rid in zip(HALVES, run):
            if "summary_graph" in cfg:
                tag = cfg["summary_graph"]
                meta = json.loads(Path(f"results/summary_graph/summarygraph_v2_mirror_pilot_{tag}_run{k + 1}_run.json")
                                  .read_text(encoding="utf-8"))["halves"][h]
                if meta["run_ids"][cfg["judge"]] != rid or meta["items_sha256"] != shas[h]:
                    raise ValueError(f"{cfg['name']} run {k + 1} {h}: the record is not {rid} on the mirror")
                rows = _rows(Path(f"results/summary_graph/summarygraph_v2_mirror_pilot_{h}_{tag}_run{k + 1}.jsonl"))
                preds = {i: (r.get(_SG_FIELD[cfg["judge"]]) or {}).get("pred_3class") for i, r in rows.items()}
            else:
                man = json.loads(Path(f"manifest/{rid}.json").read_text(encoding="utf-8"))
                if man["items_sha256"] != shas[h] or (man["model_key"], man["prompt_condition"],
                                                      man["sub_condition"]) != (cfg["model_key"], cfg["cond"], cfg["sub"]):
                    raise ValueError(f"{rid} is not {cfg['name']} on the mirror's {h} half")
                preds = {i: r.get("pred_3class") for i, r in _rows(Path(f"results/predictions/predictions_{rid}.jsonl")).items()}
            if set(preds) != set(gold[h]):
                raise ValueError(f"{rid}: its statements are not the mirror's {h} half")
            per_half[h] = preds
        runs.append(per_half)
    scores: dict[str, dict[str, list[float]]] = {}
    for key in SCORES:
        scores[key] = {}
        for g in GROUPS:
            values = []
            for per_half in runs:
                pairs = [(gold[h][i], p) for h in HALVES if g in (h, "both")
                         for i, p in per_half[h].items() if p in GOLD_3CLASS]
                values.append(_score(pairs, key))
            scores[key][g] = values
    return {"scores": scores,
            "unscored": [{h: sum(p not in GOLD_3CLASS for p in r[h].values()) for h in HALVES} for r in runs]}


def sd(values: list[float]) -> float:
    return statistics.stdev(values)


def _fmt_sd(metric: str, x: float) -> str:
    """An SD on its score's own scale: pp for accuracy, a number between 0 and 1 for the rest.
    Balanced accuracy's SD is on the same scale as balanced accuracy itself, which the tables print between
    0 and 1 (0.749): 0.0038, not 0.38 pp."""
    return f"{100 * x:.2f} pp" if metric in _PERCENT_METRICS else f"{x:.4f}"


def sd_lines(name: str | None, keys: tuple[str, ...]) -> list[str]:
    """The block a final-benchmark table set prints once: each score's SD over the pilot's three runs."""
    head = ("**Run-to-run variation, from the mirrored pilot.** Not part of any interval above. "
            "The pilot judged 300 + 300 statements three times with this configuration; ")
    if name is None:
        return [head + "it holds no three runs of THIS configuration, so no run-to-run SD can be given."]
    res = result(name)
    lines = [head + f"the SD of each score over those three runs (configuration: {name}):", "",
             "| score | scientific half | general half | both |", "|---|---:|---:|---:|"]
    for key in keys:
        words, _, metric = SCORES[key]
        cells = [sd(res["scores"][key][g]) for g in GROUPS]
        lines.append(f"| {words} | " + " | ".join(_fmt_sd(metric, c) for c in cells) + " |")
    lines += ["", "⚠️ A three-run SD is itself uncertain by about half its size. It comes from the PILOT, which holds "
              "no MSumBench or CAP statement; on ~2,000 statements per arm it should shrink to roughly 0.4× "
              f"(√(300 / 2,000) = {math.sqrt(300 / 2000):.2f})."]
    note = next((c.get("note") for c in MIRROR if c["name"] == name), None)
    if note:
        lines += ["", f"⚠️ {note}"]
    return lines


def _main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    for cfg in MIRROR:
        res = result(cfg["name"])
        print(cfg["name"])
        for key, (words, _, metric) in SCORES.items():
            vals = res["scores"][key]["both"]
            print(f"   {words:<80s} SD both {_fmt_sd(metric, sd(vals))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
