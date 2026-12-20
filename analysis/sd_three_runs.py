"""Run-to-run SD over three runs per configuration: the OG pilot (Part 1), the mirrored pilot
(Part 2) and the final-benchmark pilot (Part 3, with the briefs runs).

Plain sample SD (divide by n-1) across the three runs' scores. No bootstrap. Reads committed
predictions, manifests and summary-graph records only; makes no API call. Writes the md below.
No per-row "uncertainty of the SD" in the md. A symmetric ±50%
(SD / sqrt(2(n-1))) claims more precision than three runs give: the true SD may lie anywhere from
about 0.5x to 6x the measured one (95%, normal run scores). One note at the top of the md says the
SDs are rough noise floors, not for comparing configurations. stats() still returns that third
value because the benchmarks page's builders unpack it (their Figure 20 / 24 whiskers).

Scores: the same seven in every part, in the paper's order (its Section 4.4): the three headline
scores, balanced accuracy, macro-F1 and accuracy, on the three-class grading
(score.py's S3) and on the two-label grading (supported vs. unsupported, every statement kept: S1, or
score.select_two_class where CAP is in), then binary F1, the F1 of the unsupported class in the two-label
grading. Every score comes from score.py's own functions (_balanced_accuracy, _macro_f1, _prf), as in the
final benchmark's tables. No weighted F1 (the paper does not use it). The supported-vs-contradicted
score that left the silent statements out has been removed.
The summary table and the ranking of each part are unchanged: Part 1 three-class
macro-F1, Parts 2 and 3 three-class accuracy (the benchmarks page checks those rows). Only
configurations with three finished runs are shown (MIRROR, FINAL). Part 3's three-class scores are on the
pilot's 562 statements with a three-class label (the final benchmark's three-class version), its
two-label scores on all 600 (CAP included). A Part 3 configuration's run 1 may be its run on the
big pilot read on the pilot's 600 (FINAL's "cut_runs"; GPT-6 Luna's run 1), checked whole and said on the page.
F1 and balanced accuracy are written as numbers between 0 and 1, never as percentages, and their
SDs on the same scale; accuracy stays a percentage with its SD in pp. The page names every score
by what it measures, never by a scope code (S1/S3).

    python -m analysis.sd_three_runs [--dry-run]
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path, PureWindowsPath

from src import final_benchmark as FB
from src.artifacts import read_items
from src.paths import final_md
from src.schema import GOLD_3CLASS
from src.score import (_balanced_accuracy, _confusion, _macro_f1, _prf, select_scope,
                       select_two_class)

ITEMS = Path("items/items_pilot.jsonl")
OUT = final_md("standard-deviation-3-runs-og-pilot")

DETECTORS = {
    "Raw Sonnet 5": [
        "20260815T180545Z_condA_effort_high",
        "20260824T010355Z_condA_effort_high",
        "20260922T144535Z_condA_effort_high",
    ],
    "Raw Nemotron 3 Ultra": [
        "20260804T204759Z_condA_reasoning_max",
        "20260815T131025Z_condA_reasoning_max",
        "20260922T145427Z_condA_reasoning_max",
    ],
}
GROUPS = ("climatecheck", "triviaplus", "pooled")
GROUP_NAME = {"climatecheck": "ClimateCheck", "triviaplus": "TRIVIA+", "pooled": "Pooled"}
#: The seven scores every part reports, in the paper's order: its three headline
#: scores on the three-class grading, the same three on the two-label grading, then binary F1.
#: No weighted F1. The names and formats of "ACC3" are read by the benchmarks page's builders
#: (the mirrored-pilot and final-pilot section builders): keep them as they are.
THREE_CLASS_SCORES = ("BA_3", "F1_3", "ACC3")
TWO_LABEL_SCORES = ("BA_2", "F1_2", "ACC2", "BF1")
ALL_SCORES = THREE_CLASS_SCORES + TWO_LABEL_SCORES
SCORES = ALL_SCORES
SCORE_NAME = {
    "BA_3": "Three-class balanced accuracy (supported / contradicted / not mentioned)",
    "F1_3": "Three-class macro-F1 (supported / contradicted / not mentioned)",
    "ACC3": "Three-class accuracy",
    "BA_2": "Two-label balanced accuracy (supported vs. unsupported = contradicted + not mentioned)",
    "F1_2": "Two-label macro-F1 (supported vs. unsupported = contradicted + not mentioned)",
    "ACC2": "Two-label accuracy (supported vs. unsupported)",
    "BF1": "Binary F1 (F1 of the unsupported class, two-label grading)",
}
HEADLINE = "F1_3"

# ---- Part 2: the mirrored pilot ----------------------------------------------------------------
MIRROR_ITEMS = {
    "scientific": Path("items/items_mirror_pilot_scientific.jsonl"),
    "general": Path("items/items_mirror_pilot_general.jsonl"),
}
HALVES = ("scientific", "general")
M_GROUPS = ("scientific", "general", "pooled")
M_GROUP_NAME = {"scientific": "Scientific half", "general": "General half", "pooled": "Pooled"}
M_SCORES = ALL_SCORES
M_HEADLINE = "ACC3"
FREE_NEMOTRON_JUDGE = "free NVIDIA, tool_choice forced"

# The configurations run three times on the mirrored pilot: (scientific, general) run ids per run.
# Sonnet 5.5 raw with the lenient + list prompt (condition AN), + rationale, + critic, both
# wrappers, the summary graph (graph + document judge); Opus 5.5 raw (runs 2-3 with
# --no-document-cache).
MIRROR = [
    {"name": "Raw Sonnet 5.5, lenient + list prompt", "model_key": "claude-sonnet-5-5-cc",
     "cond": "AN", "sub": "effort_high", "runs": [
         ("20261005T151908Z_condAN_effort_high", "20261005T152243Z_condAN_effort_high"),
         ("20261013T145602Z_condAN_effort_high", "20261013T145932Z_condAN_effort_high"),
         ("20261013T150257Z_condAN_effort_high", "20261013T150623Z_condAN_effort_high")]},
    {"name": "Raw Opus 5.5", "model_key": "claude-opus-5-5-cc", "cond": "A",
     "sub": "effort_high", "runs": [
         ("20261001T164435Z_condA_effort_high", "20261001T163149Z_condA_effort_high"),
         ("20261018T154729Z_condA_effort_high", "20261018T155345Z_condA_effort_high"),
         ("20261018T225420Z_condA_effort_high", "20261018T225620Z_condA_effort_high")]},
    {"name": "Sonnet 5.5 + rationale", "model_key": "claude-sonnet-5-5-cc", "cond": "AR",
     "sub": "effort_xhigh", "runs": [
         ("20260930T234450Z_condAR_effort_xhigh", "20260930T234626Z_condAR_effort_xhigh"),
         ("20261001T001353Z_condAR_effort_xhigh", "20261001T002456Z_condAR_effort_xhigh"),
         ("20261001T003357Z_condAR_effort_xhigh", "20261001T004454Z_condAR_effort_xhigh")]},
    {"name": "Sonnet 5.5 + critic", "model_key": "claude-sonnet-5-5-cc", "cond": "AC",
     "sub": "effort_xhigh", "first_pass": "Sonnet 5.5 + rationale", "runs": [
         ("20261001T005428Z_condAC_effort_xhigh", "20261001T005845Z_condAC_effort_xhigh"),
         ("20261001T010254Z_condAC_effort_xhigh", "20261001T010720Z_condAC_effort_xhigh"),
         ("20261001T011125Z_condAC_effort_xhigh", "20261001T113526Z_condAC_effort_xhigh")]},
    {"name": "Sonnet 5.5 + RefChecker wrapper", "model_key": "claude-sonnet-5-5-cc",
     "cond": "RC", "sub": "effort_high", "claim_context": False, "runs": [
         ("20261001T151531Z_condRC_effort_high", "20261001T151118Z_condRC_effort_high"),
         ("20261001T152614Z_condRC_effort_high", "20261001T153236Z_condRC_effort_high"),
         ("20261001T153850Z_condRC_effort_high", "20261001T154518Z_condRC_effort_high")]},
    {"name": "Sonnet 5.5 + RefChecker wrapper + claim fix", "model_key": "claude-sonnet-5-5-cc",
     "cond": "RC", "sub": "effort_high", "claim_context": True, "runs": [
         ("20261002T123710Z_condRC_effort_high", "20261001T195327Z_condRC_effort_high"),
         ("20261002T123932Z_condRC_effort_high", "20261002T124642Z_condRC_effort_high"),
         ("20261002T180223Z_condRC_effort_high", "20261002T180943Z_condRC_effort_high")]},
    {"name": "Sonnet 5.5 + summary graph", "summary_graph": "claude_sonnet_5_5_cc_effort_medium",
     "judge": "SGD", "runs": [
         ("20261003T151138Z_condSGD_effort_high", "20261003T185500Z_condSGD_effort_high"),
         ("20261003T224200Z_condSGD_effort_high", "20261004T111518Z_condSGD_effort_high"),
         ("20261004T160923Z_condSGD_effort_high", "20261006T143714Z_condSGD_effort_high")]},
]

# The record field holding each summary-graph judge's verdict (SGD: graph + document, SGO:
# graph only). A configuration without "judge" is SGD.
SG_JUDGE_FIELD = {"SGD": "judge_graph_doc", "SGO": "judge_graph_only"}

# ---- Part 3: the final-benchmark pilot --------------------------------------------------------
FINAL_ITEMS = {
    "scientific": Path("items/items_final_pilot_scientific.jsonl"),
    "general": Path("items/items_final_pilot_general.jsonl"),
}
F_SCORES = ALL_SCORES
F_HEADLINE = "ACC3"
#: the scores graded over every statement of a half (CAP included); the rest use only the
#: statements with a three-class label (the final benchmark's three-class version)
F_ALL_STATEMENTS = TWO_LABEL_SCORES

#: the big pilot, which holds every statement of the final-benchmark pilot
FINAL_BIGPILOT_ITEMS = {
    "scientific": Path("items/items_final_bigpilot_scientific.jsonl"),
    "general": Path("items/items_final_bigpilot_general.jsonl"),
}

# Every configuration run three times on the final-benchmark pilot: (scientific, general) run ids
# per run. Sonnet 5.5's "+ Briefs (xhigh)": each run writes its own briefs (`store` names
# run k's store; asserted against the manifest, so a run judged with another run's briefs stops
# the build). Plain Sonnet 5.5 has one run on this pilot, so it is left out.
# Optional keys, as in MIRROR: "claim_context" (the wrapper's claim fix), "first_pass" (a critic's
# rationale configuration: critic run k reviews rationale run k), "summary_graph" + "judge" (a
# summary-graph run: its record's tag, "<model slug>_<gen sub>", and the judge). "store" may be a list
# of three names instead of a pattern. "cut_runs": (1,) marks run 1 as the configuration's
# run on the big pilot, read on the pilot's 600 statements (GPT-6 Luna's run 1): its ids are the
# big-pilot run's, its manifest / record must name the big pilot's half, and it must hold every pilot
# statement (a refusal row counts as present). Its store, if any, is the big-pilot run's.
FINAL = [
    {"name": "Sonnet 5.5 + briefs", "model_key": "claude-sonnet-5-5-cc", "cond": "BR",
     "sub": "effort_xhigh", "store": "briefs_final_pilot_sonnet55_run{}.jsonl", "runs": [
         ("20261013T175205Z_condBR_effort_xhigh", "20261013T175554Z_condBR_effort_xhigh"),
         ("20261013T182831Z_condBR_effort_xhigh", "20261013T183323Z_condBR_effort_xhigh"),
         ("20261013T190533Z_condBR_effort_xhigh", "20261013T191030Z_condBR_effort_xhigh")]},
    # GPT-6 Luna's seven configurations. Run 1 is its run on the big pilot
    #   ("cut_runs": (1,)); runs 2 and 3 are its runs on this pilot (scripts/run_final_four_api_grid.sh with
    #   PILOT=1 RUN=2 / RUN=3). Each pair is (scientific, general); the summary graph's are its SGD run ids.
    {"name": "GPT-6 Luna", "model_key": "gpt-6-luna", "cond": "AN", "sub": "effort_high", "cut_runs": (1,), "runs": [
        ("20261030T000738Z_condAN_effort_high", "20261030T000851Z_condAN_effort_high"),
        ("20261030T120046Z_condAN_effort_high", "20261030T120232Z_condAN_effort_high"),
        ("20261030T125151Z_condAN_effort_high", "20261030T125327Z_condAN_effort_high")]},
    {"name": "GPT-6 Luna + wrapper", "model_key": "gpt-6-luna", "cond": "RC", "sub": "effort_high",
     "claim_context": False, "cut_runs": (1,), "runs": [
         ("20261030T001818Z_condRC_effort_high", "20261030T002011Z_condRC_effort_high"),
         ("20261030T120350Z_condRC_effort_high", "20261030T120533Z_condRC_effort_high"),
         ("20261030T125442Z_condRC_effort_high", "20261030T125619Z_condRC_effort_high")]},
    {"name": "GPT-6 Luna + wrapper + claim fix", "model_key": "gpt-6-luna", "cond": "RC", "sub": "effort_high",
     "claim_context": True, "cut_runs": (1,), "runs": [
         ("20261030T002237Z_condRC_effort_high", "20261030T002436Z_condRC_effort_high"),
         ("20261030T120742Z_condRC_effort_high", "20261030T120943Z_condRC_effort_high"),
         ("20261030T125819Z_condRC_effort_high", "20261030T125957Z_condRC_effort_high")]},
    {"name": "GPT-6 Luna + rationale", "model_key": "gpt-6-luna", "cond": "ARN", "sub": "effort_xhigh",
     "cut_runs": (1,), "runs": [
         ("20261030T002658Z_condARN_effort_xhigh", "20261030T003412Z_condARN_effort_xhigh"),
         ("20261030T121327Z_condARN_effort_xhigh", "20261030T122026Z_condARN_effort_xhigh"),
         ("20261030T130202Z_condARN_effort_xhigh", "20261030T130807Z_condARN_effort_xhigh")]},
    {"name": "GPT-6 Luna + critic", "model_key": "gpt-6-luna", "cond": "ACN", "sub": "effort_xhigh",
     "first_pass": "GPT-6 Luna + rationale", "cut_runs": (1,), "runs": [
         ("20261030T004009Z_condACN_effort_xhigh", "20261030T004142Z_condACN_effort_xhigh"),
         ("20261030T122425Z_condACN_effort_xhigh", "20261030T122555Z_condACN_effort_xhigh"),
         ("20261030T131131Z_condACN_effort_xhigh", "20261030T131305Z_condACN_effort_xhigh")]},
    {"name": "GPT-6 Luna + summary graph", "model_key": "gpt-6-luna", "summary_graph": "gpt_6_luna_effort_medium",
     "judge": "SGD", "judge_prompt": "lenient", "sub": "effort_high", "gen_sub": "effort_medium", "cut_runs": (1,),
     "runs": [
         ("20261030T004320Z_condSGD_effort_high", "20261030T004734Z_condSGD_effort_high"),
         ("20261030T122901Z_condSGD_effort_high", "20261030T123434Z_condSGD_effort_high"),
         ("20261030T131421Z_condSGD_effort_high", "20261030T131846Z_condSGD_effort_high")]},
    {"name": "GPT-6 Luna + briefs", "model_key": "gpt-6-luna", "cond": "BRN", "sub": "effort_xhigh",
     "store": ["briefs_final_bigpilot_luna_run1.jsonl", "briefs_final_pilot_luna_run2.jsonl",
               "briefs_final_pilot_luna_run3.jsonl"], "cut_runs": (1,), "runs": [
         ("20261030T010412Z_condBRN_effort_xhigh", "20261030T010534Z_condBRN_effort_xhigh"),
         ("20261030T124753Z_condBRN_effort_xhigh", "20261030T124927Z_condBRN_effort_xhigh"),
         ("20261030T133349Z_condBRN_effort_xhigh", "20261030T133521Z_condBRN_effort_xhigh")]},
]


def load_rows(run_id: str, path: Path | None = None) -> dict[str, dict]:
    path = path or Path(f"results/predictions/predictions_{run_id}.jsonl")
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["item_id"] in rows:
                raise ValueError(f"{path}: duplicate item_id {r['item_id']}")
            rows[r["item_id"]] = r
    return rows


def pairs_for(items: list[dict], rows: dict[str, dict], group: str,
              keep: set[str] | None = None) -> list[tuple[str, str]]:
    """(gold, pred) for every item this run scored; gold from the item file."""
    out = []
    for it in items:
        if group != "pooled" and it["benchmark"] != group:
            continue
        if keep is not None and it["item_id"] not in keep:
            continue
        r = rows.get(it["item_id"])
        if r is None or r.get("pred_3class") not in GOLD_3CLASS:
            continue
        out.append((it["gold_3class"], r["pred_3class"]))
    return out


def from_confusion(gold: list[str], pred: list[str], labels: list[str], name: str) -> float:
    """One score, as a fraction between 0 and 1, from score.py's own functions."""
    m = _confusion(gold, pred, labels)
    if name in ("BA_3", "BA_2"):
        # the mean, over the gold labels present, of each label's recall
        return _balanced_accuracy(m)
    if name in ("F1_3", "F1_2"):
        # each gold label's F1, averaged with equal weight
        return _macro_f1(m)
    if name in ("ACC3", "ACC2"):
        return float(m.trace() / m.sum())
    if name == "BF1":
        # the unsupported class ("1") as the positive class: score._metrics' `binary_f1`
        assert list(labels) == ["0", "1"], labels
        return _prf(m, labels.index("1"))[2]
    raise ValueError(f"unknown score {name!r}")


def score(pairs: list[tuple[str, str]], name: str) -> float:
    """One score from (gold_3class, pred_3class) pairs, as a fraction between 0 and 1. The
    three-class scores grade the three labels as they are (score.py's S3); the two-label ones keep
    every statement, with contradicted and not_mentioned both "unsupported", on the gold side and
    on the prediction side alike (score.py's S1)."""
    if name in THREE_CLASS_SCORES:
        return from_confusion(*select_scope(pairs, "S3"), name)
    if name in TWO_LABEL_SCORES:
        return from_confusion(*select_scope(pairs, "S1"), name)
    raise ValueError(f"unknown score {name!r}")


def score_two_class(rows: list[dict], name: str) -> float:
    """A two-label score on the complete version's grading: every statement, CAP included,
    supported vs. unsupported from gold_binary -- report_final's own projection."""
    if name not in TWO_LABEL_SCORES:
        raise ValueError(f"{name!r} is not a two-label score")
    return from_confusion(*select_two_class(rows), name)


#: the scores written as a percentage, with their SDs in pp; every other score is a number between 0 and 1.
#: Named, not guessed from the key: "BF1" (binary F1) fails a startswith("F1") test and was once
#: printed as a percentage.
PERCENT_SCORES = ("ACC3", "ACC2")


def is_f1(name: str) -> bool:
    return name in ("F1_3", "F1_2", "BF1")


def on_unit_scale(name: str) -> bool:
    """F1 and balanced accuracy are written between 0 and 1; plain accuracy as a percentage."""
    if name not in SCORE_NAME:
        raise ValueError(f"unknown score {name!r}")
    return name not in PERCENT_SCORES


def fmt_score(name: str, x: float) -> str:
    """F1 and balanced accuracy as a number between 0 and 1; accuracy as a percentage."""
    return f"{x:.4f}" if on_unit_scale(name) else f"{100 * x:.2f}%"


def fmt_spread(name: str, x: float) -> str:
    """An SD, or its uncertainty, on the score's own scale: 0-to-1 units for F1 and balanced
    accuracy, pp for accuracy."""
    return f"{x:.4f}" if on_unit_scale(name) else f"{100 * x:.2f} pp"


def stats(values: list[float]) -> tuple[float, float, float]:
    """mean, sample SD (n-1), and SD/sqrt(2(n-1)). The md no longer prints the third value (see the
    module docstring); the benchmarks page's builders still unpack it."""
    n = len(values)
    sd = statistics.stdev(values)
    return sum(values) / n, sd, sd / math.sqrt(2 * (n - 1))


def checked_items(path: Path) -> list[dict]:
    items = read_items(path)
    sidecar = path.with_suffix(".sha256")
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert file_sha == sidecar.read_text(encoding="utf-8").split()[0], f"{path}: sha256 mismatch"
    return items


def mirror_results(names: Sequence[str] | None = None) -> tuple[dict, dict, dict, dict]:
    """Scores per configuration x score x group (three runs each), unscored counts per run and
    half, label counts per half, and run 1's verdict endpoints for the summary graph.
    ``names``: compute only these configurations (default: every one in ``MIRROR``)."""
    items = {h: checked_items(p) for h, p in MIRROR_ITEMS.items()}
    shas = {h: hashlib.sha256(p.read_bytes()).hexdigest() for h, p in MIRROR_ITEMS.items()}
    gold = {h: {it["item_id"]: it["gold_3class"] for it in items[h]} for h in HALVES}
    labels = {h: Counter(it["gold_3class"] for it in items[h]) for h in HALVES}
    assert all(len(items[h]) == 300 for h in HALVES), "a mirror half is not 300 statements"
    by_name = {c["name"]: c for c in MIRROR}
    unknown = sorted(set(names or ()) - set(by_name))
    assert not unknown, f"no mirrored-pilot configuration named {unknown}"

    res: dict = {}
    unscored: dict = {}
    endpoints: dict = {}
    for cfg in (MIRROR if names is None else [c for c in MIRROR if c["name"] in set(names)]):
        name = cfg["name"]
        assert len(cfg["runs"]) == 3, f"{name}: needs exactly three runs"
        preds_by_run: list[dict[str, dict[str, str | None]]] = []
        configs = set()
        for k, run in enumerate(cfg["runs"]):
            per_half: dict[str, dict[str, str | None]] = {}
            for h, rid in zip(HALVES, run):
                if "summary_graph" in cfg:
                    tag = cfg["summary_graph"]
                    judge = cfg.get("judge", "SGD")
                    field = SG_JUDGE_FIELD[judge]
                    rec_path = Path(f"results/summary_graph/summarygraph_v2_mirror_pilot_{h}_"
                                    f"{tag}_run{k + 1}.jsonl")
                    run_meta = json.loads(Path(f"results/summary_graph/summarygraph_v2_mirror_"
                                               f"pilot_{tag}_run{k + 1}_run.json").read_text(
                                                   encoding="utf-8"))
                    half_meta = run_meta["halves"][h]
                    assert half_meta["run_ids"][judge] == rid, f"{name} run {k + 1} {h}: id"
                    assert half_meta["items_sha256"] == shas[h], f"{rid}: different item file"
                    rows = load_rows(rid, rec_path)
                    preds = {i: (r.get(field) or {}).get("pred_3class")
                             for i, r in rows.items()}
                    if tag.startswith("nemotron"):  # the free-endpoint check below is Nemotron's
                        endpoints.setdefault(name, {})[(k, h)] = Counter(
                            r.get("judge_endpoint") for r in rows.values()
                            if (r.get(field) or {}).get("pred_3class") in GOLD_3CLASS)
                    pred_file = Path(f"results/summary_graph/predictions_{rid}.jsonl")
                    if pred_file.exists():  # the reported predictions file must agree with the record
                        pf = load_rows(rid, pred_file)
                        assert {i: r.get("pred_3class") for i, r in pf.items()
                                if r.get("pred_3class") in GOLD_3CLASS} == {
                            i: p for i, p in preds.items() if p in GOLD_3CLASS}, f"{rid}: record"
                    configs.add(("summary_graph", tag, judge))
                else:
                    rows = load_rows(rid)
                    man = json.loads(Path(f"manifest/{rid}.json").read_text(encoding="utf-8"))
                    assert man["items_sha256"] == shas[h], f"{rid}: different item file"
                    assert (man["model_key"], man["prompt_condition"], man["sub_condition"]) == (
                        cfg["model_key"], cfg["cond"], cfg["sub"]), f"{rid}: not {name}"
                    if "claim_context" in cfg:
                        assert bool(man.get("claim_context")) == cfg["claim_context"], rid
                    if "first_pass" in cfg:  # critic run k reviews rationale run k, same half
                        expected = by_name[cfg["first_pass"]]["runs"][k][HALVES.index(h)]
                        assert man["first_pass"]["first_pass_run_id"] == expected, (
                            f"{rid}: reviews {man['first_pass']['first_pass_run_id']}, "
                            f"not {expected}")
                    configs.add((man["model_key"], man["prompt_condition"], man["sub_condition"],
                                 man.get("detector"), man.get("prompt_sha256"),
                                 man.get("claim_context"), man.get("claim_format"),
                                 man.get("joint")))
                    preds = {i: r.get("pred_3class") for i, r in rows.items()}
                assert set(rows) == set(gold[h]), f"{rid}: item ids differ from the {h} half"
                wrong = [i for i, r in rows.items() if r.get("gold_3class") not in (None, gold[h][i])]
                assert not wrong, f"{rid}: {len(wrong)} rows disagree on gold"
                per_half[h] = preds
            preds_by_run.append(per_half)
        assert len(configs) == 1, f"{name}: runs differ in configuration: {configs}"

        res[name] = {}
        for s in M_SCORES:
            res[name][s] = {}
            for g in M_GROUPS:
                vals = []
                for per_half in preds_by_run:
                    pairs = [(gold[h][i], p) for h in HALVES if g in (h, "pooled")
                             for i, p in per_half[h].items() if p in GOLD_3CLASS]
                    vals.append(score(pairs, s))
                res[name][s][g] = vals
        unscored[name] = [{h: sum(1 for p in per_half[h].values() if p not in GOLD_3CLASS)
                           for h in HALVES} for per_half in preds_by_run]
    return res, unscored, labels, endpoints


def final_results() -> dict:
    """Part 3, the final-benchmark pilot: scores per configuration x score x group (three runs
    each), statements without an answer per run and half, the label counts, each half's
    sources, and the briefs a run judged without (BR's `briefs_empty`)."""
    items = {h: checked_items(p) for h, p in FINAL_ITEMS.items()}
    shas = {h: hashlib.sha256(p.read_bytes()).hexdigest() for h, p in FINAL_ITEMS.items()}
    assert all(len(items[h]) == 300 for h in HALVES), "a final-pilot half is not 300 statements"
    by_id = {h: {it["item_id"]: it for it in items[h]} for h in HALVES}
    # A run 1 made on the big pilot is read on these statements, all of which it holds
    big_shas = {h: hashlib.sha256(p.read_bytes()).hexdigest() for h, p in FINAL_BIGPILOT_ITEMS.items()}
    big_ids = {h: {it["item_id"] for it in checked_items(p)} for h, p in FINAL_BIGPILOT_ITEMS.items()}
    assert all(set(by_id[h]) <= big_ids[h] for h in HALVES), "the pilot is not inside the big pilot"
    by_name = {c["name"]: c for c in FINAL}
    three_ids = FB.three_class_ids()
    three = {h: {i for i in by_id[h] if i in three_ids} for h in HALVES}
    for h in HALVES:   # the three-class version: rows with a three-class gold, CAP never among them
        assert all(by_id[h][i]["gold_3class"] in GOLD_3CLASS for i in three[h]), h
        assert not any(it["gold_3class"] is None and i in three[h] for i, it in by_id[h].items()), h
    labels3 = {h: Counter(by_id[h][i]["gold_3class"] for i in three[h]) for h in HALVES}
    labels2 = {h: Counter(it["gold_binary"] for it in items[h]) for h in HALVES}
    sources = {h: Counter(it["strata"]["arm_source"] for it in items[h]) for h in HALVES}
    left_out = {h: Counter(it["strata"]["arm_source"] for i, it in by_id[h].items()
                           if i not in three[h]) for h in HALVES}

    res: dict = {}
    unscored: dict = {}
    empty_briefs: dict = {}
    for cfg in FINAL:
        name = cfg["name"]
        assert len(cfg["runs"]) == 3, f"{name}: needs exactly three runs"
        cut_runs = set(cfg.get("cut_runs", ()))
        assert cut_runs <= {1, 2, 3}, f"{name}: cut_runs names runs 1 to 3"
        preds_by_run: list[dict[str, dict[str, str | None]]] = []
        configs, stores = set(), []
        empty_briefs[name] = []
        for k, run in enumerate(cfg["runs"]):
            per_half: dict[str, dict[str, str | None]] = {}
            empties: dict[str, list[str]] = {}
            run_stores = set()
            cut = k + 1 in cut_runs     # made on the big pilot, read on the pilot's statements
            made_on_sha = big_shas if cut else shas
            for h, rid in zip(HALVES, run):
                if "summary_graph" in cfg:
                    tag, judge = cfg["summary_graph"], cfg.get("judge", "SGD")
                    field = SG_JUDGE_FIELD[judge]
                    label = "final_bigpilot" if cut else "final_pilot"
                    rec_path = Path(f"results/summary_graph/summarygraph_v2_{label}_{h}_{tag}_run{k + 1}.jsonl")
                    run_meta = json.loads(Path(f"results/summary_graph/summarygraph_v2_{label}_{tag}_run{k + 1}"
                                               f"_run.json").read_text(encoding="utf-8"))
                    half_meta = run_meta["halves"][h]
                    assert half_meta["run_ids"][judge] == rid, f"{name} run {k + 1} {h}: id"
                    assert half_meta["items_sha256"] == made_on_sha[h], f"{rid}: different item file"
                    # what the page will say about this run (its description, F_SETTINGS) is what it ran
                    if "model_key" in cfg:
                        assert run_meta["model"].split()[0] == cfg["model_key"], f"{rid}: {run_meta['model']}"
                    if "sub" in cfg:
                        assert run_meta["judges"][field]["arm"] == cfg["sub"], f"{rid}: judge effort"
                    if "gen_sub" in cfg:
                        assert run_meta["generation"]["arm"] == cfg["gen_sub"], f"{rid}: graph effort"
                    assert run_meta["judges"][field].get("judge_prompt", "original") == cfg.get(
                        "judge_prompt", "original"), f"{rid}: judge prompt"
                    rows = load_rows(rid, rec_path)
                    verdicts = {i: (r.get(field) or {}).get("pred_3class") for i, r in rows.items()}
                    pred_file = Path(f"results/summary_graph/predictions_{rid}.jsonl")
                    if pred_file.exists():  # the reported predictions file must agree with the record
                        pf = load_rows(rid, pred_file)
                        assert {i: r.get("pred_3class") for i, r in pf.items()
                                if r.get("pred_3class") in GOLD_3CLASS} == {
                            i: p for i, p in verdicts.items() if p in GOLD_3CLASS}, f"{rid}: record"
                    rows = {i: {**r, "pred_3class": verdicts[i]} for i, r in rows.items()}
                    configs.add(("summary_graph", tag, judge, run_meta["generation"]["prompt_sha256"],
                                 run_meta["judges"][field]["prompt_sha256"]))
                else:
                    rows = load_rows(rid)
                    man = json.loads(Path(f"manifest/{rid}.json").read_text(encoding="utf-8"))
                    assert man["items_sha256"] == made_on_sha[h], f"{rid}: different item file"
                    assert (man["model_key"], man["prompt_condition"], man["sub_condition"]) == (
                        cfg["model_key"], cfg["cond"], cfg["sub"]), f"{rid}: not {name}"
                    if "claim_context" in cfg:
                        assert bool(man.get("claim_context")) == cfg["claim_context"], rid
                    if "first_pass" in cfg:  # critic run k reviews rationale run k, same half
                        expected = by_name[cfg["first_pass"]]["runs"][k][HALVES.index(h)]
                        assert man["first_pass"]["first_pass_run_id"] == expected, (
                            f"{rid}: reviews {man['first_pass']['first_pass_run_id']}, not {expected}")
                    if "store" in cfg:   # each run judged with its own briefs
                        store = man["briefs"]
                        want = (cfg["store"][k] if isinstance(cfg["store"], (list, tuple))
                                else cfg["store"].format(k + 1))
                        assert PureWindowsPath(store["store_path"]).name == want, (
                            f"{rid}: judged with {store['store_path']}, not run {k + 1}'s store")
                        run_stores.add(store["store_sha256"])
                    configs.add((man["model_key"], man["prompt_condition"], man["sub_condition"],
                                 man.get("detector"), man.get("prompt_sha256"),
                                 (man.get("briefs") or {}).get("evidence_prompt_sha256"),
                                 (man.get("briefs") or {}).get("claim_prompt_sha256"),
                                 man.get("claim_context"), man.get("claim_format"), man.get("joint")))
                if cut:   # every big-pilot statement once; the pilot's are kept (a refusal row counts)
                    assert set(rows) == big_ids[h], f"{rid}: item ids differ from the big pilot's {h} half"
                    rows = {i: rows[i] for i in by_id[h]}
                assert set(rows) == set(by_id[h]), f"{rid}: item ids differ from the {h} half"
                wrong = [i for i, r in rows.items()
                         if r.get("gold_3class") != by_id[h][i]["gold_3class"]
                         or r.get("gold_binary", by_id[h][i]["gold_binary"]) != by_id[h][i]["gold_binary"]]
                assert not wrong, f"{rid}: {len(wrong)} rows disagree on gold"
                per_half[h] = {i: r.get("pred_3class") for i, r in rows.items()}
                empties.update({i: (tuple(r["briefs_empty"]), by_id[h][i]["strata"]["arm_source"])
                                for i, r in rows.items() if r.get("briefs_empty")})
            if "store" in cfg:
                assert len(run_stores) == 1, f"{name} run {k + 1}: its halves read different stores"
                stores += list(run_stores)
            preds_by_run.append(per_half)
            empty_briefs[name].append(empties)
        assert len(configs) == 1, f"{name}: runs differ in configuration: {configs}"
        assert len(set(stores)) == len(stores), f"{name}: two runs judged with the same briefs"

        res[name] = {}
        for s in F_SCORES:
            res[name][s] = {}
            for g in M_GROUPS:
                vals = []
                for per_half in preds_by_run:
                    halves = [h for h in HALVES if g in (h, "pooled")]
                    if s in F_ALL_STATEMENTS:
                        rows = [{"item_id": i, "gold_3class": by_id[h][i]["gold_3class"],
                                 "gold_binary": by_id[h][i]["gold_binary"], "pred_3class": p}
                                for h in halves for i, p in per_half[h].items() if p in GOLD_3CLASS]
                        vals.append(score_two_class(rows, s))
                    else:
                        pairs = [(by_id[h][i]["gold_3class"], p) for h in halves
                                 for i, p in per_half[h].items() if i in three[h] and p in GOLD_3CLASS]
                        vals.append(score(pairs, s))
                res[name][s][g] = vals
        # (with a three-class label, every statement) without a usable answer, per run and half
        unscored[name] = [{h: (sum(1 for i, p in per_half[h].items()
                                   if i in three[h] and p not in GOLD_3CLASS),
                               sum(1 for p in per_half[h].values() if p not in GOLD_3CLASS))
                           for h in HALVES} for per_half in preds_by_run]
    return {"res": res, "unscored": unscored, "labels3": labels3, "labels2": labels2,
            "sources": sources, "left_out": left_out, "empty_briefs": empty_briefs,
            "n_three": {h: len(three[h]) for h in HALVES}}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    items = checked_items(ITEMS)
    item_ids = {it["item_id"] for it in items}
    gold = {it["item_id"]: it["gold_3class"] for it in items}
    file_sha = hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    counts = {b: sum(1 for it in items if it["benchmark"] == b) for b in GROUPS[:2]}
    print(f"items: {len(items)} {counts}  sha {file_sha[:12]}")

    res: dict = {}
    res_common: dict = {}
    unscored: dict = {}
    for det, run_ids in DETECTORS.items():
        rows_by_run = {rid: load_rows(rid) for rid in run_ids}
        configs = set()
        for rid in run_ids:
            rows = rows_by_run[rid]
            man = json.loads(Path(f"manifest/{rid}.json").read_text(encoding="utf-8"))
            assert set(rows) == item_ids, f"{rid}: item ids differ from the pilot"
            wrong_gold = [i for i, r in rows.items()
                          if r.get("gold_3class") not in (None, gold[i])]
            assert not wrong_gold, f"{rid}: {len(wrong_gold)} rows disagree on gold"
            scored = {i for i, r in rows.items() if r.get("pred_3class") in GOLD_3CLASS}
            unscored[rid] = len(rows) - len(scored)
            configs.add((man.get("model"), man.get("sub_condition"),
                         man.get("prompt_condition"), man.get("prompt_sha256")))
            print(f"{det:22s} {rid}  rows {len(rows)}  scored {len(scored)}  "
                  f"items_sha {str(man.get('items_sha256'))[:12]}  "
                  f"{man.get('model')}/{man.get('sub_condition')}/cond{man.get('prompt_condition')}"
                  f"  prompt {str(man.get('prompt_sha256'))[:12]}  "
                  f"n_parse_failures {man.get('n_parse_failures')}")
            assert man.get("items_sha256") == file_sha, f"{rid}: different item file"
        assert len(configs) == 1, f"{det}: runs differ in configuration: {configs}"

        common = set.intersection(*[
            {i for i, r in rows_by_run[rid].items() if r.get("pred_3class") in GOLD_3CLASS}
            for rid in run_ids])
        res[det] = {s: {g: [score(pairs_for(items, rows_by_run[rid], g), s)
                            for rid in run_ids] for g in GROUPS}
                    for s in SCORES}
        res_common[det] = {s: {g: [score(pairs_for(items, rows_by_run[rid], g, common), s)
                                   for rid in run_ids] for g in GROUPS}
                           for s in SCORES}
        print(f"{det}: items scored by all three runs = {len(common)}")

    print("\n--- Part 1: each run's own scored set (all scores as fractions) ---")
    for det in DETECTORS:
        for s in SCORES:
            for g in GROUPS:
                v = res[det][s][g]
                m, sd, u = stats(v)
                sd_common = stats(res_common[det][s][g])[1]
                print(f"{det:22s} {s:4s} {g:12s} " + " ".join(f"{x:.4f}" for x in v)
                      + f" | mean {m:.4f} SD {sd:.4f} ±{u:.4f} | common-set SD {sd_common:.4f}")

    mres, munscored, mlabels, mendpoints = mirror_results()
    print(f"\n--- Part 2: mirrored pilot; labels {dict(mlabels['scientific'])} / "
          f"{dict(mlabels['general'])} ---")
    for name in mres:
        print(f"{name}: unscored per run (sci, gen) "
              + " ".join(f"({u['scientific']},{u['general']})" for u in munscored[name]))
        for s in M_SCORES:
            for g in M_GROUPS:
                v = mres[name][s][g]
                m, sd, u = stats(v)
                print(f"   {s:4s} {g:10s} " + " ".join(f"{x:.4f}" for x in v)
                      + f" | mean {m:.4f} SD {sd:.4f} ±{u:.4f}")
    for name, eps in mendpoints.items():
        for (k, h), c in sorted(eps.items()):
            print(f"{name} run {k + 1} {h}: verdict endpoints {dict(c)}")

    fin = final_results()
    print(f"\n--- Part 3: final-benchmark pilot; three-class labels "
          f"{dict(fin['labels3']['scientific'])} / {dict(fin['labels3']['general'])}; two-class "
          f"{dict(fin['labels2']['scientific'])} / {dict(fin['labels2']['general'])} ---")
    for name in fin["res"]:
        print(f"{name}: unscored per run (sci, gen) as (three-class, all) "
              + " ".join(f"({u['scientific']},{u['general']})" for u in fin["unscored"][name])
              + f"; briefs judged without: {fin['empty_briefs'][name]}")
        for s in F_SCORES:
            for g in M_GROUPS:
                v = fin["res"][name][s][g]
                m, sd, u = stats(v)
                print(f"   {s:5s} {g:10s} " + " ".join(f"{x:.4f}" for x in v)
                      + f" | mean {m:.4f} SD {sd:.4f} ±{u:.4f}")

    if "--dry-run" in sys.argv:
        return 0
    OUT.write_text(render(res, unscored, mres, munscored, mlabels, mendpoints, fin),
                   encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


def render(res: dict, unscored: dict, mres: dict, munscored: dict, mlabels: dict,
           mendpoints: dict, fin: dict) -> str:
    L: list[str] = []
    a = L.append
    a("# Run-to-run standard deviation: the original pilot, the mirrored pilot and the "
      "final-benchmark pilot")
    a("")
    a("Each configuration below judged the same 600 statements **three separate times with "
      "identical settings**. The tables show how much its score moves from one run to the next.")
    a("")
    a("**How far to trust these numbers.** Each standard deviation comes from only three runs, so "
      "it is a rough estimate of how much a score varies between runs, not a precise value. It is "
      "meant as a rough noise floor, not for comparing how stable two configurations are.")
    a("")
    a("## Part 1 — The original pilot: raw Sonnet 5 and raw Nemotron 3 Ultra")
    a("")
    a("**Data: the original pilot (OG pilot)**, the balanced pilot set: 600 statements, 300 from "
      "ClimateCheck (scientific) and 300 from TRIVIA+ (general), with 100 of each label "
      "(supported / contradicted / not mentioned) per benchmark. Each detector judged all 600 "
      "statements three times. *Raw* means the model judges each statement directly, with no "
      "extra steps around it.")
    a("")
    a("### The answer")
    a("")
    a(f"Summary score: **{SCORE_NAME[HEADLINE]}**, explained below, averaged over the "
      "three runs (every score is in the tables further down):")
    a("")
    a("| Detector | Benchmark | Mean of 3 runs | SD between runs |")
    a("|---|---|---:|---:|")
    for det in DETECTORS:
        for k, g in enumerate(GROUPS):
            m, sd, _ = stats(res[det][HEADLINE][g])
            name = f"**{det}**" if k == 0 else ""
            gname = f"**{GROUP_NAME[g]}**" if g == "pooled" else GROUP_NAME[g]
            a(f"| {name} | {gname} | {m:.3f} | {sd:.4f} |")
    a("")
    a("- **F1** is a number between 0 (worst) and 1 (perfect).")
    a("- **SD (standard deviation)**: how far a single run's score typically lands from the "
      "three-run average, on the same 0-to-1 scale as the score.")
    a("")
    a("### Every run, every score")
    a("")
    a("Seven scores come from the same answers, the same seven in every part, and every statement "
      "counts in all of them. The first three grade the answer against the true label exactly, out "
      "of the three. The other four ask only \"supported or unsupported?\": *contradicted* and "
      "*not mentioned* both count as unsupported, for the true label and for the detector's answer "
      "alike.")
    a("")
    a(f"- **{SCORE_NAME['BA_3']}**: for each of the three true labels, the share of its statements "
      "the detector gave that label (the label's *recall*), averaged with equal weight, so a rare "
      "label counts as much as a common one.")
    a(f"- **{SCORE_NAME['F1_3']}** (the summary score above): an answer's *F1* balances "
      "*precision* (when the detector gives that answer, how often it is right) against *recall* "
      "(of the statements that truly deserve that answer, how many it finds). *Macro-F1* works out "
      "the F1 of each of the three answers on its own and takes their plain average, so all three "
      "count equally.")
    a(f"- **{SCORE_NAME['ACC3']}**: the share of all statements given exactly the right label "
      "out of the three. Written as a percentage, so its SD is in **pp** (percentage points: "
      "73.0% to 74.0% is 1 pp).")
    a(f"- **{SCORE_NAME['BA_2']}**: the recall of \"supported\" and the recall of \"unsupported\", "
      "averaged.")
    a(f"- **{SCORE_NAME['F1_2']}**: the F1 for \"supported\" and the F1 for \"unsupported\", "
      "averaged.")
    a(f"- **{SCORE_NAME['ACC2']}**: the share of all statements given the right one of the two "
      "answers. A percentage, with its SD in pp.")
    a(f"- **{SCORE_NAME['BF1']}**: the F1 for \"unsupported\" alone. Unlike the six scores above "
      "it depends on how many statements are unsupported, so it compares with other papers' binary "
      "F1 but not across sets with a different label mix.")
    a("")
    a("*Pooled* = both benchmarks together as one set of 600 statements.")
    for det in DETECTORS:
        a("")
        a(f"#### {det}")
        a("")
        a("| Score | Benchmark | Run 1 | Run 2 | Run 3 | Mean | SD between runs |")
        a("|---|---|---:|---:|---:|---:|---:|")
        for s in SCORES:
            for k, g in enumerate(GROUPS):
                v = res[det][s][g]
                m, sd, _ = stats(v)
                sname = SCORE_NAME[s] if k == 0 else ""
                a(f"| {sname} | {GROUP_NAME[g]} | " + " | ".join(fmt_score(s, x) for x in v)
                  + f" | {fmt_score(s, m)} | {fmt_spread(s, sd)} |")
    a("")
    nem_runs = DETECTORS["Raw Nemotron 3 Ultra"]
    missing = [(k + 1, unscored[rid]) for k, rid in enumerate(nem_runs) if unscored[rid]]
    son_missing = [unscored[rid] for rid in DETECTORS["Raw Sonnet 5"] if unscored[rid]]
    note = ("Settings: Sonnet 5 at effort \"high\"; Nemotron 3 Ultra with thinking on.")
    for run_no, n_missing in missing:
        note += (f" Nemotron's run {run_no} gave no usable answer on {n_missing} of the 600 "
                 f"statements, so that run is scored on the {600 - n_missing} it answered.")
    assert not son_missing, "a Sonnet run has unscored items; the note must say so"
    a(f"*{note}*")
    a("")
    render_mirror(a, mres, munscored, mlabels, mendpoints)
    render_final(a, fin)
    a("## How it was calculated")
    a("")
    v = res["Raw Nemotron 3 Ultra"][HEADLINE]["pooled"]
    m, sd, _ = stats(v)
    sq = [(x - m) ** 2 for x in v]
    a("The same in all three parts.")
    a("")
    a("- **Mean** = (run 1 + run 2 + run 3) ÷ 3")
    a("- **SD** = √( [(run 1 − mean)² + (run 2 − mean)² + (run 3 − mean)²] ÷ 2 ), the "
      "ordinary sample standard deviation, dividing by (runs − 1) = 2. In Excel: `STDEV.S`.")
    a("- **Pooled** scores are computed on the statements of both halves together, not by "
      "averaging the two halves' scores.")
    a("- **Balanced accuracy** = the average of the true labels' recalls, where a label's recall "
      "is the share of the statements truly carrying it that the detector gave that label: "
      "(recall of *supported* + recall of *contradicted* + recall of *not mentioned*) ÷ 3 with three "
      "labels, (recall of *supported* + recall of *unsupported*) ÷ 2 with two.")
    a("- **F1** of one answer = 2 × precision × recall ÷ (precision + recall), and 0 when the "
      "detector never gives it correctly. **Macro-F1** averages the true labels' F1s; **binary F1** "
      "is the F1 of *unsupported* alone.")
    a("- **Accuracy** = statements given the right answer ÷ statements scored.")
    a("- Worked example, Part 1, Nemotron pooled three-class macro-F1: runs "
      + ", ".join(f"{x:.4f}" for x in v)
      + f" → mean {m:.4f} → squared gaps " + " + ".join(f"{x:.7f}" for x in sq)
      + f" = {sum(sq):.7f} → ÷ 2 = {sum(sq) / 2:.7f} → √ = **{sd:.4f}**.")
    a("- A statement a run gave no usable answer to is left out of that run's scores; it is "
      "never counted as a label.")
    a("- Nothing is resampled or simulated.")
    a("")
    return "\n".join(L)


def render_mirror(a, mres: dict, munscored: dict, mlabels: dict, mendpoints: dict) -> None:
    lab = {h: mlabels[h] for h in HALVES}
    lab["pooled"] = mlabels["scientific"] + mlabels["general"]
    nm_total = lab["pooled"]["not_mentioned"]
    # Ranked by the SD of pooled three-class accuracy, highest first; every
    # table in Part 2 uses this order.
    order = sorted(MIRROR, key=lambda c: stats(mres[c["name"]][M_HEADLINE]["pooled"])[1],
                   reverse=True)
    a(f"## Part 2 — The mirrored pilot: {len(MIRROR)} configurations, three runs each")
    a("")
    a("**Data: the mirrored pilot**: 600 statements in two halves of 300, each half drawn to "
      "mirror the label mix and document lengths of a larger benchmark built for comparing the "
      "two domains. The **scientific half** is 264 ClimateCheck statements plus 36 CovidQA "
      "statements (CovidQA is the biomedical part of TRIVIA+); the **general half** is 300 "
      "TRIVIA+ statements from its other sources. Unlike the original pilot, the labels are "
      "**not balanced**:")
    a("")
    a("| Half | Supported | Contradicted | Not mentioned |")
    a("|---|---:|---:|---:|")
    for g in M_GROUPS:
        c = lab[g]
        n = sum(c.values())
        cells = " | ".join(f"{c[x]} ({100 * c[x] / n:.1f}%)" for x in GOLD_3CLASS)
        a(f"| {M_GROUP_NAME[g]} | {cells} |")
    a("")
    a("Every configuration below judged all 600 statements three times, each run starting from "
      "scratch (no answer reused from an earlier run). Only configurations run three times are "
      "included. What each configuration adds to the model:")
    a("")
    a("- **Raw**: the model judges each statement directly.")
    a("- **Raw, lenient + list prompt**: the same, with a more lenient prompt: the model judges "
      "the statement's main point; framing, emphasis and natural conclusions are no reason to "
      "answer *not mentioned*, and a list names further cases where *not mentioned* must not be "
      "used, such as rounded figures or background facts. Every other configuration uses the "
      "original prompt.")
    a("- **+ rationale**: the model gives its verdict together with a structured written "
      "rationale explaining how it reached it.")
    a("- **+ critic**: a second pass by the same model reads the statement, the document and the "
      "rationale run's verdict and rationale, and gives the final verdict. Critic run 1 reviews "
      "rationale run 1, and so on.")
    a("- **+ RefChecker wrapper**: the statement is split into small claims, each claim is "
      "checked against the document, and the claims' verdicts are combined into one verdict for "
      "the statement.")
    a("- **+ RefChecker wrapper + claim fix**: the same, but each small claim is checked with the "
      "full statement it came from shown beside it.")
    a("- **+ summary graph**: the model first draws a small graph of what the document says "
      "about the statement, then judges with the graph and the document side by side.")
    a("- **+ summary graph, graph only**: the same graph, judged without the document.")
    a("")
    a("### The answer")
    a("")
    a(f"Summary score: **{SCORE_NAME[M_HEADLINE]}**, averaged over the three runs (every score "
      "is in the tables further down). Each statement counts once, so each label counts in "
      f"proportion to how common it is: only {nm_total} of the 600 statements are *not "
      "mentioned*, so that label carries far less weight than *supported*.")
    a("")
    a("Configurations are **ranked by the SD of their pooled accuracy, highest first**, here and "
      "in every table below. This is a display order, not a ranking of how stable each "
      "configuration is (see the note at the top).")
    a("")
    a("| Configuration | Half | Mean of 3 runs | SD between runs |")
    a("|---|---|---:|---:|")
    for cfg in order:
        for k, g in enumerate(M_GROUPS):
            m, sd, _ = stats(mres[cfg["name"]][M_HEADLINE][g])
            name = f"**{cfg['name']}**" if k == 0 else ""
            gname = f"**{M_GROUP_NAME[g]}**" if g == "pooled" else M_GROUP_NAME[g]
            a(f"| {name} | {gname} | {100 * m:.1f}% | {100 * sd:.2f} pp |")
    a("")
    a("- **SD (standard deviation)**: how far a single run's accuracy typically lands from the "
      "three-run average, in **pp** (percentage points: 65.0% to 66.0% is 1 pp).")
    a("")
    a("### Every run, every score")
    a("")
    a("The same seven scores as in Part 1, every statement counting in all of them. "
      f"{SCORE_NAME['ACC3']} is the summary score above. Three-class balanced accuracy and "
      "macro-F1 give each label equal weight, so each of the few *not mentioned* statements "
      "weighs far more in them than a *supported* one.")
    a("")
    a("F1 and balanced accuracy are numbers between 0 (worst) and 1 (perfect), and their SDs are "
      "on the same scale. *Pooled* = both halves together as one set of 600 statements.")
    for cfg in order:
        name = cfg["name"]
        a("")
        a(f"#### {name}")
        a("")
        a("| Score | Half | Run 1 | Run 2 | Run 3 | Mean | SD between runs |")
        a("|---|---|---:|---:|---:|---:|---:|")
        for s in M_SCORES:
            for k, g in enumerate(M_GROUPS):
                v = mres[name][s][g]
                m, sd, _ = stats(v)
                sname = SCORE_NAME[s] if k == 0 else ""
                a(f"| {sname} | {M_GROUP_NAME[g]} | " + " | ".join(fmt_score(s, x) for x in v)
                  + f" | {fmt_score(s, m)} | {fmt_spread(s, sd)} |")
    a("")
    short = [c["name"] for c in order
             if any(u["scientific"] or u["general"] for u in munscored[c["name"]])]
    if short:
        a("**Statements without a usable answer**, per run (scientific half / general half). "
          "They are statements the model refused, ran out of time on or answered in a form that "
          "could not be read (for the summary graph: no usable graph), and are left out of that "
          "run's scores:")
        a("")
        a("| Configuration | Run 1 | Run 2 | Run 3 |")
        a("|---|---:|---:|---:|")
        for name in short:
            a(f"| {name} | " + " | ".join(f"{u['scientific']} / {u['general']}"
                                          for u in munscored[name]) + " |")
        a("")
    note = ("Settings: Sonnet 5.5 at effort \"high\" (raw with either prompt, and both RefChecker "
            "wrappers) and "
            "\"xhigh\" (rationale and critic); MiMo-V2.6-Pro with thinking on; Nemotron 3 "
            "Ultra with thinking on. In the summary graph the same model draws the graph and "
            "judges; Sonnet 5.5 draws it at effort \"medium\" and judges at \"high\".")
    for name, eps in mendpoints.items():
        other = {h: sum(n for e, n in eps[(0, h)].items() if e != FREE_NEMOTRON_JUDGE)
                 for h in HALVES}
        for k in (1, 2):
            assert not any(e != FREE_NEMOTRON_JUDGE for h in HALVES for e in eps[(k, h)]), (
                f"{name} run {k + 1}: a verdict from another endpoint")
        if sum(other.values()):
            note += (f" In run 1 of {name}, {sum(other.values())} verdicts "
                     f"({other['scientific']} scientific, {other['general']} general) came from a "
                     "paid copy of Nemotron 3 Ultra on another host, run at lower numeric precision "
                     "(fp4); every other verdict came from NVIDIA's free endpoint.")
    a(f"*{note}*")
    a("")


#: how Part 3 describes each source of the final-benchmark pilot (strata.arm_source); the two
#: ClimateCheck parts are named together, in one clause (F_CLIMATECHECK)
F_CLIMATECHECK = ("climatecheck_test", "climatecheck_train2026")
F_SOURCE_TEXT = {
    "msumbench_medical": "MSumBench statements (sentences from summaries of medical articles)",
    "covidqa": "CovidQA statements",
    "cap_english": "CAP answers (answers to questions about research papers, judged with the "
                   "papers' pictures)",
    "triviaplus_general": "TRIVIA+ statements from its sources other than CovidQA",
}
#: Part 3's description of each kind of configuration (`final_kind`), printed once for every kind in FINAL, in this
#: order. A configuration of a kind not listed stops the build: write its line first. The wording follows
#: the detector-configuration notes, and every line names its prompt: the lenient + list prompt (AN, ARN, ACN, BRN, the
#: summary graph's judge), RefChecker's own (RC), or the original one (BR's runs; see F_ORIGINAL_PROMPT_NOTE).
F_BULLETS = {
    "AN": ("- **Plain**: one call per statement: the model reads the document, the question (if there is one) "
           "and the statement, and gives its verdict. It uses the *lenient + list* prompt: it judges the "
           "statement's main point, and a list names what is no reason to answer *not mentioned* (general "
           "framing, emphasis, a conclusion that follows naturally from the document, a figure that differs "
           "only by rounding, a point the document makes as background, and others)."),
    "RC": ("- **+ RefChecker wrapper**: RefChecker's method, with RefChecker's own prompts instead of the "
           "lenient + list prompt. The statement is split into small claims of the form (subject, predicate, "
           "object), the claims are checked against the document, up to five per call, and their labels are "
           "combined into one verdict: any contradicted claim makes the statement *contradicted*; otherwise any "
           "claim the document does not cover makes it *not mentioned*."),
    "RC+claim_fix": ("- **+ RefChecker wrapper + claim fix**: the same, but each small claim is checked with the "
                     "whole statement it came from (and its question) shown beside it, so that a pronoun or an "
                     "abbreviation in a claim keeps its meaning."),
    "ARN": ("- **+ rationale**: with the lenient + list prompt, the model gives its verdict together with a "
            "structured written account of how it reached it: the document's words it relies on, what the "
            "statement asserts, the steps to the verdict, and the closest other verdict and why it is not that "
            "one."),
    "ACN": ("- **+ critic**: a second pass by the same model, with the lenient + list prompt, reads the document, "
            "the statement and the rationale run's verdict and written account, and gives the final verdict. "
            "Critic run 1 reviews rationale run 1, and so on."),
    "summary_graph": ("- **+ summary graph**: the model first draws a small graph of what the document says about "
                      "the statement (it sees the document, the statement and the question, and gives no "
                      "verdict), then judges with the graph and the document side by side, with the lenient + "
                      "list prompt."),
    "BRN": ("- **+ briefs (lenient + list prompt)**: before judging, the model writes two short notes, each from "
            "one side alone: an *evidence brief* from the document only, and a *claim note* from the statement "
            "(and its question, if it has one) only. It then judges the statement with both notes beside the "
            "document, with the lenient + list prompt. Each run writes its own notes from scratch."),
    "BR": ("- **+ briefs**: before judging, the model writes two short notes, each from one side "
           "alone: an *evidence brief* from the document only, and a *claim note* from the statement "
           "(and its question, if it has one) only. It then judges the statement with both notes "
           "beside the document. Each run writes its own notes from scratch."),
}
#: the kinds whose verdicts come from the lenient + list prompt, and the ones on the original prompt: when both are on
#: the page, an original-prompt line says so (one page, two prompts: never read as the model alone differing)
F_LENIENT_KINDS = frozenset({"AN", "ARN", "ACN", "BRN", "summary_graph"})
F_ORIGINAL_KINDS = frozenset({"BR"})
F_ORIGINAL_PROMPT_NOTE = " Its judge used the original prompt, the stricter one the lenient + list prompt replaced."
#: how the page names a model, where a sentence names one for all its configurations
F_MODEL_NAMES = {"gpt-6-luna": "GPT-6 Luna", "claude-sonnet-5-5-cc": "Sonnet 5.5", "claude-sonnet-5-5-api": "Sonnet 5.5",
                 "claude-opus-5-5-cc": "Opus 5.5", "claude-opus-5-5-api": "Opus 5.5"}
#: the settings a configuration needs, keyed by (model, kind, effort, graph effort), in FINAL's order after "Settings:":
#: a full sentence, printed once, or a (model, phrase) pair; one model's phrases make one sentence ("GPT-6 Luna runs
#: ...; ..."). GPT-6 Luna's settings: the detector-configuration notes
F_SETTINGS = {
    ("claude-sonnet-5-5-cc", "BR", "effort_xhigh", None): ("Sonnet 5.5 writes the evidence briefs at effort "
                                                           "\"xhigh\" and the claim notes at \"high\", and judges "
                                                           "at \"xhigh\"."),
    ("gpt-6-luna", "AN", "effort_high", None): ("GPT-6 Luna", "the plain detector at effort \"high\""),
    ("gpt-6-luna", "RC", "effort_high", None): ("GPT-6 Luna", "every call of the RefChecker wrappers at \"high\""),
    ("gpt-6-luna", "RC+claim_fix", "effort_high", None): ("GPT-6 Luna",
                                                          "every call of the RefChecker wrappers at \"high\""),
    ("gpt-6-luna", "ARN", "effort_xhigh", None): ("GPT-6 Luna", "the rationale at \"xhigh\""),
    ("gpt-6-luna", "ACN", "effort_xhigh", None): ("GPT-6 Luna", "the critic at \"xhigh\""),
    ("gpt-6-luna", "summary_graph", "effort_high", "effort_medium"): ("GPT-6 Luna", "the summary graph at \"medium\" "
                                                                                    "and its judge at \"high\""),
    ("gpt-6-luna", "BRN", "effort_xhigh", None): ("GPT-6 Luna", "the evidence briefs at \"xhigh\", the claim notes "
                                                                "at \"high\" and the briefs judge at \"xhigh\""),
}


def final_kind(cfg: dict) -> str:
    """A Part 3 configuration's kind, the key of its description (F_BULLETS) and settings (F_SETTINGS): its condition,
    `RC+claim_fix` for the wrapper with the claim fix, `summary_graph` for a summary graph judged on the lenient +
    list prompt (one judged on the original prompt has no description yet, so it stops the build)."""
    if "summary_graph" in cfg:
        return "summary_graph" if cfg.get("judge_prompt") == "lenient" else "summary_graph_original"
    if cfg["cond"] == "RC" and cfg.get("claim_context"):
        return "RC+claim_fix"
    return cfg["cond"]


def by_name_final(name: str) -> dict:
    """The FINAL configuration called ``name``."""
    return next(c for c in FINAL if c["name"] == name)


def render_final(a, fin: dict) -> None:
    res, uns, src = fin["res"], fin["unscored"], fin["sources"]
    lab3 = {h: fin["labels3"][h] for h in HALVES}
    lab3["pooled"] = lab3["scientific"] + lab3["general"]
    lab2 = {h: fin["labels2"][h] for h in HALVES}
    n3 = sum(fin["n_three"].values())
    nm3 = lab3["pooled"]["not_mentioned"]
    left = fin["left_out"]
    # what the three-class version leaves out: CAP's answers (two labels only), and the same
    # number of general statements in the same length bands, so the halves stay matched
    assert set(left["scientific"]) == {"cap_english"}, left
    assert set(left["general"]) == {"triviaplus_general"}, left
    n_cap = left["scientific"]["cap_english"]
    assert left["general"]["triviaplus_general"] == n_cap, left
    assert lab2["scientific"] == lab2["general"], lab2
    order = sorted(FINAL, key=lambda c: stats(res[c["name"]][F_HEADLINE]["pooled"])[1],
                   reverse=True)

    def sources(h):
        c = src[h]
        parts = []
        if any(c[s] for s in F_CLIMATECHECK):
            test, train = (c[s] for s in F_CLIMATECHECK)
            parts.append(f"{test + train} ClimateCheck statements ({test} from its test split, "
                         f"{train} from the 2026 part of its training split)")
        parts += [f"{n} {F_SOURCE_TEXT[s]}" for s, n in c.most_common() if s not in F_CLIMATECHECK]
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    n_cfg = len(FINAL)
    a(f"## Part 3 — The final-benchmark pilot: "
      + (f"{FINAL[0]['name']}, three runs" if n_cfg == 1 else f"{n_cfg} configurations, three runs each"))
    a("")
    a("**Data: the final-benchmark pilot**: 600 statements in two halves of 300, drawn from the "
      "final matched benchmark (the larger benchmark built for comparing the two domains) so "
      "that both halves keep its matching: within every document-length step, both halves hold "
      "the same number of each label. The **scientific half** is " + sources("scientific")
      + "; the **general half** is " + sources("general") + ".")
    a("")
    a("CAP's answers carry only two labels: *supported*, or *not supported* when the answer "
      "contains a factual mistake. So the pilot is scored the two ways the final benchmark will "
      "be:")
    a("")
    a(f"- **With three labels**: the {n3} statements that have a three-label truth. CAP's "
      f"{n_cap} answers are left out, and so are the {n_cap} general statements that match them "
      "in document length, so that the two halves stay matched. The labels are **not balanced**:")
    a("")
    a("| Half | Supported | Contradicted | Not mentioned |")
    a("|---|---:|---:|---:|")
    for g in M_GROUPS:
        c = lab3[g]
        n = sum(c.values())
        cells = " | ".join(f"{c[x]} ({100 * c[x] / n:.1f}%)" for x in GOLD_3CLASS)
        a(f"| {M_GROUP_NAME[g]} | {cells} |")
    a("")
    a(f"- **With two labels**: all 600 statements, *supported* against *unsupported* "
      "(*contradicted* or *not mentioned*; for CAP, an answer with a factual mistake). Each half "
      f"holds {lab2['scientific'][0]} supported and {lab2['scientific'][1]} unsupported "
      "statements.")
    a("")
    # A configuration whose run 1 was made on the big pilot says so (GPT-6 Luna's)
    cut = [c for c in FINAL if c.get("cut_runs")]
    assert all(tuple(sorted(c["cut_runs"])) == (1,) for c in cut), "Part 3 describes a cut run 1 only"
    cut_text = ""
    if cut:
        # a model whose every configuration here is cut is named once ("each GPT-6 Luna configuration")
        parts = []
        for model in dict.fromkeys(c.get("model_key") for c in cut):
            mine = [c["name"] for c in cut if c.get("model_key") == model]
            every = [c["name"] for c in FINAL if c.get("model_key") == model]
            if model in F_MODEL_NAMES and len(every) > 1 and mine == every:
                parts.append(f"each {F_MODEL_NAMES[model]} configuration")
            else:
                parts += mine
        named = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        cut_text = (f" Run 1 of {named} is its run on the big pilot (970 statements, these 600 "
                    "among them), read on these 600 statements; runs 2 and 3 were made on this pilot.")
    a("Every configuration below judged all 600 statements three times, each run starting from "
      "scratch (no answer reused from an earlier run)." + cut_text + " Only configurations run "
      "three times are included. What each configuration adds to the model:")
    a("")
    kinds = []
    for c in FINAL:
        kind = final_kind(c)
        assert kind in F_BULLETS, (f"{c['name']}: Part 3 has no description of {kind!r} yet: add it "
                                   "to F_BULLETS")
        if kind not in kinds:
            kinds.append(kind)
    mixed = bool(set(kinds) & F_LENIENT_KINDS) and bool(set(kinds) & F_ORIGINAL_KINDS)
    for kind in F_BULLETS:
        if kind in kinds:
            a(F_BULLETS[kind] + (F_ORIGINAL_PROMPT_NOTE if mixed and kind in F_ORIGINAL_KINDS else ""))
    a("")
    a("### The answer")
    a("")
    a(f"Summary score: **{SCORE_NAME[F_HEADLINE]}**, as in Part 2, on the {n3} statements with "
      f"three labels, averaged over the three runs (every score is in the tables further down). "
      f"Only {nm3} of them are *not mentioned*, so that label carries far less weight than "
      "*supported*.")
    a("")
    if n_cfg > 1:
        a("Configurations are **ranked by the SD of their pooled accuracy, highest first**, here "
          "and in every table below. This is a display order, not a ranking of how stable each "
          "configuration is (see the note at the top).")
        a("")
    a("| Configuration | Half | Mean of 3 runs | SD between runs |")
    a("|---|---|---:|---:|")
    for cfg in order:
        for k, g in enumerate(M_GROUPS):
            m, sd, _ = stats(res[cfg["name"]][F_HEADLINE][g])
            name = f"**{cfg['name']}**" if k == 0 else ""
            gname = f"**{M_GROUP_NAME[g]}**" if g == "pooled" else M_GROUP_NAME[g]
            a(f"| {name} | {gname} | {100 * m:.1f}% | {100 * sd:.2f} pp |")
    a("")
    a("- **SD (standard deviation)**: as in Part 2, in **pp** (percentage points).")
    a("")
    a("### Every run, every score")
    a("")
    a("The same seven scores as in Part 1, graded the way the final benchmark's two versions "
      f"are: the three three-class scores on the {n3} statements with three labels, the four "
      "two-label scores on all 600, CAP's answers included (for CAP, *unsupported* is an answer "
      f"with a factual mistake). {SCORE_NAME['ACC3']} is the summary score above.")
    a("")
    a("F1 and balanced accuracy are numbers between 0 (worst) and 1 (perfect), and their SDs are "
      f"on the same scale. *Pooled* = both halves together: {n3} statements for the three-class "
      "scores, 600 for the two-label ones.")
    for cfg in order:
        name = cfg["name"]
        a("")
        a(f"#### {name}")
        a("")
        a("| Score | Half | Run 1 | Run 2 | Run 3 | Mean | SD between runs |")
        a("|---|---|---:|---:|---:|---:|---:|")
        for s in F_SCORES:
            for k, g in enumerate(M_GROUPS):
                v = res[name][s][g]
                m, sd, _ = stats(v)
                sname = SCORE_NAME[s] if k == 0 else ""
                a(f"| {sname} | {M_GROUP_NAME[g]} | " + " | ".join(fmt_score(s, x) for x in v)
                  + f" | {fmt_score(s, m)} | {fmt_spread(s, sd)} |")
    a("")
    short = [c["name"] for c in order
             if any(any(u[h][1] for h in HALVES) for u in uns[c["name"]])]
    if short:
        a("**Statements without a usable answer**, per run (scientific half / general half, out "
          "of all 300 each). They are left out of that run's scores:")
        a("")
        a("| Configuration | Run 1 | Run 2 | Run 3 |")
        a("|---|---:|---:|---:|")
        for name in short:
            a(f"| {name} | " + " | ".join(f"{u['scientific'][1]} / {u['general'][1]}"
                                          for u in uns[name]) + " |")
        a("")
    # the settings of each configuration that needs them (F_SETTINGS, keyed by model, kind, effort, graph effort)
    order: list = []                     # a full sentence, or ("model", name) for that model's phrases
    phrases: dict[str, list[str]] = {}
    for c in FINAL:
        value = F_SETTINGS.get((c.get("model_key"), final_kind(c), c.get("sub"), c.get("gen_sub")))
        if value is None:
            continue
        if isinstance(value, str):
            if value not in order:
                order.append(value)
            continue
        model, phrase = value
        if ("model", model) not in order:
            order.append(("model", model))
            phrases[model] = []
        if phrase not in phrases[model]:
            phrases[model].append(phrase)
    settings = [k if isinstance(k, str) else f"{k[1]} runs " + "; ".join(phrases[k[1]]) + "." for k in order]
    note = ("Settings: " + " ".join(settings)) if settings else ""
    for name in fin["empty_briefs"]:
        runs = fin["empty_briefs"][name]
        if not any(runs):
            continue
        # One CovidQA claim note, refused in every run, judged without it, on Sonnet 5.5. Any
        # other shape or model is new and needs its own sentence, so it stops the build.
        assert by_name_final(name).get("model_key") == "claude-sonnet-5-5-cc", name
        assert all(r == runs[0] for r in runs) and len(runs[0]) == 1, runs
        (iid, (brief_kinds, source)), = runs[0].items()
        assert brief_kinds == ("claim",) and source == "covidqa", (iid, brief_kinds, source)
        note += (" Sonnet 5.5's safety filter refused to write the claim note for one CovidQA "
                 "statement, the same one in every run; that statement was judged without it.")
    if note:
        a(f"*{note.strip()}*")
        a("")


if __name__ == "__main__":
    raise SystemExit(main())
