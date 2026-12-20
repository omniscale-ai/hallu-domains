"""MGN (Sonnet 5.5 judging with each document's MVKG graph beside it) against raw Sonnet 5.5 on one pinned set of
statements, in counts only (MVKG comparisons are given as counts, no percentages, no tables).
Reads committed predictions only; makes no call and writes nothing.

Raw Sonnet 5.5 is the big pilot's reused plain run (``src.bigpilot_reuse.REUSED["sonnet55:plain"]``: condition AN,
effort_high), never re-run, with its declared re-ask applied (the refusals it asked again, ``src.reask``), as the
big pilot's tables and comparisons apply it. Gold comes from the big pilot's item files. Grading:

- a statement with three labels: right when the verdict equals ``gold_3class``;
- a CAP statement (two labels only, ``gold_3class`` null): right when the verdict is ``supported`` exactly when
  ``gold_binary`` is 0;
- no verdict (a refusal, a time-limit skip, a parse failure): "no answer", never right or wrong, listed with its reason.

Every pinned statement needs exactly one MGN row and one raw row, and all MGN rows one judge prompt (read from the
runs' manifests); anything else stops it.

    python -m analysis.mvkg_vs_raw_counts --mgn results/predictions/predictions_<run id>_condMGN_effort_high.jsonl
    python -m analysis.mvkg_vs_raw_counts --pin results/subsets/mvkg_trial_10_10.jsonl \\
        --mgn results/predictions/predictions_20261029T210826Z_condMGN_effort_high.jsonl \\
              results/predictions/predictions_20261029T210835Z_condMGN_effort_high.jsonl   # the 20-statement trial
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.artifacts import configure_console, read_items
from src.bigpilot_reuse import PREDICTIONS, REUSED
from src.paths import FINAL_BIGPILOT_ITEMS

DEFAULT_PIN: Final[Path] = Path("results/subsets/mvkg_research_142.jsonl")
MANIFESTS: Final[Path] = Path("manifest")
LABELS: Final[frozenset[str]] = frozenset({"supported", "contradicted", "not_mentioned"})
MGN, RAW = "MGN", "AN"
GRADES: Final[tuple[str, ...]] = ("right", "wrong", "none")
SOURCE_NAMES: Final[dict[str, str]] = {"cap": "CAP", "msumbench": "MSumBench", "covidqa": "CovidQA",
                                       "nq": "Natural Questions", "trivia": "TriviaQA", "msmarco": "MS MARCO"}
HALF_NAMES: Final[dict[str, str]] = {"research_paper": "research papers", "triviaplus_match": "TRIVIA+"}


class CountsError(RuntimeError):
    """The inputs do not line up (a gap, a duplicate, another condition or prompt): nothing is counted."""


def raw_files() -> list[Path]:
    """Raw Sonnet 5.5's two predictions files, as the big pilot's reuse registry names them."""
    return [PREDICTIONS / f"predictions_{run_id}.jsonl" for run_id in REUSED["sonnet55:plain"]["run_ids"]]


def reask_files() -> list[Path]:
    """The runs that asked raw Sonnet 5.5's refusals again, as the reuse registry declares them."""
    return [PREDICTIONS / f"predictions_{run_id}.jsonl" for run_id in REUSED["sonnet55:plain"].get("reasked", ())]


def apply_reask(raw: dict[str, dict[str, Any]], raw_paths: Sequence[Path], reask_paths: Sequence[Path],
                manifests: Path = MANIFESTS) -> list[str]:
    """Replace, in ``raw`` (the pinned statements' rows), every refusal a re-ask answered (``src.reask``'s rules,
    checked against the whole raw run); returns the replaced statements."""
    from src.reask import load_reask

    if not reask_paths:
        return []
    statuses = {r["item_id"]: r.get("parse_status") for p in raw_paths for r in read_items(Path(p))}
    filled = [Path(p).name.removeprefix("predictions_").removesuffix(".jsonl") for p in raw_paths]
    replaced = []
    for one in load_reask([Path(p) for p in reask_paths], statuses=statuses, filled_run_ids=filled,
                          manifest_dir=manifests):
        for item_id, row in one.replaces.items():
            if item_id in raw:
                raw[item_id] = row
                replaced.append(item_id)
    return replaced


def grade(row: Mapping[str, Any], gold3: str | None, gold_binary: int) -> tuple[str, str | None]:
    """("right" | "wrong" | "none", why there is no answer)."""
    pred = row.get("pred_3class")
    if row.get("parse_status") != "tool_call" or pred not in LABELS:
        return "none", f"{row.get('parse_status')}/{row.get('failure_kind')}"
    if gold3 is not None:
        return ("right" if pred == gold3 else "wrong"), None
    if gold_binary not in (0, 1):
        raise CountsError(f"{row.get('item_id')}: no three-class gold and gold_binary {gold_binary!r}")
    return ("right" if (pred == "supported") == (gold_binary == 0) else "wrong"), None


def rows_for(files: Iterable[Path], ids: set[str], condition: str) -> dict[str, dict[str, Any]]:
    """The one row per pinned statement in ``files``; stops on a duplicate, a gap or another condition."""
    out: dict[str, dict[str, Any]] = {}
    for path in files:
        for row in read_items(Path(path)):
            if row["item_id"] not in ids:
                continue
            if row.get("prompt_condition") != condition:
                raise CountsError(f"{path}: {row['item_id']} is condition {row.get('prompt_condition')!r}, "
                                  f"not {condition}")
            if row["item_id"] in out:
                raise CountsError(f"{row['item_id']} has two {condition} rows")
            out[row["item_id"]] = row
    missing = sorted(ids - set(out))
    if missing:
        raise CountsError(f"{len(missing)} pinned statement(s) have no {condition} row: {missing[:5]}")
    return out


def gold_for(ids: set[str], item_files: Iterable[Path]) -> dict[str, tuple[str | None, int]]:
    gold: dict[str, tuple[str | None, int]] = {}
    for path in item_files:
        for item in read_items(Path(path)):
            if item["item_id"] in ids:
                gold[item["item_id"]] = (item.get("gold_3class"), item["gold_binary"])
    missing = sorted(ids - set(gold))
    if missing:
        raise CountsError(f"{len(missing)} pinned statement(s) are in no item file: {missing[:5]}")
    return gold


def prompts_of(files: Iterable[Path], manifests: Path = MANIFESTS) -> set[str]:
    """The judge prompts the MGN runs used, from their manifests (``predictions_<run id>.jsonl``)."""
    shas = set()
    for path in files:
        run_id = Path(path).name.removeprefix("predictions_").removesuffix(".jsonl")
        shas.add(json.loads((manifests / f"{run_id}.json").read_text(encoding="utf-8"))["prompt_sha256"])
    return shas


def tally(pin: Sequence[Mapping[str, Any]], mgn: Mapping[str, Mapping[str, Any]],
          raw: Mapping[str, Mapping[str, Any]], gold: Mapping[str, tuple[str | None, int]]
          ) -> tuple[dict[str, Counter], list[tuple[str, str, str]]]:
    """(MGN grade, raw grade) pairs overall (key "all"), per half ("half:<h>") and per source ("source:<s>"), and
    every no-answer as (item_id, detector, reason)."""
    pairs: dict[str, Counter] = {"all": Counter()}
    no_answers: list[tuple[str, str, str]] = []
    for row in pin:
        item = row["item_id"]
        (m, m_why), (r, r_why) = grade(mgn[item], *gold[item]), grade(raw[item], *gold[item])
        for key in ("all", f"half:{row.get('half')}", f"source:{row.get('source')}"):
            pairs.setdefault(key, Counter())[(m, r)] += 1
        no_answers += [(item, name, why) for name, why in (("MVKG", m_why), ("raw Sonnet 5.5", r_why)) if why]
    return pairs, no_answers


def lines_for(title: str, pairs: Counter) -> list[str]:
    def side(grades: Counter) -> str:
        text = f"{grades['right']} right, {grades['wrong']} wrong"
        return text + (f", {grades['none']} no answer" if grades["none"] else "")

    mgn, raw = Counter(), Counter()
    for (m, r), n in pairs.items():
        mgn[m] += n
        raw[r] += n
    out = [f"{title} ({sum(pairs.values())} statements)", f"  MVKG: {side(mgn)}", f"  raw Sonnet 5.5: {side(raw)}",
           f"  both right {pairs[('right', 'right')]}, both wrong {pairs[('wrong', 'wrong')]}, "
           f"only MVKG right {pairs[('right', 'wrong')]}, only raw right {pairs[('wrong', 'right')]}"]
    one_sided = sorted((k, n) for k, n in pairs.items() if "none" in k and n)
    if one_sided:
        out.append("  with a no answer: " + ", ".join(f"MVKG {m} / raw {r}: {n}" for (m, r), n in one_sided))
    return out


def report(pin: Sequence[Mapping[str, Any]], pairs: Mapping[str, Counter],
           no_answers: Sequence[tuple[str, str, str]]) -> list[str]:
    out = lines_for("All", pairs["all"])
    halves = [h for h in dict.fromkeys(row.get("half") for row in pin)]
    if len(halves) > 1:
        for half in halves:
            out += lines_for(HALF_NAMES.get(half, str(half)), pairs[f"half:{half}"])
    for source in dict.fromkeys(row.get("source") for row in pin):
        out += lines_for(SOURCE_NAMES.get(source, str(source)), pairs[f"source:{source}"])
    if no_answers:
        out.append("No answers:")
        out += [f"  {item}: {name} ({why})" for item, name, why in no_answers]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pin", type=Path, default=DEFAULT_PIN, help=f"the statements (default {DEFAULT_PIN})")
    parser.add_argument("--mgn", type=Path, nargs="+", required=True, help="the MGN run's predictions file(s)")
    parser.add_argument("--raw", type=Path, nargs="+", default=None,
                        help="raw Sonnet 5.5's predictions files (default: the big pilot's reused plain run)")
    parser.add_argument("--reask", type=Path, nargs="*", default=None,
                        help="re-ask predictions files whose answers replace raw Sonnet's refusals (default: "
                             "the registry's re-ask for the reused plain run, none when --raw is given)")
    args = parser.parse_args(argv)
    try:
        pin = read_items(args.pin)
        ids = {row["item_id"] for row in pin}
        if len(ids) != len(pin):
            raise CountsError(f"{args.pin} names a statement twice")
        raw_paths = args.raw or raw_files()
        reask_paths = args.reask if args.reask is not None else ([] if args.raw else reask_files())
        prompts = prompts_of(args.mgn)
        if len(prompts) != 1:
            raise CountsError(f"the MGN files used {len(prompts)} judge prompts: {sorted(p[:12] for p in prompts)}")
        mgn, raw = rows_for(args.mgn, ids, MGN), rows_for(raw_paths, ids, RAW)
        replaced = apply_reask(raw, raw_paths, reask_paths)
        pairs, no_answers = tally(pin, mgn, raw, gold_for(ids, FINAL_BIGPILOT_ITEMS.values()))
    except (CountsError, ValueError, OSError, KeyError) as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    print(f"MGN: {', '.join(p.name for p in args.mgn)} (judge prompt {next(iter(prompts))[:12]})")
    print(f"raw Sonnet 5.5: {', '.join(p.name for p in raw_paths)}"
          + (f" + re-ask {', '.join(p.name for p in reask_paths)} ({len(replaced)} refusal(s) of these "
             "statements answered there)" if reask_paths else ""))
    print("\n".join(report(pin, pairs, no_answers)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
