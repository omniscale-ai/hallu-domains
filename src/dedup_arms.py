"""Build the de-duplicated matched arms (``items/items_arm_*.jsonl``) from the sampler's
frozen first-version arm files.

Why this exists. The first version of the arms carries rows that are exact copies of
each other: the same source document, the same question and the same answer sentence, under
different TRIVIA+ response ids. TRIVIA+ gave each context (document + question) to up to
three LLMs and annotated each response on its own, so a one-word answer ("True", a name, a
number) that two generators both produced appears two or three times — and in a few groups
the separately-annotated copies were given different gold labels. Found in a review of the
exported package and verified against the raw parquet: the labels are TRIVIA+'s own, byte for
byte; nothing in the construction introduced them.

The rule:

* the duplicate key is ``(evidence, query, candidate)`` — the question is part of it. A
  TRIVIA+ candidate such as ``"2"`` is only a claim together with its question, and the same
  passage carries several questions whose short answers coincide by chance. A key without
  the question merges those into "conflicts" that are in fact distinct, correctly-labelled
  items (9 of the 20 rows first flagged were of that kind);
* a group whose copies carry different gold labels is removed entirely — no copy can be
  scored fairly when the benchmark itself gives two answers;
* a group whose copies agree keeps exactly one row, the one with the smallest ``item_id``
  (the first in file order), and the others are removed;
* everything else is untouched, in the original order, with every field byte-identical;
* the input files are not modified. Anything scored against them joins against
  them and ``join_predictions`` raises on a predictions row absent from the item file.

Two new strata on every v2 row, so the collapse is visible in the data itself:

    strata.dup_group_id         ``dup-NNNN`` on a kept representative that had copies, else null
    strata.dup_copies_removed   how many copies of this row were removed (0 for most rows)

The removed rows are listed, ids and reasons only, in ``items/items_arm_v2_removed_rows.jsonl``
so a third party can reproduce the exclusion exactly. No text is written anywhere: the plan
is computed on hydrated copies and applied to the committed, text-free originals, and the
writer asserts every text field is null.

    python -m src.dedup_arms --dry-run      # report only, writes nothing
    python -m src.dedup_arms                # refuses to overwrite; --force overrides

Two consequences are recorded rather than repaired here:

* three CovidQA duplicates sit in the matched long bands, so after the collapse the
  ``12K-20K`` / ``>=20K`` bands hold 29 / 111 rows in the scientific arm against 31 / 112 in
  the general arm — a 2 + 1 mismatch accepted over re-trimming the general arm;
* ``cluster_id`` is still the response. Copies of one context sit in different clusters, and
  more broadly over half of the TRIVIA+ rows share their context with another row, so a
  cluster bootstrap treats correlated rows as independent. Re-clustering on the context is
  a spec change and is flagged, not done.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final

from src.artifacts import read_items, sha256_file, verify_sha256, write_items, write_sha256, write_text_retry
from src.hydrate import hydrate
from src.loaders.triviaplus import DEFAULT_PARQUET
from src.paths import MATCHED_ARM_ITEMS

logger = logging.getLogger(__name__)

#: OUT comes from src/paths.py, the one place the arm files are named, so this module, the
#: export and the drivers cannot disagree about which is which.
#: IN: the sampler's pre-dedup intermediate.  OUT: the canonical, committed arm file.
V1_ARMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_arm_scientific_raw.jsonl"),
    "general": Path("items/items_arm_general_raw.jsonl"),
}
V2_ARMS: Final[dict[str, Path]] = MATCHED_ARM_ITEMS
REMOVED_ROWS_PATH: Final[Path] = Path("items/items_arm_v2_removed_rows.jsonl")
REPORT_PATH: Final[Path] = Path("results/arm_v2_dedup_report.json")

#: The frozen first-version row counts. The build is defined relative to those files, so a
#: drift here means the inputs are not the expected ones and the build stops.
EXPECTED_V1_ROWS: Final[dict[str, int]] = {"scientific": 1248, "general": 2550}

GROUP_ID_FORMAT: Final[str] = "dup-{n:04d}"
LONG_BANDS: Final[tuple[str, ...]] = ("5K-12K", "12K-20K", ">=20K")
TEXT_FIELDS: Final[tuple[str, ...]] = ("evidence", "query", "candidate")

REASON_CONFLICT: Final[str] = "conflicting_gold"
REASON_DUPLICATE: Final[str] = "duplicate"


class DedupError(RuntimeError):
    """The v2 build would not be the one this module describes."""


def dedup_key(item: dict[str, Any]) -> str:
    """sha256 over ``(evidence, query, candidate)`` — the identity of a judgement.

    ``query`` is part of the key on purpose (module docstring). A null query hashes as
    the empty string, so ClimateCheck rows key on ``(abstract, claim)``.
    """
    for name in ("evidence", "candidate"):
        if not isinstance(item.get(name), str) or not item[name]:
            raise DedupError(f"{item.get('item_id')}: {name} is missing — hydrate before keying")
    query = item.get("query")
    if query is not None and not isinstance(query, str):
        raise DedupError(f"{item['item_id']}: query must be a string or null")
    payload = "\x1f".join((item["evidence"], query or "", item["candidate"]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def context_key(item: dict[str, Any]) -> str:
    """sha256 over ``(evidence, query)`` — the unit TRIVIA+ gave to several generators."""
    return hashlib.sha256("\x1f".join((item["evidence"], item.get("query") or "")).encode("utf-8")).hexdigest()


def plan_dedup(hydrated: list[dict[str, Any]]) -> dict[str, Any]:
    """Decide, for every hydrated row, whether it is kept and how it is stamped.

    Pure: reads text, returns a plan; writes nothing and mutates nothing. Takes BOTH arms
    at once so a group spanning arms (which would change the design, not just trim it) is
    refused rather than silently split.

    Returns ``{"keep": {item_id: (dup_group_id | None, copies_removed)},
               "removed": [row, ...], "groups": [...]}`` where each removed row carries
    ids and reasons only.
    """
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for item in hydrated:
        if item["item_id"] in seen:
            raise DedupError(f"duplicate item_id {item['item_id']} in the input")
        seen.add(item["item_id"])
        by_key[dedup_key(item)].append(item)

    keep: dict[str, tuple[str | None, int]] = {it["item_id"]: (None, 0) for it in hydrated}
    removed: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []

    # Group numbering is by the smallest item_id in each group, so it does not depend on
    # the order the two files were concatenated in.
    multi = sorted((members for members in by_key.values() if len(members) > 1),
                   key=lambda members: min(m["item_id"] for m in members))
    for n, members in enumerate(multi, start=1):
        members = sorted(members, key=lambda m: m["item_id"])
        arms = {m["strata"]["arm"] for m in members}
        if len(arms) != 1:
            raise DedupError(f"a duplicate group spans arms {sorted(arms)}: "
                             f"{[m['item_id'] for m in members]}")
        if len({m["benchmark"] for m in members}) != 1:
            raise DedupError(f"a duplicate group spans benchmarks: {[m['item_id'] for m in members]}")
        group_id = GROUP_ID_FORMAT.format(n=n)
        labels = Counter(m["gold_3class"] for m in members)
        conflicting = len(labels) > 1
        record = {
            "dup_group_id": group_id,
            "arm": next(iter(arms)),
            "benchmark": members[0]["benchmark"],
            "n_rows": len(members),
            "item_ids": [m["item_id"] for m in members],
            "gold_3class": [m["gold_3class"] for m in members],
            "conflicting": conflicting,
            "kept_item_id": None if conflicting else members[0]["item_id"],
            "candidate_chars": members[0]["candidate_chars"],
        }
        groups.append(record)
        if conflicting:
            for m in members:
                keep.pop(m["item_id"])
                removed.append(_removed_row(m, REASON_CONFLICT, group_id, kept=None))
        else:
            kept, rest = members[0], members[1:]
            keep[kept["item_id"]] = (group_id, len(rest))
            for m in rest:
                keep.pop(m["item_id"])
                removed.append(_removed_row(m, REASON_DUPLICATE, group_id, kept=kept["item_id"]))
    removed.sort(key=lambda r: r["item_id"])
    return {"keep": keep, "removed": removed, "groups": groups}


def _removed_row(item: dict[str, Any], reason: str, group_id: str, *, kept: str | None) -> dict[str, Any]:
    """Ids, labels and reasons only — never text — so the file is committable."""
    return {
        "item_id": item["item_id"],
        "arm": item["strata"]["arm"],
        "benchmark": item["benchmark"],
        "reason": reason,
        "dup_group_id": group_id,
        "kept_item_id": kept,
        "gold_3class": item["gold_3class"],
        "arm_band": item["strata"]["arm_band"],
        "candidate_chars": item["candidate_chars"],
    }


def apply_plan(committed: list[dict[str, Any]], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Project the plan onto the committed, text-free rows of one arm.

    Every kept row is the committed row plus the two new strata; the order is the file's
    own. The text fields are asserted null so hydrated text can never reach the output.
    """
    out: list[dict[str, Any]] = []
    for item in committed:
        decision = plan["keep"].get(item["item_id"])
        if decision is None:
            continue
        row = copy.deepcopy(item)
        for name in TEXT_FIELDS:
            if row.get(name) is not None:
                raise DedupError(f"{row['item_id']}: {name} carries text — refusing to write it")
        group_id, copies_removed = decision
        row["strata"]["dup_group_id"] = group_id
        row["strata"]["dup_copies_removed"] = copies_removed
        out.append(row)
    return out


def _arm_summary(rows_hydrated: list[dict[str, Any]]) -> dict[str, Any]:
    """The counts the package README quotes, re-derived from the rows themselves."""
    tp = [r for r in rows_hydrated if r["benchmark"] == "triviaplus"]
    doc_counts = Counter(hashlib.sha256(r["evidence"].encode("utf-8")).hexdigest() for r in rows_hydrated)
    ctx_counts = Counter(context_key(r) for r in tp)
    shared_ctx_rows = [r for r in tp if ctx_counts[context_key(r)] > 1]
    return {
        "rows": len(rows_hydrated),
        "clusters": len({r["cluster_id"] for r in rows_hydrated}),
        "gold_3class": dict(Counter(r["gold_3class"] for r in rows_hydrated)),
        "arm_source": dict(Counter(r["strata"]["arm_source"] for r in rows_hydrated)),
        "arm_band": dict(Counter(r["strata"]["arm_band"] for r in rows_hydrated)),
        "gold_by_source": {src: dict(Counter(r["gold_3class"] for r in rows_hydrated
                                            if r["strata"]["arm_source"] == src))
                           for src in sorted({r["strata"]["arm_source"] for r in rows_hydrated})},
        "split_by_source": {src: dict(Counter(r["strata"]["split"] for r in tp
                                             if r["strata"]["arm_source"] == src))
                            for src in sorted({r["strata"]["arm_source"] for r in tp})},
        "distinct_evidence_documents": len(doc_counts),
        "rows_sharing_evidence": sum(1 for r in rows_hydrated if doc_counts[hashlib.sha256(r["evidence"].encode("utf-8")).hexdigest()] > 1),
        "max_evidence_reuse": max(doc_counts.values()),
        "min_evidence_chars": min(r["evidence_chars"] for r in rows_hydrated),
        "median_evidence_chars": statistics.median(r["evidence_chars"] for r in rows_hydrated),
        "max_evidence_chars": max(r["evidence_chars"] for r in rows_hydrated),
        # The module docstring's second consequence: contexts (document + question) that hold several rows, which
        # `cluster_id` (the response) does not group.
        "triviaplus_contexts": len(ctx_counts),
        "triviaplus_rows_in_shared_context": len(shared_ctx_rows),
        "triviaplus_clusters_in_shared_context": len({r["cluster_id"] for r in shared_ctx_rows}),
        # string keys, sorted, so the in-memory dict equals its own JSON round-trip
        "triviaplus_rows_per_context": {str(k): v for k, v in sorted(Counter(ctx_counts.values()).items())},
    }


def _covidqa_summary(rows_hydrated: list[dict[str, Any]]) -> dict[str, Any]:
    cov = [r for r in rows_hydrated if r["strata"]["arm_source"] == "covidqa"]
    if not cov:
        return {}
    return {
        "rows": len(cov),
        "gold_3class": dict(Counter(r["gold_3class"] for r in cov)),
        "median_evidence_chars": statistics.median(r["evidence_chars"] for r in cov),
        "median_candidate_chars": statistics.median(r["candidate_chars"] for r in cov),
        "max_candidate_chars": max(r["candidate_chars"] for r in cov),
        "generator": dict(Counter(r["strata"]["generator"] for r in cov)),
    }


def build(*, triviaplus_path: Path | str = DEFAULT_PARQUET) -> dict[str, Any]:
    """Read v1, hydrate, plan, apply. Returns everything the writer and the report need."""
    committed: dict[str, list[dict[str, Any]]] = {}
    for arm, path in V1_ARMS.items():
        if not verify_sha256(path):
            raise DedupError(f"{path} does not match its .sha256 sidecar — refusing to build from a modified v1 file")
        rows = read_items(path)
        if len(rows) != EXPECTED_V1_ROWS[arm]:
            raise DedupError(f"{path}: {len(rows)} rows, frozen at {EXPECTED_V1_ROWS[arm]}")
        if any(r["strata"].get("arm") != arm for r in rows):
            raise DedupError(f"{path}: a row does not carry strata.arm == {arm!r}")
        committed[arm] = rows

    hydrated = {arm: hydrate(copy.deepcopy(rows), triviaplus_path=triviaplus_path)
                for arm, rows in committed.items()}
    plan = plan_dedup([r for arm in V1_ARMS for r in hydrated[arm]])

    v2 = {arm: apply_plan(committed[arm], plan) for arm in V1_ARMS}
    kept_ids = {arm: {r["item_id"] for r in v2[arm]} for arm in V1_ARMS}
    v2_hydrated = {arm: [r for r in hydrated[arm] if r["item_id"] in kept_ids[arm]] for arm in V1_ARMS}

    removed_by_arm = {arm: [r for r in plan["removed"] if r["arm"] == arm] for arm in V1_ARMS}
    for arm in V1_ARMS:
        if len(v2[arm]) + len(removed_by_arm[arm]) != len(committed[arm]):
            raise DedupError(f"{arm}: kept {len(v2[arm])} + removed {len(removed_by_arm[arm])} != {len(committed[arm])}")

    bands_v2 = {arm: Counter(r["strata"]["arm_band"] for r in v2[arm]) for arm in V1_ARMS}
    band_mismatch = {band: {arm: bands_v2[arm][band] for arm in V1_ARMS}
                     for band in LONG_BANDS if bands_v2["scientific"][band] != bands_v2["general"][band]}

    report = {
        "generated_by": "python -m src.dedup_arms",
        "dedup_key": "sha256(evidence, query, candidate) — the question is part of the key",
        "rule": {REASON_CONFLICT: "every copy removed", REASON_DUPLICATE: "smallest item_id kept, the others removed"},
        "inputs": {arm: {"path": str(path).replace("\\", "/"), "sha256": sha256_file(path), "rows": len(committed[arm])}
                   for arm, path in V1_ARMS.items()},
        "groups": {
            "total": len(plan["groups"]),
            "agreeing": sum(1 for g in plan["groups"] if not g["conflicting"]),
            "conflicting": sum(1 for g in plan["groups"] if g["conflicting"]),
            "rows_in_groups": sum(g["n_rows"] for g in plan["groups"]),
            "size_distribution": {str(k): v for k, v in sorted(Counter(g["n_rows"] for g in plan["groups"]).items())},
            "by_arm": dict(Counter(g["arm"] for g in plan["groups"])),
            "by_benchmark": dict(Counter(g["benchmark"] for g in plan["groups"])),
            "conflicting_groups": [g for g in plan["groups"] if g["conflicting"]],
        },
        "removed": {
            "total": len(plan["removed"]),
            "by_reason": dict(Counter(r["reason"] for r in plan["removed"])),
            "by_arm_and_reason": {arm: dict(Counter(r["reason"] for r in removed_by_arm[arm])) for arm in V1_ARMS},
            "gold_3class_by_reason": {reason: dict(Counter(r["gold_3class"] for r in plan["removed"] if r["reason"] == reason))
                                      for reason in (REASON_CONFLICT, REASON_DUPLICATE)},
            "arm_band_by_arm": {arm: dict(Counter(r["arm_band"] for r in removed_by_arm[arm])) for arm in V1_ARMS},
        },
        "arms_v2": {arm: _arm_summary(v2_hydrated[arm]) for arm in V1_ARMS},
        "covidqa_v2": _covidqa_summary(v2_hydrated["scientific"]),
        "long_band_mismatch_v2": band_mismatch,
    }
    return {"v2": v2, "removed": plan["removed"], "report": report}


def _print_summary(result: dict[str, Any]) -> None:
    rep = result["report"]
    g, rm = rep["groups"], rep["removed"]
    print(f"duplicate groups on (evidence, query, candidate): {g['total']} "
          f"({g['rows_in_groups']} rows) — agreeing {g['agreeing']}, conflicting {g['conflicting']}")
    print(f"removed {rm['total']} rows: {rm['by_reason']}")
    for arm in V1_ARMS:
        a = rep["arms_v2"][arm]
        print(f"  {arm:>10}: {rep['inputs'][arm]['rows']} -> {a['rows']} rows "
              f"(removed {rm['by_arm_and_reason'][arm]}) · {a['clusters']} clusters · gold {a['gold_3class']}")
    if rep["long_band_mismatch_v2"]:
        print(f"⚠️  long bands no longer match: {rep['long_band_mismatch_v2']}")
    for grp in g["conflicting_groups"]:
        print(f"  conflict {grp['dup_group_id']} ({grp['arm']}): {grp['item_ids']} -> {grp['gold_3class']}")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite existing v2 files")
    parser.add_argument("--triviaplus-path", type=Path, default=DEFAULT_PARQUET)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    outputs = [*V2_ARMS.values(), REMOVED_ROWS_PATH, REPORT_PATH]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.force and not args.dry_run:
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) +
              " — the v2 files are frozen once written; pass --force only if you have decided "
              "to re-derive them.", file=sys.stderr)
        return 1

    try:
        result = build(triviaplus_path=args.triviaplus_path)
    except DedupError as exc:
        print(f"⛔ build stopped: {exc}", file=sys.stderr)
        return 1
    _print_summary(result)
    if args.dry_run:
        print("dry run — nothing written")
        return 0

    for arm, path in V2_ARMS.items():
        digest = write_items(path, result["v2"][arm])
        if write_sha256(path) != digest:
            raise DedupError(f"{path}: sidecar digest differs from the bytes written")
    write_items(REMOVED_ROWS_PATH, result["removed"])
    write_sha256(REMOVED_ROWS_PATH)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_text_retry(REPORT_PATH, json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n")
    for p in outputs:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
