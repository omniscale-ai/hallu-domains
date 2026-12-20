"""Build the train-2026 exposure pilot: 264 ClimateCheck train statements whose gold labels
went public on 15 December 2025, matched to the mirrored pilot's ClimateCheck statements.

The question it exists for: does a detector score higher on statements whose gold labels
were public before its training data ended? The mirrored pilot's scientific half
(``src.sample_mirror_pilot``) holds 264 ClimateCheck test statements, whose labels went
public on 19 June 2026, and raw Sonnet 5.5 has answered them. This file holds 264
ClimateCheck train statements from the 2026 portion, whose labels went public on
15 December 2025, matched to those 264 on what the mirrored pilot
is matched on:

    label x length band   every one of the mirror's ClimateCheck cells, same count
    how picked            at random inside each cell (seeded), so every 2026 train
                          statement in a cell has the same chance of being picked

The 36 CovidQA statements of the scientific half have no counterpart here — CovidQA is part
of TRIVIA+, not ClimateCheck — so the comparison this file serves is against the mirror's
264 ClimateCheck rows, never the whole half.

Why not whole claims, as the mirror was drawn (decided after the measurement below). The
pilot has room for only 19 not-mentioned statements, so a whole-claim draw has to skip every
claim that also has not-mentioned abstracts. Measured: 13% of its supported statements came
from such claims, against 57% across the 2026 rows — and on the mirror's own ClimateCheck
rows raw Sonnet 5.5 gets 37% of those statements right against 75% of the rest (Nemotron and
MiMo alike). The train side would have scored higher with no contamination at all. The stratified random draw gives the pool's own mix (54%).
The price is claim size: about 1.3 statements per claim against the mirror's 6.29. That
changes only how wide the train side's interval is — narrower, since more of its statements
are independent (the cluster bootstrap resamples claims on each side) — not the score it is
expected to get.

The two sides still differ in more than the release date, so a gap is an upper bound on
what exposure explains (the same caveat as the train-2025 contamination probe): train pairs were retrieved by the
organisers' own pipeline, capped at 5 per claim, and annotated at κ 0.73; test pairs were
pooled from competing systems and annotated at κ 0.66.

No source text is written: the item file carries ids, labels, strata and character
counts, and ``src.hydrate`` re-attaches text at run time from ``climatecheck_train2026``.
It carries no ``strata.arm`` — it is not an arm row — so ``run.py`` will not refuse
``--limit`` on it. Never pass one: ``stratified_subsample`` is blind to length and would
undo the matching. Run the whole file.

Usage::

    python -m src.sample_contamination_cc2026 --dry-run   # report only, writes nothing
    python -m src.sample_contamination_cc2026             # refuses to overwrite; --force overrides
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final

from src import sample_mirror_pilot as smp
from src.artifacts import read_items, sha256_file, verify_sha256, write_items, write_sha256, write_text_retry
from src.loaders.climatecheck import load_climatecheck
from src.loaders.climatecheck_train2025 import load_climatecheck_train2025
from src.loaders.climatecheck_train2026 import (
    LABELS_PUBLIC_DATE,
    TRAIN2026_ID_PREFIX,
    load_climatecheck_train2026,
)
from src.paths import CONTAMINATION_DIR
from src.sample_matched_arms import ARM_BAND_NAMES, arm_band
from src.schema import GOLD_3CLASS, validate_item

logger = logging.getLogger(__name__)

SEED: Final[int] = 20260731

#: The revision every input is read at, so a rebuild reproduces the committed file even
#: if the Hub moves on. Hydration reads the current revision and fails loudly on drift.
HF_REVISION: Final[str] = "93d0dc5007e9f86a3fc4cfe2d7998514a94f5c88"

REFERENCE_ITEMS: Final[Path] = smp.MIRROR_ITEMS["scientific"]
REFERENCE_SOURCE: Final[str] = "climatecheck"
#: The mirror's ClimateCheck statements. A different count means the mirror moved.
EXPECTED_REFERENCE_ROWS: Final[int] = 264

ITEMS_PATH: Final[Path] = Path("items/items_contamination_cc2026.jsonl")
REPORT_JSON: Final[Path] = CONTAMINATION_DIR / "contamination_cc2026_sampling_report.json"
REPORT_MD: Final[Path] = CONTAMINATION_DIR / "contamination_cc2026_sampling_report.md"


class Cc2026PilotError(RuntimeError):
    """The inputs drifted or the draw broke an invariant. Never written past."""


def pool_key(item: dict[str, Any]) -> str:
    """A train row's cell, in the mirror's ``source|gold|band`` form (it carries no stamps)."""
    return f"{REFERENCE_SOURCE}|{item['gold_3class']}|{arm_band(item['evidence_chars'])}"


def _pair(item: dict[str, Any]) -> tuple[int, int]:
    """``(claim_id, abstract_id)`` from an item id of any ClimateCheck namespace."""
    claim = int(item["item_id"].split(":claim")[1].split(":")[0])
    return claim, int(item["item_id"].split(":abs")[1])


def reference_rows() -> list[dict[str, Any]]:
    """The mirror's ClimateCheck statements — what this pilot is matched to."""
    if not verify_sha256(REFERENCE_ITEMS):
        raise Cc2026PilotError(f"{REFERENCE_ITEMS} does not match its .sha256 sidecar")
    rows = [r for r in read_items(REFERENCE_ITEMS) if r["strata"].get("arm_source") == REFERENCE_SOURCE]
    if len(rows) != EXPECTED_REFERENCE_ROWS:
        raise Cc2026PilotError(f"the mirror holds {len(rows)} ClimateCheck rows, it was frozen with {EXPECTED_REFERENCE_ROWS}")
    if not all(r["item_id"].startswith("climatecheck:test:") for r in rows):
        raise Cc2026PilotError("a mirror ClimateCheck row is not a test-split row")
    return rows


def check_disjoint(pool: list[dict[str, Any]], other: list[dict[str, Any]], name: str) -> dict[str, int]:
    """Refuse any shared claim text, (claim_id, abstract_id) pair or bare claim_id.

    A shared claim would put the same material on both sides of the comparison; a shared
    bare claim_id would let the text-keyed ``cluster_id``s collide. Shared abstracts are
    counted, not refused: the corpus is one pool of 394K abstracts and the organisers
    paired some of them with claims in both splits, so a shared abstract is not a shared
    label — the same call the train-2025 contamination probe made.
    """
    if any(i["candidate"] is None for i in pool + other):
        raise Cc2026PilotError("disjointness needs claim text — load both sides with with_text=True")
    texts = {i["candidate"] for i in pool} & {i["candidate"] for i in other}
    pairs = {_pair(i) for i in pool} & {_pair(i) for i in other}
    ids = {_pair(i)[0] for i in pool} & {_pair(i)[0] for i in other}
    if texts or pairs or ids:
        raise Cc2026PilotError(
            f"the 2026 portion overlaps {name}: {len(texts)} claim texts, {len(pairs)} pairs, "
            f"{len(ids)} claim_ids — the dataset changed; stop and report"
        )
    shared_abstracts = {_pair(i)[1] for i in pool} & {_pair(i)[1] for i in other}
    return {"claim_texts": 0, "pairs": 0, "claim_ids": 0, "abstract_ids_shared": len(shared_abstracts)}


def draw(pool: list[dict[str, Any]], target: dict[str, int]) -> list[dict[str, Any]]:
    """``target[cell]`` rows drawn at random from each cell, every row equally likely.

    One generator per cell, seeded on the cell's name, over the cell's rows in item_id
    order: the draw depends on nothing but the seed and the data, never on dict order.
    """
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: r["item_id"]):
        by_cell[pool_key(r)].append(r)
    short = {c: (n, len(by_cell[c])) for c, n in target.items() if len(by_cell[c]) < n}
    if short:
        raise Cc2026PilotError(f"the 2026 portion cannot fill these cells (wanted, available): {short}")
    chosen: list[dict[str, Any]] = []
    for cell in sorted(target):
        chosen.extend(random.Random(f"{SEED}|cc2026|{cell}").sample(by_cell[cell], target[cell]))
    return sorted(chosen, key=lambda r: r["item_id"])


def _check_pilot(pilot: list[dict[str, Any]], pool: list[dict[str, Any]], target: dict[str, int]) -> None:
    by_id = {r["item_id"]: r for r in pool}
    if len(pilot) != sum(target.values()) or len({r["item_id"] for r in pilot}) != len(pilot):
        raise Cc2026PilotError(f"drew {len(pilot)} rows ({len({r['item_id'] for r in pilot})} distinct)")
    for r in pilot:
        if not r["item_id"].startswith(TRAIN2026_ID_PREFIX):
            raise Cc2026PilotError(f"{r['item_id']} is not a train2026 row")
        if by_id.get(r["item_id"]) != r:                       # verbatim loader row
            raise Cc2026PilotError(f"{r['item_id']} is not a verbatim row of the 2026 portion")
        if r["strata"].get("data_version") != "2026" or r["strata"].get("exposure_probe") is not True:
            raise Cc2026PilotError(f"{r['item_id']} lacks the 2026 exposure-probe stamps")
        if any(r.get(k) for k in ("evidence", "candidate", "query")):
            raise Cc2026PilotError(f"{r['item_id']} carries source text")
        validate_item(r)
    if dict(Counter(pool_key(r) for r in pilot)) != target:
        raise Cc2026PilotError("the draw does not fill the mirror's cells exactly")


def _profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ev = [r["evidence_chars"] for r in rows]
    cand = [r["candidate_chars"] for r in rows]
    return {
        "rows": len(rows),
        "labels": {g: sum(r["gold_3class"] == g for r in rows) for g in GOLD_3CLASS},
        "bands": {b: sum(arm_band(r["evidence_chars"]) == b for r in rows) for b in ARM_BAND_NAMES},
        "claims": smp.cluster_stats(rows),
        "evidence_chars": {"median": float(statistics.median(ev)), "mean": round(statistics.fmean(ev), 1)},
        "candidate_chars": {"median": float(statistics.median(cand)), "mean": round(statistics.fmean(cand), 1)},
    }


def tilt_check(rows: list[dict[str, Any]], pool: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Per label, statements whose claim has not-mentioned abstracts in the 2026 portion.

    The quantity that disqualified the whole-claim draw (13% of supported statements vs the
    pool's 57%). Returned as ``[with, of]`` so a reader can re-derive the share.
    """
    nei_claims = {r["cluster_id"] for r in pool if r["gold_3class"] == "not_mentioned"}
    return {g: [sum(r["cluster_id"] in nei_claims for r in rows if r["gold_3class"] == g),
                sum(r["gold_3class"] == g for r in rows)]
            for g in ("supported", "contradicted")}


def build() -> dict[str, Any]:
    """Read and check every input, draw the pilot, return it and its report."""
    reference = reference_rows()
    target = dict(Counter(smp.cell_key(r) for r in reference))      # re-derives and checks the stamps

    pool = load_climatecheck_train2026(with_text=False, revision=HF_REVISION)
    texted = load_climatecheck_train2026(with_text=True, revision=HF_REVISION)
    test = load_climatecheck(with_text=True, revision=HF_REVISION)
    disjoint = {
        "test": check_disjoint(texted, test, "the test split"),
        "train2025": check_disjoint(texted, load_climatecheck_train2025(with_text=True, revision=HF_REVISION),
                                    "the 2025 train portion"),
    }

    pilot = draw(pool, target)
    _check_pilot(pilot, pool, target)

    pilot_abstracts = {_pair(r)[1] for r in pilot}
    report: dict[str, Any] = {
        "generated_by": "python -m src.sample_contamination_cc2026",
        "seed": SEED,
        "hf_revision": HF_REVISION,
        "labels_public": {"pilot": LABELS_PUBLIC_DATE, "reference": "2026-06-19"},
        "reference": {"path": str(REFERENCE_ITEMS).replace("\\", "/"), "sha256": sha256_file(REFERENCE_ITEMS),
                      "source": REFERENCE_SOURCE, "rows": len(reference)},
        "strata": "gold_3class x arm_band, the mirror's own ClimateCheck cell counts",
        "how_picked": "at random inside each cell, one seeded generator per cell",
        "allocation": dict(sorted(target.items())),
        "profiles": {"reference": _profile(reference), "pilot": _profile(pilot), "pool_2026": _profile(pool)},
        "claim_has_not_mentioned_abstracts": {"pilot": tilt_check(pilot, pool), "pool_2026": tilt_check(pool, pool)},
        "disjointness": disjoint,
        "pilot_abstracts_also_in": {
            "test_split": len(pilot_abstracts & {_pair(i)[1] for i in test}),
            "reference_rows": len(pilot_abstracts & {_pair(r)[1] for r in reference}),
        },
    }
    return {"items": pilot, "report": report}


def render_md(report: dict[str, Any]) -> str:
    """The sampling report — counts and character lengths only, so it is committable."""
    ref, pil = report["profiles"]["reference"], report["profiles"]["pilot"]
    n_r, n_p = ref["rows"], pil["rows"]

    def rows_for(dim: str, keys: list[str]) -> list[str]:
        return [f"| {k} | {ref[dim][k]} ({100 * ref[dim][k] / n_r:.1f}%) | {pil[dim][k]} ({100 * pil[dim][k] / n_p:.1f}%) |"
                for k in keys if ref[dim][k] or pil[dim][k]]

    rc, pc = ref["claims"], pil["claims"]
    tilt = report["claim_has_not_mentioned_abstracts"]
    (sp, sn), (pp, pn) = tilt["pilot"]["supported"], tilt["pool_2026"]["supported"]
    also = report["pilot_abstracts_also_in"]
    return "\n".join([
        "# Train-2026 exposure pilot — sampling report",
        "",
        f"Generated by `{report['generated_by']}`, seed {report['seed']}. {n_p} ClimateCheck "
        f"**train** statements from the 2026 portion (gold labels public {report['labels_public']['pilot']}), matched to "
        f"the {n_r} ClimateCheck **test** statements of the mirrored pilot's scientific half (gold labels public "
        f"{report['labels_public']['reference']}). Every label × length cell holds exactly the mirror's count, and the "
        f"statements in a cell were picked at random.",
        "",
        "| Label | Mirror, ClimateCheck rows | Train-2026 pilot |", "|---|---:|---:|",
        *rows_for("labels", list(GOLD_3CLASS)),
        "",
        "| Source length | Mirror, ClimateCheck rows | Train-2026 pilot |", "|---|---:|---:|",
        *rows_for("bands", list(ARM_BAND_NAMES)),
        "",
        "| | Mirror, ClimateCheck rows | Train-2026 pilot |", "|---|---:|---:|",
        f"| Claims | {rc['clusters']} | {pc['clusters']} |",
        f"| Statements per claim | {rc['mean_size']:.2f} | {pc['mean_size']:.2f} |",
        f"| Effective claim size | {rc['effective_size']:.2f} | {pc['effective_size']:.2f} |",
        f"| Median abstract length (chars) | {ref['evidence_chars']['median']:,.0f} | {pil['evidence_chars']['median']:,.0f} |",
        f"| Mean abstract length (chars) | {ref['evidence_chars']['mean']:,.0f} | {pil['evidence_chars']['mean']:,.0f} |",
        f"| Median claim length (chars) | {ref['candidate_chars']['median']:,.0f} | {pil['candidate_chars']['median']:,.0f} |",
        "",
        f"Statements were picked one by one rather than as whole claims. A whole-claim draw would have taken mostly "
        f"claims with no not-mentioned abstracts, which are the easier ones. Here {sp} of the {sn} supported statements "
        f"({100 * sp / sn:.0f}%) come from claims that also have not-mentioned abstracts, against {100 * pp / pn:.0f}% "
        f"across all 2026 train rows. The smaller claims change only how wide the train side's interval is "
        f"(narrower, since more of its statements are independent), not the score to expect.",
        "",
        f"No claim text, claim id or claim–abstract pair is shared with the test split or with the 2025 train portion. "
        f"{also['test_split']} of the pilot's abstracts also appear in the test split paired with other claims "
        f"({also['reference_rows']} of them among the mirror's rows).",
    ])


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite an existing pilot")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    outputs = [ITEMS_PATH, REPORT_JSON, REPORT_MD]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.force and not args.dry_run:
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) +
              " — runs are keyed to this file; pass --force only if you have decided to "
              "redraw.", file=sys.stderr)
        return 1
    try:
        result = build()
    except Cc2026PilotError as exc:
        print(f"⛔ draw stopped: {exc}", file=sys.stderr)
        return 1

    print(render_md(result["report"]))
    if args.dry_run:
        print("\ndry run — nothing written")
        return 0
    digest = write_items(ITEMS_PATH, result["items"])
    if write_sha256(ITEMS_PATH) != digest:
        raise Cc2026PilotError(f"{ITEMS_PATH}: sidecar digest differs from the bytes written")
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_retry(REPORT_JSON, json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n")
    write_text_retry(REPORT_MD, render_md(result["report"]) + "\n")
    for p in outputs:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
