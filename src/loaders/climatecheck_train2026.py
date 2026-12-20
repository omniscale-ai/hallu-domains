"""ClimateCheck train-2026 loader: the second deliberate train-split exception.

**Everywhere else in this repo, the ClimateCheck train split is never loaded.** The
train-2025 loader is one exception, for the train split's 2025 portion (gold labels public
since 1 April 2025), to measure contamination. This module is a second: the
**2026 portion** — the 1,879 pairs the 2026 edition added —
whose gold labels became public on **15 December 2025**. That date sits between the
2025 portion's (April 2025) and the test split's (19 June 2026), which is what makes the
portion useful: a detector whose training data runs past December 2025 may have seen
these labels, and may not have seen the test split's.

The date was verified against the dataset's own commit history on the Hub on 2026-09-30:
the first commit carrying these rows with their labels is a CSV at 09:26 UTC on
2025-12-15, and the first parquet (09:31 UTC) already holds all 1,879 of the current
2026-portion rows with the same label on every one. No later commit changed any of them.

Containment, exactly as for the 2025 portion:

* ``src/loaders/climatecheck.py`` (the test loader) is untouched. The train parquet is
  fetched through the train-2025 module's own download helper, so every train-split access
  in the repo still goes through ``src/loaders/climatecheck_train2025.py``.
* Items live in their own namespace, ``climatecheck:train2026:...``. Two item files hold
  them: the exposure pilot
  (``items/items_contamination_cc2026.jsonl``) and the scientific arm of the
  band-matched arms (``items/items_bandmatched_scientific.jsonl``), where they pool
  with the test split. They are never merged into ``items.jsonl`` or ``items_pilot.jsonl``.
* ``strata.exposure_probe`` is ``True`` and ``strata.data_version`` is ``"2026"`` on every
  item, so any table over these rows can label them as exposure-probe material.

Live facts verified on 2026-09-30 and asserted below (fail loudly on drift, never adjust):

* the ``data_version == "2026"`` portion = **1,879 pairs over 523 distinct claim texts**
  (953 Supports / 210 Refutes / 716 NEI).
* only **511 distinct ``claim_id``s**: the claim-id collision again — seven ids carry more
  than one claim text (two carry two, five carry three). No text maps to two ids, so ``cluster_id`` is
  keyed on claim text by the same variant scheme as the test and 2025 loaders.
* at most **5 abstracts per claim** (mean 3.59), the train cap, against up to 17 on test.
* zero overlap with the test split or the 2025 portion on claim text and on bare
  ``claim_id`` — the text-keyed ``cluster_id``s therefore cannot collide. It rests on an
  empirical fact this loader cannot see alone, so ``sample_contamination_cc2026`` asserts
  it in-band. Note that abstracts do recur: 279 of the portion's 1,593 abstracts also appear in
  the test split, paired there with different claims.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Final

import pandas as pd

from src.loaders.climatecheck import (
    ANNOTATION_TO_GOLD3,
    HF_REPO,
    ClimateCheckDataError,
    _cluster_index,
    parse_narrative,
)
from src.loaders import climatecheck_train2025 as _train2025
from src.loaders.climatecheck_train2025 import EXPECTED_COLUMNS_TRAIN, _check_full_frame
from src.schema import Item, derive_gold_binary, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "EXPECTED_2026_LABEL_COUNTS",
    "LABELS_PUBLIC_DATE",
    "TRAIN2026_ID_PREFIX",
    "load_climatecheck_train2026",
]

SPLIT_TAG: Final[str] = "train2026"
TRAIN2026_ID_PREFIX: Final[str] = "climatecheck:train2026:"

#: First commit on the Hub carrying these rows with their gold labels.
LABELS_PUBLIC_DATE: Final[str] = "2025-12-15"

EXPECTED_2026_PAIRS: Final[int] = 1879
EXPECTED_2026_CLAIM_TEXTS: Final[int] = 523
EXPECTED_2026_CLAIM_IDS: Final[int] = 511     # seven ids carry >1 text
EXPECTED_2026_COLLIDED_IDS: Final[int] = 7
EXPECTED_2026_MAX_PAIRS_PER_CLAIM: Final[int] = 5
EXPECTED_2026_LABEL_COUNTS: Final[dict[str, int]] = {
    "Supports": 953,
    "Refutes": 210,
    "Not Enough Information": 716,
}


def _check_2026_frame(df: pd.DataFrame) -> None:
    """Every live-verified structural fact about the 2026 portion; on drift, stop."""
    if len(df) != EXPECTED_2026_PAIRS:
        raise ClimateCheckDataError(
            f"2026-portion pair count changed: expected {EXPECTED_2026_PAIRS}, got "
            f"{len(df)}. STOP and report — do not adjust the expectation."
        )
    for col in EXPECTED_COLUMNS_TRAIN:
        n_null = int(df[col].isna().sum())
        if n_null:
            raise ClimateCheckDataError(f"{col!r} has {n_null} null values; expected 0")
    for col in ("claim", "abstract"):
        n_blank = int((df[col].astype(str).str.strip() == "").sum())
        if n_blank:
            raise ClimateCheckDataError(f"{col!r} has {n_blank} blank values; expected 0")
    n_dupes = len(df) - df[["claim_id", "abstract_id"]].drop_duplicates().shape[0]
    if n_dupes:
        raise ClimateCheckDataError(f"{n_dupes} duplicate (claim_id, abstract_id) pairs; expected 0")

    actual_labels = set(df["annotation"].unique())
    if actual_labels != set(ANNOTATION_TO_GOLD3):
        raise ClimateCheckDataError(
            f"`annotation` literals changed: expected {sorted(ANNOTATION_TO_GOLD3)}, "
            f"got {sorted(actual_labels)}"
        )
    counts = df["annotation"].value_counts().to_dict()
    for label, expected in EXPECTED_2026_LABEL_COUNTS.items():
        if int(counts.get(label, 0)) != expected:
            raise ClimateCheckDataError(
                f"2026-portion label count changed for {label!r}: expected {expected}, "
                f"got {int(counts.get(label, 0))}. The dataset changed — stop."
            )

    facts = {
        "distinct claim texts": (int(df["claim"].nunique()), EXPECTED_2026_CLAIM_TEXTS),
        "distinct claim_ids": (int(df["claim_id"].nunique()), EXPECTED_2026_CLAIM_IDS),
        "claim_ids carrying >1 text": (
            int((df.groupby("claim_id")["claim"].nunique() > 1).sum()), EXPECTED_2026_COLLIDED_IDS),
        "max pairs per claim": (
            int(df.groupby(["claim_id", "claim"]).size().max()), EXPECTED_2026_MAX_PAIRS_PER_CLAIM),
    }
    for what, (actual, expected) in facts.items():
        if actual != expected:
            raise ClimateCheckDataError(
                f"2026-portion {what} changed: expected {expected}, got {actual}. "
                f"STOP and report — do not adjust the expectation."
            )
    if int(df.groupby("claim")["claim_id"].nunique().max()) != 1:
        raise ClimateCheckDataError(
            "a 2026-train claim text maps to more than one claim_id; the text-keyed variant "
            "scheme's clustering assumption no longer holds"
        )


def load_climatecheck_train2026(
    *,
    with_text: bool = True,
    revision: str | None = None,
) -> list[Item]:
    """Load the 2026 portion of the ClimateCheck train split as item records.

    For two uses only: exposure measurement and the scientific arm of the band-matched
    arms. Do not feed these items into any other run or file.

    Args:
        with_text: when False, ``evidence`` / ``candidate`` / ``query`` are ``None``
            while the character counts are still computed from the real text.
        revision: pin a specific HF revision. Defaults to the current one.

    Returns:
        1,879 items over 523 clusters, ordered by ``(claim_id, abstract_id)``.

    Raises:
        ClimateCheckDataError: if the live data contradicts any recorded fact.
    """
    # Looked up on the train-2025 module at call time, never bound at import, so the one
    # train-split download path stays the one the test session's resolve cache patches.
    path, resolved = _train2025._download_train_parquet(revision)
    df = pd.read_parquet(path)
    logger.info("loaded %d train rows from %s @ %s (2026 portion wanted)",
                len(df), HF_REPO, resolved)
    _check_full_frame(df)

    d26 = df[df["data_version"].astype(str) == "2026"]
    _check_2026_frame(d26)

    d26 = d26.sort_values(["claim_id", "abstract_id"], kind="stable").reset_index(drop=True)
    variants = _cluster_index(d26)

    items: list[Item] = []
    for row in d26.itertuples(index=False):
        gold_3class = ANNOTATION_TO_GOLD3[row.annotation]
        codes, groups = parse_narrative(row.narrative)
        variant = variants[(int(row.claim_id), row.claim)]
        item: Item = {
            "item_id": f"climatecheck:{SPLIT_TAG}:claim{int(row.claim_id):04d}"
                       f":abs{int(row.abstract_id):07d}",
            "benchmark": "climatecheck",
            "domain": "scientific",
            "task_type": "claim_verification",
            # Same text-keyed scheme as the test and 2025 loaders; disjoint from both
            # because the bare claim_ids are (asserted in sample_contamination_cc2026).
            "cluster_id": f"climatecheck:claim{int(row.claim_id):04d}.{variant}",
            "evidence": row.abstract if with_text else None,
            "query": None,
            "candidate": row.claim if with_text else None,
            "gold_3class": gold_3class,
            "gold_binary": derive_gold_binary(gold_3class),
            "gold_label_source": f"field=annotation value={row.annotation!r}",
            "strata": {
                "narrative_raw": row.narrative,
                "narrative_codes": codes,
                "narrative_groups": groups,
                "is_multi_narrative": len(codes) > 1,
                "data_version": str(row.data_version),
                # These rows have been public with gold labels since 15 December 2025
                # and exist to measure exposure, not to extend any census.
                "exposure_probe": True,
            },
            "evidence_chars": len(row.abstract),
            "candidate_chars": len(row.claim),
            "sample_weight": 1.0,
        }
        validate_item(item)
        items.append(item)

    n_clusters = len({i["cluster_id"] for i in items})
    if n_clusters != EXPECTED_2026_CLAIM_TEXTS:
        raise ClimateCheckDataError(f"built {n_clusters} clusters, expected {EXPECTED_2026_CLAIM_TEXTS}")
    if len({i["item_id"] for i in items}) != len(items):
        raise ClimateCheckDataError("item_id is not unique across the 2026 portion")

    logger.info("emitted %d train2026 items over %d clusters", len(items), n_clusters)
    return items


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=2, help="how many sample records to print")
    parser.add_argument("--no-text", action="store_true",
                        help="emit the committable form, with source text stripped")
    parser.add_argument("--revision", default=None, help="pin an HF dataset revision")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    items = load_climatecheck_train2026(with_text=not args.no_text, revision=args.revision)

    counts: dict[str, int] = {}
    for item in items:
        counts[item["gold_3class"]] = counts.get(item["gold_3class"], 0) + 1
    print(f"items      : {len(items)}")
    print(f"clusters   : {len({i['cluster_id'] for i in items})}")
    print(f"gold_3class: {counts}")
    print()
    for item in items[: args.limit]:
        print(json.dumps(item, indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
