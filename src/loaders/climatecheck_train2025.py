"""ClimateCheck train-2025 loader: the contamination probe's deliberate exception.

**Everywhere else in this repo, the ClimateCheck train split is never loaded.** That
rule exists because the train split has been public with gold labels since April 2025, so
it is contamination-exposed. This module is the one deliberate exception: it loads the
**2025 portion of the train split on purpose, in order to measure that contamination**.
Running the judge on
an exposed-train sample and comparing against its test-split performance directly
measures how much exposure inflates measured performance.

Containment, so the exception cannot leak:

* ``src/loaders/climatecheck.py`` (the test loader) is untouched — its ``split="test"``
  resolution-by-filename and every row-count assertion stand exactly as before.
* Items emitted here live in their own namespace, ``climatecheck:train2025:...``, and
  their own item file (``items/items_contamination_cc2025.jsonl``). They are never
  merged into ``items.jsonl`` or ``items_pilot.jsonl``.
* ``strata.exposure_probe`` is ``True`` on every item, so any table built over these
  rows can label them as exposure-probe material.

Live facts verified on 2026-08-10 and asserted below (fail loudly on drift, never adjust):

* full train = 3,023 rows; the ``data_version == "2025"`` portion = **1,144 pairs over
  259 distinct claim texts**, matching the 2025 paper's stated training split.
* the 2025 portion carries only **252 distinct ``claim_id``s**: the claim-id collision
  seen on test occurs on train too, and worse: five ids carry more than one claim text,
  two of them carrying three texts each (test's four collided ids carry two each).
  ``cluster_id`` is therefore keyed on claim text via the same variant scheme as the
  test loader.
* the train file's column order differs from the test file's: train ends
  ``(..., annotation, data_version, narrative)``, test ends
  ``(..., annotation, narrative, data_version)``. Each loader asserts its own file's
  live order.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Final

import pandas as pd

from src.loaders.climatecheck import (
    _TRAIN_FILE,
    ANNOTATION_TO_GOLD3,
    HF_REPO,
    ClimateCheckDataError,
    _cluster_index,
)
from src.loaders.climatecheck import parse_narrative
from src.schema import Item, derive_gold_binary, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "EXPECTED_2025_LABEL_COUNTS",
    "TRAIN2025_ID_PREFIX",
    "load_climatecheck_train2025",
]

SPLIT_TAG: Final[str] = "train2025"
TRAIN2025_ID_PREFIX: Final[str] = "climatecheck:train2025:"

#: Live order of the train file, verified on 2026-08-10. Deliberately its own constant:
#: it is not the test file's order (narrative and data_version are swapped).
EXPECTED_COLUMNS_TRAIN: Final[tuple[str, ...]] = (
    "claim", "abstract", "abstract_id", "claim_id", "annotation", "data_version",
    "narrative",
)

EXPECTED_TRAIN_ROWS: Final[int] = 3023
EXPECTED_DATA_VERSIONS: Final[frozenset[str]] = frozenset({"2025", "2026"})

# --- the 2025 portion: the prompt's checkpoint plus live-verified structure --------
EXPECTED_2025_PAIRS: Final[int] = 1144        # 2025 paper's stated training split
EXPECTED_2025_CLAIM_TEXTS: Final[int] = 259   # ditto — "259 claims" matches texts
EXPECTED_2025_CLAIM_IDS: Final[int] = 252     # what claim_id actually gives (ids collide)
EXPECTED_2025_COLLIDED_IDS: Final[int] = 5    # ids carrying >1 text (two carry 3)
EXPECTED_2025_MAX_PAIRS_PER_CLAIM: Final[int] = 5   # train caps at 5 abstracts/claim
EXPECTED_2025_LABEL_COUNTS: Final[dict[str, int]] = {
    "Supports": 446,
    "Refutes": 241,
    "Not Enough Information": 457,
}


def _download_train_parquet(revision: str | None) -> tuple[str, str]:
    """Fetch the train parquet, deliberately, for the contamination probe. Returns ``(path, revision)``."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    resolved = revision or api.dataset_info(HF_REPO).sha

    files = api.list_repo_files(HF_REPO, repo_type="dataset", revision=resolved)
    if _TRAIN_FILE not in files:
        raise ClimateCheckDataError(
            f"{_TRAIN_FILE!r} not found in {HF_REPO} at revision {resolved}; "
            f"repo contains {sorted(files)}. The dataset layout changed — stop and check."
        )

    logger.info("fetching %s from %s @ %s (TRAIN split, contamination probe only)",
                _TRAIN_FILE, HF_REPO, resolved)
    path = hf_hub_download(HF_REPO, _TRAIN_FILE, repo_type="dataset", revision=resolved)
    return path, resolved


def _check_full_frame(df: pd.DataFrame) -> None:
    """Assertions on the full train frame, before the 2025 filter."""
    actual = tuple(df.columns)
    if actual != EXPECTED_COLUMNS_TRAIN:
        raise ClimateCheckDataError(
            f"train column set changed: expected {EXPECTED_COLUMNS_TRAIN}, got {actual}. "
            f"(Note the train order differs from the test file's — that is expected.)"
        )
    if len(df) != EXPECTED_TRAIN_ROWS:
        raise ClimateCheckDataError(
            f"train row count changed: expected {EXPECTED_TRAIN_ROWS}, got {len(df)}. "
            f"The dataset changed — stop, do not adjust the assertion."
        )
    versions = set(df["data_version"].astype(str).unique())
    if versions != set(EXPECTED_DATA_VERSIONS):
        raise ClimateCheckDataError(
            f"`data_version` literals changed: expected "
            f"{sorted(EXPECTED_DATA_VERSIONS)}, got {sorted(versions)}"
        )


def _check_2025_frame(df: pd.DataFrame) -> None:
    """The stated checkpoint and every live-verified structural fact; on drift, stop."""
    if len(df) != EXPECTED_2025_PAIRS:
        raise ClimateCheckDataError(
            f"2025-portion pair count changed: expected {EXPECTED_2025_PAIRS}, got "
            f"{len(df)}. STOP and report the actual numbers — do not adjust the "
            f"expectation to match."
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
        raise ClimateCheckDataError(
            f"{n_dupes} duplicate (claim_id, abstract_id) pairs; expected 0"
        )

    actual_labels = set(df["annotation"].unique())
    if actual_labels != set(ANNOTATION_TO_GOLD3):
        raise ClimateCheckDataError(
            f"`annotation` literals changed: expected {sorted(ANNOTATION_TO_GOLD3)}, "
            f"got {sorted(actual_labels)}"
        )
    counts = df["annotation"].value_counts().to_dict()
    for label, expected in EXPECTED_2025_LABEL_COUNTS.items():
        actual = int(counts.get(label, 0))
        if actual != expected:
            raise ClimateCheckDataError(
                f"2025-portion label count changed for {label!r}: expected {expected}, "
                f"got {actual}. The dataset changed — stop, do not adjust the assertion."
            )

    n_texts = int(df["claim"].nunique())
    if n_texts != EXPECTED_2025_CLAIM_TEXTS:
        raise ClimateCheckDataError(
            f"2025-portion distinct claim texts changed: expected "
            f"{EXPECTED_2025_CLAIM_TEXTS}, got {n_texts}. STOP and report — do not "
            f"adjust the expectation to match."
        )
    n_ids = int(df["claim_id"].nunique())
    if n_ids != EXPECTED_2025_CLAIM_IDS:
        raise ClimateCheckDataError(
            f"2025-portion distinct claim_ids changed: expected "
            f"{EXPECTED_2025_CLAIM_IDS} (5 ids carry >1 claim text), "
            f"got {n_ids}"
        )
    if int(df.groupby("claim")["claim_id"].nunique().max()) != 1:
        raise ClimateCheckDataError(
            "a 2025-train claim text maps to more than one claim_id; the text-keyed variant "
            "scheme's clustering assumption no longer holds"
        )
    per_id = df.groupby("claim_id")["claim"].nunique()
    n_collided = int((per_id > 1).sum())
    if n_collided != EXPECTED_2025_COLLIDED_IDS:
        raise ClimateCheckDataError(
            f"2025-portion collided claim_ids changed: expected "
            f"{EXPECTED_2025_COLLIDED_IDS}, got {n_collided}"
        )
    max_pairs = int(df.groupby(["claim_id", "claim"]).size().max())
    if max_pairs != EXPECTED_2025_MAX_PAIRS_PER_CLAIM:
        raise ClimateCheckDataError(
            f"max pairs per 2025-train claim changed: expected "
            f"{EXPECTED_2025_MAX_PAIRS_PER_CLAIM}, got {max_pairs}"
        )


def load_climatecheck_train2025(
    *,
    with_text: bool = True,
    revision: str | None = None,
) -> list[Item]:
    """Load the 2025 portion of the ClimateCheck train split as item records.

    For the contamination probe only. Do not feed these items into any run or file
    that is not explicitly about exposure measurement.

    Args:
        with_text: when False, ``evidence`` / ``candidate`` / ``query`` are ``None``
            while the character counts are still computed from the real text.
        revision: pin a specific HF revision. Defaults to the current one.

    Returns:
        1,144 items over 259 clusters, ordered by ``(claim_id, abstract_id)``.

    Raises:
        ClimateCheckDataError: if the live data contradicts any recorded fact.
    """
    path, resolved = _download_train_parquet(revision)
    df = pd.read_parquet(path)
    logger.info("loaded %d train rows from %s @ %s", len(df), HF_REPO, resolved)

    # Report the live literals before filtering — match on what is there, not on
    # assumed casing or type (data_version could have become int; it is str today).
    logger.info("live `annotation` values (full train): %s",
                sorted(df["annotation"].unique()))
    logger.info("live `data_version` values (full train): %s (dtype=%s)",
                sorted(df["data_version"].astype(str).unique()),
                df["data_version"].dtype)

    _check_full_frame(df)

    d25 = df[df["data_version"].astype(str) == "2025"]
    _check_2025_frame(d25)

    d25 = d25.sort_values(["claim_id", "abstract_id"], kind="stable").reset_index(drop=True)
    variants = _cluster_index(d25)

    items: list[Item] = []
    for row in d25.itertuples(index=False):
        gold_3class = ANNOTATION_TO_GOLD3[row.annotation]
        codes, groups = parse_narrative(row.narrative)
        variant = variants[(int(row.claim_id), row.claim)]

        item: Item = {
            "item_id": f"climatecheck:{SPLIT_TAG}:claim{int(row.claim_id):04d}"
                       f":abs{int(row.abstract_id):07d}",
            "benchmark": "climatecheck",
            "domain": "scientific",
            "task_type": "claim_verification",
            # Same text-keyed variant scheme as the test loader. Disambiguation from
            # test cluster_ids rests on an empirical fact — the two splits share no
            # bare claim_id (zero overlap, verified live on 2026-08-10) — which this
            # loader cannot see on its own. It is asserted where both splits are in
            # hand: sample_contamination.check_disjoint_from_test (in-band, raises)
            # and tests/test_sample_contamination.py.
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
                # The marker: these rows have been public with gold labels since
                # April 2025 and exist to measure exposure, not to extend any census.
                "exposure_probe": True,
            },
            "evidence_chars": len(row.abstract),
            "candidate_chars": len(row.claim),
            "sample_weight": 1.0,
        }
        validate_item(item)
        items.append(item)

    n_clusters = len({i["cluster_id"] for i in items})
    if n_clusters != EXPECTED_2025_CLAIM_TEXTS:
        raise ClimateCheckDataError(
            f"built {n_clusters} clusters, expected {EXPECTED_2025_CLAIM_TEXTS}"
        )
    n_ids = len({i["item_id"] for i in items})
    if n_ids != len(items):
        raise ClimateCheckDataError(
            f"item_id is not unique: {len(items)} items, {n_ids} distinct ids"
        )

    logger.info("emitted %d train2025 items over %d clusters", len(items), n_clusters)
    return items


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=2,
                        help="how many sample records to print")
    parser.add_argument("--no-text", action="store_true",
                        help="emit the committable form, with source text stripped")
    parser.add_argument("--revision", default=None, help="pin an HF dataset revision")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    items = load_climatecheck_train2025(with_text=not args.no_text,
                                        revision=args.revision)

    print(f"items      : {len(items)}")
    print(f"clusters   : {len({i['cluster_id'] for i in items})}")
    counts: dict[str, int] = {}
    for item in items:
        counts[item["gold_3class"]] = counts.get(item["gold_3class"], 0) + 1
    print(f"gold_3class: {counts}")
    print(f"exposure_probe on every item: "
          f"{all(i['strata']['exposure_probe'] for i in items)}")
    print()
    for item in items[: args.limit]:
        print(json.dumps(item, indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
