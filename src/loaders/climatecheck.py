"""ClimateCheck loader.

Loads `rabuahmad/climatecheck`, **test split only**, and emits the standard item record.

The train split is never fetched. It has been public since April 2025 and is
contamination-exposed; only test carries the withholding defence (gold labels released
2026-06-19). Rather than relying on a ``split=`` argument to do the right thing, this
module resolves the test parquet **by filename** and downloads that single file, so the
train file is never even transferred. ``_TRAIN_FILE`` exists only so the guard can
assert we are not looking at it.

There is one deliberate exception, and it lives elsewhere:
``src/loaders/climatecheck_train2025.py`` loads the train split's 2025 portion
on purpose, to measure the contamination this rule exists to avoid, in its own
``climatecheck:train2025:`` item namespace. This module is unaffected: the test
parquet is still resolved by filename and every assertion below stands as written.

Every assertion about the dataset's contents is checked here and fails loudly. Two of
them differ from what the original protocol stated:

* the test split has 176 distinct claim **texts** but only 172 distinct ``claim_id``s,
  so ``cluster_id`` is keyed on the text, not the id;
* ``narrative`` is a ``;``-separated multi-label string, so ``strata`` carries lists.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from typing import Any, Final

import pandas as pd

from src.schema import Item, derive_gold_binary, validate_item

logger = logging.getLogger(__name__)

__all__ = ["ClimateCheckDataError", "load_climatecheck", "parse_narrative"]

HF_REPO: Final[str] = "rabuahmad/climatecheck"
SPLIT: Final[str] = "test"

#: Resolved by filename so the train file is never downloaded. See the module docstring.
_TEST_FILE: Final[str] = "data/test-00000-of-00001.parquet"
_TRAIN_FILE: Final[str] = "data/train-00000-of-00001.parquet"

EXPECTED_COLUMNS: Final[tuple[str, ...]] = (
    "claim", "abstract", "abstract_id", "claim_id", "annotation", "narrative",
    "data_version",
)

#: Verified against the live data on 2026-08-01. Casing is exact; do not take it from the
#: paper's prose, whose casing differs.
ANNOTATION_TO_GOLD3: Final[dict[str, str]] = {
    "Supports": "supported",
    "Refutes": "contradicted",
    "Not Enough Information": "not_mentioned",
}

# --- assertions about the dataset's contents ------------------------------------------
EXPECTED_LABEL_COUNTS: Final[dict[str, int]] = {
    "Supports": 749,
    "Refutes": 266,
    "Not Enough Information": 889,
}
EXPECTED_ROWS: Final[int] = 1904
EXPECTED_CLAIM_TEXTS: Final[int] = 176      # documented "176 unique claims"
EXPECTED_CLAIM_IDS: Final[int] = 172        # what claim_id actually gives (4 ids carry two texts)
EXPECTED_MAX_PAIRS_PER_CLUSTER: Final[int] = 17

_NARRATIVE_CODE_RE: Final[re.Pattern[str]] = re.compile(r"^\d+_\d+$")
_VALID_NARRATIVE_GROUPS: Final[frozenset[str]] = frozenset("012345")


class ClimateCheckDataError(RuntimeError):
    """The live dataset does not match what the protocol asserts about it.

    Raised rather than worked around: a silent mismatch here produces wrong numbers
    with no error, which is the failure mode this project is built to avoid.
    """


def parse_narrative(raw: str) -> tuple[list[str], list[str]]:
    """Split a ``narrative`` cell into its atomic codes and top-level groups.

    ``narrative`` is multi-label, ``;``-separated with no spaces (``'2_1;1_7'``). The
    group is the digit before the underscore, so ``5_1`` → ``5`` and ``0_0`` → ``0``.
    A claim carrying several codes is counted in **every** group it carries, so both
    return values are deduplicated and sorted.

    Returns:
        ``(codes, groups)``, both sorted and unique.

    Raises:
        ClimateCheckDataError: on a code that is not ``<digits>_<digits>``, or a group
            outside 0-5.
    """
    codes = sorted({part.strip() for part in raw.split(";") if part.strip()})
    if not codes:
        raise ClimateCheckDataError(f"narrative parsed to no codes: {raw!r}")
    for code in codes:
        if not _NARRATIVE_CODE_RE.match(code):
            raise ClimateCheckDataError(
                f"narrative code {code!r} (from {raw!r}) is not <digits>_<digits>"
            )
    groups = sorted({code.split("_", 1)[0] for code in codes})
    unknown = set(groups) - _VALID_NARRATIVE_GROUPS
    if unknown:
        raise ClimateCheckDataError(
            f"narrative groups {sorted(unknown)} outside the CARDS 0-5 scheme "
            f"(from {raw!r})"
        )
    return codes, groups


def _download_test_parquet(revision: str | None) -> tuple[str, str]:
    """Fetch the test parquet only. Returns ``(local_path, revision)``."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    resolved = revision or api.dataset_info(HF_REPO).sha

    files = api.list_repo_files(HF_REPO, repo_type="dataset", revision=resolved)
    if _TEST_FILE not in files:
        raise ClimateCheckDataError(
            f"{_TEST_FILE!r} not found in {HF_REPO} at revision {resolved}; "
            f"repo contains {sorted(files)}. The dataset layout changed — stop and check."
        )

    logger.info("fetching %s from %s @ %s (train split not requested)",
                _TEST_FILE, HF_REPO, resolved)
    path = hf_hub_download(HF_REPO, _TEST_FILE, repo_type="dataset", revision=resolved)
    if _TRAIN_FILE in str(path):
        raise ClimateCheckDataError(
            f"refusing to proceed: resolved path {path!r} looks like the train split"
        )
    return path, resolved


def _check_columns(df: pd.DataFrame) -> None:
    """The released schema is exactly seven columns, in this order."""
    actual = tuple(df.columns)
    if actual != EXPECTED_COLUMNS:
        raise ClimateCheckDataError(
            f"column set changed: expected {EXPECTED_COLUMNS}, got {actual}"
        )


def _check_no_missing_values(df: pd.DataFrame) -> None:
    """No nulls anywhere, and no blank claim or abstract."""
    for col in ("claim", "abstract", "annotation", "narrative", "data_version"):
        n_null = int(df[col].isna().sum())
        if n_null:
            raise ClimateCheckDataError(f"{col!r} has {n_null} null values; expected 0")
    for col in ("claim", "abstract"):
        n_blank = int((df[col].astype(str).str.strip() == "").sum())
        if n_blank:
            raise ClimateCheckDataError(f"{col!r} has {n_blank} blank values; expected 0")


def _check_no_duplicate_pairs(df: pd.DataFrame) -> None:
    """One row is one claim-abstract pair; ``item_id`` depends on this being unique."""
    n_dupes = len(df) - df[["claim_id", "abstract_id"]].drop_duplicates().shape[0]
    if n_dupes:
        raise ClimateCheckDataError(
            f"{n_dupes} duplicate (claim_id, abstract_id) pairs; expected 0"
        )


def _check_annotation_literals(df: pd.DataFrame) -> None:
    """Exact string literals, checked against live data and never the paper's prose."""
    actual = set(df["annotation"].unique())
    if actual != set(ANNOTATION_TO_GOLD3):
        raise ClimateCheckDataError(
            f"`annotation` literals changed: expected {sorted(ANNOTATION_TO_GOLD3)}, "
            f"got {sorted(actual)}"
        )


def _check_row_count(df: pd.DataFrame) -> None:
    if len(df) != EXPECTED_ROWS:
        raise ClimateCheckDataError(
            f"row count changed: expected {EXPECTED_ROWS}, got {len(df)}. "
            f"The dataset changed — stop, do not adjust the assertion."
        )


def _check_label_counts(df: pd.DataFrame) -> None:
    counts = df["annotation"].value_counts().to_dict()
    for label, expected in EXPECTED_LABEL_COUNTS.items():
        actual = int(counts.get(label, 0))
        if actual != expected:
            raise ClimateCheckDataError(
                f"label count changed for {label!r}: expected {expected}, got {actual}. "
                f"The dataset changed — stop, do not adjust the assertion."
            )


def _check_claim_structure(df: pd.DataFrame) -> None:
    """Both claim counts are asserted, so drift in either direction fails loudly.

    The split has 176 distinct claim texts on only 172 ``claim_id``s, so the cluster is keyed
    on the text.
    """
    n_texts = int(df["claim"].nunique())
    if n_texts != EXPECTED_CLAIM_TEXTS:
        raise ClimateCheckDataError(
            f"distinct claim texts changed: expected {EXPECTED_CLAIM_TEXTS}, got {n_texts}"
        )
    n_ids = int(df["claim_id"].nunique())
    if n_ids != EXPECTED_CLAIM_IDS:
        raise ClimateCheckDataError(
            f"distinct claim_ids changed: expected {EXPECTED_CLAIM_IDS} "
            f"(4 ids carry two claim texts each), got {n_ids}"
        )
    if int(df.groupby("claim")["claim_id"].nunique().max()) != 1:
        raise ClimateCheckDataError(
            "a claim text maps to more than one claim_id; the clustering assumption "
            "no longer holds"
        )
    max_pairs = int(df.groupby(["claim_id", "claim"]).size().max())
    if max_pairs != EXPECTED_MAX_PAIRS_PER_CLUSTER:
        raise ClimateCheckDataError(
            f"max pairs per claim changed: expected {EXPECTED_MAX_PAIRS_PER_CLUSTER}, "
            f"got {max_pairs}"
        )


def _check_frame(df: pd.DataFrame) -> None:
    """Run every dataset-content assertion against the loaded frame.

    Ordered structural-first, so a shape problem is reported as a shape problem rather
    than surfacing as a confusing census-count mismatch downstream of it.
    """
    _check_columns(df)
    _check_no_missing_values(df)
    _check_no_duplicate_pairs(df)
    _check_annotation_literals(df)
    _check_row_count(df)
    _check_label_counts(df)
    _check_claim_structure(df)


def _cluster_index(df: pd.DataFrame) -> dict[tuple[int, str], int]:
    """Assign each (claim_id, claim text) a deterministic 0-based variant index.

    ``v`` is 0 for the 168 ``claim_id``s that carry a single text; the four collided
    ids get 0 and 1 in sorted-text order.
    """
    index: dict[tuple[int, str], int] = {}
    for claim_id, group in df.groupby("claim_id", sort=True):
        for variant, text in enumerate(sorted(group["claim"].unique())):
            index[(int(claim_id), text)] = variant
    return index


def load_climatecheck(
    *,
    with_text: bool = True,
    revision: str | None = None,
) -> list[Item]:
    """Load the ClimateCheck test split as item records.

    Args:
        with_text: when False, ``evidence`` / ``candidate`` / ``query`` are ``None``
            while the character counts are still computed from the real text. This is
            the committable form.
        revision: pin a specific HF revision. Defaults to the current one, which is
            logged and belongs in the run manifest.

    Returns:
        1,904 items, ordered by ``(claim_id, abstract_id)`` for reproducibility.

    Raises:
        ClimateCheckDataError: if the live data contradicts any protocol assertion.
    """
    path, resolved = _download_test_parquet(revision)
    df = pd.read_parquet(path)
    logger.info("loaded %d rows from %s @ %s", len(df), HF_REPO, resolved)

    _check_frame(df)

    df = df.sort_values(["claim_id", "abstract_id"], kind="stable").reset_index(drop=True)
    variants = _cluster_index(df)

    items: list[Item] = []
    for row in df.itertuples(index=False):
        gold_3class = ANNOTATION_TO_GOLD3[row.annotation]
        codes, groups = parse_narrative(row.narrative)
        variant = variants[(int(row.claim_id), row.claim)]

        item: Item = {
            "item_id": f"climatecheck:{SPLIT}:claim{int(row.claim_id):04d}"
                       f":abs{int(row.abstract_id):07d}",
            "benchmark": "climatecheck",
            "domain": "scientific",
            "task_type": "claim_verification",
            "cluster_id": f"climatecheck:claim{int(row.claim_id):04d}.{variant}",
            "evidence": row.abstract if with_text else None,
            # No question exists — the claim is the unit being judged. The
            # QUERY block is omitted from the prompt entirely rather than sent empty.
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
                "data_version": row.data_version,
            },
            "evidence_chars": len(row.abstract),
            "candidate_chars": len(row.claim),
            # Full census of the test split — no sampling, so no weighting.
            "sample_weight": 1.0,
        }
        validate_item(item)
        items.append(item)

    n_clusters = len({i["cluster_id"] for i in items})
    if n_clusters != EXPECTED_CLAIM_TEXTS:
        raise ClimateCheckDataError(
            f"built {n_clusters} clusters, expected {EXPECTED_CLAIM_TEXTS}"
        )
    n_ids = len({i["item_id"] for i in items})
    if n_ids != len(items):
        raise ClimateCheckDataError(
            f"item_id is not unique: {len(items)} items, {n_ids} distinct ids"
        )

    logger.info("emitted %d items over %d clusters", len(items), n_clusters)
    return items


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=3,
                        help="how many sample records to print")
    parser.add_argument("--no-text", action="store_true",
                        help="emit the committable form, with source text stripped")
    parser.add_argument("--revision", default=None, help="pin an HF dataset revision")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    items = load_climatecheck(with_text=not args.no_text, revision=args.revision)

    print(f"items      : {len(items)}")
    print(f"clusters   : {len({i['cluster_id'] for i in items})}")
    counts: dict[str, int] = {}
    for item in items:
        counts[item["gold_3class"]] = counts.get(item["gold_3class"], 0) + 1
    print(f"gold_3class: {counts}")
    print(f"gold_binary: 0={sum(1 for i in items if i['gold_binary'] == 0)} "
          f"1={sum(1 for i in items if i['gold_binary'] == 1)}")
    print()
    for item in items[: args.limit]:
        print(json.dumps(item, indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
