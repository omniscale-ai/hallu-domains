"""TRIVIA+ loader, judged at **sentence level**.

Reads `data/triviaplus_dataset.parquet` and emits one standard item per *sentence* of a
model answer, labelled from ``sentence_level_majority_vote``. An earlier design loaded
whole responses; the sentence unit replaced it.

Four things in this file exist purely to stop a silent, unerroring wrong answer:

* ``_FORBIDDEN_COLUMNS`` are the four 15%-corrupted noisy *training* targets. They are
  populated on test rows too and nothing in the schema stops you reading them, so they
  are excluded from the ``columns=`` argument and never touched on disk.
* the live label literal is ``contradicts``, **not** ``contradicted`` as some
  documentation writes it. Matching the documented spelling returns zero rows without
  raising.
* ``source`` carries both ``msmarco`` and ``ms_marco`` for the same corpus, and CovidQA
  is spelled ``covid``. Both are normalised on load.
* hyphenated column names break ``df.query()``, so they are renamed on load.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.schema import Item, derive_gold_binary, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "TriviaPlusDataError",
    "DEFAULT_PARQUET",
    "load_triviaplus",
    "normalize_source",
    "strictest_label",
]

DEFAULT_PARQUET: Final[Path] = Path("data/triviaplus_dataset.parquet")

#: 15%-corrupted training targets. Never read: they are populated on test rows too.
_FORBIDDEN_COLUMNS: Final[tuple[str, ...]] = (
    "response_level_label_binary_15pct_noise_dissenting_label",
    "response_level_label_binary_15pct_noise_dissenting_workers",
    "response_level_label_binary_15pct_noise_random_flipping",
    "response_level_label_binary_ws_llm_aaj",
)

#: Everything we do read. Deliberately explicit rather than "all minus forbidden", so a
#: new noisy column appearing upstream is excluded by default rather than by luck.
_READ_COLUMNS: Final[tuple[str, ...]] = (
    "article", "question", "answer", "answer_sentence_list", "source", "split",
    "model", "response-level-word-labels", "response_level_label",
    "response_level_label_binary", "sentence_level_majority_vote",
)

#: Verified against live data on 2026-08-01. `contradicts`, not `contradicted`.
SENTENCE_LABEL_TO_GOLD3: Final[dict[str, str]] = {
    "supports": "supported",
    "contradicts": "contradicted",
    "not-mentioned": "not_mentioned",
    # Sentence-level only. TRIVIA+'s own strictest-label rule folds it into faithful,
    # and the detector's prompt instructs it to treat such additions as supported,
    # so `supported` is the coherent gold. Flagged in strata so it stays separable.
    "supplementary": "supported",
}

#: Strictest-label precedence. Higher wins.
_STRICTNESS: Final[dict[str, int]] = {
    "supplementary": 0, "supports": 1, "not-mentioned": 2, "contradicts": 3,
}
#: Strictest rank -> `response_level_label` integer encoding (-1 = not-mentioned).
_RANK_TO_RESPONSE_LABEL: Final[dict[int, int]] = {0: 0, 1: 0, 2: -1, 3: 1}

# --- assertions -------------------------------------------------------------------
EXPECTED_ROWS: Final[int] = 3224
EXPECTED_SPLIT_SIZES: Final[dict[str, int]] = {"train": 2263, "valid": 316, "test": 645}
EXPECTED_SOURCE_COUNTS: Final[dict[str, int]] = {
    "drop": 1339, "nq": 674, "msmarco": 521, "trivia": 309, "ms_marco": 242, "covid": 139,
}
EXPECTED_NORMALIZED_SOURCE_COUNTS: Final[dict[str, int]] = {
    "drop": 1339, "msmarco": 763, "nq": 674, "trivia": 309, "covid": 139,
}
EXPECTED_GENERATORS: Final[dict[str, int]] = {
    "mixtral_8x7b": 1686, "claude": 1006, "gemma": 532,
}
EXPECTED_SENTENCE_LABEL_COUNTS: Final[dict[str, int]] = {
    "supports": 2362, "contradicts": 1016, "not-mentioned": 151, "supplementary": 29,
}
EXPECTED_SENTENCES: Final[int] = 3558
EXPECTED_RESPONSE_LABEL_COUNTS: Final[dict[int, int]] = {-1: 139, 0: 2101, 1: 984}

#: The 10 responses whose sentence labels and response label disagree on the 3-class
#: distinction — a genuine internal inconsistency in TRIVIA+, not an aggregation bug.
#: Asserted by id so drift surfaces while the discrepancy stays visible.
KNOWN_3CLASS_DISAGREEMENTS: Final[frozenset[int]] = frozenset(
    {11, 30, 72, 86, 108, 152, 248, 472, 680, 2582}
)

#: Length bands matching the paper's own stratification.
_LEN_BANDS: Final[tuple[tuple[str, int, float], ...]] = (
    ("short_lt1k", 0, 1000),
    ("medium_1k_5k", 1000, 5000),
    ("long_gt5k", 5000, float("inf")),
)

#: 1M-token context window at a conservative 2 chars/token floor. Expected to
#: fire zero times; kept as an assertion.
_MAX_CONTEXT_CHARS: Final[int] = 2_000_000

_SOURCE_NORMALIZE_RE: Final[re.Pattern[str]] = re.compile(r"[_\-\s]+")


class TriviaPlusDataError(RuntimeError):
    """The live parquet does not match what the protocol asserts about it."""


def normalize_source(raw: str) -> str:
    """Fold ``source`` onto a canonical key.

    ``msmarco`` and ``ms_marco`` are the same corpus split across two spellings (521 +
    242 rows); without this every per-domain groupby is wrong.
    """
    return _SOURCE_NORMALIZE_RE.sub("", raw.strip().lower())


def strictest_label(sentence_labels: list[str]) -> int:
    """Aggregate sentence labels to the response-level integer encoding.

    Strictest-label rule: ``contradicts`` > ``not-mentioned`` > ``supports`` >=
    ``supplementary``, and ``supplementary`` folds into faithful.

    Returns:
        ``1`` contradicted, ``-1`` not-mentioned, ``0`` faithful — matching
        ``response_level_label``'s own encoding.
    """
    known = [label for label in sentence_labels if label in _STRICTNESS]
    if not known:
        raise TriviaPlusDataError(
            f"no recognised sentence label in {sentence_labels!r}"
        )
    return _RANK_TO_RESPONSE_LABEL[max(_STRICTNESS[label] for label in known)]


def _len_band(n_chars: int) -> str:
    for name, lo, hi in _LEN_BANDS:
        if lo <= n_chars < hi:
            return name
    raise TriviaPlusDataError(f"no length band for {n_chars} chars")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename hyphenated columns; ``df.query()`` cannot parse them."""
    renames = {c: c.replace("-", "_") for c in df.columns if "-" in c}
    if renames:
        logger.debug("renaming hyphenated columns: %s", renames)
    return df.rename(columns=renames)


def _read_parquet(path: Path) -> pd.DataFrame:
    """Read only the clean columns, and prove the noisy ones were not read."""
    import pyarrow.parquet as pq

    if not path.exists():
        raise TriviaPlusDataError(
            f"{path} not found. Fetch triviaplus_dataset.parquet from "
            f"github.com/amazon-science/hallucination-benchmark-trivialplus and place "
            f"it there (the directory is gitignored — TRIVIA+ is CC BY-NC-ND)."
        )

    on_disk = set(pq.ParquetFile(path).schema_arrow.names)
    missing = set(_READ_COLUMNS) - on_disk
    if missing:
        raise TriviaPlusDataError(f"parquet is missing expected columns: {sorted(missing)}")
    unexpected_noisy = {
        c for c in on_disk
        if ("noise" in c or "ws_llm" in c) and c not in _FORBIDDEN_COLUMNS
    }
    if unexpected_noisy:
        raise TriviaPlusDataError(
            f"unrecognised noisy-looking columns {sorted(unexpected_noisy)}; refusing to "
            f"proceed until they are classified — they may be corrupted training targets"
        )

    df = pd.read_parquet(path, columns=list(_READ_COLUMNS))
    leaked = [c for c in _FORBIDDEN_COLUMNS if c in df.columns]
    if leaked:
        raise TriviaPlusDataError(f"noisy label columns leaked into the frame: {leaked}")

    # `__index_level_0__` is pandas' saved index, not a column. It is the stable
    # response id and becomes cluster_id.
    response_ids = df.index.to_numpy()
    df = df.reset_index(drop=True)
    df["response_id"] = response_ids
    return _normalize_columns(df)


def _check_frame(df: pd.DataFrame) -> None:
    if len(df) != EXPECTED_ROWS:
        raise TriviaPlusDataError(
            f"row count changed: expected {EXPECTED_ROWS}, got {len(df)}"
        )
    _check_response_ids(df)
    _check_splits(df)
    _check_sources(df)
    _check_generators(df)
    _check_response_labels(df)
    _check_sentence_lists(df)
    _check_sentence_labels(df)
    _check_context_length(df)


def _check_response_ids(df: pd.DataFrame) -> None:
    ids = df["response_id"]
    if ids.nunique() != len(df):
        raise TriviaPlusDataError(
            f"response_id is not unique: {len(df)} rows, {ids.nunique()} distinct"
        )
    if sorted(ids.tolist()) != list(range(len(df))):
        raise TriviaPlusDataError("response_id is not a contiguous 0..N-1 range")


def _check_splits(df: pd.DataFrame) -> None:
    actual = df["split"].value_counts().to_dict()
    if actual != EXPECTED_SPLIT_SIZES:
        raise TriviaPlusDataError(
            f"split sizes changed: expected {EXPECTED_SPLIT_SIZES}, got {actual}"
        )


def _check_sources(df: pd.DataFrame) -> None:
    actual = {str(k): int(v) for k, v in df["source"].value_counts().items()}
    if actual != EXPECTED_SOURCE_COUNTS:
        raise TriviaPlusDataError(
            f"`source` values changed: expected {EXPECTED_SOURCE_COUNTS}, got {actual}"
        )
    normalized = Counter(normalize_source(s) for s in df["source"])
    if dict(normalized) != EXPECTED_NORMALIZED_SOURCE_COUNTS:
        raise TriviaPlusDataError(
            f"normalised `source` counts changed: "
            f"expected {EXPECTED_NORMALIZED_SOURCE_COUNTS}, got {dict(normalized)}"
        )


def _check_generators(df: pd.DataFrame) -> None:
    actual = {str(k): int(v) for k, v in df["model"].value_counts().items()}
    if actual != EXPECTED_GENERATORS:
        raise TriviaPlusDataError(
            f"generator counts changed: expected {EXPECTED_GENERATORS}, got {actual}"
        )


def _check_response_labels(df: pd.DataFrame) -> None:
    actual = {int(k): int(v) for k, v in df["response_level_label"].value_counts().items()}
    if actual != EXPECTED_RESPONSE_LABEL_COUNTS:
        raise TriviaPlusDataError(
            f"`response_level_label` changed: expected {EXPECTED_RESPONSE_LABEL_COUNTS}, "
            f"got {actual}"
        )
    if -1 not in actual:
        raise TriviaPlusDataError("`response_level_label` no longer uses -1 for not-mentioned")
    derived = df["response_level_label"].map(lambda v: 0 if v == 0 else 1)
    n_bad = int((derived != df["response_level_label_binary"]).sum())
    if n_bad:
        raise TriviaPlusDataError(
            f"{n_bad} rows where response_level_label_binary disagrees with "
            f"response_level_label"
        )


def _check_sentence_lists(df: pd.DataFrame) -> None:
    """The build-blocking question for the sentence unit: is the vote column fully populated?"""
    n_sent = df["answer_sentence_list"].map(len)
    n_vote = df["sentence_level_majority_vote"].map(len)
    n_mismatch = int((n_sent != n_vote).sum())
    if n_mismatch:
        raise TriviaPlusDataError(
            f"{n_mismatch} rows ({n_mismatch/len(df):.2%}) where len(answer_sentence_list) "
            f"!= len(sentence_level_majority_vote). This is build-blocking: the "
            f"explode step would silently discard sentences. Stop and report."
        )
    if int(n_sent.sum()) != EXPECTED_SENTENCES:
        raise TriviaPlusDataError(
            f"total sentences changed: expected {EXPECTED_SENTENCES}, got {int(n_sent.sum())}"
        )
    if int(n_sent.min()) < 1:
        raise TriviaPlusDataError("a response has zero sentences")


def _check_sentence_labels(df: pd.DataFrame) -> None:
    counts = Counter(
        label for votes in df["sentence_level_majority_vote"] for label in votes
    )
    if set(counts) != set(SENTENCE_LABEL_TO_GOLD3):
        raise TriviaPlusDataError(
            f"sentence label literals changed: expected "
            f"{sorted(SENTENCE_LABEL_TO_GOLD3)}, got {sorted(counts)}. Note the live "
            f"literal is 'contradicts', not the documented 'contradicted'."
        )
    if dict(counts) != EXPECTED_SENTENCE_LABEL_COUNTS:
        raise TriviaPlusDataError(
            f"sentence label counts changed: expected {EXPECTED_SENTENCE_LABEL_COUNTS}, "
            f"got {dict(counts)}"
        )
    _check_strictest_aggregation(df)


def _check_strictest_aggregation(df: pd.DataFrame) -> None:
    """The label-aggregation integrity check, restated at the sentence unit.

    Binary must be exact. The 3-class comparison has exactly ten known exceptions where
    TRIVIA+'s two gold columns disagree with each other; they are asserted by id.
    """
    derived = df["sentence_level_majority_vote"].map(strictest_label)

    derived_binary = derived.map(lambda v: 0 if v == 0 else 1)
    n_bad = int((derived_binary != df["response_level_label_binary"]).sum())
    if n_bad:
        raise TriviaPlusDataError(
            f"strictest-label aggregation disagrees with response_level_label_binary on "
            f"{n_bad} rows; expected 0 (exact). The label mapping is wrong."
        )

    disagreeing = set(df.loc[derived != df["response_level_label"], "response_id"].tolist())
    if disagreeing != set(KNOWN_3CLASS_DISAGREEMENTS):
        added = sorted(disagreeing - KNOWN_3CLASS_DISAGREEMENTS)
        removed = sorted(KNOWN_3CLASS_DISAGREEMENTS - disagreeing)
        raise TriviaPlusDataError(
            f"the set of 3-class sentence/response disagreements changed "
            f"(new: {added}, gone: {removed}). Expected exactly "
            f"{sorted(KNOWN_3CLASS_DISAGREEMENTS)}."
        )


def _check_context_length(df: pd.DataFrame) -> None:
    """Keep the guard, expect it to fire zero times against a 1M-token window."""
    too_long = df[df["article"].str.len() > _MAX_CONTEXT_CHARS]
    if len(too_long):
        raise TriviaPlusDataError(
            f"{len(too_long)} articles exceed {_MAX_CONTEXT_CHARS} chars. Do not "
            f"truncate — assert and report. response_ids: "
            f"{too_long['response_id'].tolist()[:20]}"
        )


def load_triviaplus(
    *,
    with_text: bool = True,
    path: Path | str = DEFAULT_PARQUET,
    splits: tuple[str, ...] | None = None,
    exclude_covidqa: bool = False,
    drop_supplementary: bool = False,
) -> list[Item]:
    """Load TRIVIA+ as item records, one per answer sentence.

    All assertions run against the **full** parquet before any filtering, so a census
    check is never weakened by a caller's subset.

    Args:
        with_text: when False, ``evidence`` / ``query`` / ``candidate`` are ``None``
            while character counts stay computed. TRIVIA+ is CC BY-NC-ND — this is the
            only form that may ever be committed.
        path: parquet location.
        splits: restrict to these splits after validation. ``None`` pools all three,
            which the pilot requires to reach the ``not-mentioned`` target at all.
        exclude_covidqa: drop the ``covid`` slice (the only biomedical source).
        drop_supplementary: drop sentences labelled ``supplementary``.

    Returns:
        3,558 items unfiltered, ordered by ``(response_id, sentence_idx)``.
    """
    path = Path(path)
    df = _read_parquet(path)
    logger.info("loaded %d responses from %s", len(df), path)
    _check_frame(df)

    if splits is not None:
        unknown = set(splits) - set(EXPECTED_SPLIT_SIZES)
        if unknown:
            raise TriviaPlusDataError(f"unknown split(s): {sorted(unknown)}")
        df = df[df["split"].isin(splits)]
    df = df.sort_values("response_id", kind="stable")

    items: list[Item] = []
    for row in df.itertuples(index=False):
        src_norm = normalize_source(row.source)
        if exclude_covidqa and src_norm == "covid":
            continue

        article_chars = len(row.article)
        band = _len_band(article_chars)
        n_sentences = len(row.answer_sentence_list)

        for idx, (sentence, raw_label) in enumerate(
            zip(row.answer_sentence_list, row.sentence_level_majority_vote, strict=True)
        ):
            if raw_label not in SENTENCE_LABEL_TO_GOLD3:
                raise TriviaPlusDataError(
                    f"unrecognised sentence label {raw_label!r} on response "
                    f"{row.response_id} sentence {idx}"
                )
            if drop_supplementary and raw_label == "supplementary":
                continue

            gold_3class = SENTENCE_LABEL_TO_GOLD3[raw_label]
            item: Item = {
                "item_id": f"triviaplus:{row.split}:resp{int(row.response_id):04d}"
                           f":sent{idx:02d}",
                "benchmark": "triviaplus",
                # CovidQA is the only biomedical slice and is C1's treatment arm; the
                # rest is the general-domain side of C2. Kept separable.
                "domain": "biomedical" if src_norm == "covid" else "general",
                "task_type": "rag_qa_faithfulness",
                # Sentences of one response share an article and are not
                # independent, so the response is the resampling unit.
                "cluster_id": f"triviaplus:resp{int(row.response_id):04d}",
                "evidence": row.article if with_text else None,
                "query": row.question if with_text else None,
                "candidate": sentence if with_text else None,
                "gold_3class": gold_3class,
                "gold_binary": derive_gold_binary(gold_3class),
                "gold_label_source":
                    f"field=sentence_level_majority_vote[{idx}] value={raw_label!r}",
                "strata": {
                    "src": src_norm,
                    "src_raw": row.source,
                    "generator": row.model,
                    "len_band": band,
                    "split": row.split,
                    "sentence_idx": idx,
                    "n_sentences_in_response": n_sentences,
                    "sentence_label_raw": raw_label,
                    # supplementary maps to `supported`; flagged so it stays separable
                    # in S3 and can be excluded by the pilot.
                    "is_supplementary": raw_label == "supplementary",
                },
                "evidence_chars": article_chars,
                "candidate_chars": len(sentence),
                "sample_weight": 1.0,
            }
            validate_item(item)
            items.append(item)

    if splits is None and not exclude_covidqa and not drop_supplementary:
        if len(items) != EXPECTED_SENTENCES:
            raise TriviaPlusDataError(
                f"emitted {len(items)} items, expected {EXPECTED_SENTENCES}"
            )
    if len({i["item_id"] for i in items}) != len(items):
        raise TriviaPlusDataError("item_id is not unique")

    logger.info("emitted %d items over %d clusters",
                len(items), len({i["cluster_id"] for i in items}))
    return items


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--path", default=str(DEFAULT_PARQUET))
    parser.add_argument("--exclude-covidqa", action="store_true")
    parser.add_argument("--drop-supplementary", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    items = load_triviaplus(
        with_text=not args.no_text,
        path=args.path,
        exclude_covidqa=args.exclude_covidqa,
        drop_supplementary=args.drop_supplementary,
    )

    print(f"items      : {len(items)}")
    print(f"clusters   : {len({i['cluster_id'] for i in items})}")
    print(f"gold_3class: {dict(Counter(i['gold_3class'] for i in items))}")
    print(f"gold_binary: {dict(Counter(i['gold_binary'] for i in items))}")
    print(f"src        : {dict(Counter(i['strata']['src'] for i in items))}")
    print(f"len_band   : {dict(Counter(i['strata']['len_band'] for i in items))}")
    print()
    for item in items[: args.limit]:
        shown: dict[str, Any] = dict(item)
        for field in ("evidence", "query", "candidate"):
            value = shown[field]
            if isinstance(value, str) and len(value) > 200:
                shown[field] = value[:200] + f"  ... [{len(value)} chars total]"
        print(json.dumps(shown, indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
