"""The unified item record.

`items.jsonl` is the contract. Both loaders emit exactly this record type, and
everything downstream of it is benchmark-agnostic. Benchmark-specific logic must not
leak past the loaders.

Two rules in here are load-bearing and are asserted rather than trusted:

* ``gold_binary`` is **derived, never loaded**: ``supported`` → 0, everything else → 1.
  1 = unsupported, 0 = grounded, everywhere, no exceptions.
* ``items.jsonl`` carries **no source text for either benchmark** (the licences differ:
  TRIVIA+ is CC BY-NC-ND). ``strip_text`` produces the committable
  form; ``src/hydrate.py`` puts the text back at call time.

There is one exception to the first rule, and only for a benchmark that gives two labels
(CAP: supported / not supported): a binary-only item carries ``gold_3class`` None and
``strata.gold_scheme == "binary_only"``, and its ``gold_binary`` is the benchmark's own label.
``validate_item`` accepts exactly that case and nothing looser; ``score.select_scope`` refuses
such an item, so a missing three-class label can never be read as one.
"""

from __future__ import annotations

from typing import Any, Final, Mapping, TypedDict

__all__ = [
    "GOLD_3CLASS",
    "GOLD_BINARY_GROUNDED",
    "GOLD_BINARY_UNSUPPORTED",
    "GOLD_SCHEME_BINARY_ONLY",
    "GOLD_SCHEME_FIELD",
    "TEXT_FIELDS",
    "Item",
    "ItemSchemaError",
    "derive_gold_binary",
    "is_binary_only",
    "strip_text",
    "validate_item",
]

#: The normalised three-class label space. No fourth option, no abstention.
GOLD_3CLASS: Final[tuple[str, str, str]] = ("supported", "contradicted", "not_mentioned")

GOLD_BINARY_GROUNDED: Final[int] = 0
GOLD_BINARY_UNSUPPORTED: Final[int] = 1

#: The binary-only marker: ``strata[GOLD_SCHEME_FIELD] == GOLD_SCHEME_BINARY_ONLY`` on
#: an item whose benchmark gives only supported / not supported (CAP). Such an item has
#: ``gold_3class`` None. Never add the marker to an item that has a three-class label, and
#: never turn a binary-only "not supported" into ``contradicted`` or ``not_mentioned``.
GOLD_SCHEME_FIELD: Final[str] = "gold_scheme"
GOLD_SCHEME_BINARY_ONLY: Final[str] = "binary_only"

#: Fields that carry source text and are therefore never committed.
TEXT_FIELDS: Final[tuple[str, str, str]] = ("evidence", "query", "candidate")

_REQUIRED_FIELDS: Final[tuple[str, ...]] = (
    "item_id",
    "benchmark",
    "domain",
    "task_type",
    "cluster_id",
    "evidence",
    "query",
    "candidate",
    "gold_3class",
    "gold_binary",
    "gold_label_source",
    "strata",
    "evidence_chars",
    "candidate_chars",
    "sample_weight",
)


class ItemSchemaError(ValueError):
    """Raised when a record does not satisfy the item-record contract."""


class Item(TypedDict):
    """One unit of work handed to the detector."""

    item_id: str
    benchmark: str
    domain: str
    task_type: str
    cluster_id: str
    evidence: str | None
    query: str | None
    candidate: str | None
    gold_3class: str  # None only on a binary-only item (`is_binary_only`)
    gold_binary: int
    gold_label_source: str
    strata: dict[str, Any]
    evidence_chars: int
    candidate_chars: int
    sample_weight: float


def derive_gold_binary(gold_3class: str) -> int:
    """Map the three-class gold label onto the binary one.

    ``supported`` → 0 (grounded); ``contradicted`` and ``not_mentioned`` → 1
    (unsupported). This is derived and never read from a dataset column.

    Raises:
        ItemSchemaError: if ``gold_3class`` is outside the normalised label space.
    """
    if gold_3class not in GOLD_3CLASS:
        raise ItemSchemaError(
            f"gold_3class must be one of {GOLD_3CLASS}, got {gold_3class!r}"
        )
    return GOLD_BINARY_GROUNDED if gold_3class == "supported" else GOLD_BINARY_UNSUPPORTED


def is_binary_only(item: Mapping[str, Any]) -> bool:
    """Does ``item`` carry the binary-only marker (``strata.gold_scheme == "binary_only"``)?

    Read-only and total: a record whose ``strata`` is missing or not a dict is not binary-only.
    """
    strata = item.get("strata")
    return isinstance(strata, dict) and strata.get(GOLD_SCHEME_FIELD) == GOLD_SCHEME_BINARY_ONLY


def validate_item(item: dict[str, Any]) -> None:
    """Fail loudly if ``item`` violates the item record type.

    Checks presence and type of every field, the label space, and (the one that
    matters) that ``gold_binary`` actually equals what ``gold_3class`` derives to.

    A binary-only item (``is_binary_only``) is the one record allowed a
    ``gold_3class`` of None; its ``gold_binary`` must then be 0 or 1. Exactly that case: the
    marker on an item with a three-class label is refused, and so is any other
    ``strata.gold_scheme`` value. Every other item is checked exactly as before.

    Raises:
        ItemSchemaError: on the first violation found.
    """
    missing = [f for f in _REQUIRED_FIELDS if f not in item]
    if missing:
        raise ItemSchemaError(f"item is missing required fields: {missing}")
    extra = set(item) - set(_REQUIRED_FIELDS)
    if extra:
        raise ItemSchemaError(f"item carries unexpected fields: {sorted(extra)}")

    binary_only = is_binary_only(item)
    for field in ("item_id", "benchmark", "domain", "task_type", "cluster_id",
                  "gold_3class", "gold_label_source"):
        if field == "gold_3class" and binary_only:
            continue  # checked below: it must be None
        if not isinstance(item[field], str) or not item[field]:
            raise ItemSchemaError(f"{field} must be a non-empty str, got {item[field]!r}")

    for field in TEXT_FIELDS:
        if item[field] is not None and not isinstance(item[field], str):
            raise ItemSchemaError(f"{field} must be str or None, got {type(item[field])}")

    if isinstance(item["strata"], dict) and GOLD_SCHEME_FIELD in item["strata"] and not binary_only:
        raise ItemSchemaError(
            f"strata.{GOLD_SCHEME_FIELD} may only be {GOLD_SCHEME_BINARY_ONLY!r}, "
            f"got {item['strata'][GOLD_SCHEME_FIELD]!r}"
        )

    if binary_only:
        if item["gold_3class"] is not None:
            raise ItemSchemaError(
                f"a binary-only item has no three-class label: gold_3class must be None, "
                f"got {item['gold_3class']!r}"
            )
        value = item["gold_binary"]
        if not isinstance(value, int) or isinstance(value, bool) or value not in (
                GOLD_BINARY_GROUNDED, GOLD_BINARY_UNSUPPORTED):
            raise ItemSchemaError(f"a binary-only item's gold_binary must be 0 or 1, got {value!r}")
    else:
        if item["gold_3class"] not in GOLD_3CLASS:
            raise ItemSchemaError(
                f"gold_3class must be one of {GOLD_3CLASS}, got {item['gold_3class']!r}"
            )

        expected = derive_gold_binary(item["gold_3class"])
        if item["gold_binary"] != expected:
            raise ItemSchemaError(
                f"gold_binary must be derived from gold_3class: "
                f"{item['gold_3class']!r} derives to {expected}, item says {item['gold_binary']!r}"
            )

    if not isinstance(item["strata"], dict):
        raise ItemSchemaError(f"strata must be a dict, got {type(item['strata'])}")

    for field in ("evidence_chars", "candidate_chars"):
        value = item[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ItemSchemaError(f"{field} must be a non-negative int, got {value!r}")

    if not isinstance(item["sample_weight"], (int, float)) or item["sample_weight"] <= 0:
        raise ItemSchemaError(
            f"sample_weight must be a positive number, got {item['sample_weight']!r}"
        )


def strip_text(item: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with source text removed, for writing to ``items.jsonl``.

    The character counts survive, so length strata and the ``excluded_context`` guard
    stay computable without redistributing a single row of either benchmark.
    """
    stripped = dict(item)
    for field in TEXT_FIELDS:
        stripped[field] = None
    return stripped
