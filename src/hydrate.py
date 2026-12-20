"""Re-attach source text to item records at call time.

The committed item files carry item ids, labels, strata and character counts for both
benchmarks and **source text for neither**. That is what makes the repository
redistributable: TRIVIA+ is CC BY-NC-ND, so NoDerivatives bars publishing any filtered
subset or cleaned variant of its rows, and NonCommercial governs use as well as
redistribution. ClimateCheck is MIT and could in principle be committed, but the
same policy is applied to both — one rule is harder to get wrong than two.

This module puts the text back by re-deriving it from the original sources through the
loaders, so there is exactly one implementation of "what does this item_id mean".

Hydration doubles as an integrity check: the recorded ``evidence_chars`` and
``candidate_chars`` must match the re-attached text, which detects a stale item file
against a changed upstream dataset.

One exception, CAP: its evidence is the paper's markdown (``src.loaders.cap_markdown``,
pictures linked in place), not the provisional ``pdftotext`` main text its loader holds. A CAP
row's ``evidence_chars`` is the markdown's length (``cap_markdown.markdown_length``: picture
links removed, whitespace runs counted once), so it is compared with that, not with ``len``; the
markdown is also pinned by its own digest, and a paper whose markdown is missing or empty stops the
hydration (no document, no call).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Final

from src.artifacts import read_items
from src.loaders.climatecheck import load_climatecheck
from src.loaders.climatecheck_train2025 import (
    TRAIN2025_ID_PREFIX,
    load_climatecheck_train2025,
)
from src.loaders.climatecheck_train2026 import (
    TRAIN2026_ID_PREFIX,
    load_climatecheck_train2026,
)
from src.loaders import cap_markdown
from src.loaders.cap_english import ID_PREFIX as CAP_ID_PREFIX
from src.loaders.cap_english import load_cap_english, load_release_records
from src.loaders.msumbench import ID_PREFIX as MSUMBENCH_ID_PREFIX
from src.loaders.msumbench import load_msumbench
from src.loaders.triviaplus import DEFAULT_PARQUET, load_triviaplus
from src.schema import TEXT_FIELDS, Item, is_binary_only

logger = logging.getLogger(__name__)

__all__ = ["HydrationError", "hydrate", "hydrate_file"]


class HydrationError(RuntimeError):
    """An item could not be traced back to a source row, or the source has drifted."""


_LOADERS: Final[dict[str, Callable[..., list[Item]]]] = {
    "climatecheck": load_climatecheck,
    "triviaplus": load_triviaplus,
    # The medical (PubMed) claims of MSumBench, namespace `msumbench:pubmed:`.
    "msumbench": load_msumbench,
    # CAP English, namespace `cap:`. Its items are binary-only. Hydration reads the pinned
    # release alone (`load_release_records`: the question, the answer and the labels, no paper
    # text); the evidence is the paper's markdown (`_cap_markdown_text`), never the loader's
    # provisional pdftotext main text, so the pdftotext extraction is not needed here.
    "cap": load_cap_english,
}


def _cap_markdown_text(paper: str) -> str:
    """The document a CAP answer is checked against: its paper's markdown, pictures
    linked in place (``src.media`` turns each link into the picture when a request is sent).
    One function, so a test can stand in for the folder."""
    return cap_markdown.load_paper(paper).text

#: The benchmarks whose items are binary-only: `gold_3class` None, `gold_binary` the
#: benchmark's own label, `strata.gold_scheme` "binary_only". Every other benchmark has three.
_BINARY_ONLY_BENCHMARKS: Final[frozenset[str]] = frozenset({"cap"})

#: The exposure-probe namespaces (the train split's 2025 and 2026 portions): benchmark "climatecheck", but hydrated from
#: the train split's own loaders, never from the test loader.
_TRAIN_LOADERS: Final[dict[str, tuple[str, Callable[..., list[Item]]]]] = {
    TRAIN2025_ID_PREFIX: ("the 2025 exposure probe", load_climatecheck_train2025),
    TRAIN2026_ID_PREFIX: ("the 2026 exposure probe", load_climatecheck_train2026),
}


def _source_index(benchmark: str, *, triviaplus_path: Path | str) -> dict[str, Item]:
    """Build an ``item_id -> fully-texted item`` index for one benchmark."""
    if benchmark not in _LOADERS:
        raise HydrationError(
            f"unknown benchmark {benchmark!r}; expected one of {sorted(_LOADERS)}"
        )
    logger.info("loading %s source rows for hydration", benchmark)
    if benchmark == "triviaplus":
        rows = load_triviaplus(with_text=True, path=triviaplus_path)
    elif benchmark == "msumbench":
        rows = load_msumbench(with_text=True)
    elif benchmark == "cap":
        rows = load_release_records()
    else:
        rows = load_climatecheck(with_text=True)
    return {row["item_id"]: row for row in rows}


def hydrate(
    items: list[dict[str, Any]],
    *,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
    strict_chars: bool = True,
) -> list[Item]:
    """Return ``items`` with ``evidence`` / ``query`` / ``candidate`` re-attached.

    Only the benchmarks actually present are loaded, so hydrating a ClimateCheck-only
    file never touches the TRIVIA+ parquet.

    Args:
        items: records as read from a committed item file (text fields ``None``).
        triviaplus_path: parquet location.
        strict_chars: verify the recorded character counts against the re-attached
            text. Leave on — it is the check that catches a stale item file.

    Raises:
        HydrationError: on an unknown item id, or on a character-count mismatch.
    """
    # Exposure-probe items share benchmark "climatecheck" but live in their
    # own train2025 / train2026 namespaces and hydrate from their own loaders. Splitting
    # on the item_id prefix keeps the test-split path exactly as it was: a file with no
    # probe items never touches the train split, and a probe-only file never loads test.
    # MSumBench has a benchmark value of its own, so it routes by `benchmark` like the
    # test split and TRIVIA+. Its namespace and that value must agree, or an id from one
    # source would be looked up in another's index.
    mismatched = [i["item_id"] for i in items
                  if (i["benchmark"] == "msumbench") != i["item_id"].startswith(MSUMBENCH_ID_PREFIX)]
    if mismatched:
        raise HydrationError(
            f"{len(mismatched)} item(s) whose benchmark and {MSUMBENCH_ID_PREFIX!r} namespace "
            f"disagree; first few: {mismatched[:5]}"
        )
    # The same for CAP's `cap:` namespace — and a CAP item must be binary-only, while an
    # item without a three-class label must be a binary-only item of a benchmark that has two.
    mismatched = [i["item_id"] for i in items
                  if (i["benchmark"] == "cap") != i["item_id"].startswith(CAP_ID_PREFIX)]
    if mismatched:
        raise HydrationError(
            f"{len(mismatched)} item(s) whose benchmark and {CAP_ID_PREFIX!r} namespace "
            f"disagree; first few: {mismatched[:5]}"
        )
    unlabelled = [i["item_id"] for i in items
                  if (i["benchmark"] in _BINARY_ONLY_BENCHMARKS) != is_binary_only(i)
                  or (i["gold_3class"] is None) != is_binary_only(i)]
    if unlabelled:
        raise HydrationError(
            f"{len(unlabelled)} item(s) where the benchmark, the binary-only marker "
            f"(strata.gold_scheme) and a missing gold_3class do not agree; first few: "
            f"{unlabelled[:5]}. A CAP item must be marked binary-only, and only such an item may "
            f"lack a three-class label."
        )
    probe_prefixes = [p for p in _TRAIN_LOADERS
                      if any(i["item_id"].startswith(p) for i in items)]
    rest = [i for i in items
            if not i["item_id"].startswith(tuple(_TRAIN_LOADERS))]

    benchmarks = sorted({item["benchmark"] for item in rest})
    indexes = {
        benchmark: _source_index(benchmark, triviaplus_path=triviaplus_path)
        for benchmark in benchmarks
    }
    for prefix in probe_prefixes:
        deviation, loader = _TRAIN_LOADERS[prefix]
        logger.info("loading %s rows for hydration (%s)", prefix.rstrip(":"), deviation)
        indexes.setdefault("climatecheck", {}).update(
            {row["item_id"]: row for row in loader(with_text=True)}
        )

    hydrated: list[Item] = []
    mismatches: list[str] = []
    for item in items:
        source = indexes[item["benchmark"]].get(item["item_id"])
        if source is None:
            raise HydrationError(
                f"item_id {item['item_id']!r} is not present in the current "
                f"{item['benchmark']} source. The item file and the upstream dataset "
                f"have diverged — do not proceed."
            )

        filled = dict(item)
        for field in TEXT_FIELDS:
            filled[field] = source[field]

        cap_item = item["benchmark"] == "cap"
        if strict_chars:
            for field, count_field in (("evidence", "evidence_chars"),
                                       ("candidate", "candidate_chars")):
                if cap_item and field == "evidence":
                    continue  # measured on the markdown, below
                text = filled[field]
                if text is None:
                    continue
                if len(text) != item[count_field]:
                    mismatches.append(
                        f"{item['item_id']}: {count_field} recorded "
                        f"{item[count_field]}, source text is {len(text)}"
                    )

        # Gold labels are never re-derived from the source here; the frozen item file is
        # authoritative for those. But if they disagree, something is badly wrong.
        if source["gold_3class"] != item["gold_3class"]:
            raise HydrationError(
                f"{item['item_id']}: gold_3class in the item file is "
                f"{item['gold_3class']!r} but the source now says "
                f"{source['gold_3class']!r}. The dataset changed under a frozen item file."
            )
        # On a binary-only item gold_3class is None on both sides, so the check above
        # says nothing; its only gold label is gold_binary.
        if is_binary_only(item) and source["gold_binary"] != item["gold_binary"]:
            raise HydrationError(
                f"{item['item_id']}: gold_binary in the item file is {item['gold_binary']!r} "
                f"but the source now says {source['gold_binary']!r}. The dataset changed under "
                f"a frozen item file."
            )
        # CAP's evidence is its paper's markdown, pinned by its own digest; a missing or empty
        # paper stops here. `evidence_chars` is the markdown's length (picture links out,
        # whitespace runs once), the length the draw banded it by, and must equal it.
        if cap_item:
            paper = item["strata"].get("paper")
            if not paper or source["strata"].get("paper") != paper:
                raise HydrationError(
                    f"{item['item_id']}: its paper {paper!r} is not the release's "
                    f"{source['strata'].get('paper')!r} — refusing to attach another paper's text")
            try:
                filled["evidence"] = _cap_markdown_text(paper)
            except cap_markdown.CapMarkdownError as exc:
                raise HydrationError(f"{item['item_id']}: {exc}") from exc
            if not (filled["evidence"] or "").strip():
                raise HydrationError(f"{item['item_id']}: its paper {paper} has an empty markdown — "
                                     "no document, no call")
            got = cap_markdown.markdown_length(filled["evidence"])
            if strict_chars and got != item["evidence_chars"]:
                mismatches.append(f"{item['item_id']}: evidence_chars recorded {item['evidence_chars']}, "
                                  f"its paper's markdown is {got} long")

        hydrated.append(filled)  # type: ignore[arg-type]

    if mismatches:
        raise HydrationError(
            f"{len(mismatches)} character-count mismatch(es) between the item file and "
            f"the live source; first few:\n  " + "\n  ".join(mismatches[:5])
        )

    sources = benchmarks + [p.rstrip(":") for p in probe_prefixes]
    logger.info("hydrated %d items across %s", len(hydrated), sources)
    return hydrated


def hydrate_file(
    path: Path | str,
    *,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
) -> list[Item]:
    """Read a committed item file and return it hydrated."""
    return hydrate(read_items(Path(path)), triviaplus_path=triviaplus_path)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--triviaplus-path", default=str(DEFAULT_PARQUET))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    items = hydrate_file(args.items, triviaplus_path=args.triviaplus_path)
    print(f"hydrated {len(items)} items from {args.items}")
    by_benchmark: dict[str, int] = {}
    for item in items:
        by_benchmark[item["benchmark"]] = by_benchmark.get(item["benchmark"], 0) + 1
    print(f"per benchmark: {by_benchmark}")
    print()
    seen: set[str] = set()
    for item in items:
        if item["benchmark"] in seen or args.limit <= 0:
            continue
        seen.add(item["benchmark"])
        shown = dict(item)
        for field in TEXT_FIELDS:
            value = shown[field]
            if isinstance(value, str) and len(value) > 180:
                shown[field] = value[:180] + f"  ... [{len(value)} chars total]"
        print(json.dumps(shown, indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
