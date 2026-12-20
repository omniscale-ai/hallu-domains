"""The frozen item file for the full run.

| Benchmark | Take |
|---|---|
| ClimateCheck | **all 1,904 test pairs** — a full census, no sampling, no weighting |
| TRIVIA+ | all test responses + all CovidQA responses corpus-wide + a length-matched general control set, **deduplicated by row id** |

**`items.jsonl` is written once and hashed. Regenerating it invalidates every cached
response and every result already produced.** The writer refuses to overwrite an
existing file unless ``--force`` is passed.

**The planned TRIVIA+ counts (645 / 139 / 139) are response-level.** The judged
unit is a sentence, so those counts select *responses*, which then explode
into more items than responses. Selection stays at the response level for a second
reason: the length matching in C1 is on ``len(article)``, which is a property of the
response, not of a sentence. The exact emitted counts are recorded here and belong in
the run manifest.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.artifacts import sidecar_path, write_items, write_sha256
from src.loaders.climatecheck import load_climatecheck
from src.loaders.triviaplus import DEFAULT_PARQUET, load_triviaplus
from src.schema import Item, strip_text, validate_item

logger = logging.getLogger(__name__)

__all__ = ["SEED", "build_items", "length_matched_controls"]

SEED: Final[int] = 20260731
ITEMS_PATH: Final[Path] = Path("items/items.jsonl")

#: C1's control pool: everything general-domain. CovidQA is the treatment arm.
_CONTROL_SOURCES: Final[frozenset[str]] = frozenset({"drop", "msmarco", "nq", "trivia"})
_N_DECILES: Final[int] = 10


def length_matched_controls(
    treatment: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    *,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Draw a general-domain control set matching CovidQA's ``len(article)`` histogram.

    The control rule: "bin general-slice items by ``len(article)`` into the same deciles as the
    CovidQA items, sample without replacement to match the decile histogram,
    seed = 20260731."

    Length matching is not optional decoration: TRIVIA+'s own results show every
    detector losing 0.09-0.23 F1 from short to long contexts, so an unmatched control
    would measure length, not domain.

    Args:
        treatment: CovidQA responses, each with ``evidence_chars``.
        pool: candidate general-domain responses.

    Returns:
        ``(controls, diagnostics)``. On a shortfall in a decile the deficit is
        reported, never padded and never filled from an adjacent bin.
    """
    if not treatment:
        raise ValueError("treatment set is empty")

    lengths = np.array([r["evidence_chars"] for r in treatment], dtype=float)
    # Interior decile edges; outer bins are open so nothing falls outside.
    edges = np.quantile(lengths, np.linspace(0, 1, _N_DECILES + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)

    def bin_of(n_chars: int) -> int:
        return int(np.searchsorted(edges, n_chars, side="right") - 1)

    wanted = Counter(bin_of(r["evidence_chars"]) for r in treatment)
    available: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in pool:
        available[bin_of(record["evidence_chars"])].append(record)

    rng = random.Random(seed)
    controls: list[dict[str, Any]] = []
    shortfalls: dict[int, dict[str, int]] = {}
    for index in sorted(wanted):
        need = wanted[index]
        candidates = sorted(available.get(index, []), key=lambda r: r["cluster_id"])
        if len(candidates) < need:
            shortfalls[index] = {"wanted": need, "available": len(candidates)}
            controls.extend(candidates)
        else:
            controls.extend(rng.sample(candidates, need))

    diagnostics = {
        "decile_edges": [float(e) for e in edges],
        "wanted_per_bin": dict(sorted(wanted.items())),
        "drawn_per_bin": dict(sorted(Counter(
            bin_of(r["evidence_chars"]) for r in controls
        ).items())),
        "shortfalls": shortfalls,
        "n_treatment": len(treatment),
        "n_controls": len(controls),
        "treatment_median_chars": float(np.median(lengths)),
        "control_median_chars": float(np.median(
            [r["evidence_chars"] for r in controls]
        )) if controls else float("nan"),
    }
    if shortfalls:
        logger.warning(
            "length matching fell short in %d decile(s): %s — took everything "
            "available, did not pad and did not borrow from adjacent bins",
            len(shortfalls), shortfalls,
        )
    return controls, diagnostics


def _response_view(items: list[Item]) -> list[dict[str, Any]]:
    """Collapse sentence items to one record per response, for response-level selection."""
    by_cluster: dict[str, dict[str, Any]] = {}
    for item in items:
        entry = by_cluster.setdefault(item["cluster_id"], {
            "cluster_id": item["cluster_id"],
            "evidence_chars": item["evidence_chars"],
            "src": item["strata"]["src"],
            "split": item["strata"]["split"],
            "n_sentences": 0,
        })
        entry["n_sentences"] += 1
    return list(by_cluster.values())


def build_items(
    *,
    seed: int = SEED,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
) -> tuple[list[Item], dict[str, Any]]:
    """Build the full-run item set: ClimateCheck census + TRIVIA+ selection."""
    print("=" * 74)
    print(f"FULL-RUN ITEM FILE — seed={seed}")
    print("=" * 74)

    # --- ClimateCheck: full census, no sampling -----------------------------------
    cc_items = load_climatecheck(with_text=True)
    print(f"\nCLIMATECHECK — full census of the test split")
    print(f"  {len(cc_items)} pairs over {len({i['cluster_id'] for i in cc_items})} claims")
    print(f"  no sampling, no weighting: sample_weight = 1.0 on every row")
    print(f"  gold: {dict(Counter(i['gold_3class'] for i in cc_items))}")
    assert all(i["sample_weight"] == 1.0 for i in cc_items)

    # --- TRIVIA+: test + CovidQA + length-matched controls, deduped by response ----
    tp_all = load_triviaplus(with_text=True, path=triviaplus_path)
    responses = _response_view(tp_all)

    test_ids = {r["cluster_id"] for r in responses if r["split"] == "test"}
    covid = [r for r in responses if r["src"] == "covid"]
    covid_ids = {r["cluster_id"] for r in covid}
    control_pool = [
        r for r in responses
        if r["src"] in _CONTROL_SOURCES and r["cluster_id"] not in covid_ids
    ]
    controls, matching = length_matched_controls(covid, control_pool, seed=seed)
    control_ids = {r["cluster_id"] for r in controls}

    selected_ids = test_ids | covid_ids | control_ids
    tp_items = [i for i in tp_all if i["cluster_id"] in selected_ids]

    # C1 needs to know which arm a response is in, and that membership is a property of
    # this draw rather than of the dataset — so it has to be recorded in the item file
    # or T2 is not computable from it at all. Derived, never invented.
    for item in tp_items:
        cluster = item["cluster_id"]
        item["strata"]["c1_arm"] = (
            "covidqa" if cluster in covid_ids
            else "length_matched_control" if cluster in control_ids
            else "test_only"
        )
        item["strata"]["in_test_split"] = cluster in test_ids

    print(f"\nTRIVIA+ — test census + CovidQA + length-matched controls")
    print(f"  (the planned 645 / 139 / 139 are RESPONSE counts;")
    print(f"   selection is at response level, then exploded to sentences)")
    print(f"  test responses          : {len(test_ids)}")
    print(f"  CovidQA responses       : {len(covid_ids)} (corpus-wide)")
    print(f"  length-matched controls : {len(control_ids)}")
    print(f"  overlap already in test : covid={len(covid_ids & test_ids)}, "
          f"control={len(control_ids & test_ids)}")
    print(f"  union after dedup by response id : {len(selected_ids)} responses")
    print(f"  -> exploded to {len(tp_items)} sentence items")
    print(f"  gold: {dict(Counter(i['gold_3class'] for i in tp_items))}")

    print(f"\n  length matching diagnostics:")
    print(f"    treatment median chars : {matching['treatment_median_chars']:,.0f}")
    print(f"    control   median chars : {matching['control_median_chars']:,.0f}")
    print(f"    wanted per decile      : {matching['wanted_per_bin']}")
    print(f"    drawn  per decile      : {matching['drawn_per_bin']}")
    if matching["shortfalls"]:
        print(f"    !! SHORTFALLS          : {matching['shortfalls']}")
        print(f"       Took everything available; did not pad, did not borrow from")
        print(f"       adjacent bins. C1's control arm is smaller than its treatment arm.")
    else:
        print(f"    no shortfalls — every decile matched exactly")

    combined = cc_items + tp_items

    # The excluded_context guard stays as an assertion, expecting zero.
    over = [i for i in combined if i["evidence_chars"] > 2_000_000]
    assert not over, f"{len(over)} items exceed the context window — assert, never truncate"

    stats: dict[str, Any] = {
        "seed": seed,
        "n_total": len(combined),
        "climatecheck": {
            "n_items": len(cc_items),
            "n_clusters": len({i["cluster_id"] for i in cc_items}),
            "gold": dict(Counter(i["gold_3class"] for i in cc_items)),
            "mode": "full census of the test split",
        },
        "triviaplus": {
            "n_items": len(tp_items),
            "n_responses": len(selected_ids),
            "n_test_responses": len(test_ids),
            "n_covid_responses": len(covid_ids),
            "n_control_responses": len(control_ids),
            "gold": dict(Counter(i["gold_3class"] for i in tp_items)),
            "src": dict(Counter(i["strata"]["src"] for i in tp_items)),
            "len_band": dict(Counter(i["strata"]["len_band"] for i in tp_items)),
            "length_matching": matching,
        },
    }

    # Recompute TRIVIA+ base rates from items.jsonl — never the paper's figures,
    # which are corpus-wide and response-level.
    for name, subset in (
        ("climatecheck", cc_items),
        ("triviaplus", tp_items),
        ("triviaplus_general_only",
         [i for i in tp_items if i["strata"]["src"] != "covid"]),
        ("triviaplus_covidqa",
         [i for i in tp_items if i["strata"]["src"] == "covid"]),
    ):
        counts = Counter(i["gold_3class"] for i in subset)
        n = len(subset)
        # No S2 base rate (that scope, which dropped gold `not_mentioned`, was removed).
        stats.setdefault("base_rates", {})[name] = {
            "n": n,
            "S1_positive": (n - counts["supported"]) / n if n else float("nan"),
            "extrinsic_share": counts["not_mentioned"] / n if n else float("nan"),
        }

    print("\n" + "=" * 74)
    print("RECOMPUTED BASE RATES (these, not the published figures)")
    print("=" * 74)
    for name, rates in stats["base_rates"].items():
        print(f"  {name:28s} n={rates['n']:5d}  S1={rates['S1_positive']:6.2%}  "
              f"extrinsic={rates['extrinsic_share']:6.2%}")

    print(f"\nTOTAL: {len(combined)} items "
          f"({len(cc_items)} climatecheck + {len(tp_items)} triviaplus)")
    return combined, stats


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--items-path", default=str(ITEMS_PATH))
    parser.add_argument("--triviaplus-path", default=str(DEFAULT_PARQUET))
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing items.jsonl (invalidates the cache)")
    parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    items_path = Path(args.items_path)
    if items_path.exists() and not args.force and not args.dry_run:
        print(f"\nREFUSING TO OVERWRITE {items_path}.")
        print("items.jsonl is written once and hashed. Regenerating it invalidates every")
        print("cached response and every result already produced.")
        print("Pass --force only if you have decided that is what you want.")
        return 1

    items, stats = build_items(seed=args.seed, triviaplus_path=args.triviaplus_path)
    if args.dry_run:
        print("\n[dry run] nothing written")
        return 0

    stripped = [strip_text(i) for i in items]
    for item in stripped:
        validate_item(item)
        assert all(item[f] is None for f in ("evidence", "query", "candidate"))

    digest = write_items(items_path, stripped)
    write_sha256(items_path)
    print(f"\n  wrote {items_path}  ({len(stripped)} items, source text stripped)")
    print(f"  wrote {sidecar_path(items_path)}")
    print(f"  items_sha256 = {digest}   <- record this in every run manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
