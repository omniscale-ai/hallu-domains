"""Balanced 300-item pilot samples.

Two balanced sets, one per benchmark, **100 items per gold class**, written together to
``items/items_pilot.jsonl``. This is a recorded deviation from the sampling plan; the
ClimateCheck census is unchanged and remains the Phase 1 deliverable.

**These samples are balanced by construction. Natural prevalence is destroyed on
purpose**, to buy per-class resolution at 300 items. Never report prevalence-weighted
accuracy from them, and label every pilot table "balanced by construction, not
representative". Balanced accuracy and per-class metrics remain valid.

Two construction rules carry real weight:

* **ClimateCheck maximises distinct claims.** Within a label, one pair per claim is
  taken before any claim contributes a second. Test claims carry up to 17 abstracts, so
  uniform row sampling would concentrate the set on a handful of heavily-annotated
  claims and shrink the effective sample far below 300.
* **TRIVIA+ pools train + valid + test.** This is inference-time prompting of a judge,
  not training, so there is no leakage concern, and pooling is *required* to reach the
  ``not_mentioned`` target at all: the test split holds 29 such sentences against a
  target of 100.

Nothing is ever fabricated: every emitted field is traced back to a loaded row before
the file is written.
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Iterable

from src.artifacts import sidecar_path, write_items, write_sha256
from src.loaders.climatecheck import load_climatecheck
from src.loaders.triviaplus import DEFAULT_PARQUET, load_triviaplus
from src.schema import GOLD_3CLASS, Item, strip_text, validate_item

logger = logging.getLogger(__name__)

__all__ = ["SEED", "TARGET_PER_CLASS", "build_pilot", "sample_climatecheck",
           "sample_triviaplus"]

#: Frozen seed for everything. Not 42.
SEED: Final[int] = 20260731

#: 300 per benchmark = exactly 100 per class, which is why 300 and not 400.
TARGET_PER_CLASS: Final[int] = 100

ITEMS_PATH: Final[Path] = Path("items/items_pilot.jsonl")
PREVIEW_DIR: Final[Path] = Path("data/preview")


# ---------------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------------
def _report_availability(name: str, pool: list[Item], extra: str = "") -> None:
    """Print the available count per label before sampling, so a shortfall is visible."""
    counts = Counter(item["gold_3class"] for item in pool)
    print(f"\n  available pool for {name}{extra}: {len(pool)} items")
    for label in GOLD_3CLASS:
        n = counts.get(label, 0)
        share = f"{TARGET_PER_CLASS / n:.1%} of pool" if n else "EMPTY"
        flag = "" if n >= TARGET_PER_CLASS else "   *** SHORTFALL ***"
        print(f"     {label:15s} available={n:6d}  target={TARGET_PER_CLASS}"
              f"  ({share}){flag}")


def _draw_maximising_clusters(
    pool: list[Item], target: int, rng: random.Random
) -> list[Item]:
    """Take ``target`` items, spreading across clusters as widely as possible.

    Round-robin over shuffled clusters: every cluster contributes one item before any
    contributes a second. This is what "maximize distinct claims" means operationally.

    On a shortfall the whole pool is returned: never padded, never duplicated.
    """
    by_cluster: dict[str, list[Item]] = defaultdict(list)
    for item in pool:
        by_cluster[item["cluster_id"]].append(item)

    # Sort before shuffling so the draw depends only on the seed, never on input order.
    clusters = sorted(by_cluster)
    rng.shuffle(clusters)
    for cluster in clusters:
        by_cluster[cluster].sort(key=lambda i: i["item_id"])
        rng.shuffle(by_cluster[cluster])

    drawn: list[Item] = []
    depth = 0
    while len(drawn) < target:
        added = 0
        for cluster in clusters:
            if len(drawn) >= target:
                break
            members = by_cluster[cluster]
            if depth < len(members):
                drawn.append(members[depth])
                added += 1
        if added == 0:
            break                      # pool exhausted
        depth += 1
    return drawn


def _draw_uniform(pool: list[Item], target: int, rng: random.Random) -> list[Item]:
    """Plain seeded sample without replacement. On a shortfall, return everything."""
    ordered = sorted(pool, key=lambda i: i["item_id"])
    if len(ordered) <= target:
        return ordered
    return rng.sample(ordered, target)


def _warn_shortfall(benchmark: str, label: str, got: int, target: int) -> None:
    if got < target:
        message = (
            f"SHORTFALL: {benchmark} / {label} — took all {got} available against a "
            f"target of {target}. Not padded, not duplicated."
        )
        logger.warning(message)
        print(f"  !! {message}")


# ---------------------------------------------------------------------------------
# ClimateCheck
# ---------------------------------------------------------------------------------
def sample_climatecheck(
    *, target: int = TARGET_PER_CLASS, seed: int = SEED
) -> tuple[list[Item], dict[str, Any]]:
    """Draw a balanced ClimateCheck pilot from the **test split only**.

    Never loads, merges or substitutes train: it has been public since April 2025 and
    is contamination-exposed. The loader enforces this; nothing here can override it.
    """
    print("\n" + "=" * 74)
    print("CLIMATECHECK PILOT  (test split only — train is never loaded)")
    print("=" * 74)

    items = load_climatecheck(with_text=True)
    print(f"  loaded {len(items)} claim-abstract pairs over "
          f"{len({i['cluster_id'] for i in items})} distinct claims")

    raw_values = sorted({i["gold_label_source"].split("value=")[1] for i in items})
    print(f"  actual `annotation` literals present: {raw_values}")

    _report_availability("climatecheck", items)
    avail = Counter(i["gold_3class"] for i in items)
    avail_claims = {
        label: len({i["cluster_id"] for i in items if i["gold_3class"] == label})
        for label in GOLD_3CLASS
    }
    print("  distinct claims carrying each label (the binding constraint):")
    for label in GOLD_3CLASS:
        note = "" if avail_claims[label] >= target else \
            f"   -> {target - avail_claims[label]} claims must contribute a 2nd pair"
        print(f"     {label:15s} claims={avail_claims[label]:4d}{note}")

    rng = random.Random(seed)
    drawn: list[Item] = []
    for label in GOLD_3CLASS:
        pool = [i for i in items if i["gold_3class"] == label]
        picked = _draw_maximising_clusters(pool, target, rng)
        _warn_shortfall("climatecheck", label, len(picked), target)
        drawn.extend(picked)

    drawn.sort(key=lambda i: i["item_id"])
    stats = _climatecheck_stats(drawn, items, avail, avail_claims, target)
    return drawn, stats


def _climatecheck_stats(
    drawn: list[Item],
    population: list[Item],
    avail: Counter,
    avail_claims: dict[str, int],
    target: int,
) -> dict[str, Any]:
    total_claims = len({i["cluster_id"] for i in population})
    per_label = Counter(i["gold_3class"] for i in drawn)
    claims_overall = {i["cluster_id"] for i in drawn}
    claims_per_label = {
        label: len({i["cluster_id"] for i in drawn if i["gold_3class"] == label})
        for label in GOLD_3CLASS
    }
    repeats = {c: n for c, n in Counter(i["cluster_id"] for i in drawn).items() if n > 1}

    print(f"\n  --- ClimateCheck pilot result: {len(drawn)} items ---")
    for label in GOLD_3CLASS:
        print(f"     {label:15s} n={per_label.get(label, 0):4d}"
              f"   distinct claims={claims_per_label[label]:4d} / {total_claims}"
              f"   (pool had {avail.get(label, 0)} pairs over {avail_claims[label]} claims)")
    print(f"     distinct claims overall : {len(claims_overall)} / {total_claims}"
          f"  ({len(claims_overall)/total_claims:.1%} coverage)")
    print(f"     claims appearing >1 time: {len(repeats)}")
    if repeats:
        dist = Counter(repeats.values())
        for times in sorted(dist):
            print(f"        {dist[times]:4d} claim(s) appear {times} times")
        worst = sorted(repeats.items(), key=lambda kv: -kv[1])[:5]
        print(f"        most repeated: {worst}")

    pairs = {(i["item_id"]) for i in drawn}
    assert len(pairs) == len(drawn), "duplicate (claim_id, abstract_id) in the output"

    return {
        "benchmark": "climatecheck",
        "n": len(drawn),
        "target_per_class": target,
        "per_label": dict(per_label),
        "distinct_claims_overall": len(claims_overall),
        "distinct_claims_total": total_claims,
        "distinct_claims_per_label": claims_per_label,
        "pool_per_label": dict(avail),
        "pool_claims_per_label": avail_claims,
        "claims_repeated": len(repeats),
        "repeat_distribution": dict(Counter(repeats.values())),
    }


# ---------------------------------------------------------------------------------
# TRIVIA+
# ---------------------------------------------------------------------------------
def sample_triviaplus(
    *,
    target: int = TARGET_PER_CLASS,
    seed: int = SEED,
    path: Path | str = DEFAULT_PARQUET,
) -> tuple[list[Item], dict[str, Any]]:
    """Draw a balanced TRIVIA+ pilot at sentence level.

    Pools train + valid + test, stated explicitly because it matters: this is
    inference-time prompting of a judge, not training, so there is no leakage concern,
    and the ``not_mentioned`` target is unreachable from test alone.
    """
    print("\n" + "=" * 74)
    print("TRIVIA+ PILOT  (sentence level, all splits pooled, CovidQA excluded)")
    print("=" * 74)

    everything = load_triviaplus(with_text=True, path=path)
    raw_labels = sorted({i["strata"]["sentence_label_raw"] for i in everything})
    print(f"  loaded {len(everything)} sentences over "
          f"{len({i['cluster_id'] for i in everything})} responses")
    print(f"  actual unique values in `sentence_level_majority_vote`: {raw_labels}")
    print(f"    (note the live literal is 'contradicts', not the documented "
          f"'contradicted')")
    print(f"  split composition: "
          f"{dict(Counter(i['strata']['split'] for i in everything))}")
    print("  POOLING train + valid + test: this is inference-time prompting of a judge,")
    print("  not training, so there is no leakage concern — and pooling is required to")
    print("  reach the not_mentioned target at all.")

    n_covid = sum(1 for i in everything if i["strata"]["src"] == "covid")
    n_supp = sum(1 for i in everything if i["strata"]["is_supplementary"])
    pool = [
        i for i in everything
        if i["strata"]["src"] != "covid" and not i["strata"]["is_supplementary"]
    ]
    print(f"\n  excluded CovidQA        : {n_covid} sentences "
          f"(the only biomedical source; this sample is general-domain only)")
    print(f"  dropped `supplementary` : {n_supp} sentences "
          f"(folds into faithful upstream; not part of this sample)")

    _report_availability("triviaplus", pool, extra=" (post-exclusion)")
    avail = Counter(i["gold_3class"] for i in pool)
    print(f"  !! not_mentioned is the scarce class: {avail['not_mentioned']} available "
          f"corpus-wide.")
    print(f"     Taking {target} is {target/max(avail['not_mentioned'],1):.1%} of every "
          f"such sentence that exists.")
    print(f"     Report this denominator alongside any not_mentioned result and expect "
          f"wide intervals.")

    rng = random.Random(seed)
    drawn: list[Item] = []
    for label in GOLD_3CLASS:
        label_pool = [i for i in pool if i["gold_3class"] == label]
        picked = _draw_uniform(label_pool, target, rng)
        _warn_shortfall("triviaplus", label, len(picked), target)
        drawn.extend(picked)

    drawn.sort(key=lambda i: i["item_id"])

    per_label = Counter(i["gold_3class"] for i in drawn)
    print(f"\n  --- TRIVIA+ pilot result: {len(drawn)} items ---")
    for label in GOLD_3CLASS:
        n = per_label.get(label, 0)
        pool_n = avail.get(label, 0)
        print(f"     {label:15s} n={n:4d}   (pool had {pool_n}, "
              f"took {n/max(pool_n,1):.1%})")
    print(f"     distinct responses      : {len({i['cluster_id'] for i in drawn})}"
          f" / {len(drawn)} items")
    print(f"     src spread              : "
          f"{dict(Counter(i['strata']['src'] for i in drawn))}")
    print(f"     len_band spread         : "
          f"{dict(Counter(i['strata']['len_band'] for i in drawn))}")
    print(f"     generator spread        : "
          f"{dict(Counter(i['strata']['generator'] for i in drawn))}")
    print(f"     split spread            : "
          f"{dict(Counter(i['strata']['split'] for i in drawn))}")

    assert not any(i["strata"]["src"] == "covid" for i in drawn), "CovidQA leaked in"
    assert not any(i["strata"]["is_supplementary"] for i in drawn), "supplementary leaked in"

    stats = {
        "benchmark": "triviaplus",
        "n": len(drawn),
        "target_per_class": target,
        "per_label": dict(per_label),
        "pool_per_label": dict(avail),
        "distinct_responses": len({i["cluster_id"] for i in drawn}),
        "excluded_covidqa_sentences": n_covid,
        "dropped_supplementary_sentences": n_supp,
        "not_mentioned_population": avail.get("not_mentioned", 0),
        "src_spread": dict(Counter(i["strata"]["src"] for i in drawn)),
        "len_band_spread": dict(Counter(i["strata"]["len_band"] for i in drawn)),
        "split_spread": dict(Counter(i["strata"]["split"] for i in drawn)),
    }
    return drawn, stats


# ---------------------------------------------------------------------------------
# provenance, previews, output
# ---------------------------------------------------------------------------------
def _assert_nothing_fabricated(drawn: list[Item], population: Iterable[Item]) -> None:
    """Every emitted record must be identical to a record the loader produced."""
    by_id = {item["item_id"]: item for item in population}
    for item in drawn:
        source = by_id.get(item["item_id"])
        if source is None:
            raise AssertionError(f"{item['item_id']} was not produced by any loader")
        if source != item:
            differing = [k for k in item if source.get(k) != item[k]]
            raise AssertionError(
                f"{item['item_id']} differs from its loaded row on {differing}"
            )
        validate_item(item)


def _write_preview(path: Path, items: list[Item]) -> None:
    """Human-readable CSV **with full source text**, for eyeballing.

    Gitignored, and it must stay that way: these carry abstracts, articles, questions
    and answers, so committing the TRIVIA+ one would breach CC BY-NC-ND.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    strata_keys: list[str] = []
    for item in items:
        for key in item["strata"]:
            if key not in strata_keys:
                strata_keys.append(key)

    columns = [
        "item_id", "benchmark", "domain", "task_type", "cluster_id",
        "gold_3class", "gold_binary", "gold_label_source",
        "evidence_chars", "candidate_chars", "sample_weight",
        *[f"strata.{k}" for k in strata_keys],
        "query", "candidate", "evidence",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for item in items:
            row: dict[str, Any] = {c: item.get(c) for c in columns if "." not in c}
            for key in strata_keys:
                value = item["strata"].get(key)
                row[f"strata.{key}"] = (
                    ";".join(map(str, value)) if isinstance(value, list) else value
                )
            writer.writerow(row)
    logger.info("wrote preview CSV %s (%d rows, contains source text)", path, len(items))


def build_pilot(
    *,
    seed: int = SEED,
    target: int = TARGET_PER_CLASS,
    items_path: Path = ITEMS_PATH,
    preview_dir: Path = PREVIEW_DIR,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
    write: bool = True,
) -> dict[str, Any]:
    """Build both balanced pilot sets, write the item file, hash it, write previews."""
    print("=" * 74)
    print(f"BALANCED PILOT SAMPLES — seed={seed}, {target} per class, "
          f"{target * 3} per benchmark")
    print("=" * 74)
    print("BALANCED BY CONSTRUCTION, NOT REPRESENTATIVE. Natural prevalence is destroyed")
    print("on purpose. Never report prevalence-weighted accuracy from these tables;")
    print("balanced accuracy and per-class metrics remain valid.")

    cc_population = load_climatecheck(with_text=True)
    cc_drawn, cc_stats = sample_climatecheck(target=target, seed=seed)
    _assert_nothing_fabricated(cc_drawn, cc_population)

    tp_population = load_triviaplus(with_text=True, path=triviaplus_path)
    tp_drawn, tp_stats = sample_triviaplus(target=target, seed=seed, path=triviaplus_path)
    _assert_nothing_fabricated(tp_drawn, tp_population)

    combined = cc_drawn + tp_drawn
    print("\n" + "=" * 74)
    print(f"COMBINED: {len(combined)} items "
          f"({len(cc_drawn)} climatecheck + {len(tp_drawn)} triviaplus)")
    print("=" * 74)
    print(f"  gold_3class : {dict(Counter(i['gold_3class'] for i in combined))}")
    print(f"  gold_binary : {dict(Counter(i['gold_binary'] for i in combined))}")
    print(f"  domain      : {dict(Counter(i['domain'] for i in combined))}")

    result: dict[str, Any] = {
        "seed": seed, "target_per_class": target,
        "climatecheck": cc_stats, "triviaplus": tp_stats,
        "n_total": len(combined),
    }
    if not write:
        return result

    stripped = [strip_text(item) for item in combined]
    for item in stripped:
        validate_item(item)
        assert all(item[f] is None for f in ("evidence", "query", "candidate")), \
            "source text must never reach the committed item file"

    digest = write_items(items_path, stripped)
    sidecar_digest = write_sha256(items_path)
    assert digest == sidecar_digest, "in-memory and on-disk hashes disagree"

    _write_preview(preview_dir / "pilot_climatecheck.csv", cc_drawn)
    _write_preview(preview_dir / "pilot_triviaplus.csv", tp_drawn)

    print(f"\n  wrote {items_path}  ({len(stripped)} items, source text stripped)")
    print(f"  wrote {sidecar_path(items_path)}")
    print(f"  items_pilot.sha256 = {digest}")
    print(f"  wrote {preview_dir / 'pilot_climatecheck.csv'}  (gitignored, WITH text)")
    print(f"  wrote {preview_dir / 'pilot_triviaplus.csv'}    (gitignored, WITH text)")
    print("\n  Reminder: the preview CSVs contain full source text. data/ is gitignored")
    print("  and must stay that way — committing the TRIVIA+ one breaches CC BY-NC-ND.")

    result["items_sha256"] = digest
    result["items_path"] = str(items_path)
    return result


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--target-per-class", type=int, default=TARGET_PER_CLASS)
    parser.add_argument("--items-path", default=str(ITEMS_PATH))
    parser.add_argument("--preview-dir", default=str(PREVIEW_DIR))
    parser.add_argument("--triviaplus-path", default=str(DEFAULT_PARQUET))
    parser.add_argument("--dry-run", action="store_true",
                        help="report only; write nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    build_pilot(
        seed=args.seed,
        target=args.target_per_class,
        items_path=Path(args.items_path),
        preview_dir=Path(args.preview_dir),
        triviaplus_path=args.triviaplus_path,
        write=not args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
