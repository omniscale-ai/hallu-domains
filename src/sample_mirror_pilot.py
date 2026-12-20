"""Build the mirrored pilot: 300 statements per matched arm, drawn to mirror that arm.

The balanced pilot (``items/items_pilot.jsonl``) measures run-to-run variation on a
set built nothing like the matched arms: a third of it is ``not_mentioned`` against
3.5-6.5% in the arms, it has no CovidQA at all, and its length mix is its own. A standard
deviation measured on it is the pilot's, not the arms'. This module draws a second pilot
from the arms themselves, so a replicate run on it measures the arms' own variability.

What is mirrored, per arm:

    arm_source   climatecheck / covidqa / triviaplus_general   (the scientific arm's two halves)
    gold_3class  supported / contradicted / not_mentioned
    arm_band     the arms' own six length bands (score.LENGTH_BANDS with 5K-20K split at 12K)
    clusters     how many statements share a claim (ClimateCheck) or an answer (TRIVIA+)

Each (source, label, band) cell gets its share of the 300 by the largest-remainder rule
(``sample_matched_arms.largest_remainder``), and the label totals are then brought to their
own best rounding by moving seats only inside one (source, band) — see :func:`allocate`.

The cells are filled with whole clusters, never single statements. A ClimateCheck claim
carries 6.22 abstracts on average in the arm; drawing statements one by one kept 2.00, so
the mirror would have under-represented how answers about one claim move together between
runs, the within-cluster part of the run-to-run variance. :func:`_draw_whole_clusters`
searches, per source, for a set of complete clusters whose statements fill every cell
exactly, holding the number of clusters at the arm's own density. The result is exact on
every cell for all three sources, with cluster size, effective size and the share of
clusters mixing labels all within a few percent of the arm. It is a balanced selection
(seeded, deterministic, never an outcome in the objective), not a simple random sample.

Every row is a verbatim copy of its arm row: same ``item_id``, same strata, nothing
added. The cache key is built on ``item_id``, so a pass over the mirror writes exactly the
entries a full-arm run would read. That cuts both ways:

* The shared ``cache/`` already holds answers under some of these ids (the balanced
  pilot's, for the rows the two share), and a pass against it would reuse them silently.
  So every pass is new: each gets its own fresh ``--cache-dir``, pass 1 included.
* The final full-arm run then points at pass 1's directory (never the shared cache), so
  the 600 mirror answers carry into it and pass 1 costs nothing extra.

It carries ``strata.arm``, so ``run.py`` refuses ``--limit`` / ``--benchmark`` and
``report.py`` refuses ``--balanced`` on it exactly as on the arms. That is wanted: the
mirror is not balanced, and a limit would undo the mirroring.

Usage::

    python -m src.sample_mirror_pilot --dry-run     # report only, writes nothing
    python -m src.sample_mirror_pilot               # refuses to overwrite; --force overrides
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final

from src.artifacts import read_items, sha256_file, verify_sha256, write_items, write_sha256, write_text_retry
from src.paths import MATCHED_ARM_ITEMS
from src.sample_matched_arms import ARM_BAND_NAMES, arm_band, arm_source, largest_remainder
from src.schema import GOLD_3CLASS, validate_item

logger = logging.getLogger(__name__)

SEED: Final[int] = 20260731
PER_ARM: Final[int] = 300
ARMS: Final[tuple[str, ...]] = ("scientific", "general")

#: The de-duplicated arms. A different count means the arm files moved under us:
#: stop rather than mirror something that is no longer the benchmark.
EXPECTED_ARM_ROWS: Final[dict[str, int]] = {"scientific": 1_245, "general": 2_485}

MIRROR_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_mirror_pilot_scientific.jsonl"),
    "general": Path("items/items_mirror_pilot_general.jsonl"),
}
REPORT_JSON: Final[Path] = Path("results/mirror_pilot_sampling_report.json")
REPORT_MD: Final[Path] = Path("results/mirror_pilot_sampling_report.md")

SOURCE_ORDER: Final[tuple[str, ...]] = ("climatecheck", "covidqa", "triviaplus_general")

#: The whole-cluster search. Each restart stops as soon as it fills every cell exactly;
#: the exact fills are then compared on cluster-size spread and length (_draw_whole_clusters).
DRAW_RESTARTS: Final[int] = 64
DRAW_STEPS: Final[int] = 60_000
#: Weight on the statement-total term relative to one cell's squared miss.
TOTAL_WEIGHT: Final[int] = 4


class MirrorPilotError(RuntimeError):
    """The inputs drifted or the draw broke an invariant. Never written past."""


def cell_key(item: dict[str, Any]) -> str:
    """The stratum an arm row belongs to: ``source|gold|band``.

    Re-derived from the row and checked against its stamp, rather than trusted: a
    stamp that disagreed with ``evidence_chars`` would mirror a length mix the arm does
    not actually have.
    """
    strata = item["strata"]
    band, source = arm_band(item["evidence_chars"]), arm_source(item)
    if strata.get("arm_band") != band or strata.get("arm_source") != source:
        raise MirrorPilotError(
            f"{item['item_id']}: stamped ({strata.get('arm_source')}, {strata.get('arm_band')}) "
            f"but derives as ({source}, {band})"
        )
    return f"{source}|{item['gold_3class']}|{band}"


def cell_order() -> list[str]:
    """Every possible cell in a fixed order: the deterministic tie-break for allocation."""
    return [f"{s}|{g}|{b}" for s in SOURCE_ORDER for g in GOLD_3CLASS for b in ARM_BAND_NAMES]


def allocate_joint(rows: list[dict[str, Any]], total: int) -> dict[str, int]:
    """Seats per cell, proportional to the arm, by largest remainder over the joint table."""
    weights = Counter(cell_key(r) for r in rows)
    return largest_remainder(total, dict(weights), cell_order())


def allocate(rows: list[dict[str, Any]], total: int) -> dict[str, int]:
    """The joint allocation, with the label marginal then brought to its own best rounding.

    Rounding every joint cell independently leaves each marginal off by the sum of the
    cells' rounding: on the scientific arm that put `contradicted` at 70 of 300 where the
    arm's share is 68.9. So the label totals are set to their own largest-remainder
    apportionment, and seats are moved between labels **only inside one (source, band)**:
    a move there cannot touch a band or source total, so those marginals stay exactly as
    the joint allocation left them (labels closer, the rest as is).

    Each move takes from the label cell most over its exact share and gives to the one
    most under it, in integer arithmetic (the float-ULP lesson in ``largest_remainder``),
    ties broken by the fixed cell order, so the result is deterministic.
    """
    weights = Counter(cell_key(r) for r in rows)
    quota = allocate_joint(rows, total)
    pool = sum(weights.values())
    label_pool: Counter = Counter()
    for cell, w in weights.items():
        label_pool[cell.split("|")[1]] += w
    target = largest_remainder(total, dict(label_pool), list(GOLD_3CLASS))
    rank = {c: i for i, c in enumerate(cell_order())}

    def label_total(g: str) -> int:
        return sum(v for c, v in quota.items() if c.split("|")[1] == g)

    for _ in range(total):
        over = [g for g in GOLD_3CLASS if label_total(g) > target[g]]
        under = [g for g in GOLD_3CLASS if label_total(g) < target[g]]
        if not over:
            break
        best: tuple[tuple[int, int, int], str, str] | None = None
        for src_cell, seats in quota.items():
            source, gold, band = src_cell.split("|")
            if gold not in over or seats == 0:
                continue
            for to_gold in under:
                dst_cell = f"{source}|{to_gold}|{band}"
                if quota.get(dst_cell, 0) >= weights.get(dst_cell, 0):
                    continue            # empty in the arm, or already holds its whole pool
                # (over-allocation of the donor + under-allocation of the receiver) x pool
                gain = (seats * pool - weights[src_cell] * total) + \
                       (weights[dst_cell] * total - quota.get(dst_cell, 0) * pool)
                key = (gain, -rank[src_cell], -rank[dst_cell])
                if best is None or key > best[0]:
                    best = (key, src_cell, dst_cell)
        if best is None:
            raise MirrorPilotError("no (source, band) can move a seat between the labels that need it")
        _, src_cell, dst_cell = best
        quota[src_cell] -= 1
        quota[dst_cell] = quota.get(dst_cell, 0) + 1

    if {g: label_total(g) for g in GOLD_3CLASS} != target:
        raise MirrorPilotError(f"label rebalancing did not reach {target}")
    return quota


def _draw_whole_clusters(
    rows: list[dict[str, Any]], target: dict[str, int], seed_key: str
) -> list[dict[str, Any]]:
    """Complete clusters of one source whose statements fill ``target`` exactly.

    The number of clusters is fixed at the source's own density,
    ``round(statements x clusters / rows)``, and the search only swaps one chosen cluster
    for one unchosen one, so that count never moves. The cost is the squared miss on every
    cell plus a weighted squared miss on the statement total; it reaches 0 exactly when
    every cell is filled. Simulated annealing from a seeded random start, restarted until
    a restart hits 0. Only cell counts enter the objective, never a label a detector gave,
    so nothing about any outcome can steer which clusters are chosen.
    """
    cells: dict[str, Counter] = defaultdict(Counter)
    members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["item_id"]):
        cells[r["cluster_id"]][cell_key(r)] += 1
        members[r["cluster_id"]].append(r)
    ids = sorted(cells)
    size = {c: len(members[c]) for c in ids}
    want_rows = sum(target.values())
    want_clusters = round(want_rows * len(ids) / len(rows))
    if not 0 < want_clusters <= len(ids):
        raise MirrorPilotError(f"{seed_key}: cannot hold {want_clusters} of {len(ids)} clusters")
    # Plain-dict views of `cells` for the annealing loop below, which takes millions of
    # steps per build: Counter's __missing__/update/subtract were most of its runtime.
    # Same integer arithmetic and the same random draws in the same order, so the draw
    # is byte-identical (pinned by tests/test_sample_mirror_pilot.py).
    cell_counts = {c: dict(cells[c]) for c in ids}
    cell_keys = {c: frozenset(cells[c]) for c in ids}
    chars = {c: [r["evidence_chars"] for r in members[c]] for c in ids}
    all_chars = [x for c in ids for x in chars[c]]
    arm_profile = (sum(s * s for s in size.values()) / len(rows),
                   statistics.fmean(all_chars), statistics.median(all_chars))

    def distance(sel: list[str]) -> float:
        """Relative distance from the arm on effective cluster size, mean and median length."""
        picked = [x for c in sel for x in chars[c]]
        profile = (sum(size[c] ** 2 for c in sel) / len(picked),
                   statistics.fmean(picked), statistics.median(picked))
        return sum(abs(p / a - 1) for p, a in zip(profile, arm_profile))

    # Every restart that fills every cell exactly is a candidate. The length bands are
    # already exact, but within a band (above all the open-ended >=20K one, which runs to
    # ~95K chars) which documents are drawn moves the mean length a lot (measured: +11% on
    # the general arm from one draw), and the spread of cluster sizes drives the design
    # effect. So the candidate closest to the arm on those three wins. Exactness on the
    # cells is never traded for any of it.
    exact: list[list[str]] = []
    best: tuple[int, list[str]] | None = None
    for restart in range(DRAW_RESTARTS):
        rng = random.Random(f"{SEED}|{seed_key}|{restart}")
        chosen = rng.sample(ids, want_clusters)
        chosen_set = set(chosen)
        spare = [c for c in ids if c not in chosen_set]
        at_in = {c: i for i, c in enumerate(chosen)}
        at_out = {c: i for i, c in enumerate(spare)}
        tot: dict[str, int] = {}
        for c in chosen:
            for k, v in cell_counts[c].items():
                tot[k] = tot.get(k, 0) + v
        n_rows = sum(size[c] for c in chosen)
        cost = (sum((tot.get(k, 0) - target.get(k, 0)) ** 2 for k in set(tot) | set(target))
                + TOTAL_WEIGHT * (n_rows - want_rows) ** 2)
        run_best = (cost, sorted(chosen))
        temp = 20.0
        for _ in range(DRAW_STEPS):
            if cost == 0 or not spare:
                break
            add = spare[rng.randrange(len(spare))]
            drop = chosen[rng.randrange(len(chosen))]
            c_add, c_drop = cell_counts[add], cell_counts[drop]
            delta = 0
            for k in cell_keys[add] | cell_keys[drop]:
                t, old = target.get(k, 0), tot.get(k, 0)
                new = old - c_drop.get(k, 0) + c_add.get(k, 0)
                delta += (new - t) ** 2 - (old - t) ** 2
            new_rows = n_rows - size[drop] + size[add]
            delta += TOTAL_WEIGHT * ((new_rows - want_rows) ** 2 - (n_rows - want_rows) ** 2)
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                for k, v in c_drop.items():
                    tot[k] = tot.get(k, 0) - v
                for k, v in c_add.items():
                    tot[k] = tot.get(k, 0) + v
                n_rows, cost = new_rows, cost + delta
                i, j = at_in.pop(drop), at_out.pop(add)
                chosen[i], spare[j] = add, drop
                at_in[add], at_out[drop] = i, j
                if cost < run_best[0]:
                    run_best = (cost, sorted(chosen))
            temp = max(0.02, temp * 0.9998)
        if best is None or run_best[0] < best[0]:
            best = run_best
        if run_best[0] == 0:
            exact.append(run_best[1])
    assert best is not None
    pick = min(exact, key=distance) if exact else best[1]
    return [r for c in pick for r in members[c]]


def draw_arm(rows: list[dict[str, Any]], arm: str, *, total: int) -> list[dict[str, Any]]:
    """Fill the arm's allocation with whole clusters, one source at a time."""
    quota = allocate(rows, total)
    chosen: list[dict[str, Any]] = []
    for source in SOURCE_ORDER:
        part = [r for r in rows if r["strata"]["arm_source"] == source]
        if not part:
            continue
        target = {c: v for c, v in quota.items() if v and c.split("|")[0] == source}
        chosen.extend(_draw_whole_clusters(part, target, f"{arm}|{source}"))
    return sorted(chosen, key=lambda r: r["item_id"])


def _check_mirror(arm: str, mirror: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    by_id = {r["item_id"]: r for r in rows}
    ids = [r["item_id"] for r in mirror]
    if len(mirror) != PER_ARM:
        raise MirrorPilotError(f"{arm}: drew {len(mirror)}, wanted {PER_ARM}")
    if len(set(ids)) != len(ids):
        raise MirrorPilotError(f"{arm}: duplicate item_id in the draw")
    for r in mirror:
        # byte-for-byte the arm's row: the cache reuse depends on nothing being altered
        if by_id.get(r["item_id"]) != r:
            raise MirrorPilotError(f"{arm}: {r['item_id']} is not a verbatim row of its arm")
        if r["strata"].get("arm") != arm:
            raise MirrorPilotError(f"{arm}: {r['item_id']} carries strata.arm={r['strata'].get('arm')!r}")
        validate_item(r)
    got = Counter(cell_key(r) for r in mirror)
    want = {k: v for k, v in allocate(rows, PER_ARM).items() if v}
    if dict(got) != want:
        off = {k: got.get(k, 0) - want.get(k, 0) for k in set(got) | set(want) if got.get(k, 0) != want.get(k, 0)}
        raise MirrorPilotError(f"{arm}: the whole-cluster search could not fill every cell exactly: {off}")
    # every chosen cluster is complete: the point of drawing clusters rather than rows
    arm_sizes = Counter(r["cluster_id"] for r in rows)
    for cluster, n in Counter(r["cluster_id"] for r in mirror).items():
        if n != arm_sizes[cluster]:
            raise MirrorPilotError(f"{arm}: cluster {cluster} drawn partially ({n} of {arm_sizes[cluster]})")


def _marginals(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        "arm_source": {s: n for s in SOURCE_ORDER if (n := sum(r["strata"]["arm_source"] == s for r in rows))},
        "gold_3class": {g: sum(r["gold_3class"] == g for r in rows) for g in GOLD_3CLASS},
        "arm_band": {b: sum(r["strata"]["arm_band"] == b for r in rows) for b in ARM_BAND_NAMES},
    }


def _lengths(rows: list[dict[str, Any]]) -> dict[str, float]:
    chars = [r["evidence_chars"] for r in rows]
    return {"median": float(statistics.median(chars)), "mean": round(statistics.fmean(chars), 1)}


def cluster_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Cluster structure: count, mean and effective (Kish) size, and how often labels mix."""
    labels: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        labels[r["cluster_id"]].append(r["gold_3class"])
    sizes = [len(v) for v in labels.values()]
    n = sum(sizes)
    return {
        "clusters": len(sizes),
        "mean_size": round(n / len(sizes), 2),
        "effective_size": round(sum(s * s for s in sizes) / n, 2),
        "median_size": float(statistics.median(sizes)),
        "largest": max(sizes),
        "share_mixing_labels": round(sum(len(set(v)) > 1 for v in labels.values()) / len(sizes), 3),
    }


def build() -> dict[str, Any]:
    """Read and check the arms, draw both mirrors, return the draw and its report."""
    arms: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        path = MATCHED_ARM_ITEMS[arm]
        if not verify_sha256(path):
            raise MirrorPilotError(f"{path} does not match its .sha256 sidecar — refusing to draw from it")
        rows = read_items(path)
        if len(rows) != EXPECTED_ARM_ROWS[arm]:
            raise MirrorPilotError(f"{arm} arm has {len(rows)} rows, it was frozen with {EXPECTED_ARM_ROWS[arm]}")
        if any(r["strata"].get("arm") != arm for r in rows):
            raise MirrorPilotError(f"{arm} arm: a row does not carry strata.arm == {arm!r}")
        arms[arm] = rows

    mirror: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {
        "generated_by": "python -m src.sample_mirror_pilot",
        "seed": SEED,
        "per_arm": PER_ARM,
        "strata": "arm_source x gold_3class x arm_band; largest remainder, labels rebalanced inside (source, band)",
        "unit_drawn": "whole clusters (ClimateCheck claims, TRIVIA+ answers), filling every cell exactly",
        "inputs": {arm: {"path": str(p).replace("\\", "/"), "sha256": sha256_file(p)}
                   for arm, p in MATCHED_ARM_ITEMS.items()},
        "arms": {},
    }
    for arm in ARMS:
        rows = arms[arm]
        drawn = draw_arm(rows, arm, total=PER_ARM)
        _check_mirror(arm, drawn, rows)
        mirror[arm] = drawn
        report["arms"][arm] = {
            "arm_rows": len(rows),
            "mirror_rows": len(drawn),
            "clusters": {"arm": len({r["cluster_id"] for r in rows}),
                         "mirror": len({r["cluster_id"] for r in drawn})},
            "cluster_structure": {
                source: {"arm": cluster_stats([r for r in rows if r["strata"]["arm_source"] == source]),
                         "mirror": cluster_stats([r for r in drawn if r["strata"]["arm_source"] == source])}
                for source in SOURCE_ORDER if any(r["strata"]["arm_source"] == source for r in rows)
            },
            "marginals": {"arm": _marginals(rows), "mirror": _marginals(drawn)},
            "evidence_chars": {"arm": _lengths(rows), "mirror": _lengths(drawn)},
            "allocation": {k: v for k, v in allocate(rows, PER_ARM).items() if v},
        }
    return {"mirror": mirror, "report": report}


def render_md(report: dict[str, Any]) -> str:
    """The sampling report: counts and character lengths only, so it is committable."""
    out = [
        "# Mirrored pilot — sampling report",
        "",
        f"Generated by `{report['generated_by']}`. Seed {report['seed']}, "
        f"{report['per_arm']} statements per arm, drawn from the de-duplicated matched arms and "
        f"stratified on source × label × length band. The unit drawn is the whole cluster, and "
        f"every cell is filled exactly. Every row is a verbatim copy of its arm row.",
        "",
    ]
    for arm, a in report["arms"].items():
        out += [f"## {arm.capitalize()} arm — {a['arm_rows']:,} → {a['mirror_rows']}", ""]
        for dim, title in (("gold_3class", "label"), ("arm_band", "length band"), ("arm_source", "source")):
            arm_m, mir_m = a["marginals"]["arm"][dim], a["marginals"]["mirror"][dim]
            out += [f"| {title} | arm | arm % | mirror | mirror % |", "|---|---:|---:|---:|---:|"]
            for key, n in arm_m.items():
                m = mir_m.get(key, 0)
                out.append(f"| {key} | {n:,} | {100 * n / a['arm_rows']:.1f}% | {m} | {100 * m / a['mirror_rows']:.1f}% |")
            out.append("")
        out += ["| clusters, by source | arm | mirror |", "|---|---|---|"]
        for source, cs in a["cluster_structure"].items():
            fmt = lambda s: (f"{s['clusters']:,} · mean {s['mean_size']:.2f} · effective {s['effective_size']:.2f} · "
                             f"largest {s['largest']} · mixing labels {100 * s['share_mixing_labels']:.0f}%")
            out.append(f"| {source} | {fmt(cs['arm'])} | {fmt(cs['mirror'])} |")
        L = a["evidence_chars"]
        out += ["",
                f"- evidence length: median {L['arm']['median']:,.0f} → {L['mirror']['median']:,.0f} chars, "
                f"mean {L['arm']['mean']:,.0f} → {L['mirror']['mean']:,.0f}", ""]
    return "\n".join(out)


def _print_summary(report: dict[str, Any]) -> None:
    for arm, a in report["arms"].items():
        mm, am, n = a["marginals"]["mirror"], a["marginals"]["arm"], a["arm_rows"]
        print(f"\n{arm}: {n:,} -> {a['mirror_rows']}  ·  clusters {a['clusters']['mirror']}")
        for dim in ("gold_3class", "arm_band", "arm_source"):
            cells = "  ".join(f"{k} {mm[dim].get(k, 0)} ({100 * mm[dim].get(k, 0) / PER_ARM:.1f}% vs "
                              f"{100 * v / n:.1f}%)" for k, v in am[dim].items())
            print(f"  {dim:<12} {cells}")
        for source, cs in a["cluster_structure"].items():
            print(f"  {source:<19} per cluster {cs['mirror']['mean_size']:.2f} vs {cs['arm']['mean_size']:.2f}  "
                  f"effective {cs['mirror']['effective_size']:.2f} vs {cs['arm']['effective_size']:.2f}")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite existing mirror files")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    outputs = [*MIRROR_ITEMS.values(), REPORT_JSON, REPORT_MD]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.force and not args.dry_run:
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) +
              " — the mirror files are frozen once written, and runs are keyed to them; "
              "pass --force only if you have decided to redraw.", file=sys.stderr)
        return 1

    try:
        result = build()
    except MirrorPilotError as exc:
        print(f"⛔ draw stopped: {exc}", file=sys.stderr)
        return 1
    _print_summary(result["report"])
    if args.dry_run:
        print("\ndry run — nothing written")
        return 0

    for arm, path in MIRROR_ITEMS.items():
        digest = write_items(path, result["mirror"][arm])
        if write_sha256(path) != digest:
            raise MirrorPilotError(f"{path}: sidecar digest differs from the bytes written")
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_retry(REPORT_JSON, json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n")
    write_text_retry(REPORT_MD, render_md(result["report"]) + "\n")
    for p in outputs:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
