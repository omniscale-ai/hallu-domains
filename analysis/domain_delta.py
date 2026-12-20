"""The domain delta: balanced accuracy on one scored set minus another.

    python -m analysis.domain_delta --contrast refchecker-pilot
    python -m analysis.domain_delta --contrast matched-arms \\
        --scientific-predictions results/predictions/predictions_<id>.jsonl \\
        --general-predictions    results/predictions/predictions_<id>.jsonl

**ΔBA = BA(scientific side) − BA(general side)**, at both scopes (S3, the headline, and S1;
S2 was removed because it dropped statements on their gold label), with a
cluster bootstrap on each side. This is the number the matched evaluation arms exist to
produce, and `report.py` structurally cannot emit it: it groups every table by
``benchmark``, so it renders the scientific arm as a ``climatecheck`` block plus a
``triviaplus`` block and can never emit one arm-level row.

**There is no built-in matched-arm contrast.** This repository ships the pipeline and
the two constructed benchmarks, not results over them, so an arm delta is computed by
naming both predictions files on the command line.

It is also the committed module for the RefChecker domain delta, which was first
computed ad hoc from `score.delta_with_ci` (ΔBA S1 = −0.151 [−0.216, −0.082] and
S3 = −0.106 [−0.178, −0.031]; its S2 figure, −0.153, was the headline until S2 was
removed). So this module ships with the already-known contrasts as **named
configurations**, and reproducing them is what validates it: without a contrast whose
answer is already on record, the first number this module ever printed would be
unfalsifiable. Note: most contrasts had a recorded figure at S2 only, so they carry
S3 / S1 pins computed when S2 was removed (each S3 pin agrees exactly with ``report.py``'s
T1 headline delta on the same predictions); ``refchecker-pilot`` keeps its recorded S1 and S3
figures, and ``super-pilot`` (no predictions on disk) carries none.

Nothing here is new arithmetic. ``load_predictions``, ``scored_triples`` and the scope
projection are **imported from** ``analysis/paired_contamination_delta``, deliberately
rather than reimplemented, so every paired delta in this repo comes out of one
implementation and the figures are comparable by construction rather than by assertion.

**Three things it reports that a single delta would hide:**

* **Both scopes.** S3 (three classes, every item kept) is the headline; S1 sits beside it
  because a reader shown one scope cannot tell whether the sign is robust to the
  projection.
* **Parse failures per side.** A stratum above 5% is void, and failures are excluded
  from metrics rather than scored as errors, so a delta computed over a side that lost
  8% of its items is not the delta it appears to be.
* **Clusters and Kish's effective cluster size per side.** The bootstrap resamples clusters, and
  the matched arms' two sides can differ by an order of magnitude in effective size
  despite differing by only 2x in item count. An interval read without that is misread.

**No McNemar test, deliberately.** McNemar is for *paired* data: the same items
scored twice. The two sides of a domain contrast are **disjoint item sets**, so there are
no discordant pairs to count and the test is undefined. `delta_with_ci` resamples the two
sides independently, which is correct here for exactly the same reason.

**Generation variance is in none of these intervals.** The bootstrap resamples items;
two byte-identical re-asks of one detector agreed on 91.9% of verdicts. Every
interval below is anti-conservative by an unmeasured amount.

Makes no API call; reads committed item files and predictions only.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

from src.artifacts import read_items
from src.score import BOOTSTRAP_RESAMPLES, SEED, Interval, delta_with_ci
from src.score import SCOPES as _SCORE_SCOPES
from analysis.paired_contamination_delta import (
    _ba,
    _metric,
    _project,
    load_predictions,
    scored_triples,
)

logger = logging.getLogger(__name__)

__all__ = ["CONTRASTS", "Contrast", "Side", "compare", "render"]

#: The headline first. No S2: it dropped every item whose gold is not_mentioned.
SCOPES: Final[tuple[str, str]] = ("S3", "S1")
assert set(SCOPES) == set(_SCORE_SCOPES), (SCOPES, _SCORE_SCOPES)

#: A stratum whose parse-failure rate exceeds this is void.
VOID_THRESHOLD: Final[float] = 0.05


@dataclass(frozen=True)
class Side:
    """One side of a contrast: an item file, a predictions file, an optional filter.

    ``benchmark`` exists because the pre-matched-arms contrasts split **one** item file
    and **one** predictions file by the ``benchmark`` field; that is what "ClimateCheck
    vs TRIVIA+" has always meant. The matched arms instead ship one item file per side
    and leave it ``None``.
    """

    label: str
    items: Path
    predictions: Path | None = None
    benchmark: str | None = None

    def load(self, override: Path | None = None) -> tuple[list[dict[str, Any]], Path]:
        path = override or self.predictions
        if path is None:
            raise ValueError(
                f"side {self.label!r} has no predictions file; supply one on the "
                f"command line"
            )
        items = read_items(self.items)
        if self.benchmark is not None:
            items = [i for i in items if i["benchmark"] == self.benchmark]
        return items, Path(path)


@dataclass(frozen=True)
class Contrast:
    """Two sides, plus whatever is already on record about the answer."""

    name: str
    scientific: Side
    general: Side
    note: str
    #: scope -> (point, lo, hi) as previously recorded, for validation. ``None`` when
    #: the contrast has never been computed (which is the matched arms' whole point) or
    #: cannot be (``super-pilot``: its only recorded figure was at S2, the removed
    #: scope, and its predictions are not on disk).
    known: dict[str, tuple[float, float, float]] | None = None
    known_source: str = ""
    #: Set when the contrast's raw output is not on disk, so the recorded figure cannot
    #: be re-derived at all. Kept as a contrast rather than deleted, because a gap that
    #: is recorded in code is a finding and a gap that is quietly removed is not.
    unreproducible: str = ""


_PILOT: Final[Path] = Path("items/items_pilot.jsonl")
_PRED: Final[Path] = Path("results/predictions")

#: Where the S3 / S1 pins come from on a contrast whose recorded figure was at S2 only.
_D123_SOURCE: Final[str] = (
    "computed 2026-10-14 when S2 was removed, the one scope a figure was recorded at: the S3 "
    "delta agrees exactly (point and interval) with report.py's T1 headline delta on the same "
    "predictions, a separate projection path; S1 is this module's own figure from that day")

CONTRASTS: Final[dict[str, Contrast]] = {
    # There is no `matched-arms` contrast: this repository ships the pipeline and the
    # two constructed benchmarks, not results over them, so the predictions files such a
    # contrast would name are not here. To compute an arm delta, pass
    # --scientific-predictions / --general-predictions explicitly.
    # ---- already on record; reproducing them is what validates the module ----
    "refchecker-pilot": Contrast(
        name="refchecker-pilot",
        scientific=Side(
            "ClimateCheck (RefChecker joint-5)", _PILOT,
            _PRED / "predictions_20260815T001219Z_condRC_reasoning_max.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (RefChecker joint-5)", _PILOT,
            _PRED / "predictions_20260814T103941Z_condRC_reasoning_max.jsonl",
            benchmark="triviaplus"),
        note=(
            "Nemotron 3 Ultra under the RefChecker wrapper, joint(5), "
            "reasoning_max, 300 items per benchmark on the pilot item file. The largest "
            "domain gap measured in this project.\n"
            "  ⛔ CORRECTED 2026-08-26: it is NOT mostly a wrapper effect, and the claim "
            "that it is came from comparing against the wrong arm. The `direct-pilot` "
            "contrast (-0.030) is the THINKING-OFF arm, while these runs are "
            "`reasoning_max` — so that comparison varies the wrapper and the reasoning "
            "arm together. The arm-matched control is `raw-reasoning-max-pilot`: the "
            "same model, same items, same `reasoning_max` arm, no wrapper, giving "
            "-0.092 [-0.165, -0.016] (and -0.090 in its replicate) at S2, the scope "
            "later removed. So roughly 60% of this gap was already present WITHOUT "
            "the wrapper; the wrapper added about -0.061, not -0.123."
        ),
        # Its S2 figure, -0.153 [-0.226, -0.075], is no longer computed (S2 was removed).
        known={"S1": (-0.151, -0.216, -0.082),
               "S3": (-0.106, -0.178, -0.031)},
        known_source="the 2026-08-14 status block",
    ),
    # The arm-matched control for `refchecker-pilot`. Without it, the RefChecker delta
    # was once read without its baseline; its figure was in a committed table the whole
    # time.
    "raw-reasoning-max-pilot": Contrast(
        name="raw-reasoning-max-pilot",
        scientific=Side(
            "ClimateCheck (raw, reasoning_max)", _PILOT,
            _PRED / "predictions_20260804T204759Z_condA_reasoning_max.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (raw, reasoning_max)", _PILOT,
            _PRED / "predictions_20260804T204759Z_condA_reasoning_max.jsonl",
            benchmark="triviaplus"),
        note=(
            "Nemotron 3 Ultra, `reasoning_max`, n=600 on the pilot, NO wrapper. This is "
            "the arm-matched control for `refchecker-pilot` — same model, same items, "
            "same reasoning arm, wrapper the only difference. Read the two together; "
            "reading `refchecker-pilot` against `direct-pilot` instead varies the "
            "wrapper and the reasoning arm at once."
        ),
        # Its one recorded figure was at the removed S2, -0.092 [-0.165, -0.016]
        # (results/full_og_pilot_runs/raw_llm/tables_reasoning_max_pilot_ultra/T1.md).
        known={"S3": (-0.100, -0.174, -0.026), "S1": (-0.098, -0.166, -0.028)},
        known_source=_D123_SOURCE,
    ),
    "raw-reasoning-max-replicate": Contrast(
        name="raw-reasoning-max-replicate",
        scientific=Side(
            "ClimateCheck (raw, reasoning_max, replicate)", _PILOT,
            _PRED / "predictions_20260815T131025Z_condA_reasoning_max.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (raw, reasoning_max, replicate)", _PILOT,
            _PRED / "predictions_20260815T131025Z_condA_reasoning_max.jsonl",
            benchmark="triviaplus"),
        note=(
            "A byte-identical re-ask of `raw-reasoning-max-pilot` eleven days "
            "later. It matters here because it bounds how much of the arm-matched gap "
            "is re-ask noise: the two agreed to 0.002 at S2 (the scope later "
            "removed), so the unwrapped domain gap is stable and not an artefact of one "
            "draw."
        ),
        # Its one recorded figure was at the removed S2, -0.090 [-0.164, -0.013]
        # (results/full_og_pilot_runs/raw_llm/tables_reasoning_max_pilot_ultra_replicate/T1.md).
        known={"S3": (-0.070, -0.143, 0.003), "S1": (-0.095, -0.165, -0.026)},
        known_source=_D123_SOURCE,
    ),
    "direct-pilot": Contrast(
        name="direct-pilot",
        scientific=Side(
            "ClimateCheck (raw, direct)", _PILOT,
            _PRED / "predictions_20260802T172009Z_condA_direct.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (raw, direct)", _PILOT,
            _PRED / "predictions_20260802T172009Z_condA_direct.jsonl",
            benchmark="triviaplus"),
        note=(
            "Nemotron 3 Ultra, thinking OFF, n=600 on the pilot. One predictions file "
            "split by benchmark. This is the contrast the matched arms are built to "
            "improve on.\n"
            "  ⚠️ Do NOT use it as the unwrapped control for `refchecker-pilot`. The "
            "wrapper runs are `reasoning_max`, so differencing against this arm varies "
            "the wrapper and the reasoning arm together — which is how the project came "
            "to record the domain gap as a wrapper effect. `raw-reasoning-max-pilot` is "
            "the arm-matched control."
        ),
        # Its one recorded figure was at the removed S2, -0.030 [-0.106, +0.049]
        # (results/full_og_pilot_runs/raw_llm/tables_thinking_off_ultra/T1*.md).
        known={"S3": (0.010, -0.061, 0.082), "S1": (-0.073, -0.142, -0.002)},
        known_source=_D123_SOURCE,
    ),
    "super-pilot": Contrast(
        name="super-pilot",
        scientific=Side(
            "ClimateCheck (Nemotron Super, effort_medium)", _PILOT,
            _PRED / "predictions_20260806T200831Z_condA_effort_medium.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (Nemotron Super, effort_medium)", _PILOT,
            _PRED / "predictions_20260806T200831Z_condA_effort_medium.jsonl",
            benchmark="triviaplus"),
        note="Nemotron 3 Super, effort_medium, n=600 on the pilot.",
        # Its one recorded figure was at the removed S2 (quoted in `unreproducible` below), and
        # with no predictions file no figure at another scope can be computed.
        unreproducible=(
            "⛔ ITS RAW OUTPUT IS NOT ON DISK. `results/full_og_pilot_runs/raw_llm/"
            "tables_effort_medium_nemotron_super/` is committed and its T9 names "
            "run `20260806T200831Z_condA_effort_"
            "medium`, but neither `results/predictions/predictions_20260806T200831Z_"
            "condA_effort_medium.jsonl` nor `manifest/20260806T200831Z_condA_effort_"
            "medium.json` exists. The run's reasoning sidecar survives beside its "
            "tables; the predictions and the manifest do not, and the repository has no "
            "commits, so git cannot recover them.\n"
            "  Found 2026-08-26 by pointing this module at the contrast. It is the ONLY "
            "tables directory in the repo whose predictions file is missing — every "
            "other one resolves. The consequence is that Super's recorded domain delta "
            "of -0.075 [-0.153, +0.006] (at S2, a scope since removed; source: "
            "results/full_og_pilot_runs/raw_llm/tables_effort_medium_nemotron_super/"
            "T1*.md) is asserted by a committed table and cannot be re-derived from "
            "anything in the repository.\n"
            "  ⚠️ Do not mistake `predictions_20260815T125545Z_condA_effort_medium."
            "jsonl` for it — that is a 3-item claude-sonnet-5 smoke test that happens to "
            "share the arm name."
        ),
    ),
    "sonnet-pilot": Contrast(
        name="sonnet-pilot",
        scientific=Side(
            "ClimateCheck (Sonnet 5, effort_high)", _PILOT,
            _PRED / "predictions_20260815T180545Z_condA_effort_high.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (Sonnet 5, effort_high)", _PILOT,
            _PRED / "predictions_20260815T180545Z_condA_effort_high.jsonl",
            benchmark="triviaplus"),
        note="claude-sonnet-5-cc, effort_high, n=600 on the pilot, Team seat.",
        # Its one recorded figure was at the removed S2, -0.090 [-0.165, -0.013]
        # (results/full_og_pilot_runs/raw_llm/tables_effort_high_sonnet5_subscription_run1/T1*.md).
        known={"S3": (-0.053, -0.133, 0.027), "S1": (-0.098, -0.168, -0.026)},
        known_source=_D123_SOURCE,
    ),
    "opus-pilot": Contrast(
        name="opus-pilot",
        scientific=Side(
            "ClimateCheck (Opus 5, effort_high)", _PILOT,
            _PRED / "predictions_20260819T203303Z_condA_effort_high.jsonl",
            benchmark="climatecheck"),
        general=Side(
            "TRIVIA+ (Opus 5, effort_high)", _PILOT,
            _PRED / "predictions_20260819T203303Z_condA_effort_high.jsonl",
            benchmark="triviaplus"),
        note=(
            "claude-opus-5-cc, effort_high, n=600 on the pilot, Max seat. ⚠️ At S2 "
            "(the scope since removed) its domain delta flipped verdict against Sonnet's "
            "on the same items — Sonnet's interval excluded zero, Opus's covered it, "
            "while the point estimates differed by 0.020 and the intervals overlapped "
            "almost entirely. Both are consistent with a modest scientific-domain penalty "
            "measured imprecisely; neither should be read as a finding on its own."
        ),
        # Its one recorded figure was at the removed S2, -0.070 [-0.144, +0.006]
        # (results/full_og_pilot_runs/raw_llm/tables_effort_high_opus5_subscription/T1*.md).
        known={"S3": (-0.047, -0.119, 0.026), "S1": (-0.093, -0.160, -0.025)},
        known_source=_D123_SOURCE,
    ),
}


#: What must agree between the two sides of a domain contrast. Every one of these is
#: already carried on each prediction row; none was being read.
_PROVENANCE_FIELDS: Final[tuple[str, ...]] = (
    "model", "provider", "prompt_condition", "sub_condition", "detector",
    "claim_format", "prompt_sha256",
)


def _provenance(
    items: Sequence[dict[str, Any]], preds: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """What produced this side's predictions, read off the rows themselves.

    This is the module's most important guard. Without it nothing binds a predictions
    file to the run that produced it, so a contrast could be handed two files from
    different detectors and would render the result as a domain delta. Demonstrated:
    pointing `refchecker-pilot`'s general side at the unwrapped `direct` predictions
    gave ΔBA = -0.135 [-0.210, -0.058] at S2 (a scope since removed), excluding zero,
    under a "domain delta" heading: a **detector** difference, labelled a domain one.

    That was caught only by the recorded-figure check, which exists on the contrasts
    that need it least. **`matched-arms` has no recorded figure**, so on the one contrast
    this module exists for the same mistake would have exited 0 with a plausible
    interval: scientific arm on Sonnet, general arm on Nemotron, printed as ΔBA.

    Values are collected as sets, so a side that is itself internally mixed is visible
    rather than silently reduced to its first row.
    """
    found: dict[str, set[str]] = {field: set() for field in _PROVENANCE_FIELDS}
    for item in items:
        record = preds.get(item["item_id"])
        if record is None:
            continue
        for field in _PROVENANCE_FIELDS:
            value = record.get(field)
            if value is not None:
                found[field].add(str(value))
    return {field: sorted(values) for field, values in found.items() if values}


def _side_stats(triples: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    """Cluster bookkeeping required beside every interval."""
    clusters = Counter(c for _, _, c in triples)
    n = len(triples)
    sizes = list(clusters.values())
    b_eff = (sum(s * s for s in sizes) / n) if n else 0.0
    return {
        "n": n,
        "clusters": len(clusters),
        "items_per_cluster_mean": round(n / len(clusters), 4) if clusters else 0.0,
        # Kish's effective cluster size, not the design effect. The deff is
        # 1 + (b_eff - 1) * rho; score.py measures the real one from the bootstrap as
        # (se_cluster/se_item)**2 and it is smaller. Named apart so the two are not
        # reconciled.
        "effective_cluster_size_kish": round(b_eff, 4),
        "effective_n_at_rho_1_floor": round(n / b_eff, 1) if b_eff else 0.0,
        "gold": dict(Counter(g for g, _, _ in triples)),
    }


def compare(
    contrast: Contrast,
    *,
    scientific_predictions: Path | None = None,
    general_predictions: Path | None = None,
    seed: int = SEED,
    resamples: int | None = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Compute ΔBA at every scope, with a cluster bootstrap on each side."""
    # Recorded, because the rendered caption cites the default and a reader cannot otherwise
    # tell whether it was honoured. `--resamples 1` produced
    # `S3 +0.010 [-0.063, -0.063]` (an interval that does not contain its own point
    # estimate) under a caption asserting the default, and exited 0. The point estimate is
    # bootstrap-independent by design, so the recorded-figure check cannot catch it.
    effective_resamples = BOOTSTRAP_RESAMPLES if resamples is None else resamples
    result: dict[str, Any] = {
        "contrast": contrast.name,
        "note": contrast.note,
        "seed": seed,
        "resamples": effective_resamples,
        "resamples_is_protocol_default": effective_resamples == BOOTSTRAP_RESAMPLES,
        "sides": {},
        "scopes": {},
    }
    if resamples is not None and resamples != BOOTSTRAP_RESAMPLES:
        logger.warning(
            "resamples=%d, NOT the default %d — every interval below is a different "
            "quantity from the ones in results/*/*/tables_*/",
            resamples, BOOTSTRAP_RESAMPLES)
    kwargs: dict[str, Any] = {"seed": seed}
    if resamples is not None:
        kwargs["resamples"] = resamples

    loaded: dict[str, Any] = {}
    for key, side, override in (
        ("scientific", contrast.scientific, scientific_predictions),
        ("general", contrast.general, general_predictions),
    ):
        items, pred_path = side.load(override)
        preds = load_predictions(pred_path)
        # Three returns, not two. An `unsure` (condition UN's fourth verdict) counted as
        # a parse failure would give a condition-`UN` side that abstained on more than 5%
        # of items the 5% void banner in the published markdown: a deliberate answer
        # attributed to the error path, which is exactly the wrong conclusion the
        # three-bucket rule exists to prevent. 0 on every other condition.
        triples, failures, n_unsure = scored_triples(items, preds)

        # `unsure` is attempted (the call was made and answered), so it belongs on
        # this side of the subtraction. Leaving it out would report every abstention as
        # an item that was never called: the incomplete-run failure mode in reverse.
        missing = len(items) - len(triples) - failures - n_unsure
        attempted = len(triples) + failures + n_unsure
        # Divided by rows attempted, not by the item file. The void rule judges the failure
        # rate among items that were actually called, and `score_cell` divides the same
        # way; dividing by the item file dilutes it by exactly the coverage shortfall
        # and understates the void gate in the unsafe direction. Measured: a side that
        # stopped at 150 of 300 with 11 failures is 7.3% (VOID) and was reported as 3.7%.
        rate = failures / attempted if attempted else 0.0
        stats = _side_stats(triples)
        stats.update({
            "label": side.label,
            "items_file": str(side.items),
            "predictions_file": str(pred_path),
            "items_in_file": len(items),
            "attempted": attempted,
            "parse_failures": failures,
            "parse_failure_rate": round(rate, 4),
            # Its own count and its own rate, over the same attempted denominator
            # the failure rate uses so the two are readable side by side.
            # Never added into `parse_failure_rate`: `voided_over_5pct` below is
            # computed from that rate alone and must stay that way.
            "n_unsure": n_unsure,
            "unsure_rate": round(n_unsure / attempted if attempted else 0.0, 4),
            "parse_failure_rate_of_item_file": round(
                failures / len(items) if items else 0.0, 4),
            "voided_over_5pct": rate > VOID_THRESHOLD,
            "provenance": _provenance(items, preds),
            # A run that exits 0 is not evidence every item was
            # attempted. An item present in the item file and absent from the
            # predictions was never scored at all, and nothing else surfaces it.
            "unattempted": missing,
        })
        if rate > VOID_THRESHOLD:
            logger.warning("%s: parse-failure rate %.1f%% exceeds the 5%% void "
                           "threshold", side.label, rate * 100)
        if missing:
            logger.warning("%s: %d item(s) in the item file have no prediction row",
                           side.label, missing)
        result["sides"][key] = stats
        loaded[key] = triples
        result["sides"][key]["_item_ids"] = {i["item_id"] for i in items}

    # The precondition for independent resampling, enforced rather than assumed.
    # `delta_with_ci` resamples the two sides independently, which is correct only
    # because they are disjoint item sets. Overlap would make the two draws share items,
    # understate the delta's variance and produce an interval that is too narrow,
    # silently, with no error anywhere. It is exactly the defect already recorded against
    # using `delta_with_ci` for one item set measured twice.
    ids_a = result["sides"]["scientific"].pop("_item_ids")
    ids_b = result["sides"]["general"].pop("_item_ids")
    overlap = ids_a & ids_b
    if overlap:
        raise ValueError(
            f"the two sides of contrast {contrast.name!r} share {len(overlap)} "
            f"item_id(s) — first few {sorted(overlap)[:5]}. They must be disjoint: "
            f"`delta_with_ci` resamples them independently, so an overlap makes the "
            f"interval too narrow and it will not say so."
        )
    result["sides_disjoint"] = True
    result["shared_predictions_file"] = (
        result["sides"]["scientific"]["predictions_file"]
        == result["sides"]["general"]["predictions_file"]
    )

    # Without this check a side with nothing scored reaches `np.percentile` on an empty
    # array and dies with `IndexError: index -1 is out of bounds`, naming neither side nor file.
    for key, stats in result["sides"].items():
        if stats["n"] == 0:
            raise ValueError(
                f"the {stats['label']} has ZERO scored items: none of the "
                f"{stats['items_in_file']} items in {stats['items_file']} has a usable "
                f"prediction in {stats['predictions_file']}. Those two files are "
                f"probably not from the same run."
            )

    # The provenance guard. A domain delta is only a domain delta if the detector,
    # the arm and the prompt are held constant across the two sides. Refuse rather than
    # warn: a warning on a research number is a warning that gets read after the number.
    disagree = {
        field: {
            "scientific": result["sides"]["scientific"]["provenance"].get(field),
            "general": result["sides"]["general"]["provenance"].get(field),
        }
        for field in _PROVENANCE_FIELDS
        if (result["sides"]["scientific"]["provenance"].get(field)
            != result["sides"]["general"]["provenance"].get(field))
    }
    if disagree and not allow_mismatch:
        lines = "\n".join(
            f"    {f}: scientific={v['scientific']} vs general={v['general']}"
            for f, v in disagree.items()
        )
        raise ValueError(
            f"the two sides of contrast {contrast.name!r} were NOT produced by the same "
            f"detector, arm or prompt, so their difference is not a domain effect:\n"
            f"{lines}\n"
            f"  Whatever varies here varies WITH the domain and cannot be separated "
            f"from it. Point both sides at runs of the same arm, or pass "
            f"allow_mismatch=True if the difference is deliberate and you intend to "
            f"report what actually varied."
        )
    result["provenance_agrees"] = not disagree
    result["provenance_disagreements"] = disagree
    result["provenance"] = {
        field: values for field, values
        in result["sides"]["scientific"]["provenance"].items()
        if field not in disagree
    }

    for scope in SCOPES:
        a, labels = _project(loaded["scientific"], scope)
        b, _ = _project(loaded["general"], scope)
        interval: Interval = delta_with_ci(a, b, labels, _metric, **kwargs)
        # Rounded to 6dp, not to the 3dp everything downstream prints at. Rounding
        # here and formatting again later is a double round: the old S2 delta (a scope
        # since removed) was -0.152507, which is -0.153 at 3dp, but round(x, 4) = -0.1525
        # formatted as `.3f` gives "-0.152", so a 4dp round reported the then-headline
        # domain figure one thousandth off its own record and called it a mismatch.
        row: dict[str, Any] = {
            "ba_scientific": round(_ba(loaded["scientific"], scope), 6),
            "ba_general": round(_ba(loaded["general"], scope), 6),
            "delta": round(interval.point, 6),
            "lo": round(interval.lo, 6),
            "hi": round(interval.hi, 6),
            "se": round(interval.se, 6),
            "excludes_zero": not (interval.lo <= 0.0 <= interval.hi),
            "n_scientific": len(a[0]),
            "n_general": len(b[0]),
        }
        if contrast.known and scope in contrast.known:
            point, lo, hi = contrast.known[scope]
            row["recorded"] = {"delta": point, "lo": lo, "hi": hi}
            # The point estimate is deterministic (it does not touch the bootstrap),
            # so it must reproduce to rounding or something is genuinely different. The
            # interval depends on the seed and the resample count, so it is compared but
            # not required to match to the last digit.
            # Compared at the recorded precision. The recorded figures are given to
            # three decimals, so demanding more is demanding precision that was never
            # published, and an absolute tolerance would call -0.152507 against a
            # recorded -0.153 a near-miss when they are the same number.
            row["point_reproduces"] = round(interval.point, 3) == round(point, 3)
            row["ci_max_abs_diff"] = round(
                max(abs(round(interval.lo, 3) - lo), abs(round(interval.hi, 3) - hi)), 4)
        result["scopes"][scope] = row

    if contrast.known is not None:
        unknown_scopes = set(contrast.known) - set(SCOPES)
        if unknown_scopes:
            raise ValueError(
                f"contrast {contrast.name!r} records figures for {sorted(unknown_scopes)},"
                f" which are not scopes ({SCOPES}). A typo here makes validation pass "
                f"vacuously — it would check nothing and report success."
            )
        checked = [s for s in SCOPES if s in contrast.known]
        if not checked:
            raise ValueError(
                f"contrast {contrast.name!r} has a `known` block that names no scope, so "
                f"validation would succeed without checking anything"
            )
        result["validation"] = {
            "source": contrast.known_source,
            "scopes_checked": checked,
            "all_points_reproduce": all(
                result["scopes"][s].get("point_reproduces") for s in checked),
            "worst_ci_diff": max(
                (result["scopes"][s]["ci_max_abs_diff"] for s in checked), default=0.0),
        }
    return result


def render(result: dict[str, Any]) -> str:
    """Markdown. Counts and metrics only, no source text, so it is committable."""
    sci, gen = result["sides"]["scientific"], result["sides"]["general"]
    out: list[str] = [
        f"# Domain delta — `{result['contrast']}`",
        "",
        f"**ΔBA = BA(scientific) − BA(general)**, cluster bootstrap on each side "
        f"(seed {result['seed']}, **{result['resamples']:,} resamples**"
        + (", the default)" if result["resamples_is_protocol_default"]
           else " — ⛔ **NOT the default 10,000**, so every interval below is a different "
                "quantity from the ones in `results/*/*/tables_*/`)")
        + ". Generated by `python -m analysis.domain_delta`; no number here is typed by "
          "hand.",
        "",
        result["note"],
        "",
        "## The sides",
        "",
        "| | scientific | general |",
        "|---|---|---|",
        f"| set | {sci['label']} | {gen['label']} |",
        f"| items file | `{sci['items_file']}` | `{gen['items_file']}` |",
        f"| predictions | `{Path(sci['predictions_file']).name}` "
        f"| `{Path(gen['predictions_file']).name}` |",
        f"| items | {sci['items_in_file']} | {gen['items_in_file']} |",
        f"| scored | {sci['n']} | {gen['n']} |",
        f"| parse failures | {sci['parse_failures']} "
        f"({sci['parse_failure_rate']:.1%}) | {gen['parse_failures']} "
        f"({gen['parse_failure_rate']:.1%}) |",
        # Its own row, beneath the failures and never inside them, so the
        # accounting line reconciles honestly on a condition-UN side.
        *([f"| declared `unsure` | {sci.get('n_unsure', 0)} "
           f"({sci.get('unsure_rate', 0.0):.1%}) | {gen.get('n_unsure', 0)} "
           f"({gen.get('unsure_rate', 0.0):.1%}) |"]
          if sci.get("n_unsure") or gen.get("n_unsure") else []),
        f"| never attempted | {sci['unattempted']} | {gen['unattempted']} |",
        f"| clusters | {sci['clusters']} | {gen['clusters']} |",
        f"| items/cluster | {sci['items_per_cluster_mean']:.2f} "
        f"| {gen['items_per_cluster_mean']:.2f} |",
        f"| b_eff (Kish) | {sci['effective_cluster_size_kish']:.2f} "
        f"| {gen['effective_cluster_size_kish']:.2f} |",
        f"| eff. n at rho=1 (floor) | {sci['effective_n_at_rho_1_floor']:.0f} "
        f"| {gen['effective_n_at_rho_1_floor']:.0f} |",
        "",
        "### What produced these predictions",
        "",
        "A difference between the two sides is only a **domain** difference if the "
        "detector, the arm and the prompt are the same on both. These are read off the "
        "prediction rows themselves, and a disagreement stops the run.",
        "",
        "| field | scientific | general |",
        "|---|---|---|",
    ]
    fields = sorted(set(sci.get("provenance", {})) | set(gen.get("provenance", {})))
    for field in fields:
        a = ", ".join(sci.get("provenance", {}).get(field, [])) or "—"
        b = ", ".join(gen.get("provenance", {}).get(field, [])) or "—"
        flag = "" if a == b else "  ⛔ **DIFFERS**"
        out.append(f"| `{field}` | {a} | {b}{flag} |")
    if not fields:
        out.append("| *(the prediction rows carry no provenance fields)* | — | — |")
    out += [
        "",
        ("✅ Both sides agree on every recorded field."
         if result.get("provenance_agrees", True)
         else "⛔ **The sides DISAGREE on a field above** — whatever varies there varies "
              "WITH the domain and cannot be separated from it. This page was produced "
              "with the mismatch deliberately allowed."),
        "",
    ]
    if result.get("shared_predictions_file"):
        out += [
            "⚠️ **Both sides read the SAME predictions file** — this is one run split by "
            "the `benchmark` field, not two independent runs. The two sides are still "
            "**disjoint item sets** (verified: zero shared `item_id`, zero shared "
            "cluster), which is the precondition for resampling them independently. But "
            "they share a detector, a session and a decoding draw, so nothing here "
            "separates a domain effect from a run-level one.",
            "",
        ]
    for side in (sci, gen):
        # Said before the void banner, because on a condition-UN side the two
        # numbers are adjacent and a reader who conflated them would draw the opposite
        # conclusion: an abstention is a successful forced tool call, not a failure.
        if side.get("n_unsure"):
            out += [f"⭐ **{side['label']}: {side['n_unsure']} item(s) "
                    f"({side['unsure_rate']:.1%}) DECLARED `unsure`** (condition `UN`). "
                    f"Excluded from every figure below, counted here, and "
                    f"**not** part of the parse-failure rate — the 5% void rule "
                    f"judges that rate alone. ⛔ So this side's BA is computed on a "
                    f"smaller, self-selected set than the other's, and the delta is not "
                    f"a like-for-like comparison; see `analysis/unsure_migration.py`.",
                    ""]
        if side["voided_over_5pct"]:
            out += [f"⛔ **{side['label']} exceeds the 5% parse-failure threshold "
                    f"({side['parse_failure_rate']:.1%}) — that stratum is VOID.**", ""]
        if side["unattempted"]:
            out += [f"⛔ **{side['unattempted']} item(s) of {side['label']} have no "
                    f"prediction row at all** — the run did not cover its item file. "
                    f"Every figure below is computed over what was actually scored.", ""]

    out += [
        "## The delta",
        "",
        "| scope | BA scientific | BA general | ΔBA | 95% CI | excludes 0? |",
        "|---|---:|---:|---:|---|---|",
    ]
    for scope in SCOPES:
        r = result["scopes"][scope]
        head = "**S3**" if scope == "S3" else scope
        out.append(
            f"| {head} | {r['ba_scientific']:.3f} | {r['ba_general']:.3f} "
            f"| {r['delta']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] "
            f"| {'**yes**' if r['excludes_zero'] else 'no'} |"
        )
    out += [
        "",
        "**S3 is the headline** — three classes, every item kept (S2 was removed: it "
        "dropped every item whose gold is `not_mentioned`). S1 is supported vs. unsupported "
        "over every item. A negative delta means the detector does **worse** on the "
        "scientific side.",
        "",
        "⛔ **No McNemar test, and that is not an omission.** McNemar counts discordant "
        "pairs on the *same* items scored twice; the two sides here are disjoint item "
        "sets, so it is undefined. `delta_with_ci` resamples the two sides "
        "independently for the same reason, which is correct for a contrast and would "
        "be wrong for one item set measured twice.",
        "",
        "⚠️ **Generation variance is in none of these intervals.** The bootstrap "
        "resamples items; two byte-identical re-asks of one detector agreed on 91.9% of "
        "verdicts, 96% of the flips involving `not_mentioned`. Every interval "
        "above is anti-conservative by an unmeasured amount.",
        "",
    ]
    if sci["effective_n_at_rho_1_floor"] and gen["effective_n_at_rho_1_floor"]:
        ratio = (gen["effective_n_at_rho_1_floor"]
                 / max(sci["effective_n_at_rho_1_floor"], 1e-9))
        item_ratio = gen["n"] / max(sci["n"], 1)
        out += [
            f"⚠️ **Cluster structure differs between the sides.** The scientific side "
            f"carries {sci['items_per_cluster_mean']:.2f} items per cluster against "
            f"{gen['items_per_cluster_mean']:.2f}, so at the ρ=1 **worst case** the "
            f"general side would hold {ratio:.1f}x the effective sample size on "
            f"{item_ratio:.1f}x the items.",
            "",
            "⛔ **That is a floor, not a measurement, and on this project's data the "
            "measured relationship has gone the other way.** The design effect "
            "actually needed is `(se_cluster/se_item)²`, which `score.py` measures "
            "from the bootstrap and `report.py` prints in T1 — and on the pilot "
            "contrasts T1's measured effective n is *larger* for the scientific side, "
            "not smaller, because its intra-cluster correlation is nowhere near 1. Read "
            "the measured figures out of the run's own T1; the column above is only "
            "useful for the thing it can do that T1 cannot — bound the power **before "
            "any call is made**.",
            "",
        ]

    if "validation" in result:
        v = result["validation"]
        out += [
            "## Regression pin against the recorded figures",
            "",
            f"Source: {v['source']}.",
            "",
            "⛔ **This is a regression pin, NOT independent confirmation.** The recorded "
            "figures were produced by `score.delta_with_ci` at seed 20260731 with "
            "10,000 resamples, and this module calls the same function, at the same "
            "seed, over the same predictions, through helpers imported from the module "
            "that produced them. Agreement is guaranteed by construction. What it "
            "genuinely proves is that the **configuration** is right — the right "
            "predictions file, the right item file, the right benchmark filter, the "
            "right scope projection, and no double-round in the print path. It proves "
            "nothing about whether balanced accuracy, the projection or the bootstrap "
            "are themselves correct.",
            "",
            "| scope | recorded ΔBA | recomputed | point reproduces? | max CI diff |",
            "|---|---|---|---|---:|",
        ]
        for scope in v["scopes_checked"]:
            r = result["scopes"][scope]
            k = r["recorded"]
            out.append(
                f"| {scope} | {k['delta']:+.3f} [{k['lo']:+.3f}, {k['hi']:+.3f}] "
                f"| {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                f"| {'yes' if r['point_reproduces'] else '**NO**'} "
                f"| {r['ci_max_abs_diff']:.4f} |"
            )
        out += [
            "",
            "⭐ The **point estimate does not touch the bootstrap**, so it must "
            "reproduce exactly; a mismatch there means the sides, the item file or the "
            "scope projection differ, not that the resampling drew differently. The "
            "interval depends on the seed and the resample count, so a small difference "
            "there is expected if the recorded figure was computed with either changed.",
            "",
        ]
    return "\n".join(out) + "\n"


def _final_benchmark(args: argparse.Namespace) -> int | None:
    """The domain gap of one run on the final matched benchmark (its scientific half and its general
    half), on both versions with every grading, through ``analysis.final_benchmark_stats``. Returns None when
    neither file is a final-benchmark run, so every other contrast takes ``_main``'s path unchanged. Writes
    only to an output path given explicitly (no derived default)."""
    from analysis import final_benchmark_stats as FS

    paths = [Path(p) for p in (args.scientific_predictions, args.general_predictions) if p]
    final = [FS.is_final_run(p) for p in paths]
    if not any(final):
        return None
    from src.artifacts import configure_console, write_text_retry
    configure_console()
    if len(paths) != 2 or not all(final):
        print("\nREFUSED: a run on the final matched benchmark is compared with ITSELF here (its domain gap): give "
              "its scientific half as --scientific-predictions and its general half as --general-predictions.")
        return 1
    try:
        # a run made on the big pilot is scored there; --bigpilot cuts a full-benchmark run to it (reuse)
        run = FS.load_run(paths, allow_mixed=args.allow_mismatch, cut=args.bigpilot,
                          allow_routes=args.allow_mixed_routes)
    except FS.FinalStatsError as exc:
        print(f"\nREFUSED: {exc}")
        return 1
    problem = FS.require_complete(run, allow_partial=args.allow_partial)
    if problem:
        print(f"\nREFUSED: {problem}\nNothing was written.")
        return 1
    text, result = FS.render_arm_deltas(run, resamples=args.resamples or BOOTSTRAP_RESAMPLES, seed=args.seed)
    print(text)
    targets = ((args.json_out, FS.to_json(result) + "\n"), (args.md_out, text))
    for target, payload in targets:
        if target in (None, "-"):
            continue
        if target == "auto":
            print("  --md-out auto names a shipped contrast's write-up; give a path to write this one.")
            continue
        write_text_retry(Path(target), payload)
        print(f"  wrote {target}")
    return 0


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contrast", default="refchecker-pilot", choices=sorted(CONTRASTS),
                        help="which pair of scored sets to compare")
    parser.add_argument("--scientific-predictions", default=None,
                        help="predictions for the scientific side (required for "
                             "--contrast matched-arms, which has no default)")
    parser.add_argument("--general-predictions", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resamples", type=int, default=None,
                        help="bootstrap resamples; defaults to 10,000")
    parser.add_argument("--allow-mismatch", action="store_true",
                        help="proceed even when the two sides were produced by "
                             "different detectors, arms or prompts. Off by default: "
                             "whatever varies varies WITH the domain.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="proceed even when a side has items with no prediction "
                             "row. Off by default: a delta over a partial arm reads as "
                             "a finished one.")
    parser.add_argument("--bigpilot", action="store_true",
                        help="score a run of the final matched benchmark on the BIG PILOT, cutting its "
                             "files' rows to the big pilot's statements (every one must have a row). A run made on "
                             "the big pilot is scored there without it")
    parser.add_argument("--allow-mixed-routes", action="store_true",
                        help="one model's answers may come through two routes (the claim-fix continuation); "
                             "only the model key and provider may differ, and the routes are printed")
    parser.add_argument("--json-out", default=None,
                        help="default: results/comparisons/domain_delta_<contrast>.json "
                             "(src/paths.py). Pass `-` to skip writing it.")
    parser.add_argument("--md-out", default=None,
                        help="the write-up. NOT written unless asked: the narrative "
                             "belongs with the other write-ups, and `--md-out auto` puts it at "
                             "domain_delta_<contrast>.md there (src/paths.py's comparison_md).")
    args = parser.parse_args(argv)

    final = _final_benchmark(args)
    if final is not None:
        return final

    # Placement is derived, never typed. `src/paths.py` is the single source of truth
    # for the results/ layout, so a comparison cannot land back at the top level by
    # someone forgetting the flag. `-` opts out; `auto` asks for the derived path.
    from src.paths import comparison_json, comparison_md
    stem = f"domain_delta_{args.contrast.replace('-', '_')}"
    if args.json_out is None:
        args.json_out = str(comparison_json(stem))
    elif args.json_out == "-":
        args.json_out = None
    if args.md_out == "auto":
        args.md_out = str(comparison_md(stem))

    from src.artifacts import configure_console, write_text_retry
    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    contrast = CONTRASTS[args.contrast]
    if contrast.unreproducible:
        print(f"\nCONTRAST {contrast.name!r} CANNOT BE RECOMPUTED.\n")
        print(contrast.unreproducible)
        if contrast.known:
            print(f"\nRecorded figure, for the record: "
                  f"{ {k: v for k, v in contrast.known.items()} }")
            print(f"Source: {contrast.known_source}")
        return 1

    for side, override, flag in (
        (contrast.scientific, args.scientific_predictions, "--scientific-predictions"),
        (contrast.general, args.general_predictions, "--general-predictions"),
    ):
        if side.predictions is None and override is None:
            print(f"\n{flag} is required for --contrast {args.contrast}: the "
                  f"{side.label} has not been run, so this module has no committed "
                  f"predictions file to read.")
            print("\nThe matched arms are built and frozen but NOT run. To produce the "
                  "number this module exists for:")
            print(f"    python -m src.run --items {side.items} --sub <arm> --pilot")
            print("    ...then pass the resulting predictions file here.")
            print("⛔ Do NOT pass --benchmark, --limit or --balanced.")
            return 1
        if not side.items.exists():
            print(f"\n{side.items} does not exist. Build it first:")
            print("    python -m src.sample_matched_arms")
            return 1
        # Without this, a configured-but-absent predictions file surfaces as a bare
        # FileNotFoundError traceback out of `load_predictions`, which says nothing
        # useful about which file is missing.
        chosen = Path(override) if override else side.predictions
        if chosen is not None and not chosen.exists():
            print(f"\n{chosen} does not exist, so the {side.label} cannot be scored.")
            if contrast.name == "matched-arms":
                # Not a missing artefact: the repository ships the pipeline and the two
                # constructed benchmarks, never results over them, so a matched-arm
                # contrast always needs predictions the caller made. Saying "report that
                # rather than working around it" here would send the reader hunting for a
                # file nobody lost.
                print("⭐ EXPECTED, not a gap. The repository ships no results over the "
                      "matched arms: run each arm with `python -m src.run` (one run per arm's item file), then "
                      "point --scientific-predictions / --general-predictions at the "
                      "predictions files those runs write.")
            else:
                print("If this is a contrast shipped with the module, its raw output is "
                      "missing from the repository — report that rather than working "
                      "around it. If you passed the path, check for a typo, and remember "
                      "that a resume mints a NEW run id and a new predictions file.")
            return 1

    try:
        result = compare(
            contrast,
            scientific_predictions=(Path(args.scientific_predictions)
                                    if args.scientific_predictions else None),
            general_predictions=(Path(args.general_predictions)
                                 if args.general_predictions else None),
            seed=args.seed,
            resamples=args.resamples,
            allow_mismatch=args.allow_mismatch,
        )
    except ValueError as exc:
        # The refusals — provenance mismatch, overlapping sides, an empty side — are
        # conditions a caller can fix, not bugs. A traceback buries the message that
        # says which.
        print(f"\nREFUSED: {exc}")
        return 1
    text = render(result)
    print()
    print(text)

    # The writes go after both gates below, and that ordering is load-bearing.
    # Writing first means a run that then exits 1 (a point that failed to reproduce,
    # or a side that was not fully scored) has already overwritten the committed
    # artifact with the result it is in the middle of refusing: the exit code says
    # "refused" and the file on disk says the opposite. This happened once: a full
    # `pytest` run left `domain_delta_refchecker_pilot.json` holding a 20-resample,
    # 178-item truncated side in place of the committed 10,000-resample, 294-item one.
    def _write() -> None:
        if args.json_out:
            write_text_retry(Path(args.json_out),
                             json.dumps(result, indent=2, sort_keys=True) + "\n")
            print(f"  wrote {args.json_out}")
        if args.md_out:
            write_text_retry(Path(args.md_out), text)
            print(f"  wrote {args.md_out}")

    if "validation" in result and not result["validation"]["all_points_reproduce"]:
        print("\n⛔ A recorded point estimate did NOT reproduce. Stop and report — the "
              "sides, the item file or the scope projection differ from what produced "
              "the recorded figure.")
        print("Nothing was written: the artifact on disk is untouched.")
        return 1

    # Applied here because this module owns its own exit semantics: a run that exits 0
    # is not evidence every item was attempted, and the matched arms are 1,248 and 2,550
    # items across days of resumes after spent usage windows, so a predictions file
    # covering 60% of an arm is the expected accident, not an exotic one. Measured on
    # exactly that: 180 of 300 ClimateCheck rows still produced ΔBA = -0.154 against the
    # full -0.153 (at S2, a scope since removed). The delta itself gives no hint at all;
    # only this does.
    short = {k: v["unattempted"] for k, v in result["sides"].items() if v["unattempted"]}
    if short and not args.allow_partial:
        print(f"\n⛔ INCOMPLETE: {short} item(s) have no prediction row at all, so a "
              f"side was not fully scored.")
        print("A delta over a partial arm looks entirely normal — it is close to the "
              "full one and carries a plausible interval — so this exits non-zero "
              "rather than letting it read as a finished result.")
        print("Point at the NEWEST predictions file for that arm (a resume mints a "
              "new run id and a new file containing every item finished so far), or "
              "pass --allow-partial if you are deliberately inspecting a partial run.")
        print("Nothing was written: the artifact on disk is untouched.")
        return 1
    _write()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
