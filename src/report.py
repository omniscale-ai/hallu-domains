"""Result tables T1-T9, plus T10 (length bands) and T11 (plain accuracy).

Reads a predictions file, joins it to the frozen item file for strata, and writes
markdown to ``results/tables/``. **Any number in a table is computed here, never typed
by hand.**

Tables that need data this phase does not yet produce (Condition B for T6, the
reasoning sub-condition for T8) are emitted as a stub naming exactly what is missing,
rather than silently omitted — an absent table reads as an oversight, a stub reads as a
plan.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Final, Iterable, Mapping, Sequence

from src.artifacts import configure_console, read_items, write_text_retry
from src.models import MODELS
from src.parse import PARSE_FAILURE, UNSURE
from src.schema import GOLD_3CLASS
from src.score import (
    BOOTSTRAP_RESAMPLES,
    LENGTH_BAND_NAMES,
    PARSE_FAILURE_VOID_THRESHOLD,
    SCOPES,
    SEED,
    CellResult,
    delta_with_ci,
    length_band,
    score_cell,
    select_scope,
    summarise_predictions,
    _balanced_accuracy,
    _confusion,
)

logger = logging.getLogger(__name__)

__all__ = ["build_all_tables", "join_predictions"]

TABLES_DIR: Final[Path] = Path("results/tables")

#: Where auto-numbered run directories are created, and the prefix they use.
RESULTS_DIR: Final[Path] = Path("results")
RUN_DIR_PREFIX: Final[str] = "run_"


def next_run_dir(base: Path = RESULTS_DIR, *, prefix: str = RUN_DIR_PREFIX) -> Path:
    """Return the first unused ``<base>/<prefix>N``, counting from 1.

    Table output used to default to a single ``results/tables/``, which `report.py`
    rewrites in place — so reporting a second sub-condition silently destroyed the
    first one's committed tables. Numbering the directory instead makes every report a
    new artifact and makes accidental loss impossible rather than merely discouraged.

    The scan is over existing directory names, not a counter file, so it stays correct
    if a run directory is renamed, archived or deleted by hand.

    Numbering is **monotonic, not gap-filling**: with `run_1`, `run_2` and `run_4`
    present this returns `run_5`, not `run_3`. Recycling a freed number would put a
    newer run behind an older one in sort order, and would make "look at run_3" mean two
    different things depending on when it was said.
    """
    base.mkdir(parents=True, exist_ok=True)
    used = {0}
    for path in base.iterdir():
        if path.is_dir() and path.name.startswith(prefix):
            suffix = path.name[len(prefix):]
            if suffix.isdigit():
                used.add(int(suffix))
    return base / f"{prefix}{max(used) + 1}"

_BALANCED_WARNING: Final[str] = (
    "> ⚠️ **Balanced by construction, not representative.** Natural prevalence is "
    "destroyed on purpose to buy per-class resolution at 300 items. Prevalence-weighted "
    "accuracy is meaningless here; balanced accuracy and per-class metrics are valid."
)

#: Plain-language gloss on the comparison scopes, emitted above any table whose rows are
#: split by scope. Both come from the **same** predictions — the detector is asked the
#: same question once, and the scopes are two ways of marking the same answer sheet. They
#: are not two runs, and the model is never told which is in play. Written out because
#: "S1 / S3" is unreadable to anyone who has not just read the scope definitions, and these
#: tables are meant to be read by people who have not.
#:
#: The former scope S2 (items whose true label is `not_mentioned` dropped) is gone, so
#: every scope here grades every item.
_SCOPE_EXPLAINER: Final[str] = "\n".join([
    "**What S1 and S3 mean.** The detector answers one question per item — "
    "`supported`, `contradicted`, or `not_mentioned`. The two scopes are two ways of "
    "grading that same answer, not two separate runs, and both use every item:",
    "",
    "| scope | the question it grades | how answers are collapsed | items used |",
    "|---|---|---|---|",
    "| **S1** | *Is this statement backed by the source — yes or no?* | `supported` → "
    "grounded; `contradicted` **and** `not_mentioned` → not grounded | all |",
    "| **S3** | *Which of the three is it?* | nothing collapsed; the label must match "
    "exactly | all |",
    "",
    "**S3's balanced accuracy is the headline**: the mean of the three labels' "
    "recalls, so its chance level is 1/3 whatever the label mix — always answering the "
    "most common label scores exactly chance.",
    "",
    "There is no S2: the scope that dropped every item whose true label is "
    "`not_mentioned` was removed, because it threw part of the items away.",
])


#: Pretty names for the sampled-decoding footnote. Falls back to the registry key.
#: The ``-cc`` keys name the subscription CLI route, not the first-party API,
#: and the distinction belongs in the footnote: the two routes send different requests
#: and their reasoning fields mean different things (see `_sampled_decoding_footnote`).
_MODEL_DISPLAY: Final[dict[str, str]] = {
    "claude-sonnet-5": "Sonnet 5",
    "claude-sonnet-5-cc": "Sonnet 5 (subscription CLI)",
    "claude-opus-5-cc": "Opus 5 (subscription CLI)",
    "claude-sonnet-5-5-cc": "Sonnet 5.5 (subscription CLI)",
    "claude-opus-5-5-cc": "Opus 5.5 (subscription CLI)",
    # The direct API routes: the route is part of the name, as above, because the
    # API runs and the CLI runs of one model are not comparable byte for byte.
    "claude-sonnet-5-5-api": "Sonnet 5.5 (Anthropic API)",
    "claude-opus-5-5-api": "Opus 5.5 (Anthropic API)",
    "gpt-6-luna": "GPT-6 Luna (OpenAI API)",
}


def run_id_from_predictions(predictions_path: Path) -> str | None:
    """``predictions_<run_id>.jsonl`` → ``<run_id>``; ``None`` if it does not fit.

    The one place the predictions↔manifest naming convention is written down. Both the
    sampled-decoding footnote and T9 resolve a run through it, so a future change to the filename
    shape breaks one function rather than drifting silently between two.
    """
    stem = predictions_path.stem
    prefix = "predictions_"
    return stem[len(prefix):] if stem.startswith(prefix) and len(stem) > len(prefix) else None


def _load_run_manifest(manifest_dir: Path, run_id: str) -> dict[str, Any] | None:
    """The manifest for one run, as a raw dict, or ``None`` if absent or unreadable.

    Read as JSON rather than through :func:`manifest.load_manifest` on purpose: the
    committed manifests predate several fields, and a dataclass would fill those with
    defaults that read as measurements. ``.get()`` with an explicit fallback keeps an
    absent field visibly absent.
    """
    path = manifest_dir / f"{run_id}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("could not read manifest %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _sampled_decoding_footnote(
    predictions_path: Path, manifest_dir: Path
) -> str | None:
    """The sampled-decoding caveat, derived from the run's manifest — never hand-typed.

    A model whose registry entry carries ``temperature=None`` sends no sampling
    parameters at all (the Anthropic route rejects them), so its decoding is sampled
    and the cluster bootstrap — which resamples *items* — cannot see generation
    variance. Every table built from such a run carries this footnote automatically.

    The run is identified from the manifest matching the predictions filename
    (``predictions_<run_id>.jsonl`` → ``manifest/<run_id>.json``); when no manifest is
    found, the predictions records' own ``model`` field is the fallback, so a table
    built from a moved file still gets the caveat.

    **The reasoning sentence is decided by the data, not by the route.** A fixed clause
    asserting the run's reasoning lengths measure Anthropic's *summarized*
    thinking is true on the first-party API, and **false on the subscription CLI
    route, which returns thinking blocks but never thinking text**. Every one of
    the 600 rows of ``20260815T180545Z`` carries ``reasoning_chars: 0``, so such a clause
    would promise a measurement its predictions do not contain. Keying the
    clause on ``reasoning_chars`` rather than on a hard-coded list of routes means a
    future transport that *does* return summaries gets the summary wording with no
    edit here, and one that does not can never acquire the false claim.
    """
    model_keys: set[str] = set()
    run_id = run_id_from_predictions(predictions_path)
    data = _load_run_manifest(manifest_dir, run_id) if run_id else None
    if data:
        key = data.get("model_key") or data.get("model")
        if key:
            model_keys.add(key)
    predictions = read_items(predictions_path)
    if not model_keys:
        model_keys = {p.get("model") for p in predictions if p.get("model")}

    sampled = sorted(
        k for k in model_keys if k in MODELS and MODELS[k].temperature is None
    )
    if not sampled:
        return None
    display = ", ".join(_MODEL_DISPLAY.get(k, k) for k in sampled)
    # Any non-zero value means a reasoning trace really was returned and kept; all-zero
    # means the transport never handed one back, and the run has no reasoning length to
    # describe in either direction.
    has_reasoning_text = any(p.get("reasoning_chars") for p in predictions)
    reasoning_note = (
        "Reasoning lengths from this run measure Anthropic's *summarized* thinking, "
        "not a verbatim chain."
        if has_reasoning_text
        else "This run returned **no reasoning text at all** — `reasoning_chars` is 0 "
        "on every row, because the route records that the model thought without "
        "returning what it thought."
    )
    if not has_reasoning_text and {MODELS[k].provider_api for k in sampled} == {"openai"}:
        # The OpenAI route: its own reason, not the CLI's.
        reasoning_note = (
            "This run returned **no reasoning text at all** — the OpenAI Responses API never "
            "returns the reasoning itself and no summary is requested; `reasoning_tokens` on "
            "every row is the billed count of it.")
    return (
        f"> **Sampled decoding.** {display} does not accept `temperature` or "
        f"`seed`; decoding is sampled. Intervals reflect sampling variance across "
        f"items only and exclude generation variance, so they are anti-conservative. "
        f"The measured verdict flip rate (`python -m src.probe_stability`) is the "
        f"number to quote beside every interval from this run. {reasoning_note}"
    )


def _ba(gold, pred, labels) -> float:  # noqa: ANN001
    return _balanced_accuracy(_confusion(gold, pred, labels))


def _fmt(value: float | None, places: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{places}f}"


def _pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value * 100:.1f}%"


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _stub(number: str, title: str, missing: str) -> str:
    return (f"# {number} — {title}\n\n"
            f"**Not yet computable.** {missing}\n")


# ---------------------------------------------------------------------------------
# joining
# ---------------------------------------------------------------------------------
def join_predictions(
    items_path: Path, predictions_path: Path
) -> list[dict[str, Any]]:
    """Join predictions onto the frozen item file.

    The item file is authoritative for gold labels, strata and cluster ids; the
    predictions file contributes only ``pred_3class`` and parse bookkeeping. That
    asymmetry is deliberate — a predictions file cannot redefine the gold standard.
    """
    items = {i["item_id"]: i for i in read_items(items_path)}
    joined: list[dict[str, Any]] = []
    missing: list[str] = []
    for prediction in read_items(predictions_path):
        item = items.get(prediction["item_id"])
        if item is None:
            missing.append(prediction["item_id"])
            continue
        joined.append({
            **item,
            "pred_3class": prediction.get("pred_3class"),
            "parse_status": prediction.get("parse_status"),
            "prompt_condition": prediction.get("prompt_condition"),
            "sub_condition": prediction.get("sub_condition"),
            "completion_tokens": prediction.get("completion_tokens"),
        })
    if missing:
        raise ValueError(
            f"{len(missing)} predictions reference item_ids absent from {items_path}; "
            f"first few: {missing[:5]}. The predictions and the item file disagree."
        )
    logger.info("joined %d predictions against %d items", len(joined), len(items))
    return joined


#: The two dimensions a metric table can group its rows by.
GROUP_BENCHMARK: Final[str] = "benchmark"
GROUP_ARM: Final[str] = "arm"


def _row_arm(row: dict[str, Any]) -> str | None:
    """The matched arm a row belongs to, or ``None`` if it carries no arm."""
    strata = row.get("strata")
    return strata.get("arm") if isinstance(strata, dict) else None


def grouping_dimension(rows: Sequence[dict[str, Any]]) -> str:
    """Which field the metric tables group by - ``arm`` or ``benchmark``.

    - **``arm`` only when the rows span more than one matched arm**, i.e. a report
    merged across both arms. Every other run in this project carries zero arms (the
    pilot, both contamination draws, the census) or one, and keeps ``benchmark`` - so
    every existing table is byte-identical and this function is inert on them.

    Important: **grouping a merged report by `benchmark` would be silently wrong, which is
    the whole reason this exists.** The scientific arm contributes 153 CovidQA sentences
    whose ``benchmark`` is ``triviaplus``; a ``triviaplus`` row would therefore blend
    them into the general arm's 2,550 and the matched design would disappear into an
    average - no error, a plausible table, and the wrong number under the heading the
    project reads as the domain result.

    Raises ``ValueError`` when arms are present but not on every row. That is a merge of
    an arm file with a non-arm one, and there is no honest grouping of it: falling back
    to ``benchmark`` would produce exactly the silent blend described above.
    """
    arms = {a for a in (_row_arm(r) for r in rows) if a}
    if len(arms) <= 1:
        return GROUP_BENCHMARK
    unarmed = [r["item_id"] for r in rows if not _row_arm(r)]
    if unarmed:
        raise ValueError(
            f"these rows span {len(arms)} matched arms ({', '.join(sorted(arms))}) but "
            f"{len(unarmed)} of {len(rows)} carry no `strata.arm` - first few: "
            f"{unarmed[:5]}. A matched-arm report cannot be merged with a non-arm one: "
            f"grouping the result by `benchmark` would blend the arms together "
            f"silently. Report them separately."
        )
    return GROUP_ARM


#: The order arm groups appear in, and therefore the sign of T1's delta.
#: Important: this is load-bearing, not cosmetic. Alphabetically `general` sorts before
#: `scientific`, which would print `Δ BA (general − scientific)` — the correct magnitude
#: with the sign inverted against every other delta in this project (T1's own
#: `climatecheck − triviaplus`, and `analysis/domain_delta.py`, which reports
#: scientific-minus-general) under an identical heading. Benchmark groups are unaffected
#: and stay alphabetical, so no existing table moves.
ARM_ORDER: Final[tuple[str, ...]] = ("scientific", "general")


def _group_sort_key(dimension: str, label: str) -> tuple[int, int, str]:
    """Sort key for one group label — arms in `ARM_ORDER`, everything else A-Z."""
    if dimension == GROUP_ARM and label in ARM_ORDER:
        return (0, ARM_ORDER.index(label), "")
    return (1, 0, label)


def group_of(row: dict[str, Any], dimension: str) -> str:
    """The group label of one row under ``dimension``."""
    if dimension == GROUP_ARM:
        return _row_arm(row) or ""
    return row["benchmark"]


def grouped(
    rows: Sequence[dict[str, Any]]
) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """``(dimension, {label: rows})``, label-sorted. The grouping every table uses."""
    dimension = grouping_dimension(rows)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[group_of(row, dimension)].append(row)
    order = sorted(out, key=lambda label: _group_sort_key(dimension, label))
    return dimension, {k: out[k] for k in order}


def _cells(rows: list[dict[str, Any]], resamples: int) -> dict[str, CellResult]:
    return {
        scope: score_cell(rows, scope=scope, resamples=resamples)
        for scope in SCOPES
    }


def _metric_row(label: str, cell: CellResult,
                *, with_unsure: bool = False) -> list[str]:
    """One row of a T1-shaped table.

    ``with_unsure`` is ``False`` for every caller but condition ``UN``'s tables, and when it is
    ``False`` the returned row has exactly the columns it has always had — so every
    existing table is byte-identical. It is set only when the rows being tabulated
    actually contain a declared ``unsure``, which only condition ``UN`` can produce.

    The abstention column sits beside ``parse-fail``, never inside it. The protocol voids a
    stratum on the parse-failure rate, and an abstention is a successful forced tool
    call — merging the two would void an arm at any abstention rate above 5%.
    """
    ci = cell.ci.get("balanced_accuracy")
    n_eff = cell.effective_n.get("balanced_accuracy")
    deff = cell.design_effect.get("balanced_accuracy")
    notes = []
    if cell.stratum_void:
        notes.append("VOID")
    if deff is not None and math.isfinite(deff) and deff < 1:
        notes.append("deff<1 †")
    if with_unsure and cell.n_unsure:
        notes.append("self-selected ‡")
    row = [
        label, str(cell.n_scored),
        str(cell.n_clusters or "—"),
        _fmt(deff, 2) if deff is not None and math.isfinite(deff) else "—",
        _fmt(n_eff, 0) if n_eff and math.isfinite(n_eff) else "—",
        f"{_fmt(cell.balanced_accuracy)} [{_fmt(ci.lo)}, {_fmt(ci.hi)}]" if ci
        else _fmt(cell.balanced_accuracy),
        _fmt(cell.macro_f1), _fmt(cell.binary_f1), _fmt(cell.binary_precision),
        _fmt(cell.binary_recall), _pct(cell.parse_failure_rate),
    ]
    if with_unsure:
        row.append(f"{cell.n_unsure} ({_pct(cell.unsure_rate)})")
    row.append(" ".join(notes))
    return row


def scored_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows that enter a metric: not a parse failure, not missing, not ``unsure``.

    The single place this module decides what "scored" means. Six call sites spelling out
    ``pred_3class not in (None, PARSE_FAILURE)`` each would be correct
    while there are exactly two ways not to be scored, and silently wrong the moment a
    third arrives: a declared ``unsure`` would be passed to ``select_scope`` and
    into a confusion matrix that has no column for it.

    ``unsure`` is excluded here and counted separately, never merged into the
    parse-failure rate (the 5% void rule judges that rate alone) and never mapped onto
    ``not_mentioned``.

    Identical to that expression on every predictions file without an ``unsure`` row.
    """
    return [r for r in rows
            if r.get("pred_3class") not in (None, PARSE_FAILURE, UNSURE)]


def n_unsure(rows: Iterable[dict[str, Any]]) -> int:
    """How many rows declared ``unsure``. 0 on every condition but ``UN``."""
    return sum(1 for r in rows if r.get("pred_3class") == UNSURE)


def has_unsure(rows: Sequence[dict[str, Any]]) -> bool:
    """Did any row declare ``unsure``?

    The single switch every table in this module consults, so the abstention column and
    its caveat appear together or not at all. ``False`` for every condition but ``UN``,
    which is what keeps every
    existing table byte-identical.
    """
    return any(r.get("pred_3class") == UNSURE for r in rows)


#: No MCC column (the Matthews correlation coefficient was dropped everywhere).
_MAIN_HEADERS: Final[tuple[str, ...]] = (
    "row", "n", "clusters", "deff", "eff. n", "BA [95% CI]", "macro-F1", "bin-F1",
    "P", "R", "parse-fail", "note",
)

#: ``_MAIN_HEADERS`` with the abstention column spliced in before ``note``.
#: Used only when :func:`has_unsure` is true, so the tuple above is what every existing
#: table still renders.
_MAIN_HEADERS_UNSURE: Final[tuple[str, ...]] = (
    *_MAIN_HEADERS[:-1], "unsure", _MAIN_HEADERS[-1],
)


def _main_headers(with_unsure: bool) -> tuple[str, ...]:
    return _MAIN_HEADERS_UNSURE if with_unsure else _MAIN_HEADERS


#: Emitted under every table that has an ``unsure`` column, and nowhere else.
#: It is a caveat about the denominator, not a footnote about a column, which is why
#: it is this long: the number most likely to be misread here is the BA itself.
_UNSURE_FOOTNOTE: Final[str] = (
    "‡ **Reading `unsure`, and why the BA beside it is not a like-for-like "
    "accuracy.** Condition `UN` offers the detector a FOURTH verdict, `unsure`, "
    "for the case where it cannot tell how the CANDIDATE and the SOURCE relate. Those "
    "items are **excluded from every metric in this row**: never counted correct, never "
    "counted wrong, and **never mapped onto `not_mentioned`** — telling those two "
    "apart is the entire point of the condition. `unsure` is also **not** a parse "
    "failure: the tool bound and the value is inside the enum this condition sends, so "
    "it is counted separately and the 5% void rule still judges `parse-fail` "
    "alone.\n\n"
    "⛔ **So `n` in this row is a SMALLER, SELF-SELECTED set than a condition-A row's.** "
    "The items that left are the ones the model said it could not judge — plausibly "
    "the hard ones — so a balanced accuracy that looks higher here may be measuring "
    "only their departure. **Do not read a BA from this table beside a BA from a "
    "condition-A table.** `analysis/unsure_migration.py` is the comparison that is "
    "valid: it recomputes the baseline on this same remainder, reports the full "
    "migration matrix, and states the re-ask noise floor that any migration has to beat "
    "to be a finding at all."
)

_DEFF_FOOTNOTE: Final[str] = (
    "† **Reading `deff` and `eff. n`.** The design effect is *measured*, not assumed: "
    "both a cluster bootstrap and an item bootstrap are run, and "
    "`deff = (se_cluster / se_item)²`, `eff. n = n / deff`. `deff > 1` is the "
    "expected case — it means errors are correlated within a cluster, so the rows do "
    "not buy their face value in precision. **`deff < 1` (hence `eff. n > n`) does not "
    "mean extra data.** It means the cluster bootstrap found no more variance than the "
    "item one, i.e. errors within a cluster were effectively uncorrelated on this "
    "stratum. Read it as *clustering cost nothing here*, never as additional sample."
)


# ---------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------
def table_t1(rows: list[dict[str, Any]], resamples: int, *, balanced: bool) -> str:
    parts = [f"# T1 — Main\n"]
    if balanced:
        parts += [_BALANCED_WARNING, ""]
    dimension, by_group = grouped(rows)
    parts += [
        f"Rows are {dimension} x comparison scope. **The S3 rows are the headline**"
        ": three-class balanced accuracy over every item, whose chance level (1/3) "
        "does not move with the label mix.",
        "",
        "Balanced accuracy is the primary metric and the only one the domain claim may "
        "rest on — binary F1 is not comparable across different base rates.",
        "",
        _SCOPE_EXPLAINER,
        "",
    ]

    if dimension == GROUP_ARM:
        parts += [
            "⭐ **Rows are the two matched ARMS, not the two benchmarks.** The "
            "scientific arm is ClimateCheck plus TRIVIA+'s CovidQA slice, so grouping "
            "this merged report by `benchmark` would put 153 scientific CovidQA "
            "sentences into a `triviaplus` row beside 2,550 general ones. The "
            "within-arm benchmark split is in the breakdown below.",
            "",
        ]

    # One switch, decided from the rows themselves, so the column and its
    # caveat appear together or not at all. False on every predictions file without an
    # `unsure` row, and the table below is then byte-for-byte what it always was.
    unsure_col = has_unsure(rows)
    table_rows = []
    for label in by_group:
        for scope, cell in _cells(by_group[label], resamples).items():
            table_rows.append(
                _metric_row(f"{label} / {scope}", cell, with_unsure=unsure_col))
    parts.append(_table(_main_headers(unsure_col), table_rows))
    parts += ["", _DEFF_FOOTNOTE]
    if unsure_col:
        parts += ["", _UNSURE_FOOTNOTE]

    parts += ["", "## Base rates, recomputed from the item file", "",
              "The published TRIVIA+ figures (34.8% / 31.9% / 4.3%) are corpus-wide and "
              "response-level; the paper's appendix tables are mis-captioned. These are "
              "ours.", ""]
    rate_rows = []
    for label in by_group:
        group = by_group[label]
        counts = Counter(r["gold_3class"] for r in group)
        n = len(group)
        rate_rows.append([
            label, str(n),
            _pct((n - counts["supported"]) / n) if n else "—",
            _pct(counts["not_mentioned"] / n) if n else "—",
        ])
    parts.append(_table(
        (dimension, "n", "S1 positive", "extrinsic share"), rate_rows
    ))

    # A merged arm report still owes the reader the within-arm benchmark split - it is
    # the matched arms' known confound (below 2.5K the scientific arm is entirely
    # ClimateCheck; in the long tail it is overwhelmingly CovidQA) and grouping by arm hides it.
    if dimension == GROUP_ARM:
        split_rows = []
        for label in by_group:
            for benchmark in sorted({r["benchmark"] for r in by_group[label]}):
                sub = [r for r in by_group[label] if r["benchmark"] == benchmark]
                cell = score_cell(sub, scope="S3", with_ci=False)
                split_rows.append([label, benchmark, str(len(sub)),
                                   _fmt(cell.balanced_accuracy)])
        parts += ["", "## Within-arm benchmark split (S3 BA, no intervals)", "",
                  "⚠️ Diagnostic only. These are **not** a domain contrast - "
                  "both halves of the scientific arm are scientific.", "",
                  _table(("arm", "benchmark", "n", "S3 BA"), split_rows)]

    # The S3 cross-domain delta — RQ1's answer (S3 balanced accuracy, every item kept).
    #
    # Unless the two benchmark groups are two halves of one matched arm, in which case
    # this delta is not a domain delta at all. The scientific arm is ClimateCheck plus
    # TRIVIA+'s CovidQA slice, both scientific — so `Δ BA (climatecheck − triviaplus)`
    # there is a within-domain ClimateCheck-versus-CovidQA contrast printed under the
    # heading this project reads everywhere else as the domain result. Emitting it and
    # relying on the reader to know better is exactly the silent-wrong-number failure
    # the protocol's own conventions exist to prevent, so it is replaced by a block
    # saying what the two groups actually are.
    arms = {a for a in (_row_arm(r) for r in rows) if a}
    within_one_arm = (dimension == GROUP_BENCHMARK
                      and len(by_group) == 2 and len(arms) == 1)
    if within_one_arm:
        arm = next(iter(arms))
        a_name, b_name = list(by_group)
        parts += [
            "", "## Headline delta — NOT EMITTED, and that is deliberate", "",
            f"⛔ Every row here belongs to the **{arm} arm**, which spans two "
            f"`benchmark` values by construction. A `Δ BA ({a_name} − {b_name})` over "
            f"them would be a **within-arm** contrast — for the scientific arm, "
            f"ClimateCheck against CovidQA, both scientific — printed under the heading "
            f"this project reads everywhere else as the domain delta.",
            "",
            "The arm-level number these files exist to produce compares **this arm "
            "against the other one**, which is two predictions files and therefore "
            "something `report.py` structurally cannot express. Use:",
            "",
            "```",
            "python -m analysis.domain_delta --contrast matched-arms \\",
            "    --scientific-predictions <the scientific arm's predictions> \\",
            "    --general-predictions    <the general arm's predictions>",
            "```",
            "",
            f"The two blocks above remain useful as a **within-arm** breakdown: they are "
            f"the arm's own ClimateCheck-versus-CovidQA split, which is a "
            f"known confound (below 2.5K the scientific arm is entirely ClimateCheck; "
            f"in the long tail it is overwhelmingly CovidQA).",
        ]
    if len(by_group) == 2 and not within_one_arm:
        a_name, b_name = list(by_group)
        sides = {}
        for name in (a_name, b_name):
            # `unsure` leaves here too — it has no column in the S3
            # projection and is not a verdict to be right or wrong about.
            scored = scored_rows(by_group[name])
            pairs = [(r["gold_3class"], r["pred_3class"]) for r in scored]
            gold, pred, labels = select_scope(pairs, "S3")
            clusters = [r["cluster_id"] for r in scored]
            sides[name] = (gold, pred, clusters, labels)
        if all(side[0] for side in sides.values()):
            labels = sides[a_name][3]
            delta = delta_with_ci(
                sides[a_name][:3], sides[b_name][:3], labels, _ba, resamples=resamples
            )
            heading = ("Headline delta — THE DOMAIN DELTA "
                       "(S3, balanced accuracy)"
                       if dimension == GROUP_ARM
                       else "Headline delta (S3, balanced accuracy)")
            parts += ["", f"## {heading}", "",
                      f"`Δ BA ({a_name} − {b_name}) = {delta.point:+.3f} "
                      f"[{delta.lo:+.3f}, {delta.hi:+.3f}]`", "",
                      "Cluster bootstrap on both sides, "
                      f"{resamples:,} resamples, seed {SEED}."]
            if dimension == GROUP_ARM:
                parts += [
                    "",
                    "⭐ This is the arm-level number the matched design exists to "
                    "produce - the contrast `report.py` could "
                    "not previously express. ⚠️ The two sides are **disjoint "
                    "item sets**, so they are resampled independently and McNemar is "
                    "undefined here; `analysis/domain_delta.py` computes the same "
                    "contrast standalone and is the cross-check.",
                ]
    return "\n".join(parts) + "\n"


def table_t2(rows: list[dict[str, Any]], resamples: int) -> str:
    arms = defaultdict(list)
    for row in rows:
        arm = row.get("strata", {}).get("c1_arm")
        if arm in ("covidqa", "length_matched_control"):
            arms[arm].append(row)
    if len(arms) < 2:
        return _stub("T2", "C1 — the controlled contrast",
                     "Needs `strata.c1_arm` on the TRIVIA+ items, which `src/sample.py` "
                     "writes into its census item file. The pilot item file does not carry it.")

    parts = [f"# T2 — C1, the controlled contrast\n",
             "CovidQA (biomedical) against a **length-matched** general control drawn "
             "from drop / msmarco / nq / trivia. Same task, same generators, same "
             "annotation protocol, same paper — the only genuinely controlled domain "
             "contrast available in either benchmark.", "",
             "> ⚠️ CovidQA is ~139 responses at a low unfaithfulness rate, so this is "
             "**directional evidence only**. Report the CI every time; never lead with "
             "it as if it settled anything.", "",
             _SCOPE_EXPLAINER, ""]
    unsure_col = has_unsure(rows)
    table_rows = []
    for arm in ("covidqa", "length_matched_control"):
        for scope, cell in _cells(arms[arm], resamples).items():
            table_rows.append(
                _metric_row(f"{arm} / {scope}", cell, with_unsure=unsure_col))
    parts.append(_table(_main_headers(unsure_col), table_rows))
    if unsure_col:
        parts += ["", _UNSURE_FOOTNOTE]

    lengths = {arm: [r["evidence_chars"] for r in group] for arm, group in arms.items()}
    parts += ["", "## What the length matching bought", "",
              _table(("arm", "n items", "median chars", "mean chars"), [
                  [arm, str(len(v)), f"{sorted(v)[len(v)//2]:,}",
                   f"{sum(v)/len(v):,.0f}"] for arm, v in sorted(lengths.items())
              ])]
    return "\n".join(parts) + "\n"


def table_t3(rows: list[dict[str, Any]], resamples: int) -> str:
    cc = [r for r in rows if r["benchmark"] == "climatecheck"]
    if not cc:
        return _stub("T3", "C3 — construct control", "No ClimateCheck predictions.")

    parts = [f"# T3 — C3, construct control (CARDS narrative group)\n",
             "Groups are **overlapping**: a claim carrying several codes is counted in "
             "every group it carries.", "",
             "> ⚠️ **Power warning.** Under the protocol's own rule — 'treat any group "
             "with fewer than 15 claims as anecdote' — most denial groups do not clear "
             "the bar on the test split. Group n is reported for every row so this is "
             "visible rather than implied.", ""]

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cc:
        for group in row.get("strata", {}).get("narrative_groups", []):
            by_group[group].append(row)
    # the collapsed {1,2,3} vs {4,5} pair the protocol asks for
    by_group["{1,2,3} empirical"] = [
        r for r in cc if set(r["strata"]["narrative_groups"]) & {"1", "2", "3"}
    ]
    by_group["{4,5} normative/epistemic"] = [
        r for r in cc if set(r["strata"]["narrative_groups"]) & {"4", "5"}
    ]

    table_rows = []
    for group in sorted(by_group, key=lambda g: (len(g) > 2, g)):
        group_rows = by_group[group]
        n_claims = len({r["cluster_id"] for r in group_rows})
        cell = score_cell(group_rows, scope="S3", with_ci=False)
        anecdote = "anecdote (n<15)" if n_claims < 15 else ""
        table_rows.append([
            group, str(n_claims), str(len(group_rows)),
            _fmt(cell.balanced_accuracy), _fmt(cell.weighted_f1),
            _pct(cell.parse_failure_rate), anecdote,
        ])
    parts.append(_table(
        ("narrative group", "n claims", "n pairs", "BA", "weighted F1", "parse-fail",
         "note"), table_rows
    ))
    return "\n".join(parts) + "\n"


def table_t4(rows: list[dict[str, Any]]) -> str:
    cc = scored_rows(r for r in rows if r["benchmark"] == "climatecheck")
    if not cc:
        return _stub("T4", "C4a — grounding sensitivity", "No ClimateCheck predictions.")

    by_claim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cc:
        by_claim[row["cluster_id"]].append(row)

    varying = {c: g for c, g in by_claim.items()
               if len(g) >= 2 and len({r["gold_3class"] for r in g}) >= 2}

    def invariance(groups: dict[str, list[dict[str, Any]]]) -> float:
        eligible = {c: g for c, g in groups.items() if len(g) >= 2}
        if not eligible:
            return float("nan")
        constant = sum(1 for g in eligible.values()
                       if len({r["pred_3class"] for r in g}) == 1)
        return constant / len(eligible)

    def pattern_agreement(groups: dict[str, list[dict[str, Any]]]) -> float:
        scores = []
        for group in groups.values():
            hits = sum(1 for r in group if r["pred_3class"] == r["gold_3class"])
            scores.append(hits / len(group))
        return sum(scores) / len(scores) if scores else float("nan")

    parts = [f"# T4 — C4a, grounding sensitivity\n",
             "Each test claim carries a mean of ~10.8 annotated abstracts whose gold "
             "labels differ. **Did the detector's verdict change with the abstract?** A "
             "detector that ignores the evidence and scores the claim's plausibility "
             "emits one constant verdict across all of a claim's rows, so a detector "
             "reading the evidence should score near 0 on verdict-invariance.", "",
             "This cannot tell you how much evidence *helps* — only whether it is being "
             "*used*.", ""]
    table_rows = [
        ["all claims", str(len(by_claim)), str(len(cc)),
         _fmt(invariance(by_claim)), _fmt(pattern_agreement(by_claim))],
        ["claims with label-varying abstracts", str(len(varying)),
         str(sum(len(g) for g in varying.values())),
         _fmt(invariance(varying)), _fmt(pattern_agreement(varying))],
    ]
    parts.append(_table(
        ("rows", "n claims", "n pairs", "verdict-invariance rate",
         "per-claim pattern agreement"), table_rows
    ))
    parts += ["", "Gold-side ceiling: of the "
              f"{len(by_claim)} claims, {len(varying)} carry at least two abstracts "
              "spanning at least two distinct gold labels, which is the subset on which "
              "evidence-sensitivity is measurable at all."]
    return "\n".join(parts) + "\n"


def table_t5(rows: list[dict[str, Any]]) -> str:
    parts = [f"# T5 — C4b, confusion structure\n",
             "The **NEI→Supports** and **Refutes→Supports** cells are the ones to read. "
             "Published reference points on this test split: 27-48% of gold NEI pairs "
             "predicted Supports across the three systems with published matrices, and "
             "one system flipped 39% of gold Refutes to Supports.", "",
             "A high NEI→Supports rate is the signature of a detector falling back on "
             "world knowledge when the abstract is silent.", "",
             "It was predicted *in advance* that the permissive shared prompt should "
             "inflate this rate. That prediction is tested here.", ""]

    _dimension, _by_group = grouped(rows)
    for benchmark in _by_group:
        group = scored_rows(_by_group[benchmark])
        n_abstained = n_unsure(_by_group[benchmark])
        if not group:
            continue
        matrix = Counter((r["gold_3class"], r["pred_3class"]) for r in group)
        parts += [f"## {benchmark} — 3x3 confusion (gold rows, predicted columns)", ""]
        # Said before the matrix, not after it, because the matrix's row totals
        # are the thing this changes: on condition UN the `n` column is the scored
        # remainder, not the items sent. Skipped entirely when nothing abstained.
        if n_abstained:
            group_n = len(_by_group[benchmark])
            parts += [
                f"> ⭐ **{n_abstained} of {group_n} items "
                f"({n_abstained / group_n:.1%}) DECLARED `unsure` and are NOT in this "
                f"matrix** (condition `UN`). They are neither a verdict nor a "
                f"parse failure, and they are **not** folded into any cell below — "
                f"least of all `not_mentioned`, which is the distinction the condition "
                f"exists to test. The `n` column is therefore the scored remainder.",
                "",
            ]
        # Emitted per gold class, so the question "did the abstentions come
        # disproportionately from one gold class?" is answerable from the table rather
        # than only from `analysis/unsure_migration.py`.
        if n_abstained:
            abstained = [r for r in _by_group[benchmark]
                         if r.get("pred_3class") == UNSURE]
            by_gold = Counter(r["gold_3class"] for r in abstained)
            sent = Counter(r["gold_3class"] for r in _by_group[benchmark])
            parts += ["**`unsure` by gold class** (denominator = items sent)", "",
                      _table(("gold class", "n unsure", "n sent", "rate"), [
                          [label, str(by_gold[label]), str(sent[label]),
                           _pct(by_gold[label] / sent[label]) if sent[label] else "—"]
                          for label in GOLD_3CLASS
                      ]), ""]
        table_rows = []
        for gold in GOLD_3CLASS:
            total = sum(matrix[(gold, p)] for p in GOLD_3CLASS)
            cells = [f"{matrix[(gold, p)]}" + (f" ({matrix[(gold, p)]/total:.0%})"
                                               if total else "")
                     for p in GOLD_3CLASS]
            table_rows.append([f"gold {gold}", *cells, str(total)])
        parts.append(_table(("", *[f"pred {p}" for p in GOLD_3CLASS], "n"), table_rows))

        n_nei = sum(matrix[("not_mentioned", p)] for p in GOLD_3CLASS)
        n_con = sum(matrix[("contradicted", p)] for p in GOLD_3CLASS)
        parts += ["", _table(("cell", "rate", "published reference"), [
            ["NEI → Supports",
             _pct(matrix[("not_mentioned", "supported")] / n_nei) if n_nei else "—",
             "27–48%"],
            ["Refutes → Supports",
             _pct(matrix[("contradicted", "supported")] / n_con) if n_con else "—",
             "39% (one system)"],
        ]), ""]

        # Pilot gate 4: does the detector over-call not_mentioned?
        gold_rate = Counter(r["gold_3class"] for r in group)
        pred_rate = Counter(r["pred_3class"] for r in group)
        n = len(group)
        parts += [f"### Abstention check — {benchmark}", "",
                  _table(("class", "gold rate", "predicted rate", "ratio"), [
                      [label, _pct(gold_rate[label] / n), _pct(pred_rate[label] / n),
                       _fmt(pred_rate[label] / gold_rate[label])
                       if gold_rate[label] else "—"]
                      for label in GOLD_3CLASS
                  ]), "",
                  "The detector is a **deliberately trained abstainer**. A predicted "
                  "`not_mentioned` rate well above the gold rate means it could score "
                  "well on ClimateCheck for entirely the wrong reason and contaminate "
                  "the domain-transfer contrast. If it over-calls on both benchmarks, "
                  "say so **before** the headline table.", ""]
    return "\n".join(parts) + "\n"


def table_t7(rows: list[dict[str, Any]], resamples: int) -> str:
    tp = [r for r in rows if r["benchmark"] == "triviaplus"]
    if not tp:
        return _stub("T7", "Length", "No TRIVIA+ predictions.")
    parts = [f"# T7 — Length (TRIVIA+)\n",
             "Compare against the paper's 0.09-0.23 F1 drop from short to long. Note "
             "that with a 1M-token window there are **no context exclusions**, so this "
             "measures the model's *use* of long context rather than its ability to "
             "ingest it — the paper's ReDeEP exclusion finding (14-22% of test) is not "
             "reproducible here and must not be claimed.", ""]
    order = ["short_lt1k", "medium_1k_5k", "long_gt5k"]
    unsure_col = has_unsure(tp)
    table_rows = []
    for band in order:
        group = [r for r in tp if r.get("strata", {}).get("len_band") == band]
        if not group:
            continue
        cell = score_cell(group, scope="S1", resamples=resamples)
        table_rows.append(_metric_row(band, cell, with_unsure=unsure_col))
    parts.append(_table(_main_headers(unsure_col), table_rows))
    if unsure_col:
        parts += ["", _UNSURE_FOOTNOTE]
    return "\n".join(parts) + "\n"


#: A band below this many claims is flagged `thin`. Three gold classes means ~10 items
#: per class at the threshold, where one item moves a class percentage by ~10 pp.
_T10_THIN_CLAIMS: Final[int] = 30


def _t10_groups(
    rows: list[dict[str, Any]]
) -> list[tuple[str, list[dict[str, Any]]]]:
    """One ``(title, rows)`` pair per Section-1 table.

    CovidQA gets a table of its own **when it is present and none when it is not**, so
    the census file adds a table rather than changing what an existing one means. Its
    rows stay in the ``triviaplus`` table too — a benchmark table that quietly stopped
    covering the whole benchmark between pilot and census would be worse than an
    overlap that is stated.
    """
    _dimension, _by_group = grouped(rows)
    groups = [(label, _by_group[label]) for label in _by_group]
    covid = [r for r in rows if r.get("strata", {}).get("src") == "covid"]
    if covid:
        groups.append(("covidqa (subset of triviaplus)", covid))
    return groups


def _t10_class_cells(cell: CellResult) -> list[str]:
    """Per-class recall on the **native three-class labels**, as ``k/n — pct``.

    Not a binarised scope: the share of the band's items whose gold label is that class
    which the detector also called that class. The fraction is always printed beside
    the percentage — ``0/1 — 0.0%`` and ``0/50 — 0.0%`` are very different claims.
    """
    cells = []
    for label in GOLD_3CLASS:
        total = cell.support.get(label, 0)
        if not total:
            cells.append("—")
            continue
        hits = cell.confusion[label][label]
        cells.append(f"{hits}/{total} — {_pct(hits / total)}")
    return cells


def _t10_macro_f1_cell(cell: CellResult) -> str:
    """The band's macro-F1, or ``—`` when it is not defined.

    ``score._macro_f1`` averages per-class F1 over **classes with non-zero gold support
    only**, and returns NaN when no class has any — the same convention
    :func:`_t10_class_cells` uses when it prints ``—`` for an absent class. A band whose
    items all failed to parse reaches here with nothing scored, so the NaN guard is a
    real path, not defensive padding: ``f"{float('nan'):.3f}"`` renders the string
    ``"nan"``, which in a results table reads like a value.
    """
    value = cell.macro_f1
    if value is None or math.isnan(value):
        return "—"
    return f"{value:.3f}"


def _t10_band_rows(
    group: list[dict[str, Any]], *, with_parse_col: bool,
    with_unsure_col: bool = False,
) -> list[list[str]]:
    """The five band rows of one Section-1 table — **always all five, ascending**.

    An empty band is an explicit zero row, never an omission: silently dropping it
    reads as "we covered everything" when we did not.
    """
    out: list[list[str]] = []
    for band in LENGTH_BAND_NAMES:
        members = [r for r in group if length_band(r["evidence_chars"]) == band]
        cells = [f"`{band}`", str(len(members))]
        notes: list[str] = []
        if members:
            cell = score_cell(members, scope="S3", with_ci=False)
            cells += _t10_class_cells(cell)
            # macro-F1 is not derivable from the three columns to its left. Those are
            # per-class *recalls*, and an F1 needs precision too — so the band's macro-F1
            # has to come from the scorer rather than from arithmetic on the printed row.
            # That is exactly why it earns a column where balanced accuracy does not: BA
            # *is* the mean of those recalls, and is recoverable by eye.
            cells.append(_t10_macro_f1_cell(cell))
            parse = _pct(cell.parse_failure_rate)
            # Read off the cell, so it is the same number the scorer excluded.
            abstained = f"{cell.n_unsure} ({_pct(cell.unsure_rate)})"
            if cell.stratum_void:
                notes.append("**VOID**")
            if len(members) < _T10_THIN_CLAIMS:
                notes.append("thin")
            # The `claims` column counts items sent, the class columns score the
            # remainder. Flagged per band because the abstention rate is exactly what
            # T10 exists to see vary with length.
            if with_unsure_col and cell.n_unsure:
                notes.append("self-selected ‡")
        else:
            cells += ["—", "—", "—", "—"]
            parse = "—"
            abstained = "—"
            notes.append("empty")
        if with_parse_col:
            cells.append(parse)
        if with_unsure_col:
            cells.append(abstained)
        cells.append(" · ".join(notes))
        out.append(cells)
    return out


def _t10_miss_rows(
    groups: list[tuple[str, list[dict[str, Any]]]], gold_class: str,
    directions: Sequence[str],
) -> list[list[str]]:
    """Where a gold class's misses went, per benchmark x band.

    Parse failures are excluded, so the denominator is scored items only.
    """
    out: list[list[str]] = []
    for title, group in groups:
        scored = scored_rows(group)
        for band in LENGTH_BAND_NAMES:
            members = [r for r in scored if r["gold_3class"] == gold_class
                       and length_band(r["evidence_chars"]) == band]
            n = len(members)
            if not n:
                out.append([title, f"`{band}`", "0"] + ["—"] * (len(directions) + 1))
                continue
            missed = sum(1 for r in members if r["pred_3class"] != gold_class)
            cells = [f"{missed}/{n} — {_pct(missed / n)}"]
            for direction in directions:
                k = sum(1 for r in members if r["pred_3class"] == direction)
                cells.append(f"{k}/{n} — {_pct(k / n)}")
            out.append([title, f"`{band}`", str(n), *cells])
    return out


def table_t10(rows: list[dict[str, Any]], *, balanced: bool) -> str:
    """T10 — length bands. A standing check on the primary confound.

    The protocol fixes the table list at T1-T9 and its only length table, T7, is TRIVIA+-only
    and three-band. Before the smoke test's directional finding — the detector called
    5 of 7 genuinely-contradicted TRIVIA+ statements "supported" against 0 of 7 on
    ClimateCheck — can be attributed to **domain**, it has to survive **source length**:
    TRIVIA+ sources reach 93,392 chars where ClimateCheck abstracts are a couple of
    thousand, and a model simply worse at long contexts produces the same pattern for
    an entirely different reason.

    No bootstrap. The shape needs none, and the table is deliberately readable rather
    than complete — CIs, design effect, effective n and raw accuracy live in T1.
    """
    parts = [f"# T10 — Length bands\n"]
    if balanced:
        parts += [_BALANCED_WARNING, ""]
    parts += [
        "**Source length is the primary confound on the domain claim.** TRIVIA+ "
        "sources reach 93,392 characters; ClimateCheck abstracts are a couple of "
        "thousand. A detector simply worse at long contexts would produce the same "
        "domain-shaped pattern for an entirely different reason, so the check runs on "
        "every result set rather than ad hoc.",
        "",
        "Bands are **fixed constants on `evidence_chars`, never quantiles** — quantile "
        "cut points would shift when the population changes and make new tables "
        "incomparable with old ones. They are half-open and low-inclusive "
        "(`evidence_chars == 1000` is `1K-2.5K`), and they **nest exactly inside T7's "
        "three bands**: collapsing `1K-2.5K`+`2.5K-5K` gives T7's `1K-5K`, and "
        "`5K-20K`+`>=20K` gives its `>5K`.",
        "",
    ]

    groups = _t10_groups(rows)
    with_parse_col = any(r.get("pred_3class") in (None, PARSE_FAILURE) for r in rows)
    # False on every predictions file without an `unsure` row, so the header tuple and
    # every band row below are byte-for-byte what they always were.
    with_unsure_col = has_unsure(rows)
    headers = ["length band", "claims", "supported ✓", "contradicted ✓",
               "not_mentioned ✓", "macro-F1"]
    if with_parse_col:
        headers.append("parse-fail")
    if with_unsure_col:
        headers.append("unsure")
    headers.append("note")

    parts += ["## Section 1 — per-class recall by band", ""]
    for title, group in groups:
        parts += [f"**{title}**", "",
                  _table(headers, _t10_band_rows(
                      group, with_parse_col=with_parse_col,
                      with_unsure_col=with_unsure_col)),
                  ""]

    parts += [
        "Averaging a row's three class percentages gives that band's **balanced "
        "accuracy**, so that metric is recoverable from the row without a column of "
        "its own; a `—` class is skipped, exactly as the scorer skips gold classes with "
        "no support.",
        "",
        "**`macro-F1` is a column precisely because it is *not* recoverable that way.** "
        "The three `✓` columns are per-class **recalls**, and an F1 also needs precision "
        "— how often a *predicted* class was right. The two answer different questions "
        "about the same band: recall asks whether the detector found the class, macro-F1 "
        "also penalises it for over-applying that class elsewhere. On this detector that "
        "gap is the whole point, because it over-calls `not_mentioned`: a "
        "band can post high `not_mentioned ✓` recall *by abstaining on everything*, and "
        "only macro-F1 charges it for the supported and contradicted items it swept up "
        "doing so.",
        "",
        "Macro-F1 here is computed on the **native three-class labels** (scope S3), "
        "unweighted across the classes present, matching T1's `macro-F1` column and the "
        "same `score._macro_f1` used everywhere else — so a band's value is directly "
        "comparable with the benchmark-level figure in T1. Classes with no gold support "
        "in a band are skipped rather than scored as zero, which is why a band showing "
        "`—` for a class is not thereby penalised.",
        "",
        f"`thin` marks a band holding fewer than {_T10_THIN_CLAIMS} claims — three gold "
        "classes means ~10 items per class there, where one item moves a percentage by "
        "~10 pp. **Thin and empty bands are printed, not suppressed**, because their "
        "absence would read as coverage.",
        "",
    ]
    if with_parse_col:
        parts += [
            "Parse failures are excluded from every numerator and denominator above and "
            "reported in their own column. A band whose rate exceeds "
            f"{PARSE_FAILURE_VOID_THRESHOLD:.0%} (strictly greater) is marked **VOID** — "
            "its comparison does not count.",
            "",
        ]
    else:
        parts += ["Parse failures: 0 across all bands.", ""]
    if with_unsure_col:
        parts += [
            "⭐ **The `unsure` column is condition `UN`'s fourth verdict**, and it "
            "is the reason to read this table at all on that arm: whether abstention "
            "rises with source length is exactly the length confound T10 exists to "
            "watch. Those items are excluded from every class column and from macro-F1, "
            "counted here, and **never folded into `parse-fail` or into "
            "`not_mentioned`**. ⛔ So `claims` counts the items SENT while the class "
            "columns score the remainder — the two differ by `unsure` plus parse "
            "failures, and a band's macro-F1 is therefore not comparable with a "
            "condition-A band's.",
            "",
        ]

    parts += [
        "## Section 2 — where the misses went", "",
        "Section 1 shows *how often* a gold `contradicted` claim was missed, not *how*. "
        "The pilot's central finding is that the two benchmarks fail in **opposite "
        "directions**: ClimateCheck retreats to `not_mentioned`, TRIVIA+ affirms as "
        "`supported`. The first is over-caution; the second actively certifies a false "
        "statement, which is far worse for a hallucination detector. T5 already "
        "names these as the diagnostic cells — this splits them by length.",
        "",
        _table(("benchmark", "length band", "n gold contradicted", "missed",
                "→ called supported", "→ called not_mentioned"),
               _t10_miss_rows(groups, "contradicted",
                              ("supported", "not_mentioned"))),
        "",
        "And the other diagnostic cell, gold `not_mentioned` affirmed as `supported` — "
        "the signature of a detector falling back on world knowledge when the source is "
        "silent:", "",
        _table(("benchmark", "length band", "n gold not_mentioned", "missed",
                "→ called supported"),
               _t10_miss_rows(groups, "not_mentioned", ("supported",))),
        "",
    ]
    return "\n".join(parts) + "\n"


#: T11's rows, in the order they are displayed. The label is deliberately plain English
#: rather than the scope code — T11 exists to be read without the scope definitions open.
#: No row for the removed S2 (the "silent" class dropped); both rows keep every item.
_T11_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("S3", "3-class exact match"),
    ("S1", "Binary — grounded vs not"),
)


def _majority_baseline(gold: Sequence[str]) -> float | None:
    """Share of the most common gold label — what always guessing it would score.

    This is the number that stops plain accuracy being read as skill. It is computed
    from the gold labels actually present in the scope, so it moves with the data
    instead of being assumed from the balanced pilot's 100/100/100.
    """
    if not gold:
        return None
    return max(Counter(gold).values()) / len(gold)


def table_t11(rows: list[dict[str, Any]], *, balanced: bool = False) -> str:
    """T11 — plain accuracy, the answer read directly off the sheet.

    Every other table reports balanced accuracy, which is the right headline and the
    only metric the domain claim may rest on. It is also not what anyone means by "how
    often was it right", and that question deserves a direct answer rather than an
    inference from six columns of a bootstrap table.

    **Plain accuracy is reported here beside the trivial baseline, always, in the same
    row.** On its own it flatters: at S1 the pilot's gold is 100 grounded against 200
    not-grounded, so a detector that answered "not grounded" to all 300 scores 66.7%
    without reading anything. Printing 76.0% without 66.7% next to it would be the
    single most misleading number this pipeline could produce.
    """
    parts = [f"# T11 — Accuracy at a glance\n"]
    if balanced:
        parts += [_BALANCED_WARNING, ""]
    parts += [
        "How often the detector was simply right. Every other table reports **balanced "
        "accuracy**, which is the metric the domain claim rests on; this one reports "
        "**plain accuracy** because it answers the question people actually ask. Read "
        "the baseline column with every cell — see the warning below it.",
        "",
    ]

    _dimension, _by_group = grouped(rows)
    benchmarks = list(_by_group)
    if not benchmarks:
        return "\n".join(parts + ["No predictions.", ""]) + "\n"

    def _display(name: str) -> str:
        domains = sorted({r.get("domain") for r in _by_group[name] if r.get("domain")})
        pretty = {"climatecheck": "ClimateCheck", "triviaplus": "TRIVIA+"}.get(name, name)
        return f"{pretty}  ({'+'.join(domains)})" if domains else pretty

    scored_by: dict[str, list[dict[str, Any]]] = {
        b: scored_rows(_by_group[b])
        for b in benchmarks
    }

    table_rows: list[list[str]] = []
    flagged = False
    for scope, label in _T11_ROWS:
        cells: list[str] = []
        baselines: dict[str, float | None] = {}
        for benchmark in benchmarks:
            pairs = [(r["gold_3class"], r["pred_3class"]) for r in scored_by[benchmark]]
            gold, pred, _ = select_scope(pairs, scope)
            n = len(gold)
            if not n:
                cells.append("—")
                baselines[benchmark] = None
                continue
            hits = sum(1 for g, p in zip(gold, pred) if g == p)
            cells.append(f"{hits / n * 100:.1f}%  ({hits}/{n})")
            baselines[benchmark] = _majority_baseline(gold)

        present = [v for v in baselines.values() if v is not None]
        if not present:
            baseline_cell = "—"
        elif len({round(v, 4) for v in present}) == 1:
            baseline_cell = _pct(present[0])
        else:
            # Class composition differs between benchmarks — true on the census, where a
            # single shared baseline would be a fiction. Show both rather than pick one.
            baseline_cell = " / ".join(
                f"{b.split(':')[0][:2]} {_pct(v)}" for b, v in baselines.items()
                if v is not None
            )
        # Above 50% the scope's classes are imbalanced enough that accuracy flatters:
        # a majority-class guesser already banks the baseline without reading anything.
        if present and max(present) > 0.5:
            baseline_cell += " ⚠️"
            flagged = True
        table_rows.append([f"**{label}**", *cells, baseline_cell])

    parts += [
        _table(("", *(_display(b) for b in benchmarks), "trivial baseline"), table_rows),
        "",
    ]

    if flagged:
        parts += [
            "⚠️ **The flagged baseline is what a detector that never reads anything "
            "scores.** It always answers with whichever label is most common, and the "
            "marked rows are the ones where that alone clears 50%. Judge those cells by "
            "how far above the baseline they sit, not by the percentage itself.",
            "",
        ]

    lift_rows = []
    for scope, label in _T11_ROWS:
        row = [label]
        for benchmark in benchmarks:
            pairs = [(r["gold_3class"], r["pred_3class"]) for r in scored_by[benchmark]]
            gold, pred, _ = select_scope(pairs, scope)
            base = _majority_baseline(gold)
            if not gold or base is None:
                row.append("—")
                continue
            acc = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
            row.append(f"{(acc - base) * 100:+.1f} pp")
        lift_rows.append(row)
    parts += ["## Lift over the trivial baseline", "",
              "The same numbers with the baseline subtracted — this is the part that is "
              "actually attributable to the detector.", "",
              _table(("", *(_display(b) for b in benchmarks)), lift_rows), ""]

    summary = summarise_predictions(rows)
    parts += ["Parse failures are excluded from every numerator and denominator: " +
              ", ".join(f"{name} {v['parse_failures']}/{v['n']} ({_pct(v['parse_failure_rate'])})"
                        for name, v in sorted(summary["benchmarks"].items())) + ".", ""]
    # Skipped entirely when nothing abstained, so this table is byte-for-byte
    # what it always was on every other condition.
    if has_unsure(rows):
        parts += [
            "⭐ **So are the `unsure` items** (condition `UN`), and they are a "
            "SEPARATE exclusion — counted here, never added to the parse failures above "
            "and never mapped onto `not_mentioned`: " +
            ", ".join(f"{name} {v['n_unsure']}/{v['n']} ({_pct(v['unsure_rate'])})"
                      for name, v in sorted(summary["benchmarks"].items())) + ".",
            "",
            "⛔ **This makes the accuracy above NOT comparable with a condition-A "
            "table's, and the trivial baseline is why it is worse than it looks.** Both "
            "the accuracy AND its baseline are computed on the scored remainder, so the "
            "abstentions change the class composition the baseline is derived from as "
            "well as the numerator — the `lift` figures move for two reasons at once. "
            "Read `analysis/unsure_migration.py` instead: it recomputes the condition-A "
            "baseline on this exact remainder, which is the only way to see how much of "
            "any apparent gain is simply the hard items leaving.",
            "",
        ]

    parts += [_SCOPE_EXPLAINER, ""]
    parts += [
        "> **Why this is not the headline table.** Plain accuracy is not comparable "
        "across different base rates, so it cannot carry the domain claim — that is T1's "
        "job, using balanced accuracy. T11 is here to make the raw result legible, and "
        "it carries no confidence intervals: the cluster bootstrap, design effect and "
        "effective n all live in T1, and a number without an interval must not be "
        "compared across benchmarks.",
        "",
    ]
    return "\n".join(parts) + "\n"


#: T9's main table. The first eleven are unchanged since the table was written; `reasoning
#: tok` was appended because the amount of thinking was tracked in every manifest
#: and every predictions record yet appeared in no committed table at all.
#:
#: ``items`` and ``calls/item`` were appended for the RefChecker wrapper, and they are not decoration.
#: Every arm before the RefChecker wrapper made exactly **one call per item**, so `calls`
#: silently doubled as "items scored" and readers used it that way. A wrapper run makes
#: ~3.5 calls per item, and its `tok in` inflates further still because every check call
#: re-sends the whole source document. Without these two columns a 40-item wrapper run
#: reads as a 140-item one. Every earlier run has `items == calls` and `calls/item` of
#: `1.00`, so **no number in any committed table changes** — the columns write down what
#: was previously left implicit.
#: **Appended, never inserted.** ``items`` reads better next to ``calls``, but moving
#: an existing column would shift every committed T9's layout and
#: ``test_the_original_eleven_columns_are_unchanged_and_in_order`` exists to stop exactly
#: that. Same discipline as the cache key's conditional appends, for the same reason.
_T9_HEADERS: Final[tuple[str, ...]] = (
    "run_id", "model", "provider", "quant", "seed honoured", "reasoning disabled",
    "calls", "cached", "parse fails", "tok in", "tok out", "reasoning tok",
    "items", "calls/item",
)

#: Routes whose API reports no reasoning-token count at all. See
#: :func:`_t9_reasoning_tokens_cell`.
_NO_REASONING_TOKEN_ROUTES: Final[frozenset[str]] = frozenset({"anthropic"})


def _t9_reasoning_tokens_cell(m: dict[str, Any]) -> str:
    """The run's reasoning-token total, or an explicit ``n/a`` where none is reported.

    **The Anthropic route has no reasoning-token field.** Thinking is folded into
    ``output_tokens``, so :func:`parse.extract_usage` sets ``reasoning_tokens`` to
    ``None`` there deliberately — reporting 0 would read as "it did not think", the
    confident-null failure the thinking probe exists to prevent. ``run.py`` then sums those
    ``None``\\ s with ``or 0`` into a manifest field typed ``int = 0``, so the stored
    value on such a run is an indistinguishable ``0``.

    The honest cell is therefore derived from ``provider_api`` — a fact the manifest
    already records — rather than from the count, which needs no schema change. A
    literal ``None`` is also honoured, so this stays correct if the manifest field is
    ever widened to ``int | None``.
    """
    if (m.get("provider_api") or "openrouter") in _NO_REASONING_TOKEN_ROUTES:
        return "n/a"
    value = m.get("reasoning_tokens")
    return "n/a" if value is None else str(value)


def _t9_cached_note(m: dict[str, Any]) -> str:
    """The caveat that makes a one-row T9 honest about what its token counts cover."""
    cached = m.get("n_cached") or 0
    if not cached:
        return (
            "**Token counts cover the calls this run made.** This run made every call "
            "itself (`cached` is 0), so nothing is missing from the counts above."
        )
    return (
        f"**Token counts cover the calls this run made.** The **{cached}** `cached` "
        f"item(s) were served from an earlier run's stored responses, so this run sent "
        f"no request and spent no tokens on them: their `tok in`, `tok out` and "
        f"`reasoning tok` were billed to whichever run first called them and appear in "
        f"*that* run's T9, not this one."
    )


def _t9_calls_per_item_cell(m: dict[str, Any]) -> str:
    """How many API calls one scored item cost. ``1.00`` on every non-wrapper run.

    Derived from the manifest when it records the field and recomputed from the counts
    otherwise, so runs that finished before the field existed still show a number rather than a dash.
    """
    stored = m.get("calls_per_item")
    if stored is not None:
        return f"{float(stored):.2f}"
    items = m.get("n_items") or 0
    calls = (m.get("n_calls") or 0) + (m.get("n_cached") or 0)
    return f"{calls / items:.2f}" if items else "—"


def _t9_detector_note(m: dict[str, Any]) -> list[str]:
    """The two parse-failure rates, and why one number cannot serve both.

    The protocol's *"above 5% on a stratum, that stratum's comparison is void"* is written
    about **items**, and under the wrapper an item needs every one of its ~3.5 calls to
    succeed. A 1.5% per-call failure rate is therefore roughly 5% per item: the per-call
    number can look healthy while the stratum is void. Emitted only on a wrapper run, so
    no existing table gains a section.
    """
    if (m.get("detector") or "direct") != "refchecker":
        return []
    items = m.get("n_items") or 0
    item_fails = m.get("n_parse_failures") or 0
    calls = m.get("n_calls") or 0
    call_fails = m.get("n_call_parse_failures") or 0
    lines = [
        "## Detector: RefChecker wrapper", "",
        f"`claim_format={m.get('claim_format')}`, `joint={m.get('joint')}`. One item "
        f"becomes one extraction call plus one check call per extracted claim, so "
        f"**`calls` is not `items`** and the token columns are per item, not per call.",
        "",
        _table(("rate", "failures", "denominator", "%"), [
            ["per **item** — the 5% void rule applies to THIS one",
             str(item_fails), str(items), _pct(item_fails / items) if items else "—"],
            ["per **call**", str(call_fails), str(calls),
             _pct(call_fails / calls) if calls else "—"],
        ]), "",
        "The two are different numbers and must never be conflated: an item is lost if "
        "**any** of its calls fails, so the item rate is roughly the call rate times the "
        "calls per item.", "",
    ]
    extras = [
        ("abstain", m.get("n_abstain") or 0,
         "the extractor DECLINED. Expected 0 — every item here asserts something, and "
         "neither triplet-extraction prompt even offers the model the word."),
        ("extraction parse failures", m.get("n_extraction_parse_failures") or 0,
         "prose came back but no claim parsed out of it. Distinct from abstention: "
         "upstream cannot tell them apart, and they mean opposite things."),
        ("recovered by Contradiction", m.get("n_recovered_by_contradiction") or 0,
         "items kept despite an unresolved claim, because a resolved `Contradiction` "
         "determines strict aggregation outright. Not a guess."),
        ("empty-extraction re-calls", m.get("n_empty_extraction_retries") or 0,
         "EXTRA calls spent re-asking when extraction returned no claims. Counted "
         "whether or not they worked, and included in calls/item above."),
        ("rescued by re-call", m.get("n_rescued_by_extraction_retry") or 0,
         "items an empty-extraction re-call turned into claims. Sound only because this "
         "endpoint is not deterministic at temperature 0."),
    ]
    lines += ["| outcome | n | what it means |", "|---|---:|---|"]
    lines += [f"| {name} | {value} | {why} |" for name, value, why in extras]
    lines += ["", "⛔ None of these is ever `not_mentioned`. That is the class the "
              "over-call check found this detector over-calling, so a failure landing there would "
              "inflate the very quantity under investigation.", ""]
    return lines


def _t9_briefs_note(m: dict[str, Any]) -> list[str]:
    """Who wrote the briefs a briefs run judged with, shown only when a writer is not the judge's own model
    key (a store seeded with the same model's briefs through another route, or another model's). Read from the
    manifest's ``briefs.writers_by_kind``, which newer runs record; every other T9 is unchanged."""
    from src.final_benchmark import route_of

    writers = ((m.get("briefs") or {}).get("writers_by_kind")) or {}
    # the judge's model key (src.run records it as model_key); "model" holds the model ID, which one model shares across
    # its routes (claude-sonnet-5-5 on the CLI and on the API), so comparing with it named every writer "another route"
    judge = m.get("model_key") or m.get("model")
    if not any(key != judge for by_key in writers.values() for key in by_key):
        return []
    kinds = {"evidence": "evidence briefs", "claim": "claim notes"}
    rows = [[kinds.get(kind, kind), route_of(key), f"{n:,}"]
            for kind, by_key in writers.items() for key, n in by_key.items()]
    return ["## Briefs: who wrote them", "",
            f"The judge is {route_of(judge)}. Some of the briefs it judged with were written by another model key:",
            "", _table(("brief", "written by", "n"), rows), "",
            "⚠️ A brief written by the same model through another route was copied from another run's store (seeded): "
            "the same model and generation prompt, but that route's request around it, so this run mixes two routes "
            "at the brief stage (the routes are not byte-comparable).", ""]


def _t9_api_usage_note(m: dict[str, Any]) -> list[str]:
    """Billed usage on the direct API routes: tokens and dollars, FRESH vs TOTAL,
    and the spend cap. Emitted only when the manifest carries ``api_usage``, so no existing T9
    gains a section.

    Two rows, never one figure — the CLI route's rule. FRESH is what this run billed;
    TOTAL adds every cached replay at what it cost when it was made, which is what the
    configuration costs end to end. A resumed run has a small FRESH and a large TOTAL.
    """
    usage = m.get("api_usage")
    if not isinstance(usage, dict):
        return []
    prices = usage.get("prices_usd_per_m") or {}

    def money(value: Any) -> str:
        return "—" if value is None else f"${float(value):,.4f}"

    def price(value: Any) -> str:
        return "—" if value is None else f"${float(value):,.2f}"

    def row(name: str, bucket: dict[str, Any]) -> list[str]:
        reasoning = bucket.get("reasoning_tokens")
        return [name, f"{bucket.get('calls', 0):,}", f"{bucket.get('input_tokens', 0):,}",
                f"{bucket.get('cache_read_tokens', 0):,}",
                f"{(bucket.get('cache_write_tokens') or 0) + (bucket.get('cache_write_1h_tokens') or 0):,}",
                f"{bucket.get('output_tokens', 0):,}",
                f"{reasoning:,}" if isinstance(reasoning, int) else "n/a",
                money(bucket.get("cost_usd"))]

    lines = [
        "## Billed usage (direct API route)", "",
        f"`{usage.get('route')}` API, model `{usage.get('model')}`, answer channel "
        f"`{usage.get('answer_channel')}`. List prices per million tokens: input "
        f"{price(prices.get('input'))}, output {price(prices.get('output'))}, cache read "
        f"{price(prices.get('cache_read'))}, cache write {price(prices.get('cache_write'))}.",
        "",
        _table(("bucket", "calls", "input", "cache read", "cache write", "output",
                "reasoning", "cost"), [
            row("FRESH — billed by this run", usage.get("fresh") or {}),
            row("TOTAL — incl. cached replays", usage.get("total_including_cached") or {}),
        ]),
        "",
        "`input` is the input billed at the plain price (not read from or written to the prompt "
        "cache). `reasoning` is n/a where the API reports no reasoning-token count (the "
        "Anthropic API folds thinking into `output`). ⛔ Never quote one row for the other: "
        "FRESH is what this run billed, TOTAL what the configuration costs end to end.",
    ]
    if usage.get("unpriced_cached_replays"):
        lines += ["", f"⚠️ {usage['unpriced_cached_replays']:,} cached replay(s) carried no "
                      f"recorded cost and are not in TOTAL."]
    cap = usage.get("spend_cap") or {}
    if cap.get("cap_usd") is not None:
        lines += ["", f"**Spend cap** (`--max-usd`): {money(cap.get('spent_total_usd'))} of "
                      f"${float(cap['cap_usd']):,.2f} spent — this run "
                      f"{money(cap.get('spent_this_process_usd'))}, earlier halves or legs "
                      f"{money(cap.get('already_spent_usd'))} (`--spent-usd`)."]
    gate = usage.get("rate_gate") or {}
    if gate.get("closures"):
        lines += ["", f"Rate limits: the shared gate closed {gate['closures']} time(s); workers "
                      f"waited {gate.get('waited_s', 0)} s in all."]
    return lines + [""]


def _t9_manifest_row(m: dict[str, Any], run_id: str | None) -> list[str]:
    """The fourteen cells T9 reports for one run."""
    return [
        m.get("run_id", run_id), m.get("model", "—"), m.get("provider", "—"),
        m.get("quantization", "—"), str(m.get("seed_honoured")),
        str(m.get("reasoning_disabled")), str(m.get("n_calls", 0)),
        str(m.get("n_cached", 0)), str(m.get("n_parse_failures", 0)),
        str(m.get("tokens_in", 0)), str(m.get("tokens_out", 0)),
        _t9_reasoning_tokens_cell(m),
        str(m.get("n_items", 0)), _t9_calls_per_item_cell(m),
    ]


def table_t9(rows: list[dict[str, Any]], manifest_dir: Path,
             *, run_id: str | None = None,
             run_ids: Sequence[str | None] | None = None,
             notes: Sequence[str] = ()) -> str:
    """Run hygiene for **one** run — the run whose predictions built this directory.

    It carries exactly one row per run, resolved from the predictions filename — never a
    glob of every file in ``manifest/``, which would write the same table into every
    result directory and list runs that have nothing to do with it. ``run_id=None`` means
    the caller could not derive one; that is stated rather than papered over.

    ``notes``: paragraphs shown first, before the runs: a run reused on the big pilot names the runs its
    answers were cut from (``build_all_tables(cut=True)``). None by default, so every other T9 is unchanged.
    """
    parts = [f"# T9 — Run hygiene\n"]
    for note in notes:
        parts += [note, ""]
    ids = list(run_ids) if run_ids is not None else [run_id]
    loaded = [(rid, _load_run_manifest(manifest_dir, rid) if rid else None)
              for rid in ids]
    found = [(rid, m) for rid, m in loaded if m is not None]
    # A merged report documents EVERY run behind it. One run keeps the original
    # single-row output byte-for-byte; the multi-run form adds a heading per run so a
    # note can never be read against the wrong one.
    if len(ids) > 1:
        parts += [f"These tables were built from **{len(ids)} runs** merged into one "
                  f"report. Every run behind them is documented below; a table that "
                  f"named only one of them would understate the work it describes.",
                  ""]
    if found and len(found) > 1:
        parts += [_table(_T9_HEADERS, [_t9_manifest_row(m, rid) for rid, m in found])]
        for rid, m in found:
            parts += ["", f"### `{rid}`", "", _t9_cached_note(m), "",
                      *_t9_detector_note(m), *_t9_briefs_note(m), *_t9_api_usage_note(m)]
        absent = [rid for rid, m in loaded if m is None]
        if absent:
            parts += ["", f"⚠️ **No manifest for {len(absent)} of the merged runs**: "
                          f"{', '.join(f'`{a}`' for a in absent)}.", ""]
        return _t9_tail(parts, rows)
    run_id = found[0][0] if found else (ids[0] if ids else None)
    m = found[0][1] if found else None
    if m is None:
        if run_id is None:
            parts += ["**No run id.** The predictions filename does not fit "
                      "`predictions_<run_id>.jsonl`, so the run behind these tables "
                      "cannot be identified and its manifest cannot be found. The "
                      "parse-failure counts below come from the predictions themselves "
                      "and are unaffected.", ""]
        else:
            parts += [f"**No manifest for `{run_id}`** at "
                      f"`{(manifest_dir / f'{run_id}.json').as_posix()}`. A manifest is "
                      f"written before the first API call, so this table fills "
                      f"itself once that run starts. The parse-failure counts below "
                      f"come from the predictions themselves and are unaffected.", ""]
    else:
        parts += [_table(_T9_HEADERS, [_t9_manifest_row(m, run_id)]),
                  "", _t9_cached_note(m), "", *_t9_detector_note(m), *_t9_briefs_note(m),
                  *_t9_api_usage_note(m)]

    return _t9_tail(parts, rows)


def _t9_tail(parts: list[str], rows: list[dict[str, Any]]) -> str:
    """The parse-failure and uncontrolled-variable sections every T9 ends with."""
    summary = summarise_predictions(rows)
    parts += ["## Parse failures by benchmark", "",
              _table(("benchmark", "n", "parse failures", "rate"), [
                  [name, str(v["n"]), str(v["parse_failures"]),
                   _pct(v["parse_failure_rate"])]
                  for name, v in sorted(summary["benchmarks"].items())
              ]), "",
              "Parse failures are excluded from metrics but reported in every table. "
              "Above 5% on a stratum, that stratum's comparison is void.", ""]
    # The 5% void rule is judged per stratum, and on a merged arm report the arm is a
    # stratum the benchmark table above cannot show: the scientific arm's CovidQA
    # failures would be diluted across 2,703 `triviaplus` rows.
    if grouping_dimension(rows) == GROUP_ARM:
        arm_rows = []
        for label, group in grouped(rows)[1].items():
            failed = sum(1 for r in group
                         if r.get("pred_3class") in (None, PARSE_FAILURE))
            arm_rows.append([label, str(len(group)), str(failed),
                             _pct(failed / len(group)) if group else "—"])
        parts += ["## Parse failures by arm", "",
                  _table(("arm", "n", "parse failures", "rate"), arm_rows), ""]
    parts += ["## Uncontrolled variable", "",
              "Quantization on the free endpoint is reported as `unknown` and cannot be "
              "pinned. If the provider changes the served quantization mid-run, nothing "
              "in the request would catch it. The `provider` field is logged on every "
              "call and asserted constant.", ""]
    return "\n".join(parts) + "\n"


def _read_pin(path: Path) -> tuple[str, ...]:
    """``--subset``: the item ids a pin file names (``results/subsets/*.jsonl``, one ``item_id`` per row, no text), in
    its order, checked against its ``.sha256`` sidecar when it has one. An empty pin, a row without an id and an id
    named twice are refused."""
    from src.artifacts import sidecar_path, verify_sha256

    path = Path(path)
    if sidecar_path(path).exists() and not verify_sha256(path):
        raise ValueError(f"--subset: {path} does not match its sha256 sidecar {sidecar_path(path)}")
    ids = [row.get("item_id") for row in read_items(path)]
    if not ids:
        raise ValueError(f"--subset: {path} names no statement")
    if not all(ids):
        raise ValueError(f"--subset: {path} has a row without an item_id")
    twice = sorted(i for i, n in Counter(ids).items() if n > 1)
    if twice:
        raise ValueError(f"--subset: {path} names {len(twice)} statement(s) twice (first: {twice[:3]})")
    return tuple(ids)


def _cut_join(sources: Sequence[tuple[Path, Path]], manifest_dir: Path,
              made_on_items: Mapping[Path, Path | str] | None = None,
              reask: Sequence[Path] = (),
              subset: Any = None,
              ) -> tuple[list[dict[str, Any]], list[str], list[str | None]]:
    """A run reused on a smaller statement set, cut to it: ``(rows, T9 notes, run ids)``.

    Every item file must be one of the big pilot's two, or one of the final-benchmark pilot's two: the
    target set, one for the whole report. A predictions file whose run was made on a set the target lies inside
    (``final_benchmark.CONTAINED_IN``: the final matched benchmark's complete file for the big pilot; the big pilot's
    or the complete file for the final-benchmark pilot) of the same half is cut to that item file's statements by item
    id (no new call); one whose run was made on the target set itself is joined whole, as ``join_predictions`` joins
    it. Then every statement of every item file named must have exactly one row across the files given for it (a
    refusal or other missing answer is a row, and stays missing in the tables); anything else stops the report. The
    rows come out in the item files' own order (the cluster bootstrap reads row order), so a cut run's tables are the
    tables a run made on the target set with the same answers would have. Nothing is written into
    results/predictions/: the cut exists only in these tables, and T9 names the runs it came from.

    ``made_on_items``: the item file each predictions file's run was made on, for runs that have no ``src.run``
    manifest (the summary graph's, whose report knows its runs' item files from their run state); every other file
    is read off its manifest, as before.

    ``reask``: predictions files of runs that asked again statements these runs refused (same model,
    condition, effort and prompt: ``src.reask``); each answer replaces its refusal row, a statement not answered again
    stays a refusal, and a note says which. The re-ask run ids are appended to the returned run ids.

    ``subset`` (``src.report_final.Subset``, ``--subset PIN``): a pinned subset of the target set is the statement
    set instead. Each item file's statements are narrowed to the pin's ids (an item file holding none of them is
    refused), every predictions file is cut to them, a run made on the target set itself too (its other rows dropped,
    never refused), every pinned statement must be in an item file given and have exactly one row, and the T9 note names
    the subset and each run's kept rows. None by default, so every other cut is unchanged.
    """
    from src.final_benchmark import ARMS, CONTAINED_IN, STATEMENT_SETS, route_of, statement_set_of
    from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_BIGPILOT_ITEMS, FINAL_PILOT_ITEMS

    item_files = {"final": FINAL_BENCHMARK_ITEMS, "bigpilot": FINAL_BIGPILOT_ITEMS, "pilot": FINAL_PILOT_ITEMS}
    half_of = {s: {p.name: arm for arm, p in files.items()} for s, files in item_files.items()}
    by_items: dict[Path, dict[str, dict[str, Any]]] = {}
    item_order: dict[Path, list[str]] = {}
    routes: dict[str, Counter] = {}
    cut_lines, run_ids = [], []
    subset_lines: list[str] = []          # --subset: each run's rows kept
    wanted = frozenset(subset.ids) if subset is not None else None
    target: str | None = None
    for one_items, one_predictions in sources:
        one_set = statement_set_of(one_items)
        if one_set not in ("bigpilot", "pilot"):
            if subset is not None:
                raise ValueError(f"--subset reports a subset of the big pilot or of the final-benchmark pilot, given "
                                 f"with that set's item files: {one_items} is neither's item file "
                                 "(items/items_final_bigpilot_<half>.jsonl, items/items_final_pilot_<half>.jsonl)")
            raise ValueError(f"--cut cuts a run to the BIG PILOT's statements only, or to the final-benchmark "
                             f"pilot's: {one_items} is neither's item file (items/items_final_bigpilot_<half>.jsonl, "
                             "items/items_final_pilot_<half>.jsonl)")
        if target is not None and one_set != target:
            raise ValueError(f"--cut: one report cuts to ONE statement set, and these item files are {STATEMENT_SETS[target]}'s "
                             f"and {STATEMENT_SETS[one_set]}'s: report them separately")
        target = one_set
        flag = "--subset" if subset is not None else "--cut"
        half = half_of[target].get(one_items.name) or next(
            (arm for arm in ARMS if read_items(one_items)[0]["strata"]["arm"] == arm), None)
        items = {i["item_id"]: i for i in read_items(one_items)}
        in_file = set(items)
        if wanted is not None:
            # --subset: the pinned statements of this item file, in its own order
            items = {i: item for i, item in items.items() if i in wanted}
            if not items:
                raise ValueError(f"--subset: {subset.pin} names no statement of {one_items}: give only the item files "
                                 "its statements are in")
        item_order.setdefault(one_items, list(items))
        joined = by_items.setdefault(one_items, {})
        rid = run_id_from_predictions(one_predictions)
        run_ids.append(rid)
        source_items = (made_on_items or {}).get(Path(one_predictions))
        if source_items is None:
            manifest = _load_run_manifest(manifest_dir, rid) if rid else None
            if manifest is None:
                raise ValueError(f"{flag}: {one_predictions.name} has no manifest in {manifest_dir}, so what it was "
                                 "made on cannot be shown")
            source_items = manifest.get("items_path")
        made_on = statement_set_of(source_items)
        predictions = read_items(one_predictions)
        if made_on in CONTAINED_IN[target]:
            source_half = half_of[made_on].get(PurePosixPath(str(source_items).replace("\\", "/")).name)
            if source_half != half:
                where = "the final benchmark" if made_on == "final" else STATEMENT_SETS[made_on]
                raise ValueError(f"{flag}: {one_predictions.name} was made on {where}'s {source_half} half, "
                                 f"but is given for {STATEMENT_SETS[target]}'s {half} half")
            kept = [p for p in predictions if p["item_id"] in items]
            cut_lines.append(f"`{rid}` ({half} half): {len(kept):,} rows")
            subset_lines.append(f"`{rid}` ({half} half): {len(kept):,} rows")
        elif made_on == target:
            outside = [p["item_id"] for p in predictions if p["item_id"] not in in_file]
            if outside:
                raise ValueError(f"{len(outside)} predictions reference item_ids absent from {one_items}; first few: "
                                 f"{outside[:5]}. The predictions and the item file disagree.")
            kept = predictions if wanted is None else [p for p in predictions if p["item_id"] in items]
            cut_lines.append(f"`{rid}` ({half} half): {len(kept):,} rows")
            subset_lines.append(f"`{rid}` ({half} half): {len(kept):,} rows")
        elif target == "bigpilot":
            raise ValueError(f"{flag}: {one_predictions.name} was made on {source_items}, neither the "
                             "final matched benchmark's complete file nor the big pilot's: it cannot be cut to the big "
                             "pilot")
        else:
            raise ValueError(f"{flag}: {one_predictions.name} was made on {source_items}, neither the "
                             "final-benchmark pilot's own file nor a set it lies inside (the big pilot's or the final "
                             "matched benchmark's complete file): it cannot be cut to the final-benchmark pilot")
        for p in kept:
            if p["item_id"] in joined:
                raise ValueError(f"item_id {p['item_id']!r} appears in two merged sources (one of them "
                                 f"{one_predictions}). Merging would count it twice in every table.")
            item = items[p["item_id"]]
            joined[p["item_id"]] = {**item, "pred_3class": p.get("pred_3class"), "parse_status": p.get("parse_status"),
                                    "prompt_condition": p.get("prompt_condition"),
                                    "sub_condition": p.get("sub_condition"),
                                    "completion_tokens": p.get("completion_tokens")}
            routes.setdefault(half, Counter())[p.get("model")] += 1
    assert target is not None       # sources is never empty here (build_all_tables refuses an empty list)
    if subset is not None:
        placed = {i for order in item_order.values() for i in order}
        absent = [i for i in subset.ids if i not in placed]
        if absent:
            raise ValueError(f"--subset: {len(absent)} of the {len(subset.ids):,} statements of {subset.pin} are in no "
                             f"item file given (first: {absent[:3]}): give the item files of the set it is drawn from")
    reask_notes: list[str] = []
    if reask:
        # A declared re-ask's answers replace the refusals it asked again (src.reask checks every rule)
        from src.reask import load_reask, reask_note

        filled_ids = [r for r in run_ids if r]
        statuses = {i: row.get("parse_status") for joined in by_items.values() for i, row in joined.items()}
        reasks = load_reask([Path(p) for p in reask], statuses=statuses, filled_run_ids=filled_ids,
                            manifest_dir=manifest_dir)
        for one in reasks:
            for item_id, p in one.replaces.items():
                joined = next(j for j in by_items.values() if item_id in j)
                joined[item_id] = {**joined[item_id], "pred_3class": p.get("pred_3class"),
                                   "parse_status": p.get("parse_status"), "prompt_condition": p.get("prompt_condition"),
                                   "sub_condition": p.get("sub_condition"),
                                   "completion_tokens": p.get("completion_tokens")}
            run_ids.append(one.run_id)
        reask_notes.append(reask_note(reasks, " + ".join(f"`{r}`" for r in filled_ids)))
    set_word = STATEMENT_SETS[target]
    rows: list[dict[str, Any]] = []
    for one_items, joined in by_items.items():
        missing = [i for i in item_order[one_items] if i not in joined]
        if missing and subset is not None:
            raise ValueError(f"--subset: {len(missing)} of the {len(item_order[one_items]):,} statements of "
                             f"{subset.pin} in {one_items} have no row in the files given for it (first: "
                             f"{missing[:3]}). Every statement of the subset needs exactly one row: stop and ask before "
                             "reporting it.")
        if missing:
            every = ("every big-pilot statement: stop and ask before reporting it" if target == "bigpilot"
                     else f"every statement of {set_word}: stop and ask before reporting it")
            raise ValueError(f"--cut: {len(missing)} of the {len(item_order[one_items]):,} statements of {one_items} "
                             f"have no row in the files given for it (first: {missing[:3]}). A reused run must hold "
                             f"{every}.")
        rows += [joined[i] for i in item_order[one_items]]
    n = len(rows)
    if subset is not None:
        # --subset: the statement set is the pin
        notes = [f"**A pinned subset of {set_word}.** These tables report the {n:,} statements of the pinned subset "
                 f"`{subset.pin}` (item ids only) and no other statement: every score in them is computed on those "
                 "statements only. The answers come from " + "; ".join(subset_lines) + f". Every one of the {n:,} "
                 "statements has exactly one row here (a refusal or other missing answer counts as a row, and is "
                 "counted as missing in every table). The calls, tokens and parse failures in the run table below are "
                 "each run's own totals."]
    else:
        notes = [f"**The answers behind these tables.** These tables report {set_word}'s {n:,} statements, with "
                 "the answers of " + "; ".join(cut_lines) + f". Every one of the {n:,} statements has exactly one "
                 "row here (a refusal or other missing answer counts as a row, and is counted as missing in every "
                 "table). The calls, tokens and parse failures in the run table below are each run's own totals."]
    if any(len(c) > 1 for c in routes.values()) or len({k for c in routes.values() for k in c}) > 1:
        notes.append("**Routes.** " + "; ".join(
            f"{half}: " + ", ".join(f"{k:,} answers from {route_of(m)}" for m, k in sorted(c.items(), key=str))
            for half, c in routes.items())
            + ". The two routes send the same prompts but are not byte-comparable, so a comparison across the "
              "halves carries any difference between the routes with it.")
    notes += reask_notes
    return rows, notes, run_ids


# ---------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------
def build_all_tables(
    *,
    items_path: Path | None = None,
    predictions_path: Path | None = None,
    sources: Sequence[tuple[Path, Path]] | None = None,
    tables_dir: Path | None = None,
    manifest_dir: Path = Path("manifest"),
    resamples: int = BOOTSTRAP_RESAMPLES,
    balanced: bool = False,
    force: bool = False,
    cut: bool = False,
    cut_made_on: Mapping[Path | str, Path | str] | None = None,
    reask: Sequence[Path | str] = (),
    subset: Path | str | None = None,
) -> dict[str, Path]:
    """Write T1-T11. ``tables_dir=None`` allocates the next free ``results/run_N``.

    ``reask`` (with ``cut=True`` or ``subset`` only): predictions files of runs that asked again statements the
    cut runs refused; their answers replace those refusals (``src.reask``), T9 names the re-ask runs and says which.

    ``subset`` (``--subset PIN``): report a pinned subset of the big pilot (or of the final-benchmark pilot), given with
    that set's item files: the pin's item ids are the statement set. Every predictions file is cut to them by
    ``_cut_join`` (the cut's checks; a run made on the set itself is cut too), ``reask`` applies as on a cut, and the
    tables are computed on the subset only and describe it (``src.report_final.Subset``). None by default.

    ``cut=True``: the item files are the big pilot's, and a predictions file of a run made on the final
    matched benchmark is cut to the big pilot's statements (``_cut_join``: every one of them required once; T9
    names the runs). Or the item files are the final-benchmark pilot's, and a run made on the big pilot
    (or the full benchmark) is cut to the pilot's 600, as GPT-6 Luna's pilot run 1 is. Off by default, so every
    other report joins exactly as before. ``cut_made_on`` names the item file a predictions file's run was made on
    where no ``src.run`` manifest exists (the summary graph's report, ``src.summary_graph.report --cut-to-pilot``).

    Pass either one ``(items_path, predictions_path)`` pair or ``sources``, a list of
    such pairs to merge into a single report. Merging is what makes one run directory
    per *run* possible when a run needed more than one item file - the matched
    arms are two files by construction (a combined item file could be run but
    neither arm could be reported out of it), yet they are one sweep and deserve one
    set of tables.

    With more than one source the tables group by ``strata.arm`` instead of
    ``benchmark`` - see `grouping_dimension`, and the note there for why grouping
    a merged arm report by benchmark is silently wrong.

    Refuses to write into a directory that already holds tables unless ``force``.
    """
    if sources is None:
        if items_path is None or predictions_path is None:
            raise TypeError("pass either items_path+predictions_path, or sources")
        sources = [(items_path, predictions_path)]
    sources = [(Path(i), Path(p)) for i, p in sources]
    if not sources:
        raise ValueError("no sources to report from")
    if tables_dir is None:
        tables_dir = next_run_dir()
    existing = sorted(tables_dir.glob("T*.md")) if tables_dir.exists() else []
    if existing and not force:
        raise FileExistsError(
            f"{tables_dir} already holds {len(existing)} table(s) "
            f"({', '.join(p.name for p in existing[:4])}"
            f"{', ...' if len(existing) > 4 else ''}). Refusing to overwrite them. "
            f"Pass a different --tables-dir, omit it to get the next free "
            f"{RUN_DIR_PREFIX}N automatically, or pass --force to overwrite in place."
        )

    rows: list[dict[str, Any]] = []
    cut_notes: list[str] = []
    pinned = None
    if subset is not None:
        # --subset: a pinned subset of the statement set the item files hold, joined by the cut's own checks
        from src.final_benchmark import STATEMENT_SETS, statement_set_of
        from src.report_final import Subset

        pinned = Subset(pin=Path(subset).as_posix(), of_set=STATEMENT_SETS.get(statement_set_of(sources[0][0]), "?"),
                        ids=_read_pin(Path(subset)))
    by_cut = cut or pinned is not None      # a cut, or a pinned subset (joined by the cut's own checks)
    if cut_made_on and not by_cut:
        raise ValueError("cut_made_on goes with cut=True")
    if reask and not by_cut:
        raise ValueError("--reask goes with --cut or --subset: a re-ask fills the refusals of a run reused by "
                         "a cut")
    if by_cut:
        # A full-benchmark run reused on the big pilot, cut by item id (checked, never a cache accident)
        rows, cut_notes, _ = _cut_join(sources, manifest_dir,
                                       {Path(p): i for p, i in (cut_made_on or {}).items()},
                                       reask=[Path(p) for p in reask], subset=pinned)
    seen: dict[str, Path] = {}
    for one_items, one_predictions in sources if not by_cut else ():
        for row in join_predictions(one_items, one_predictions):
            # A merged report must not double-count. Two sources sharing an item_id
            # would silently weight it twice in every cell.
            clash = seen.get(row["item_id"])
            if clash is not None:
                raise ValueError(
                    f"item_id {row['item_id']!r} appears in two merged sources "
                    f"({clash} and {one_predictions}). Merging would count it twice in "
                    f"every table."
                )
            seen[row["item_id"]] = one_predictions
            rows.append(row)
    if len(sources) > 1:
        logger.info("merged %d sources into %d rows", len(sources), len(rows))
    tables_dir.mkdir(parents=True, exist_ok=True)

    # T9 documents the runs these tables were built from, and only those (a re-ask's run too).
    run_ids = [run_id_from_predictions(p) for _, p in sources] + [run_id_from_predictions(Path(p)) for p in reask]
    for (_, one_predictions), one_id in zip(sources, run_ids):
        if one_id is None:
            logger.warning(
                "predictions file %s does not fit predictions_<run_id>.jsonl; T9 cannot "
                "identify the run behind these tables", one_predictions.name,
            )
    run_id = run_ids[0]

    # The final matched benchmark gets its own two table sets (the three-class and the
    # complete version) from the same predictions. Chosen by the item file, so every other report
    # takes the path below, byte for byte as before. A merge of a final-benchmark file with any
    # other item file has no honest pair of versions, and is refused.
    # The final-benchmark pilot takes the same path (its rows are verbatim rows of the benchmark),
    # but never in one report with the benchmark's own files.
    # The big pilot too, on its own (a full-benchmark run reused there comes in through `cut`).
    from src.final_benchmark import is_final_bigpilot_file, is_final_family_file, is_final_pilot_file

    final = [is_final_family_file(one_items) for one_items, _ in sources]
    if any(final):
        if not all(final):
            raise ValueError("a final-matched-benchmark item file cannot be merged with another item file "
                             "into one report: report them separately")
        if len({is_final_pilot_file(one_items) for one_items, _ in sources}) > 1:
            raise ValueError("the final-benchmark pilot cannot be merged with the final benchmark's own files "
                             "into one report: report them separately")
        if len({is_final_bigpilot_file(one_items) for one_items, _ in sources}) > 1:
            raise ValueError("the big pilot cannot be merged with another statement set's item files into one "
                             "report (a full-benchmark run reused on the big pilot is given with the big pilot's "
                             "item files and --cut): report them separately")
        from src.report_final import build_final_tables

        written_final = build_final_tables(rows, tables_dir, manifest_dir=manifest_dir, run_ids=run_ids,
                                           resamples=resamples,
                                           pilot=all(is_final_pilot_file(i) for i, _ in sources),
                                           bigpilot=all(is_final_bigpilot_file(i) for i, _ in sources),
                                           t9_notes=cut_notes, subset=pinned)
        notes = [n for n in (_sampled_decoding_footnote(p, manifest_dir) for _, p in sources) if n]
        if notes:
            footnote = "\n\n".join(dict.fromkeys(notes))
            for path in written_final.values():
                write_text_retry(path, path.read_text(encoding="utf-8").rstrip("\n") + "\n\n" + footnote + "\n")
        return written_final

    written: dict[str, Path] = {}
    contents: dict[str, str] = {
        "T1": table_t1(rows, resamples, balanced=balanced),
        "T2": table_t2(rows, resamples),
        "T3": table_t3(rows, resamples),
        "T4": table_t4(rows),
        "T5": table_t5(rows),
        "T6": _stub("T6", "Prompt sensitivity",
                    "Needs Condition B predictions. The specification describes the native prompts "
                    "but does not give them verbatim, and TRIVIA+ has since moved to the "
                    "sentence unit that the specification's response-level framing predates — so "
                    "authoring them is a spec decision needing sign-off."),
        "T7": table_t7(rows, resamples),
        "T8": _stub("T8", "Reasoning effort",
                    "Needs the `reasoning_high` sub-condition on the 300-item "
                    "stratified subsample."),
        "T9": table_t9(rows, manifest_dir, run_ids=run_ids),
        "T10": table_t10(rows, balanced=balanced),
        "T11": table_t11(rows, balanced=balanced),
    }
    # A run whose decoding is sampled carries the anti-conservative-intervals
    # caveat under every table, derived from the manifest — automatic, not hand-typed.
    seen_notes: list[str] = []
    for _, one_predictions in sources:
        note = _sampled_decoding_footnote(one_predictions, manifest_dir)
        if note and note not in seen_notes:
            seen_notes.append(note)
    footnote = "\n\n".join(seen_notes)
    if footnote:
        contents = {
            name: text.rstrip("\n") + "\n\n" + footnote + "\n"
            for name, text in contents.items()
        }
    for name, text in contents.items():
        path = tables_dir / f"{name}.md"
        write_text_retry(path, text)
        written[name] = path
        logger.info("wrote %s", path)
    return written


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Repeatable, so one run directory can describe a run that needed more than
    # one item file. `--predictions` may be given N times; `--items` either once (all
    # predictions share an item file) or N times, paired in order.
    parser.add_argument("--items", action="append", default=None,
                        help="item file. Repeat to merge several sources into one "
                             "report, paired in order with --predictions; give it once "
                             "and every --predictions is joined against it. "
                             "Default: items/items_pilot.jsonl")
    parser.add_argument("--predictions", action="append", required=True,
                        help="predictions file. Repeat to merge several runs into a "
                             "single set of tables (the matched arms are two "
                             "files by construction but one sweep).")
    parser.add_argument(
        "--tables-dir", default=None,
        help=f"where to write T1-T10. Omit to use the next free "
             f"results/{RUN_DIR_PREFIX}N. A directory that already holds tables is "
             f"never overwritten without --force.",
    )
    parser.add_argument("--manifest-dir", default="manifest")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--balanced", action="store_true",
                        help="mark tables 'balanced by construction' (pilot samples)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite tables in --tables-dir instead of refusing")
    parser.add_argument("--cut", action="store_true",
                        help="report a run REUSED on the big pilot. Give the big pilot's item files; a "
                             "predictions file of a run made on the final matched benchmark is cut to their "
                             "statements by item id (no new call), every big-pilot statement must have exactly one "
                             "row, and T9 names the runs the answers were cut from. Or give the "
                             "final-benchmark pilot's item files instead to cut a big-pilot (or full) run to the "
                             "pilot's 600, as GPT-6 Luna's pilot run 1")
    parser.add_argument("--reask", action="append", default=None, metavar="PREDICTIONS",
                        help="with --cut or --subset only: a predictions file of a run that asked again "
                             "statements the cut runs REFUSED (same model, condition, effort and prompt); its answers "
                             "replace those refusals and T9 says which. Repeatable")
    parser.add_argument("--subset", default=None, metavar="PIN",
                        help="report a PINNED SUBSET of the big pilot (or the final-benchmark pilot) whose item files "
                             "are given: the item ids in PIN (a results/subsets/*.jsonl file) are the statement set. "
                             "Every predictions file is cut to them by item id (no new call), each needs exactly one "
                             "row, every score is computed on them only and the tables name the subset. Takes "
                             "--reask; needs --tables-dir")
    args = parser.parse_args(argv)
    if args.subset and not args.tables_dir:
        parser.error("--subset needs --tables-dir: a subset's tables go where you name them, never into a statement "
                     "set's own folder")

    items_args = args.items or ["items/items_pilot.jsonl"]
    predictions_args = args.predictions
    if len(items_args) == 1:
        items_args = items_args * len(predictions_args)
    if len(items_args) != len(predictions_args):
        parser.error(
            f"--items given {len(items_args)} times and --predictions "
            f"{len(predictions_args)} times. Give --items once (shared by every "
            f"predictions file) or exactly as many times as --predictions, paired in "
            f"order."
        )
    sources = [(Path(i), Path(pr))
               for i, pr in zip(items_args, predictions_args)]

    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # `--balanced` stamps every table "balanced by construction, natural
    # prevalence destroyed on purpose", which is TRUE of the pilot and FALSE of the
    # matched arms: they preserve each source's own class mix except where the design
    # deliberately trims one class. Keyed on `strata.arm`, so only the arm files are
    # affected and every existing command means exactly what it did.
    if args.balanced:
        arms = {i["strata"]["arm"]
                for one_items, _ in sources
                for i in read_items(one_items)
                if "arm" in i.get("strata", {})}
        if arms:
            print(f"\nABORT: --balanced on a matched-arm item file "
                  f"(strata.arm = {', '.join(sorted(arms))}).")
            print("That flag stamps every table 'balanced by construction, not")
            print("representative'. The matched arms are not balanced by construction —")
            print("they keep each source's own class mix except for the deliberate NEI")
            print("trim, and their two sides differ on the supported/contradicted ratio")
            print("(70.6/22.9 against 64.0/32.4). Re-run without --balanced; the design")
            print("records which comparisons the unequal mixes do and do not affect.")
            return 1

    # Placement guidance when --tables-dir is omitted. The fallback below is still
    # `results/run_N` at the top level — deliberately, because that behaviour is tested
    # and a report must never silently land somewhere the caller did not name. But an
    # unplaced run is how `results/` filled up with 30 flat directories, so say plainly
    # where this one belongs. The path is derived from the run id and the row count by
    # `src/paths.py`, the same rule `analysis/index_runs.py` indexes by.
    if not args.tables_dir:
        try:
            from src.paths import (auto_tables_name, is_final_bigpilot_items, is_final_pilot_items,
                                   is_full_benchmark_items, is_mirror_pilot_items, tables_dir_for)
            stem = sources[0][1].stem                       # predictions_<run_id>
            run_id = stem[len("predictions_"):] if stem.startswith("predictions_") else ""
            manifest = json.loads(
                (Path(args.manifest_dir) / f"{run_id}.json").read_text(encoding="utf-8"))
            n_rows = sum(1 for _, one_predictions in sources
                         for line in one_predictions.read_text(
                             encoding="utf-8").splitlines() if line.strip())
            name = auto_tables_name(
                manifest["sub_condition"], manifest["model_key"],
                detector=manifest.get("detector", "direct"),
                prompt_condition=manifest.get("prompt_condition", "A"))
            # A cut run's manifest names the set it was made on, but its tables are the set its item files
            # hold (the big pilot's, or the final-benchmark pilot's)
            if args.cut:
                from src.final_benchmark import statement_set_of
                target = statement_set_of(sources[0][0])
                bigpilot, pilot = target == "bigpilot", target == "pilot"
            else:
                bigpilot = is_final_bigpilot_items(manifest.get("items_path"))
                pilot = is_final_pilot_items(manifest.get("items_path"))
            args.tables_dir = str(tables_dir_for(
                run_id, n_rows, name,
                full_benchmark=is_full_benchmark_items(manifest.get("items_path")) and not (bigpilot or pilot),
                mirror_pilot=is_mirror_pilot_items(manifest.get("items_path")),
                final_pilot=pilot,
                final_bigpilot=bigpilot))
            print()
            print(f"→ --tables-dir was omitted; auto-placing at:\n    {args.tables_dir}")
            print("  ⚠️  The NAME is generated from the manifest, not chosen. It records")
            print("      the arm and the model and nothing else — not that a run is a")
            print("      replicate, a re-ask, a context variant, or which batch size it")
            print("      used. Those are what the hand-picked names in this repo carry.")
            print("      Prefer passing --tables-dir with a name you thought about; this")
            print("      exists so a report is never lost at the top level, not because")
            print("      a generated name is as good as a chosen one.")
            print()
        except Exception as exc:
            # No manifest, an unreadable one, or an unknown condition: fall back to the
            # numbered directory rather than inventing a placement from half the facts.
            logger.debug("could not auto-place the tables: %s", exc)

    try:
        written = build_all_tables(
            sources=sources,
            tables_dir=Path(args.tables_dir) if args.tables_dir else None,
            manifest_dir=Path(args.manifest_dir),
            resamples=args.resamples,
            balanced=args.balanced,
            force=args.force,
            cut=args.cut,
            reask=[Path(p) for p in (args.reask or [])],
            subset=args.subset,
        )
    except FileExistsError as exc:
        print(f"ABORT: {exc}")
        return 1
    except ValueError as exc:
        if not (args.cut or args.subset):      # every other report's refusals keep their traceback, as before
            raise
        print(f"ABORT: {exc}")
        return 1
    out_dir = next(iter(written.values())).parent if written else args.tables_dir
    print(f"wrote {len(written)} tables to {out_dir}:")
    for name, path in written.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
