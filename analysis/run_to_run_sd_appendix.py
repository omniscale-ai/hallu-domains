"""The run-to-run standard deviations behind Section 4.4's rule: every table of the appendix's context file
(``Run-to-Run Variation.md``).

The SDs are not a result. They are the noise floor in Section 4.4's rule: a difference counts only if its 95% interval
excludes zero and its absolute size is larger than the SD of the difference, the square root of the sum of the squared
SDs of the scores involved. Sections 5.1 and 5.2 (configuration against configuration, both halves together) use each
configuration's pooled SD; Section 5.3 (the domain gap) uses the two halves' SDs: a gap's SD is
sqrt(SD_sci^2 + SD_gen^2), a gap change's sqrt of the four squared half-SDs added together.

The numbers are the SD document's (``standard-deviation-3-runs-og-pilot.md``, Parts 2 and 3), never
new ones:

* **The mapping** (``PAPER_ROWS``): each of the paper's 15 configurations to one entry of
  ``analysis/sd_three_runs.py``'s ``MIRROR`` (the mirrored pilot, the SD document's Part 2) or ``FINAL`` (the
  final-benchmark pilot, Part 3). An entry missing there gives "no three-run SD", never another entry's SD; an entry
  name found twice, or two rows on one entry, stops the computation.
* **The values**: ``sd_three_runs.mirror_results`` / ``final_results`` recompute every run's score from its predictions
  with ``src/score.py``'s own functions (the module that renders the SD document). Only two scores, both on the two-label
  grading (supported vs. unsupported, every statement, CAP included where the pilot has it): balanced accuracy and
  accuracy. SD = the sample SD of the three runs (dividing by 2).
* **The checks** (every computation runs them, and stops on a difference): each recomputed row (three runs, mean, SD;
  pooled, scientific, general) must equal the SD document's row character for character; the committed port of the
  mirrored pilot's run ids (``analysis.mirror_pilot_sd.MIRROR``) must name the same runs; the context files of
  Sections 5.1-5.3 are looked for (none existed when this was written: their SDs, once they exist, must be these).

The values come from ``analysis/sd_three_runs.py``. The comparison with the SD document runs only where that
document is present. The logic below (``combined_sd``, ``resolve``, the tables, ``check_doc``) is tested on
made-up data.

Reads committed predictions, manifests, summary-graph records, item files and the SD document; makes no call and writes
nothing.

    python -m analysis.run_to_run_sd_appendix --tables
    python -m analysis.run_to_run_sd_appendix --check-doc "<path to Run-to-Run Variation.md>"

``--check-doc`` recomputes every table, requires each one verbatim in the file and every table in the file to be one of
them, and requires every decimal and percentage written in the file to appear in them; exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import importlib
import math
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from src.paths import final_md

__all__ = ["PAPER_ROWS", "PaperRow", "Table", "check_against_sd_doc", "check_doc", "combined_sd", "compute",
           "gap_sd", "resolve", "sd", "tables"]

SD_DOC: Final[Path] = final_md("standard-deviation-3-runs-og-pilot")
SD_MODULE: Final[str] = "analysis.sd_three_runs"
#: the context files of Sections 5.1-5.3, whose SDs (once written) must be these
CONTEXT_FILES: Final[tuple[Path, ...]] = tuple(final_md(name) for name in (
    "Effect of the Constructions", "Overall Performance and Model Comparison", "The Domain Gap"))

#: the two scores, both on the two-label grading; keys as ``sd_three_runs`` names them
SCORES: Final[tuple[str, ...]] = ("BA_2", "ACC2")
#: each score's row name in the SD document (asserted against ``sd_three_runs.SCORE_NAME``)
DOC_SCORE_NAME: Final[dict[str, str]] = {
    "BA_2": "Two-label balanced accuracy (supported vs. unsupported = contradicted + not mentioned)",
    "ACC2": "Two-label accuracy (supported vs. unsupported)",
}
HALVES: Final[tuple[str, ...]] = ("scientific", "general")
GROUPS: Final[tuple[str, ...]] = ("pooled", "scientific", "general")
DOC_GROUP_NAME: Final[dict[str, str]] = {"scientific": "Scientific half", "general": "General half", "pooled": "Pooled"}
#: the SD document's parts: 2 = the mirrored pilot (``MIRROR``), 3 = the final-benchmark pilot (``FINAL``)
PART_PILOT: Final[dict[int, str]] = {2: "mirrored pilot", 3: "final-benchmark pilot"}
NO_SD: Final[str] = "no three-run SD"
RUNS: Final[int] = 3

#: the paper's configuration names, by code key
CONFIGURATIONS: Final[dict[str, str]] = {
    "plain": "plain detector",
    "wrapper": "+ RefChecker",
    "wrapper_claim_fix": "+ RefChecker + Statement Context",
    "rationale": "+ Rationale",
    "critic": "+ Rationale + Critic",
    "briefs": "+ Briefs",
    "summary_graph_doc": "+ Summary Graph + Document",
}


@dataclass(frozen=True)
class PaperRow:
    """One configuration the paper reports, and the SD document's entry its SD is read from."""

    model: str
    key: str
    part: int
    entry: str

    @property
    def configuration(self) -> str:
        return CONFIGURATIONS[self.key]

    @property
    def label(self) -> str:
        return f"{self.model} {self.configuration}"


_SONNET, _OPUS, _LUNA = "Claude Sonnet 5.5", "Claude Opus 5.5", "GPT-6 Luna"
#: the 15 rows, in the paper's order (each SD is used as it is)
PAPER_ROWS: Final[tuple[PaperRow, ...]] = (
    PaperRow(_OPUS, "plain", 2, "Raw Opus 5.5"),
    PaperRow(_SONNET, "plain", 2, "Raw Sonnet 5.5, lenient + list prompt"),
    PaperRow(_SONNET, "wrapper", 2, "Sonnet 5.5 + RefChecker wrapper"),
    PaperRow(_SONNET, "wrapper_claim_fix", 2, "Sonnet 5.5 + RefChecker wrapper + claim fix"),
    PaperRow(_SONNET, "rationale", 2, "Sonnet 5.5 + rationale"),
    PaperRow(_SONNET, "critic", 2, "Sonnet 5.5 + critic"),
    PaperRow(_SONNET, "briefs", 3, "Sonnet 5.5 + briefs"),
    PaperRow(_SONNET, "summary_graph_doc", 2, "Sonnet 5.5 + summary graph"),
    PaperRow(_LUNA, "plain", 3, "GPT-6 Luna"),
    PaperRow(_LUNA, "wrapper", 3, "GPT-6 Luna + wrapper"),
    PaperRow(_LUNA, "wrapper_claim_fix", 3, "GPT-6 Luna + wrapper + claim fix"),
    PaperRow(_LUNA, "rationale", 3, "GPT-6 Luna + rationale"),
    PaperRow(_LUNA, "critic", 3, "GPT-6 Luna + critic"),
    PaperRow(_LUNA, "briefs", 3, "GPT-6 Luna + briefs"),
    PaperRow(_LUNA, "summary_graph_doc", 3, "GPT-6 Luna + summary graph"),
)

#: display names of the pilots' sources (``strata.arm_source``); an unknown one stops the computation
SOURCE_NAME: Final[dict[str, str]] = {
    "climatecheck": "ClimateCheck (test split)",
    "climatecheck_test": "ClimateCheck test split",
    "climatecheck_train2026": "ClimateCheck 2026 portion",
    "covidqa": "CovidQA",
    "msumbench_medical": "MSumBench",
    "cap_english": "CAP",
    "triviaplus_general": "TRIVIA+ without CovidQA",
}


class AppendixError(RuntimeError):
    """A check failed: the appendix would not show the SDs the paper's rule used. Stop and ask."""


# ---------------------------------------------------------------------------------------
# the arithmetic
# ---------------------------------------------------------------------------------------
def sd(values: Sequence[float]) -> float:
    """The sample SD of three runs' scores (dividing by runs - 1 = 2), ``STDEV.S``."""
    if len(values) != RUNS:
        raise ValueError(f"an SD here is over exactly {RUNS} runs, not {len(values)}")
    return statistics.stdev(values)


def combined_sd(*sds: float) -> float:
    """Section 4.4's SD of a difference: the square root of the sum of the squared SDs of the scores involved."""
    if not sds:
        raise ValueError("no SD to combine")
    return math.sqrt(sum(x * x for x in sds))


def gap_sd(sd_scientific: float, sd_general: float) -> float:
    """The SD of a domain gap (scientific minus general): the two halves' SDs combined."""
    return combined_sd(sd_scientific, sd_general)


def true_sd_range(runs: int = RUNS) -> tuple[float, float]:
    """The 95% range of the true SD as a multiple of a measured three-run SD, for normal run scores:
    sqrt(2 / chi2_0.975) to sqrt(2 / chi2_0.025), chi-square with 2 degrees of freedom (quantile -2 ln(1 - p))."""
    if runs != 3:
        raise ValueError("the closed form below is for 2 degrees of freedom (three runs)")
    df = runs - 1

    def quantile(p: float) -> float:
        return -2.0 * math.log(1.0 - p)

    return math.sqrt(df / quantile(0.975)), math.sqrt(df / quantile(0.025))


# ---------------------------------------------------------------------------------------
# the mapping
# ---------------------------------------------------------------------------------------
def resolve(rows: Sequence[PaperRow], entries_by_part: Mapping[int, Sequence[Mapping[str, Any]]]
            ) -> dict[PaperRow, Mapping[str, Any] | None]:
    """Each paper row's SD-document entry, or None when its part has no entry of that name ("no three-run SD").
    Raises when a part is unknown, an entry name appears twice in its part, or two rows map to one entry."""
    out: dict[PaperRow, Mapping[str, Any] | None] = {}
    taken: dict[tuple[int, str], PaperRow] = {}
    for row in rows:
        if row.key not in CONFIGURATIONS:
            raise ValueError(f"{row}: unknown configuration key {row.key!r}")
        if row.part not in entries_by_part:
            raise ValueError(f"{row.label}: the SD document has no part {row.part}")
        matches = [e for e in entries_by_part[row.part] if e.get("name") == row.entry]
        if len(matches) > 1:
            raise AppendixError(f"{row.label}: {len(matches)} entries named {row.entry!r} in part {row.part}: ask")
        if matches:
            if (row.part, row.entry) in taken:
                raise AppendixError(f"{row.label} and {taken[row.part, row.entry].label} both map to {row.entry!r}")
            taken[row.part, row.entry] = row
        if row in out:
            raise ValueError(f"{row.label}: listed twice")
        out[row] = matches[0] if matches else None
    return out


def run_ids(entry: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """(scientific, general) run ids per run."""
    runs = tuple(tuple(r) for r in entry["runs"])
    if len(runs) != RUNS or any(len(r) != 2 for r in runs):
        raise ValueError(f"{entry.get('name')}: needs {RUNS} runs of two halves")
    return runs  # type: ignore[return-value]


_LENIENT: Final[frozenset[str]] = frozenset({"AN", "ARN", "ACN", "BRN"})
_ORIGINAL: Final[frozenset[str]] = frozenset({"A", "AR", "AC", "BR"})


def prompt_version(entry: Mapping[str, Any]) -> str:
    """Which verdict prompt the entry's runs used, read off its condition (``sd_three_runs`` checks each run's
    manifest, or summary-graph record, against it)."""
    if "summary_graph" in entry:
        lenient = entry.get("judge_prompt", "original") == "lenient"
        return "lenient + list" if lenient else "earlier, stricter version"
    cond = entry["cond"]
    if cond == "RC":
        return "RefChecker's own prompts"
    if cond in _LENIENT:
        return "lenient + list"
    if cond in _ORIGINAL:
        return "earlier, stricter version"
    raise ValueError(f"{entry.get('name')}: unknown condition {cond!r}")


def entry_notes(entry: Mapping[str, Any]) -> str:
    """What else a reader must know about how the entry's three runs were made."""
    notes = []
    if 1 in entry.get("cut_runs", ()):
        notes.append("run 1 is its run on the evaluation subset, read on the pilot's statements")
    if "first_pass" in entry:
        notes.append("critic run k reviews rationale run k")
    if "store" in entry:
        notes.append("each run writes its own briefs")
    if entry.get("claim_context"):
        notes.append("each claim checked with its whole statement shown")
    return "; ".join(notes) or "none"


# ---------------------------------------------------------------------------------------
# the check against the SD document
# ---------------------------------------------------------------------------------------
def fmt_run(score: str, x: float) -> str:
    """A score as the SD document writes it: balanced accuracy 0-1 with four decimals, accuracy a percentage."""
    return f"{x:.4f}" if score == "BA_2" else f"{100 * x:.2f}%"


def fmt_sd(score: str, x: float | None) -> str:
    """An SD: balanced accuracy's on the 0-1 scale with four decimals, accuracy's in percentage points."""
    if x is None:
        return NO_SD
    return f"{x:.4f}" if score == "BA_2" else f"{100 * x:.2f} pp"


def doc_rows(text: str, part: int, entry: str, score: str) -> dict[str, list[str]]:
    """The SD document's row cells (run 1, run 2, run 3, mean, SD) for one entry and score, by group name."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(f"## Part {part} ")), None)
    if start is None:
        raise AppendixError(f"the SD document has no Part {part}")
    out: dict[str, list[str]] = {}
    inside = False
    current = ""
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("#### "):
            inside = line[5:].strip() == entry
            continue
        if inside and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 7 or set(cells[0]) <= {"-"} and cells[0]:
                continue
            current = cells[0] or current
            if current == DOC_SCORE_NAME[score]:
                out[cells[1]] = cells[2:7]
    return out


def expected_row(score: str, values: Sequence[float]) -> list[str]:
    return [fmt_run(score, x) for x in values] + [fmt_run(score, sum(values) / len(values)), fmt_sd(score, sd(values))]


def check_against_sd_doc(text: str, values: Mapping[PaperRow, Mapping[str, Mapping[str, Sequence[float]]] | None]
                         ) -> tuple[list[str], int]:
    """(differences, rows compared): every recomputed row (pooled, scientific, general x both scores) against the
    SD document's, character for character."""
    problems, compared = [], 0
    for row, by_score in values.items():
        if by_score is None:
            continue
        for score in SCORES:
            found = doc_rows(text, row.part, row.entry, score)
            for group in GROUPS:
                want = expected_row(score, by_score[score][group])
                got = found.get(DOC_GROUP_NAME[group])
                compared += 1
                if got != want:
                    problems.append(f"{row.label} ({row.entry!r}), {score}, {group}: SD document {got}, "
                                    f"recomputed {want}")
    return problems, compared


# ---------------------------------------------------------------------------------------
# the computation
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Result:
    entries: Mapping[PaperRow, Mapping[str, Any] | None]
    values: Mapping[PaperRow, Mapping[str, Mapping[str, tuple[float, ...]]] | None]
    unanswered: Mapping[PaperRow, tuple[tuple[int, int], ...]]
    checks: tuple[tuple[str, str], ...]
    pilots: tuple[tuple[str, str, int, str, int, int], ...]


def _load_sd_module() -> Any:
    try:
        return importlib.import_module(SD_MODULE)
    except ModuleNotFoundError as exc:
        raise AppendixError(f"needs {SD_MODULE.replace('.', '/')}.py: {exc}") from exc


def _composition(name: str, paths: Mapping[str, Path]) -> list[tuple[str, str, int, str, int, int]]:
    from src.artifacts import read_items

    out = []
    for half in HALVES:
        items = read_items(paths[half])
        sources = Counter(it["strata"]["arm_source"] for it in items)
        unknown = set(sources) - set(SOURCE_NAME)
        if unknown:
            raise AppendixError(f"{paths[half]}: unknown sources {sorted(unknown)}")
        binary = Counter(it["gold_binary"] for it in items)
        text = ", ".join(f"{SOURCE_NAME[s]} {n}" for s, n in sorted(sources.items(), key=lambda kv: (-kv[1], kv[0])))
        out.append((name, half, len(items), text, binary[0], binary[1]))
    return out


def compute(sd_doc: Path = SD_DOC) -> Result:
    """Every number of the appendix, after every check; raises AppendixError on any difference."""
    S = _load_sd_module()
    for score in SCORES:
        if S.SCORE_NAME[score] != DOC_SCORE_NAME[score]:
            raise AppendixError(f"{SD_MODULE} names {score} {S.SCORE_NAME[score]!r} now")
    entries = resolve(PAPER_ROWS, {2: S.MIRROR, 3: S.FINAL})
    mres, munscored, _, _ = S.mirror_results([row.entry for row, entry in entries.items()
                                              if row.part == 2 and entry is not None])
    fin = S.final_results()

    values: dict[PaperRow, Any] = {}
    unanswered: dict[PaperRow, tuple[tuple[int, int], ...]] = {}
    for row, entry in entries.items():
        if entry is None:
            values[row] = None
            continue
        res = mres if row.part == 2 else fin["res"]
        values[row] = {s: {g: tuple(res[row.entry][s][g]) for g in GROUPS} for s in SCORES}
        if row.part == 2:   # the mirrored pilot has no CAP: every statement has three labels
            unanswered[row] = tuple((u["scientific"], u["general"]) for u in munscored[row.entry])
        else:               # (three-class, every statement); the two-label scores count every statement
            unanswered[row] = tuple((u["scientific"][1], u["general"][1]) for u in fin["unscored"][row.entry])

    sd_doc = Path(sd_doc)
    if sd_doc.is_file():   # the rendered SD document; a copy of the repository without it skips this check
        problems, compared = check_against_sd_doc(sd_doc.read_text(encoding="utf-8"), values)
        if problems:
            raise AppendixError("the recomputed SDs differ from the SD document:\n  " + "\n  ".join(problems))
        doc_check = f"{compared} of {compared} identical"
    else:
        doc_check = "not compared: the SD document is not in this copy of the repository"

    from analysis.mirror_pilot_sd import MIRROR as PORT

    port = {c["name"]: c for c in PORT}
    same = 0
    for row, entry in entries.items():
        if row.part != 2 or entry is None:
            continue
        if row.entry not in port:
            raise AppendixError(f"analysis.mirror_pilot_sd.MIRROR has no entry {row.entry!r}")
        if run_ids(port[row.entry]) != run_ids(entry):
            raise AppendixError(f"{row.entry!r}: analysis.mirror_pilot_sd.MIRROR and {SD_MODULE}.MIRROR name "
                                "different runs: two records disagree, ask")
        same += 1
    present = [p.name for p in CONTEXT_FILES if p.exists()]
    with_sd = sum(v is not None for v in values.values())
    checks = (
        ("Configurations with a three-run entry in the SD document", f"{with_sd} of {len(PAPER_ROWS)}"),
        ("SD-document rows recomputed from the runs' predictions (run 1, run 2, run 3, mean and SD; two scores, "
         "three halves, each configuration)", doc_check),
        ("Mirrored-pilot run ids in the committed copy of the list (analysis/mirror_pilot_sd.py)",
         f"identical for {same} of {same} entries"),
        ("Context files of Sections 5.1, 5.2 and 5.3",
         "present, not compared: " + "; ".join(present) if present else "none exist: nothing to compare"),
    )
    pilots = tuple(_composition("mirrored pilot", S.MIRROR_ITEMS) + _composition("final-benchmark pilot", S.FINAL_ITEMS)
                   + _composition("evaluation subset (for comparison)", S.FINAL_BIGPILOT_ITEMS))
    return Result(entries, values, unanswered, checks, pilots)


# ---------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Table:
    key: str
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def render(self) -> str:
        lines = ["| " + " | ".join(self.headers) + " |", "|" + "|".join("---" for _ in self.headers) + "|"]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in self.rows]
        return "\n".join(lines)


def sd_table(key: str, score: str, title: str, values: Mapping[PaperRow, Any]) -> Table:
    """Pooled, scientific and general SD, and the domain gap's SD, one row per configuration (unrounded inputs)."""
    rows = []
    for row in PAPER_ROWS:
        by_group = values.get(row)
        if by_group is None:
            cells = (NO_SD,) * 4
        else:
            sds = {g: sd(by_group[score][g]) for g in GROUPS}
            cells = (fmt_sd(score, sds["pooled"]), fmt_sd(score, sds["scientific"]), fmt_sd(score, sds["general"]),
                     fmt_sd(score, gap_sd(sds["scientific"], sds["general"])))
        rows.append((row.model, row.configuration, *cells))
    return Table(key, title, ("Model", "Configuration", "Both halves (pooled)", "Scientific half", "General half",
                              "Domain gap (scientific − general)"), tuple(rows))


def runs_table(key: str, score: str, title: str, values: Mapping[PaperRow, Any]) -> Table:
    rows = []
    for row in PAPER_ROWS:
        by_group = values.get(row)
        for group in GROUPS:
            if by_group is None:
                rows.append((row.model, row.configuration, DOC_GROUP_NAME[group], "", "", "", NO_SD))
                continue
            v = by_group[score][group]
            rows.append((row.model, row.configuration, DOC_GROUP_NAME[group], *(fmt_run(score, x) for x in v),
                         fmt_sd(score, sd(v))))
    return Table(key, title, ("Model", "Configuration", "Half", "Run 1", "Run 2", "Run 3", "SD"), tuple(rows))


def tables(r: Result) -> list[Table]:
    """Every table of the file, in the file's order."""
    ba = sd_table("ba", "BA_2", "Run-to-run SD of two-label balanced accuracy (complete version)", r.values)
    acc = sd_table("acc", "ACC2", "Run-to-run SD of two-label accuracy (complete version), only if accuracy is "
                   "reported", r.values)
    entries = Table("entries", "Each configuration's SD-document entry", (
        "Model", "Configuration", "SD-document entry", "Pilot (SD-document part)", "Verdict prompt", "Notes"),
        tuple((row.model, row.configuration, f"“{row.entry}”" if e is not None else f"“{row.entry}”: absent",
               f"{PART_PILOT[row.part]} (Part {row.part})", prompt_version(e) if e is not None else "",
               entry_notes(e) if e is not None else NO_SD)
              for row, e in r.entries.items()))
    ids_rows = []
    for row, e in r.entries.items():
        if e is None:
            continue
        for k, (sci, gen) in enumerate(run_ids(e), start=1):
            ids_rows.append((row.model, row.configuration, str(k), sci, gen))
    ids = Table("run_ids", "The three runs of each configuration", (
        "Model", "Configuration", "Run", "Scientific half", "General half"), tuple(ids_rows))
    pilots = Table("pilots", "The pilots' statements", (
        "Set", "Half", "Statements", "Sources", "Supported", "Unsupported"),
        tuple((name, half + " half", str(n), text, str(s), str(u)) for name, half, n, text, s, u in r.pilots))
    checks = Table("checks", "The checks", ("Check", "Result"), r.checks)
    ba_runs = runs_table("ba_runs", "BA_2", "The three runs behind each SD: two-label balanced accuracy", r.values)
    acc_runs = runs_table("acc_runs", "ACC2", "The three runs behind each SD: two-label accuracy", r.values)
    missing_rows = tuple(
        (row.model, row.configuration, *(f"{sci} / {gen}" for sci, gen in counts))
        for row, counts in r.unanswered.items() if any(sci or gen for sci, gen in counts))
    unanswered = Table("unanswered", "Statements without a usable answer, per run (scientific / general)", (
        "Model", "Configuration", "Run 1", "Run 2", "Run 3"), missing_rows)
    lo, hi = true_sd_range()
    precision = Table("precision", "How precise a three-run SD is", (
        "Runs", "95% range of the true SD, as a multiple of the measured SD (normal run scores)"),
        ((str(RUNS), f"{lo:.2f}× to {hi:.2f}×"),))
    return [ba, acc, entries, pilots, ids, checks, ba_runs, acc_runs, unanswered, precision]


def rendered(all_tables: Sequence[Table]) -> dict[str, str]:
    return {t.key: t.render() for t in all_tables}


# ---------------------------------------------------------------------------------------
# --check-doc
# ---------------------------------------------------------------------------------------
#: names that hold a decimal but are not numbers: model names, section numbers (a list of them too), heading numbers
NOT_NUMBERS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\b(?:Sonnet|Opus|Haiku|Fable|Luna)\s+\d+(?:\.\d+)?"),
    re.compile(r"\b(?:Sections?|§)\s*\d+(?:\.\d+)*(?:\s*(?:,|and|or|to|–)\s*\d+(?:\.\d+)*)*"),
    re.compile(r"^#+\s*\d+(?:\.\d+)*", re.M),
)
NUMBER: Final[re.Pattern[str]] = re.compile(r"(?<![\w.])[+\-−]?\d+\.\d+%?(?![.\d]*\d)|(?<![\w.])\d+%")


def table_blocks(text: str) -> list[str]:
    """Every markdown table in ``text``: runs of lines starting with ``|``."""
    blocks, cur = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            cur.append(line.rstrip())
        elif cur:
            blocks.append("\n".join(cur))
            cur = []
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def number_tokens(text: str) -> list[str]:
    """Every decimal and percentage written in ``text`` (code and names left out), the minus sign normalised."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    for pattern in NOT_NUMBERS:
        text = pattern.sub(" ", text)
    return [t.replace("−", "-") for t in NUMBER.findall(text)]


def check_doc(path: Path, generated: Mapping[str, str]) -> list[str]:
    """The differences between the context file and the tables computed now; [] when there are none."""
    text = Path(path).read_text(encoding="utf-8")
    problems = []
    blocks = table_blocks(text)
    for key, table in generated.items():
        if table not in blocks:
            problems.append(f"table {key} is not in the file as computed now")
    known = set(generated.values())
    for block in blocks:
        if block not in known:
            problems.append(f"a table in the file is not one computed now (first line: {block.splitlines()[0][:100]})")
    in_tables = set(number_tokens("\n".join(generated.values())))
    magnitudes = {t.lstrip("+-") for t in in_tables}
    for token in dict.fromkeys(number_tokens(text)):
        if token in in_tables or (token[0] not in "+-" and token in magnitudes):
            continue
        problems.append(f"the file writes {token!r}, which no table computed now holds")
    return problems


# ---------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tables", action="store_true", help="print every table of the context file")
    mode.add_argument("--check-doc", type=Path, metavar="PATH",
                      help="compare a context file's tables and numbers with the tables computed now (exit 1 on any "
                           "difference)")
    args = parser.parse_args(argv)
    try:
        r = compute()
        all_tables = tables(r)
    except (AppendixError, ValueError, OSError, KeyError) as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    if args.tables:
        for t in all_tables:
            print(f"### {t.key}: {t.title}\n\n{t.render()}\n")
        return 0
    problems = check_doc(args.check_doc, rendered(all_tables))
    if problems:
        print(f"⛔ {args.check_doc}: {len(problems)} difference(s)")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    print(f"✓ {args.check_doc}: every table as computed now ({len(all_tables)}), every decimal and percentage in them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
