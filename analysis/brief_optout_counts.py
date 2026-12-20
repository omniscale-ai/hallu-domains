"""How often a + Briefs run's two writers answered NO SCAFFOLDING NEEDED, per half, source and length band.

For the paper's Appendix C.3.2 (+ Briefs) and the calls-and-intermediate-outputs table of Appendix C.5. Reads one
brief store (each + Briefs run writes its own, e.g. results/briefs/briefs_final_four_sonnet55api_run1.jsonl on the
machine that ran it: the store is gitignored), the item files it was written for, and their texts from the
self-contained file (checked against the committed digests, as every run is). Every statement's two briefs are
resolved the way the judge resolves them: the store's own address (``src.briefs.store_key``) under the prompt hashes
of the current prompt files, or, given ``--predictions``, the hashes the judge's rows record.

* Units: an evidence brief per distinct document text and a claim note per distinct (statement, question) pair, as
  the writer was called; and every statement, which reads the brief of its document and the note of its pair.
* Outcomes, kept apart and never summed (the store holds only the reply kept after any re-asks, and its last row per
  address is the one read):
    - opt-out     ``src.briefs.is_no_scaffolding``: the reply, stripped of surrounding white space and trailing full
                  stops, is "NO SCAFFOLDING NEEDED" in any letter case, and nothing else. The judge is shown no block.
    - written     any other reply of 40 characters or more (``src.generate_briefs._MIN_BRIEF_CHARS``).
    - empty       a reply under 40 characters, kept after the two re-asks. An empty string is shown as no block, a
                  short non-empty reply as a block; the checks list says which.
    - not stored  no record: the reply was truncated three times, or cut at the per-call time limit, or failed
                  otherwise. The judge refuses to start while any statement lacks a record, so a finished run has none.
* Halves and sources: ``strata.arm`` and ``strata.arm_source``. A document in two sources (an abstract in ClimateCheck's
  test split and in its 2026 training portion) counts in both source rows and once in its half.
* Length band: the document's ``strata.arm_band``.

Counts, ids and digests only: no brief or source text reaches either output, so both are committable. Makes no API
call; writes nothing unless ``--md-out`` / ``--csv-out`` are given (the tables go to stdout).

    python -m analysis.brief_optout_counts --store results/briefs/briefs_final_four_sonnet55api_run1.jsonl
    python -m analysis.brief_optout_counts --store <store> --predictions <sci predictions> <gen predictions> \\
        --md-out <path>.md --csv-out <path>.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.artifacts import configure_console, sha256_file, write_text_retry
from src.briefs import (
    CLAIM_KIND, EVIDENCE_KIND, NO_SCAFFOLDING, BriefRecord, BriefStore, claim_input, evidence_input,
    is_no_scaffolding, load_brief_prompts, store_key,
)
from src.generate_briefs import _MIN_BRIEF_CHARS as MIN_BRIEF_CHARS
from src.sample_matched_arms import ARM_BAND_NAMES

__all__ = ["OUTCOMES", "Unit", "Statement", "Tally", "build", "check_predictions", "csv_text", "main",
           "outcome_of", "phrase_position", "render"]

logger = logging.getLogger(__name__)

OPT_OUT: Final[str] = "opt-out"
WRITTEN: Final[str] = "written"
EMPTY: Final[str] = "empty"
NOT_STORED: Final[str] = "not stored"
OUTCOMES: Final[tuple[str, ...]] = (OPT_OUT, WRITTEN, EMPTY, NOT_STORED)

#: The request's order: the general half first, then the scientific half's sources as the paper lists them.
HALVES: Final[tuple[str, ...]] = ("general", "scientific")
SOURCES: Final[Mapping[str, tuple[str, ...]]] = {
    "general": ("triviaplus_general",),
    "scientific": ("climatecheck_test", "climatecheck_train2026", "msumbench_medical", "covidqa", "cap_english"),
}
SOURCE_WORDS: Final[Mapping[str, str]] = {
    "triviaplus_general": "TRIVIA+",
    "climatecheck_test": "ClimateCheck, test split",
    "climatecheck_train2026": "ClimateCheck, 2026 training portion",
    "msumbench_medical": "MSumBench, medical",
    "covidqa": "CovidQA (from TRIVIA+)",
    "cap_english": "CAP",
}
KIND_WORDS: Final[Mapping[str, str]] = {EVIDENCE_KIND: "evidence brief", CLAIM_KIND: "claim note"}

DEFAULT_ITEMS: Final[tuple[Path, Path]] = (Path("items/items_bandmatched_four_scientific.jsonl"),
                                           Path("items/items_bandmatched_four_general.jsonl"))
DEFAULT_TEXT_FROM: Final[Path] = Path("data/final_matched_benchmark/final_matched_benchmark.jsonl")


class BriefCountError(RuntimeError):
    """The store, the items or the judge's rows do not fit together; the counts would be wrong."""


# ---------------------------------------------------------------------------------------
# one brief, one statement
# ---------------------------------------------------------------------------------------
def outcome_of(record: BriefRecord | None) -> str:
    """The outcome of one stored reply, by the generator's own rules (see the module docstring)."""
    if record is None:
        return NOT_STORED
    if is_no_scaffolding(record.brief):
        return OPT_OUT
    return WRITTEN if len(record.brief) >= MIN_BRIEF_CHARS else EMPTY


def phrase_position(text: str) -> str | None:
    """Where "NO SCAFFOLDING NEEDED" sits in a reply that is not an opt-out, or None when it is absent (or the
    reply is an opt-out). Case and white-space runs are ignored, as nothing else in the reply is shown here."""
    if is_no_scaffolding(text):
        return None
    normal = " ".join((text or "").upper().split())
    if NO_SCAFFOLDING not in normal:
        return None
    core = normal.strip(" .*_`'\"!:;-#>()[]")
    if core == NO_SCAFFOLDING:
        return "the phrase alone, with markup or punctuation"
    if core.startswith(NO_SCAFFOLDING):
        return "opens with it"
    if core.endswith(NO_SCAFFOLDING):
        return "ends with it"
    return "inside other text"


@dataclass
class Unit:
    """One writer call: an evidence brief (one document) or a claim note (one statement-question pair)."""

    kind: str
    address: str
    text_chars: int
    record: BriefRecord | None
    item_ids: list[str] = field(default_factory=list)
    halves: set[str] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)
    bands: set[str] = field(default_factory=set)

    @property
    def outcome(self) -> str:
        return outcome_of(self.record)

    @property
    def half(self) -> str:
        return next(iter(self.halves))

    @property
    def example_item_id(self) -> str:
        """The lowest item id sharing this text: the id the generator addressed its call with."""
        return min(self.item_ids)

    @property
    def reply_chars(self) -> int | None:
        return None if self.record is None else len(self.record.brief)

    @property
    def shown_as_block(self) -> bool:
        """Whether the judge is shown a block for this brief (the rule of ``src.briefs._block_value``)."""
        return self.record is not None and not is_no_scaffolding(self.record.brief) and bool(self.record.brief)


@dataclass(frozen=True)
class Statement:
    item_id: str
    half: str
    source: str
    band: str
    evidence: Unit
    claim: Unit


def _order_key(half: str, source: str) -> tuple[int, int]:
    return HALVES.index(half), SOURCES[half].index(source)


def build(items: Sequence[Mapping[str, Any]], store: BriefStore, *,
          prompt_sha: Mapping[str, str]) -> tuple[list[Statement], dict[str, dict[str, Unit]]]:
    """Every statement with its two units, and every unit by kind and address. ``items`` must be hydrated."""
    units: dict[str, dict[str, Unit]] = {EVIDENCE_KIND: {}, CLAIM_KIND: {}}
    statements: list[Statement] = []
    for item in sorted(items, key=lambda i: str(i["item_id"])):
        strata = item.get("strata") or {}
        half, source, band = strata.get("arm"), strata.get("arm_source"), strata.get("arm_band")
        if half not in SOURCES or source not in SOURCES[half]:
            raise BriefCountError(f"{item['item_id']}: half {half!r} / source {source!r} is not one this count "
                                  f"knows ({dict(SOURCES)}); add it rather than let its statements drop out")
        if band not in ARM_BAND_NAMES:
            raise BriefCountError(f"{item['item_id']}: length band {band!r} is not one of {ARM_BAND_NAMES}")
        pair: dict[str, Unit] = {}
        for kind, source_input in ((EVIDENCE_KIND, evidence_input(item)), (CLAIM_KIND, claim_input(item))):
            address = store_key(source_input)
            unit = units[kind].get(address)
            if unit is None:
                chars = (len(source_input.evidence) if kind == EVIDENCE_KIND else len(source_input.candidate))
                unit = units[kind][address] = Unit(kind, address, chars,
                                                   store.get(source_input, kind, prompt_sha[kind]))
            unit.item_ids.append(str(item["item_id"]))
            unit.halves.add(half)
            unit.sources.add(source)
            unit.bands.add(band)
            pair[kind] = unit
        statements.append(Statement(str(item["item_id"]), half, source, band,
                                    pair[EVIDENCE_KIND], pair[CLAIM_KIND]))
    for kind, by_address in units.items():
        for unit in by_address.values():
            if len(unit.halves) != 1:
                raise BriefCountError(f"one {KIND_WORDS[kind]} ({unit.example_item_id}) is shared by both halves: "
                                      "the per-half counts would overlap")
            if kind == EVIDENCE_KIND and len(unit.bands) != 1:
                raise BriefCountError(f"document of {unit.example_item_id} sits in {sorted(unit.bands)}: a "
                                      "document has one length, so its statements must share one band")
    return statements, units


# ---------------------------------------------------------------------------------------
# the counts
# ---------------------------------------------------------------------------------------
@dataclass
class Tally:
    n: int = 0
    by: Counter = field(default_factory=Counter)

    def add(self, outcome: str) -> None:
        self.n += 1
        self.by[outcome] += 1


def _cell(n: int, total: int) -> str:
    return f"{n:,} / {total:,} ({100.0 * n / total:.1f}%)" if total else f"{n:,} / 0 (–)"


def _unit_rows(units: Iterable[Unit]) -> list[tuple[str, str, Tally]]:
    """(half, source or "" for the whole half, tally) over distinct units, in the request's order."""
    units = list(units)
    rows: list[tuple[str, str, Tally]] = []
    for half in HALVES:
        in_half = [u for u in units if u.half == half]
        for source in SOURCES[half]:
            tally = Tally()
            for unit in in_half:
                if source in unit.sources:
                    tally.add(unit.outcome)
            rows.append((half, source, tally))
        if len(SOURCES[half]) > 1:
            tally = Tally()
            for unit in in_half:
                tally.add(unit.outcome)
            rows.append((half, "", tally))
    return rows


def _statement_rows(statements: Sequence[Statement], kind: str) -> list[tuple[str, str, Tally]]:
    rows: list[tuple[str, str, Tally]] = []
    for half in HALVES:
        in_half = [s for s in statements if s.half == half]
        for source in SOURCES[half]:
            tally = Tally()
            for s in in_half:
                if s.source == source:
                    tally.add((s.evidence if kind == EVIDENCE_KIND else s.claim).outcome)
            rows.append((half, source, tally))
        if len(SOURCES[half]) > 1:
            tally = Tally()
            for s in in_half:
                tally.add((s.evidence if kind == EVIDENCE_KIND else s.claim).outcome)
            rows.append((half, "", tally))
    return rows


def _label(half: str, source: str) -> tuple[str, str]:
    if source:
        return half, SOURCE_WORDS[source]
    return half, f"**all {half}**"


def _outcome_table(rows: Sequence[tuple[str, str, Tally]], unit_word: str, opt_out_word: str) -> list[str]:
    out = [f"| Half | Source | {unit_word} | {opt_out_word} | Written | Empty | Not stored |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for half, source, tally in rows:
        h, s = _label(half, source)
        out.append(f"| {h} | {s} | {tally.n:,} | " + " | ".join(
            _cell(tally.by[o], tally.n) for o in OUTCOMES) + " |")
    return out


def _both_aids_table(statements: Sequence[Statement]) -> list[str]:
    out = ["| Half | Statements | Both opted out | Only the evidence brief opted out | "
           "Only the claim note opted out | Neither opted out |",
           "|---|---:|---:|---:|---:|---:|"]
    for half in HALVES:
        in_half = [s for s in statements if s.half == half]
        n = len(in_half)
        both = sum(1 for s in in_half if s.evidence.outcome == OPT_OUT and s.claim.outcome == OPT_OUT)
        ev_only = sum(1 for s in in_half if s.evidence.outcome == OPT_OUT and s.claim.outcome != OPT_OUT)
        cl_only = sum(1 for s in in_half if s.evidence.outcome != OPT_OUT and s.claim.outcome == OPT_OUT)
        neither = n - both - ev_only - cl_only
        out.append(f"| {half} | {n:,} | {_cell(both, n)} | {_cell(ev_only, n)} | {_cell(cl_only, n)} | "
                   f"{_cell(neither, n)} |")
    return out


def _band_table(statements: Sequence[Statement], units: Mapping[str, Unit]) -> list[str]:
    out = ["| Half | Length band of the document | Documents | NO SCAFFOLDING NEEDED (documents) | Statements | "
           "Statements whose evidence brief opted out |",
           "|---|---|---:|---:|---:|---:|"]
    for half in HALVES:
        for band in ARM_BAND_NAMES:
            docs = [u for u in units.values() if u.half == half and band in u.bands]
            stmts = [s for s in statements if s.half == half and s.band == band]
            d_opt = sum(1 for u in docs if u.outcome == OPT_OUT)
            s_opt = sum(1 for s in stmts if s.evidence.outcome == OPT_OUT)
            out.append(f"| {half} | {band} | {len(docs):,} | {_cell(d_opt, len(docs))} | {len(stmts):,} | "
                       f"{_cell(s_opt, len(stmts))} |")
    return out


# ---------------------------------------------------------------------------------------
# the judge's own rows, as a cross-check
# ---------------------------------------------------------------------------------------
def prompt_sha_from_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The two brief prompt hashes the judge looked the briefs up under (one value each, or stop)."""
    found = {kind: {str(r.get(f"briefs_{kind}_prompt_sha256") or "") for r in rows} for kind in
             (EVIDENCE_KIND, CLAIM_KIND)}
    for kind, values in found.items():
        if len(values) != 1 or "" in values:
            raise BriefCountError(f"the judge's rows carry {sorted(values)} as the {KIND_WORDS[kind]} prompt hash: "
                                  "expected exactly one (are these + Briefs rows of one run?)")
    return {kind: next(iter(values)) for kind, values in found.items()}


def check_predictions(rows: Sequence[Mapping[str, Any]], statements: Sequence[Statement], *,
                      prompt_sha: Mapping[str, str]) -> dict[str, Any]:
    """Does every judge row name exactly the briefs this count resolved? Digests, prompt hashes, the stored reply's
    length and the empty flag, row by row. Returns counts and the first few mismatches (ids only)."""
    by_id = {s.item_id: s for s in statements}
    mismatches: list[str] = []
    not_in_items: list[str] = []
    stores = Counter(str(r.get("briefs_store") or "") for r in rows)
    seen: set[str] = set()
    for row in rows:
        item_id = str(row.get("item_id"))
        s = by_id.get(item_id)
        if s is None:
            not_in_items.append(item_id)
            continue
        seen.add(item_id)
        problems = []
        empty_kinds = []
        for kind, unit in ((EVIDENCE_KIND, s.evidence), (CLAIM_KIND, s.claim)):
            if row.get(f"briefs_{kind}_sha256") != unit.address:
                problems.append(f"{kind} digest")
            if row.get(f"briefs_{kind}_prompt_sha256") != prompt_sha[kind]:
                problems.append(f"{kind} prompt hash")
            if row.get(f"briefs_{kind}_chars") != (unit.reply_chars or 0):
                problems.append(f"{kind} reply length")
            if unit.record is not None and unit.record.brief == "":
                empty_kinds.append(kind)
        if sorted(row.get("briefs_empty") or []) != sorted(empty_kinds):
            problems.append("empty flag")
        if problems:
            mismatches.append(f"{item_id}: {', '.join(problems)}")
    return {"n_rows": len(rows), "n_checked": len(seen), "n_mismatched": len(mismatches),
            "mismatches": mismatches[:10], "not_in_items": not_in_items[:10], "n_not_in_items": len(not_in_items),
            "n_statements_without_row": len(by_id) - len(seen), "stores": dict(stores)}


# ---------------------------------------------------------------------------------------
# the store's own facts
# ---------------------------------------------------------------------------------------
def store_facts(store_path: Path, units: Mapping[str, Mapping[str, Unit]],
                prompt_sha: Mapping[str, str]) -> dict[str, Any]:
    """Lines vs. distinct addresses, generators, prompt hashes, rows no statement reads, re-appended addresses."""
    lines: list[dict[str, Any]] = []
    with open(store_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                lines.append(json.loads(line))
    texts_by_address: dict[tuple[str, str, str], set[str]] = {}
    for row in lines:
        texts_by_address.setdefault((row["kind"], row["source_sha256"], row["prompt_sha256"]), set()).add(
            row["brief"])
    per_kind: dict[str, dict[str, Any]] = {}
    for kind in (EVIDENCE_KIND, CLAIM_KIND):
        rows = [r for r in lines if r["kind"] == kind]
        addresses = {(r["source_sha256"], r["prompt_sha256"]) for r in rows}
        used = {(a, prompt_sha[kind]) for a in units[kind]}
        per_kind[kind] = {
            "lines": len(rows),
            "distinct": len(addresses),
            "generators": dict(Counter(f"{r.get('model_key')} · {r.get('sub_condition')}" for r in rows)),
            "run_ids": dict(Counter(str(r.get("run_id")) for r in rows)),
            "prompt_hashes": dict(Counter(str(r["prompt_sha256"])[:12] for r in rows)),
            "other_prompt": len({a for a in addresses if a[1] != prompt_sha[kind]}),
            "unread": len({a for a in addresses if a[1] == prompt_sha[kind]} - used),
            "readdressed": sum(1 for (k, s, p), t in texts_by_address.items() if k == kind and len(t) > 1),
        }
    return {"path": str(store_path), "sha256": sha256_file(store_path), "lines": len(lines), "per_kind": per_kind}


# ---------------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------------
def render(statements: Sequence[Statement], units: Mapping[str, Mapping[str, Unit]], *, facts: Mapping[str, Any],
           prompt_sha: Mapping[str, str], prompt_sha_from: str, item_paths: Sequence[Path],
           predictions: Mapping[str, Any] | None = None, title: str | None = None) -> str:
    ev, cl = units[EVIDENCE_KIND], units[CLAIM_KIND]
    store_name = Path(facts["path"]).name
    out: list[str] = [f"# {title or 'NO SCAFFOLDING NEEDED in a + Briefs run, by half and source'}", ""]
    out.append(f"Brief store `{store_name}` (sha256 `{facts['sha256'][:12]}`), "
               f"{len(statements):,} statements from {', '.join(f'`{p.name}`' for p in item_paths)}. "
               "Outcomes are kept apart: NO SCAFFOLDING NEEDED (the opt-out; the judge is shown no block), "
               f"a written reply ({MIN_BRIEF_CHARS} characters or more), an empty reply (under {MIN_BRIEF_CHARS} "
               "characters, kept after the two re-asks) and no stored reply.")
    out += ["", "## 1. Evidence briefs, one per distinct document", ""]
    out += _outcome_table(_unit_rows(ev.values()), "Documents", "NO SCAFFOLDING NEEDED")
    shared = sum(1 for u in ev.values() if len(u.sources) > 1)
    if shared:
        out += ["", f"{shared:,} document(s) appear in two sources (one brief each): counted in both source rows "
                    "and once in their half's row."]
    out += ["", "## 2. Evidence briefs, per statement", "",
            "Statements that share a document share its brief. The opt-out column is the number of statements "
            "whose judge call had no evidence-brief block because the writer opted out."]
    out += [""] + _outcome_table(_statement_rows(statements, EVIDENCE_KIND), "Statements",
                                 "No block (opt-out)")
    out += ["", "## 3. Claim notes, one per distinct statement-question pair", ""]
    out += _outcome_table(_unit_rows(cl.values()), "Notes", "NO SCAFFOLDING NEEDED")
    out += ["", "### 3b. Claim notes, per statement", ""]
    out += _outcome_table(_statement_rows(statements, CLAIM_KIND), "Statements", "No block (opt-out)")
    out += ["", "## 4. Both aids together, per statement", ""] + _both_aids_table(statements)
    out += ["", "## 5. Evidence-brief opt-outs by the document's length band", ""] + _band_table(statements, ev)

    out += ["", "## Checks", ""]
    out.append("* **What counts as an opt-out** (`src.briefs.is_no_scaffolding`): "
               "`(brief or \"\").strip().rstrip(\".\").upper() == \"NO SCAFFOLDING NEEDED\"`. Surrounding white "
               "space, any number of trailing full stops and any letter case are accepted; anything else in the "
               "reply (other text, markup such as `**`, other punctuation, a line break inside the phrase) makes "
               "it not an opt-out. The generator also strips the reply before storing it.")
    forms = Counter(u.record.brief for by in units.values() for u in by.values()
                    if u.record is not None and is_no_scaffolding(u.record.brief))
    out.append("* **Stored forms counted as opt-outs:** " + (", ".join(
        f"`{form}` × {n:,}" for form, n in forms.most_common()) or "none") + ".")
    phrase_units = [u for by in units.values() for u in by.values()
                    if u.record is not None and phrase_position(u.record.brief)]
    out.append(f"* **Replies containing the phrase with other text** (not opt-outs; the judge is shown them): "
               f"{len(phrase_units):,}.")
    for u in sorted(phrase_units, key=lambda u: (u.kind, u.example_item_id)):
        out.append(f"    * {KIND_WORDS[u.kind]} of `{u.example_item_id}` ({u.half}, "
                   f"{' + '.join(SOURCE_WORDS[s] for s in sorted(u.sources))}): {u.reply_chars:,} characters, "
                   f"{phrase_position(u.record.brief)}; counted as {u.outcome}.")
    empties = [u for by in units.values() for u in by.values() if u.outcome == EMPTY]
    out.append(f"* **Empty replies:** {len(empties):,}.")
    for u in sorted(empties, key=lambda u: (u.kind, u.example_item_id)):
        shown = "no block (an empty string)" if not u.record.brief else f"a {u.reply_chars}-character block"
        out.append(f"    * {KIND_WORDS[u.kind]} of `{u.example_item_id}` ({u.half}, "
                   f"{' + '.join(SOURCE_WORDS[s] for s in sorted(u.sources))}; {len(u.item_ids)} statement(s)): "
                   f"the judge was shown {shown}.")
    missing = [u for by in units.values() for u in by.values() if u.outcome == NOT_STORED]
    out.append(f"* **Not stored:** {len(missing):,}" + (" (a finished judge run cannot have any: it refuses to "
                                                         "start while a statement lacks a record)." if not missing
                                                         else "."))
    for u in sorted(missing, key=lambda u: (u.kind, u.example_item_id))[:50]:
        out.append(f"    * {KIND_WORDS[u.kind]} of `{u.example_item_id}` ({u.half}, "
                   f"{' + '.join(SOURCE_WORDS[s] for s in sorted(u.sources))}; {len(u.item_ids)} statement(s))")
    if len(missing) > 50:
        out.append(f"    * ... and {len(missing) - 50:,} more (all in the CSV)")
    out.append(f"* **Distinct units:** {len(ev):,} documents and {len(cl):,} statement-question pairs, "
               f"{len(ev) + len(cl):,} writer calls in all; by half, documents "
               + ", ".join(f"{h} {sum(1 for u in ev.values() if u.half == h):,}" for h in HALVES)
               + ", notes " + ", ".join(f"{h} {sum(1 for u in cl.values() if u.half == h):,}" for h in HALVES)
               + ", statements " + ", ".join(f"{h} {sum(1 for s in statements if s.half == h):,}" for h in HALVES)
               + ".")
    out.append(f"* **Prompt hashes looked up** ({prompt_sha_from}): evidence `{prompt_sha[EVIDENCE_KIND][:12]}`, "
               f"claim `{prompt_sha[CLAIM_KIND][:12]}`.")
    out.append(f"* **The store:** {facts['lines']:,} lines.")
    for kind, f in facts["per_kind"].items():
        out.append(f"    * {KIND_WORDS[kind]}s: {f['lines']:,} lines, {f['distinct']:,} distinct addresses; "
                   f"written by {', '.join(f'{g} ({n:,})' for g, n in f['generators'].items()) or 'nothing'}; "
                   f"run ids {', '.join(f'{r} ({n:,})' for r, n in f['run_ids'].items()) or 'none'}; "
                   f"prompt hashes {', '.join(f'{p} ({n:,})' for p, n in f['prompt_hashes'].items()) or 'none'}; "
                   f"{f['other_prompt']:,} under another prompt hash and {f['unread']:,} read by no statement "
                   f"here (both ignored); {f['readdressed']:,} address(es) holding two different replies "
                   "(the last one is read).")
    if predictions is not None:
        p = predictions
        out.append(f"* **The judge's rows** ({p['n_rows']:,}, store "
                   f"{', '.join(f'`{Path(s).name}` ({n:,})' for s, n in p['stores'].items())}): "
                   f"{p['n_checked']:,} checked against this count, {p['n_mismatched']:,} mismatched on the "
                   "digests, prompt hashes, reply lengths or empty flag; "
                   f"{p['n_not_in_items']:,} not in these item files; {p['n_statements_without_row']:,} "
                   "statements without a row.")
        for line in p["mismatches"]:
            out.append(f"    * {line}")
    return "\n".join(out) + "\n"


CSV_FIELDS: Final[tuple[str, ...]] = (
    "kind", "example_item_id", "address_sha256", "half", "source", "length_band", "n_statements", "outcome",
    "empty_reply", "phrase_with_other_text", "text_chars", "reply_chars", "item_ids")


def csv_text(units: Mapping[str, Mapping[str, Unit]]) -> str:
    """One row per evidence brief, then one per claim note: ids, digests, half, source, band, outcome. No text."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for kind in (EVIDENCE_KIND, CLAIM_KIND):
        ordered = sorted(units[kind].values(), key=lambda u: (
            min(_order_key(u.half, s) for s in u.sources), u.example_item_id))
        for u in ordered:
            sources = sorted(u.sources, key=lambda s: _order_key(u.half, s))
            bands = sorted(u.bands, key=ARM_BAND_NAMES.index)
            empty = "" if u.outcome != EMPTY else ("blank" if not u.record.brief else "short")
            writer.writerow({
                "kind": kind, "example_item_id": u.example_item_id, "address_sha256": u.address,
                "half": u.half, "source": "+".join(sources), "length_band": "+".join(bands),
                "n_statements": len(u.item_ids), "outcome": u.outcome, "empty_reply": empty,
                "phrase_with_other_text": int(bool(u.record is not None and phrase_position(u.record.brief))),
                "text_chars": u.text_chars, "reply_chars": "" if u.reply_chars is None else u.reply_chars,
                "item_ids": ";".join(sorted(u.item_ids)),
            })
    return buffer.getvalue()


# ---------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True, help="the run's brief store (briefs_*.jsonl)")
    parser.add_argument("--items", type=Path, nargs="+", default=list(DEFAULT_ITEMS),
                        help="the item files the briefs were written for (default: the final benchmark's two)")
    parser.add_argument("--text-from", type=Path, default=DEFAULT_TEXT_FROM,
                        help="the self-contained file the texts are read from (checked against the digests)")
    parser.add_argument("--predictions", type=Path, nargs="*", default=[],
                        help="the judge's predictions files (both halves): their prompt hashes are used and every "
                             "row is checked against the count")
    parser.add_argument("--title", default=None)
    parser.add_argument("--md-out", type=Path, default=None, help="write the tables here (default: stdout only)")
    parser.add_argument("--csv-out", type=Path, default=None, help="write the per-brief CSV here")
    args = parser.parse_args(argv)
    configure_console()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    from src import final_benchmark as FB  # imported here: it loads nothing until called

    if not args.store.is_file():
        print(f"ABORT: no brief store at {args.store}. A + Briefs run writes its own (gitignored) store on the "
              "machine that ran it.")
        return 2
    items = [row for path in args.items for row in _read_jsonl(path)]
    hydrated = FB.texts_from_file(args.text_from, items)
    store = BriefStore(args.store).load()
    rows = [row for path in args.predictions for row in _read_jsonl(path)]
    if rows:
        prompt_sha, prompt_sha_from = prompt_sha_from_predictions(rows), "from the judge's rows"
    else:
        prompt_sha = {kind: load_brief_prompts(kind).prompt_sha256 for kind in (EVIDENCE_KIND, CLAIM_KIND)}
        prompt_sha_from = "the current prompt files', as the judge uses"
    statements, units = build(hydrated, store, prompt_sha=prompt_sha)
    facts = store_facts(args.store, units, prompt_sha)
    checked = check_predictions(rows, statements, prompt_sha=prompt_sha) if rows else None
    text = render(statements, units, facts=facts, prompt_sha=prompt_sha, prompt_sha_from=prompt_sha_from,
                  item_paths=args.items, predictions=checked, title=args.title)
    print(text)
    if args.md_out:
        write_text_retry(args.md_out, text)
        print(f"wrote {args.md_out}")
    if args.csv_out:
        write_text_retry(args.csv_out, csv_text(units))
        print(f"wrote {args.csv_out}")
    if checked and (checked["n_mismatched"] or checked["n_not_in_items"]):
        print("⚠️  the judge's rows do not match this count: see the checks")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
