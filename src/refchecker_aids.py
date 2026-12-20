"""The RefChecker check stage with two reading aids beside the document.

The claim-fix wrapper checks each batch of fact triplets against the
item's document alone. Under ``--check-aids`` the same check call also carries two
artefacts that earlier runs produced, and that this module only reads:

    REFERENCE BRIEF   condition BR's evidence brief: reading notes written
                      from the document alone (claude-opus-5-cc, effort_xhigh)
    SUMMARY GRAPH     the v2 summary graph: what the document says that bears on
                      the statement, built from the document, the statement and the
                      question (claude-sonnet-5-cc, effort_medium)

Everything else about the wrapper is unchanged, so the run pairs with the claim-fix
baseline row for row: same triplets (extraction is re-served from cache), same label
tool, same ``strict_agg``.

**Nothing here generates a brief or a graph, and nothing writes to either store.** The
brief store is read through :class:`src.briefs.BriefStore`'s own loader, whose ``append``
is never called here; :class:`SummaryGraphStore` has no write path at all. An item a
store does not cover is shown as :data:`NOT_AVAILABLE` — never generated, never dropped,
never a reason to abort.

**Both renderings are borrowed, not re-authored.**

* The brief goes through :func:`src.briefs.brief_blocks`, the function condition BR
  fills its ``SOURCE_BRIEF`` block with, and is dropped by BR's own emptiness test
  (``value.strip()``). So a ``NO SCAFFOLDING NEEDED`` opt-out renders exactly as BR
  renders it: as no block at all.
* The graph goes through :func:`render_summary_graph`, the one expression the SGD judge's
  text was built with (in the summary-graph runner). That run recorded the
  text's digest as ``graph_fp`` on every row, and :class:`SummaryGraphStore` re-derives it
  for every graph it loads — so a renderer that drifted fails at load, before any call,
  rather than showing the checker a different graph from the one SGD saw.

**The aids join the check-stage cache key**, composed inside ``item_id`` as
``#aids:<12 hex>`` — the mechanism BR's ``#br:`` and GR's ``#gr:`` use — beside the new
prompt files' own stage hash. ``client.cache_key`` is untouched.

**Extraction is not touched.** ``RefCheckerConfig.extract_cache_suffix`` ignores this
option exactly as it ignores ``joint`` and ``claim_context``, so every extraction the
baseline made is re-served and both runs check the identical triplets.

Source-derived text. A brief or graph over a TRIVIA+ article is a derivative of a
CC BY-NC-ND work: both stores are gitignored by their filename prefixes, and committed
prediction rows carry statuses, sizes and digests only (:meth:`ReadingAids.row_extras`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping

from src.briefs import (
    EVIDENCE_KIND, BriefStore, BriefView, brief_blocks, evidence_input, store_key,
)
from src.prompting import AIDS_CHECK_FILES, PROMPT_DIR

logger = logging.getLogger(__name__)

__all__ = [
    "AIDS_CACHE_TAG",
    "NOT_AVAILABLE",
    "OMITTED",
    "PRESENT",
    "ReadingAids",
    "ReadingAidsError",
    "SummaryGraphStore",
    "UNAVAILABLE",
    "aids_edits",
    "derive_aids_prompt",
    "graph_fingerprint",
    "reading_aids_for",
    "render_summary_graph",
]

#: What the checker is shown in place of an aid the stores do not hold. One line, the
#: same for both aids, and named in the prompt ("marked (not available)").
NOT_AVAILABLE: Final[str] = "(not available)"

#: The ``item_id`` component that carries the aids' fingerprint on a check call.
AIDS_CACHE_TAG: Final[str] = "#aids:"

#: The graph store's gitignored filename prefix — the same one every graph store in
#: this repo carries (``graphs_*.jsonl``). A summary graph restates its document.
SUMMARY_GRAPHS_PREFIX: Final[str] = "graphs_"

#: How each aid reached the prompt. ``OMITTED`` is the brief's opt-out (no block);
#: ``UNAVAILABLE`` is "the store holds nothing usable" (the not-available line).
PRESENT: Final[str] = "present"
OMITTED: Final[str] = "omitted"
UNAVAILABLE: Final[str] = "not_available"


class ReadingAidsError(RuntimeError):
    """A store, a rendering or a prompt derivation does not hold what it must."""


# ---------------------------------------------------------------------------------
# 1. the summary graph — rendering and the read-only store
# ---------------------------------------------------------------------------------

def render_summary_graph(graph: Mapping[str, Any]) -> str:
    """The graph exactly as the SGD judge was shown it.

    **Ported, not re-authored.** This is the expression at the SGD judge's call site in
    the summary-graph runner and its probe, which
    placed the result verbatim under the judge's ``SOURCE_GRAPH:`` header. Key order is
    the stored order, which is the order the extractor emitted. ``tests/`` pins it twice:
    against the runner's source line, and against every ``graph_fp`` the run recorded.
    """
    return json.dumps(graph, indent=2, ensure_ascii=False)


def graph_fingerprint(rendered: str) -> str:
    """The 12-hex digest the summary-graph run recorded on each row as ``graph_fp``."""
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class _GraphRow:
    item_id: str
    rendered: str | None          # None when the run recorded a failure for the item
    generator: str | None         # "version/sub/model/extract-prompt-12hex"
    failed: str | None


class SummaryGraphStore:
    """The v2 summary-graph run's store, keyed on ``item_id``. Read-only by construction.

    The run that wrote it keyed its graphs on the item, so the lookup here does
    the same. Each row is either a graph with its ``graph_fp`` or a recorded failure;
    anything else is refused rather than guessed at.

    :meth:`load` re-renders every graph and compares the digest with the ``graph_fp``
    the run recorded. That digest was taken over the exact text the SGD judge received,
    so equality on every row is the byte-identity of this port, re-checked on each load.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.name.startswith(SUMMARY_GRAPHS_PREFIX):
            raise ReadingAidsError(
                f"a summary-graph store is named {SUMMARY_GRAPHS_PREFIX}*.jsonl, got "
                f"{self.path.name!r}. The PREFIX is what .gitignore matches — a graph "
                f"restates its document, and a graph over a TRIVIA+ article is a "
                f"derivative of a CC BY-NC-ND work."
            )
        self._rows: dict[str, _GraphRow] = {}
        self._loaded = False

    def load(self) -> "SummaryGraphStore":
        if not self.path.is_file():
            raise ReadingAidsError(
                f"no summary-graph store at {self.path}. This option only READS an "
                f"existing store; it never generates one."
            )
        self._rows.clear()
        with open(self.path, encoding="utf-8") as handle:        # read-only
            for lineno, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ReadingAidsError(
                        f"{self.path}:{lineno} is not valid JSON: {exc}") from exc
                item_id = row.get("item_id")
                if not isinstance(item_id, str) or not item_id:
                    raise ReadingAidsError(f"{self.path}:{lineno} has no item_id")
                if item_id in self._rows:
                    raise ReadingAidsError(
                        f"{self.path}:{lineno}: {item_id} appears twice. The store keys "
                        f"on the item, so two rows would leave the graph ambiguous.")
                graph = row.get("graph")
                if isinstance(graph, dict):
                    rendered = render_summary_graph(graph)
                    recorded = row.get("graph_fp")
                    if graph_fingerprint(rendered) != recorded:
                        raise ReadingAidsError(
                            f"{self.path}:{lineno}: {item_id}'s rendered graph digests to "
                            f"{graph_fingerprint(rendered)}, but the run recorded "
                            f"{recorded!r}. The renderer no longer reproduces the text "
                            f"the SGD judge was shown.")
                    generator = "/".join(str(row.get(k) or "?") for k in (
                        "version", "sub", "model")) + "/" + str(
                        row.get("extract_prompt_sha") or "?")[:12]
                    self._rows[item_id] = _GraphRow(item_id, rendered, generator, None)
                elif "failed" in row:
                    self._rows[item_id] = _GraphRow(
                        item_id, None, None, str(row.get("failed") or ""))
                else:
                    raise ReadingAidsError(
                        f"{self.path}:{lineno}: {item_id} has neither a graph nor a "
                        f"recorded failure")
        self._loaded = True
        logger.info("loaded %d summary-graph row(s) from %s", len(self._rows), self.path)
        return self

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise ReadingAidsError(f"{self.path} was never loaded; call .load() first")

    def rendered(self, item_id: str) -> str | None:
        """The rendered graph, or ``None`` when the store holds no usable one."""
        self._require_loaded()
        row = self._rows.get(item_id)
        return row.rendered if row is not None else None

    def status(self, item_id: str) -> str:
        """``present``, ``failed`` (the run recorded a failure) or ``missing``."""
        self._require_loaded()
        row = self._rows.get(item_id)
        if row is None:
            return "missing"
        return PRESENT if row.rendered is not None else "failed"

    def generators(self) -> dict[str, int]:
        """How many graphs each generator configuration produced."""
        self._require_loaded()
        return dict(Counter(r.generator for r in self._rows.values() if r.generator))

    def __len__(self) -> int:
        self._require_loaded()
        return len(self._rows)


# ---------------------------------------------------------------------------------
# 2. one item's aids
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class ReadingAids:
    """The two aids for one item, as the check prompt will show them.

    ``reference_brief`` is ``None`` when the brief's block is omitted — BR's rendering of
    a ``NO SCAFFOLDING NEEDED`` opt-out — and :data:`NOT_AVAILABLE` when the brief store
    holds no brief for the item's document. ``summary_graph`` is never omitted: it is the
    rendered graph or :data:`NOT_AVAILABLE`.
    """

    item_id: str
    reference_brief: str | None
    summary_graph: str
    brief_status: str
    graph_status: str
    #: ``model_key/sub_condition`` of the brief row that was used, for the provenance
    #: check; ``None`` when no row was found.
    brief_generator: str | None = None

    @property
    def fingerprint(self) -> str:
        """12 hex over exactly what the aids add to the check prompt.

        An omitted brief (``null``) and a not-available one (the line) digest
        differently, because the checker is shown different prompts for the two.
        """
        material = json.dumps(
            {"reference_brief": self.reference_brief,
             "summary_graph": self.summary_graph},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]

    def cache_item_id(self, check_id: str) -> str:
        """The check call's ``item_id`` with the aids' fingerprint composed in."""
        return f"{check_id}{AIDS_CACHE_TAG}{self.fingerprint}"

    def row_extras(self) -> dict[str, Any]:
        """The committed prediction row's fields: statuses, sizes, a digest. No text."""
        return {
            "aids_fingerprint": self.fingerprint,
            "aids_reference_brief": self.brief_status,
            "aids_summary_graph": self.graph_status,
            "aids_reference_brief_chars": (len(self.reference_brief or "")
                                           if self.brief_status == PRESENT else 0),
            "aids_summary_graph_chars": (len(self.summary_graph)
                                         if self.graph_status == PRESENT else 0),
        }


def reading_aids_for(
    item: Mapping[str, Any], *, brief_store: BriefStore, evidence_prompt_sha256: str,
    graph_store: SummaryGraphStore,
) -> ReadingAids:
    """Resolve one hydrated item's two aids out of the stores. Reads only.

    The brief is looked up exactly as condition BR looks it up — by the evidence text and
    the evidence-brief prompt hash — and passed through BR's own ``brief_blocks``. The
    claim note is never looked up and never shown.
    """
    item_id = str(item["item_id"])
    source = evidence_input(item)
    record = brief_store.get(source, EVIDENCE_KIND, evidence_prompt_sha256)
    brief_generator: str | None = None
    if record is None:
        reference_brief: str | None = NOT_AVAILABLE
        brief_status = UNAVAILABLE
    else:
        brief_generator = f"{record.model_key}/{record.sub_condition}"
        block = brief_blocks(BriefView(
            item_id=item_id, evidence_brief=record.brief, claim_brief="",
            evidence_sha256=store_key(source), claim_sha256=""))["source_brief"]
        # BR keeps the block iff `str(value).strip()` (prompting._drop_empty_blocks).
        if block.strip():
            reference_brief, brief_status = block, PRESENT
        else:
            reference_brief, brief_status = None, OMITTED
    rendered = graph_store.rendered(item_id)
    if rendered is None:
        summary_graph, graph_status = NOT_AVAILABLE, UNAVAILABLE
    else:
        summary_graph, graph_status = rendered, PRESENT
    return ReadingAids(item_id=item_id, reference_brief=reference_brief,
                       summary_graph=summary_graph, brief_status=brief_status,
                       graph_status=graph_status, brief_generator=brief_generator)


# ---------------------------------------------------------------------------------
# 3. the check prompts — derived mechanically from the claim-fix pair
# ---------------------------------------------------------------------------------

#: The parents: the claim-fix run's own batched check prompts, never edited.
#: Question-free first, question-bearing second — the same pairing as
#: :data:`src.prompting.AIDS_CHECK_FILES`.
PARENT_FILES: Final[tuple[str, str]] = (
    "refchecker_check_triplet_joint_context.txt",
    "refchecker_check_triplet_joint_context_q.txt",
)

#: The last sentence of the claim-fix paragraph. The aids paragraph goes after it.
_AIDS_ANCHOR: Final[str] = (
    "Judge ONLY the fact triplets themselves, not the rest of the claim.\n")

#: The omittable brief block, exactly as edit 2 inserts it.
BRIEF_BLOCK: Final[str] = "### Reference brief:\n[REFERENCE_BRIEF]\n\n"


def _aids_paragraph(question: bool) -> str:
    """Edit 1's text. It names the question only where a question block exists — the
    question-free file must not mention one (the claim-context prompts' rule)."""
    saw = ("the reference, the claim and the question" if question
           else "the reference and the claim")
    return (
        "Two reading aids about the reference are also provided below. The reference "
        "brief is reading notes on the reference, written by an assistant that saw only "
        "the reference. The summary graph records what the reference says that bears on "
        "the claim, for it, against it or qualifying it, as short summaries joined by "
        f"links; it was built by an assistant that saw {saw} and was not allowed to "
        "decide whether the claim is true.\n"
        "The reference is the authority. Use the reading aids ONLY to find and "
        "understand the relevant passages of the reference, and judge every fact triplet "
        "against the reference itself. Where a reading aid and the reference disagree, "
        "the reference wins. A reading aid may be incomplete, absent or marked (not "
        "available); what it leaves out tells you nothing about the reference, and if it "
        "says the reference does not mention something, check the reference yourself. If "
        "a reading aid seems to argue for a label, ignore that part and judge from the "
        "reference.\n"
        "In the reference brief, a line tagged [BG] is background the brief's author "
        "supplied, not something the reference says: it may help you understand a term, "
        "but it can never support or contradict a fact triplet. A line tagged [DOC] "
        "restates the reference, and a restatement can be imprecise.\n"
        'In the summary graph, each summary has a short "gist", other names the '
        'reference uses for it ("aliases"), and a "text" saying what the reference says '
        "about it, who says it (the reference itself, a work it cites, or someone it "
        "quotes) and what kind of statement it is. A link joins the two summaries listed "
        'in its "members"; links have no direction, so the link\'s "label" says which way '
        'the relationship runs. A link\'s "polarity" is "asserted" when the reference '
        'states the relationship holds, "negated" when the reference states it does NOT '
        'hold (a statement in the reference, not a gap in it), and "ambiguous" when the '
        'reference leaves it open. Its "attribution" says what kind of statement it is '
        '(finding, background, expectation, speculation or procedure), and a "basis" of '
        '"inferred" means the graph\'s author combined separate statements, so check it '
        "against the reference before relying on it.\n"
    )


def aids_edits(question: bool) -> list[tuple[str, str]]:
    """The declared edits, ``(anchor, replacement)``, each applied exactly once.

    1. the aids paragraph, after the claim-fix sentence;
    2. the reference-brief block, before the reference (condition BR's placement);
    3. the summary-graph block, after the reference and before the claim (the SGD
       judge's placement), so the claim stays next to the fact triplets.
    """
    return [
        (_AIDS_ANCHOR, _AIDS_ANCHOR + _aids_paragraph(question)),
        ("### Reference:\n", BRIEF_BLOCK + "### Reference:\n"),
        ("### Claim:\n", "### Summary graph:\n[SUMMARY_GRAPH]\n\n### Claim:\n"),
    ]


def derive_aids_prompt(parent_text: str, *, question: bool) -> str:
    """Apply :func:`aids_edits` to a parent. Each anchor must occur exactly once."""
    text = parent_text
    for number, (anchor, replacement) in enumerate(aids_edits(question), start=1):
        if text.count(anchor) != 1:
            raise ReadingAidsError(
                f"edit {number}'s anchor {anchor!r} occurs {text.count(anchor)} time(s) "
                f"in the parent; the parent moved, so the derivation is stale")
        text = text.replace(anchor, replacement)
    return text


def derived_prompts(prompt_dir: Path = PROMPT_DIR) -> dict[str, str]:
    """``{file name: derived text}`` for both aids prompts."""
    out: dict[str, str] = {}
    for question, (parent, child) in enumerate(zip(PARENT_FILES, AIDS_CHECK_FILES)):
        parent_text = (prompt_dir / parent).read_bytes().decode("utf-8")
        out[child] = derive_aids_prompt(parent_text, question=bool(question))
    return out


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write-prompts", action="store_true",
        help="write the two aids check prompts from their parents + the declared edits")
    args = parser.parse_args(argv)
    stale = 0
    for name, text in derived_prompts().items():
        path = PROMPT_DIR / name
        current = path.read_bytes().decode("utf-8") if path.exists() else None
        if args.write_prompts and current != text:
            path.write_bytes(text.encode("utf-8"))
            print(f"wrote {path}  sha256 "
                  f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}")
        elif current == text:
            print(f"ok    {path}  equals its derivation")
        else:
            stale += 1
            print(f"STALE {path}  differs from its derivation; re-run with --write-prompts")
    return 1 if stale and not args.write_prompts else 0


if __name__ == "__main__":
    raise SystemExit(_main())
