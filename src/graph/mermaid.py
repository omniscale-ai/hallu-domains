"""Render a stored graph as a Mermaid script you can paste into https://mermaid.live.

    python -m src.graph.mermaid --store results/graphs/graphs_<...>.jsonl \\
        --item-id climatecheck:test:claim0742:abs0054213

**Opt-in, and it makes no API call.** It reads a graph that is already on disk and is
deliberately not wired into :mod:`src.run` or :mod:`src.generate_graphs` — nothing about a
subscription run touches this module, and a test pins that. Run it by hand when you want to
look at a graph.

**The shape vocabulary, which is the whole point of the diagram:**

**Every link is a diamond** sitting between the two concepts it joins
(``c1 --- l1 --- c2``), rather than an edge label. Mermaid edge labels are cramped and a
link carries `label`, `polarity`, `attribution`, `rationale.basis`, a `passage` of up to 300
characters, an `inference` of up to 400 and its own attributes — none of which fits on an
edge. As a node it fits, and the diamond makes a link unmistakable beside a concept.

**Every concept gets a shape from its ``kind``**, all seven distinct and none of them a
diamond — see :data:`KIND_SHAPES`. That is the single place to change the mapping.

**Nothing the JSON records is dropped.** Aliases, attributes, definitions with their
`source`, the full passage and the full inference all reach the diagram. Long fields are
wrapped, never truncated: a graph stands in place of its document, so a renderer that
quietly dropped half of it would be showing you a different graph from the one the judge
sees.

**Read-only, and it never repairs a graph.** :mod:`src.graph.validate`'s rule: a
graph that breaks a structural rule is rendered exactly as stored, with a Mermaid comment
naming the defect. A dangling member gets a visible ``MISSING`` placeholder node rather than
Mermaid's silent implicit one, because an invented node is the failure mode this whole
project is organised against.

**A rendered graph is source-derived text.** A diagram of a graph over a TRIVIA+ article
is a derivative of a CC BY-NC-ND work exactly as the graph store is,
so output is gitignored by the ``mermaid_`` filename prefix and the protection travels with
the file wherever ``--out`` puts it.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Final, Mapping

logger = logging.getLogger(__name__)

__all__ = [
    "KIND_SHAPES",
    "LINK_SHAPE",
    "MERMAID_PREFIX",
    "escape",
    "mermaid_filename",
    "render_graph",
    "wrap",
]

#: The gitignored filename prefix — ``reasoning_``, ``claims_``,
#: ``rationales_``, ``briefs_`` and ``graphs_`` all work this way, and
#: for the same reason: the file may be written anywhere, including beside a run's
#: committable tables, so the protection has to travel with the name rather than the folder.
MERMAID_PREFIX: Final[str] = "mermaid_"

#: ``kind`` -> the Mermaid shape delimiters, as ``(open, close)`` around a quoted label.
#: All seven are visually distinct from each other and from the link diamond. This dict is
#: the only place the mapping exists; the legend is generated from it, so the two cannot
#: disagree.
#:
#: **No circle and no stadium, and that is a fix rather than a preference.** Both were
#: used in the first version and both clip their own text: Mermaid sizes a curved shape
#: from the label's bounding box and then draws the curve inside it, so a tall
#: multi-line label spills through the top and bottom caps. Observed on a real
#: `event` node — "current solar minimum" cut off at the top, "(e.g. sunspots, output) is
#: at its lowest" running out through the bottom. Every shape below is
#: rectangle-derived, with straight top and bottom edges, so the label's own box is the
#: shape's box.
#:
#: The diamond has the same geometry problem in principle and is kept anyway, because
#: distinguishing a link at a glance is the whole point of it. It is
#: mitigated by :data:`DEFAULT_WRAP` instead — see there.
KIND_SHAPES: Final[dict[str, tuple[str, str]]] = {
    "entity":    ("[",   "]"),      # rectangle     — a thing, person, place, substance
    "method":    ("[[",  "]]"),     # subroutine    — a technique, design, instrument
    "measure":   ("[(",  ")]"),     # cylinder      — a quantity, variable, outcome
    "process":   ("{{",  "}}"),     # hexagon       — a mechanism or ongoing change
    "condition": ("[/",  "/]"),     # parallelogram — a constraint, assumption, scenario
    "event":     ("[/",  "\\]"),    # trapezoid     — a bounded or dated occurrence
    "other":     ("(",   ")"),      # rounded rect  — none of the above
}

#: The diamond, reserved for links. No concept kind may use it.
LINK_SHAPE: Final[tuple[str, str]] = ("{", "}")

#: What each ``kind`` means, for the legend — the schema's own wording, shortened. A
#: reader looking at a shape should not have to open the schema to find out what it is
#: claiming. Keys are asserted equal to :data:`KIND_SHAPES` at import.
KIND_GLOSS: Final[dict[str, str]] = {
    "entity":    "a thing, person, place, organisation, substance or group",
    "method":    "a technique, study design, instrument, assay or intervention",
    "measure":   "a quantity, variable, metric or outcome",
    "process":   "a mechanism or ongoing change",
    "condition": "a circumstance, constraint, assumption or scenario",
    "event":     "a bounded or dated occurrence",
    "other":     "none of the above",
}
assert set(KIND_GLOSS) == set(KIND_SHAPES), "the gloss and the shapes disagree on kinds"

#: What the colours mean. `polarity` is the document's own position on a relationship,
#: never the extractor's confidence — the distinction the schema is most emphatic about,
#: so the legend states it.
POLARITY_GLOSS: Final[dict[str, str]] = {
    "asserted":  "the document states this relationship HOLDS",
    "negated":   "the document states it does NOT hold — a stated negative is a FINDING, "
                 "not a gap",
    "ambiguous": "the document raises it and declines to settle it — its position, never "
                 "the extractor's confidence",
}

#: What the line style means.
BASIS_GLOSS: Final[dict[str, str]] = {
    "stated":   "readable from the one quoted passage",
    "inferred": "the extractor combined separate statements — see its `inference`",
}

#: The badge on the entry concept — where to start reading.
#:
#: **What it honestly means**: the first concept in stored order, which is the order the
#: extractor emitted. That order tends to follow the document, and on all three graphs of
#: the first shape probe the first concept was exactly the document's opening subject
#: (*"solar outputs"*, *"record of Earth's climate"*, *"Earth's positive radiative
#: forcing"*). n=3, and nothing in the schema or the prompt requires it — the ids are
#: only required to be unique and to match ``^c[0-9]+$``. So this is a reliable-looking
#: convention, not a guarantee, and the legend says so.
#:
#: **It is not a direction.** The graph design makes links undirected on purpose: the
#: pair in `members` is sorted so a link serialises identically every time, and direction
#: lives in the `label` as words. So there is no reading order to mark beyond the entry
#: point, and implying one would be inventing structure the graph does not have.
START_BADGE: Final[str] = "▶ START HERE"

#: Used when a stored concept carries a ``kind`` outside the enum. The validator reports
#: that as an ERROR; this renders it rather than crashing, in a shape that is obviously not
#: one of the seven.
UNKNOWN_KIND_SHAPE: Final[tuple[str, str]] = (">", "]")     # asymmetric

#: A Mermaid node id must be an identifier. Real graphs use ``c1``/``l1``, which already
#: are; anything else is substituted and the substitution is stated in a comment.
_SAFE_ID: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

#: Default label wrap width, in characters of the original text. Wrapping happens before
#: escaping, so an escape that expands one character into five (``<`` -> ``&lt;``) does not
#: distort the visual width.
#:
#: **Raised from 48 to 64 to make labels shorter rather than narrower.**
#: Height is what breaks a non-rectangular shape: the taller the label, the more a curved
#: or angled edge cuts into it. A 300-character passage is ~7 lines at 48 and ~5 at 64, so
#: a wider wrap is the one mitigation available for the diamond, whose geometry wastes the
#: most vertical space and which is kept for other reasons. ``--wrap`` overrides it.
DEFAULT_WRAP: Final[int] = 64

_RULE: Final[str] = "──────────"

#: Stroke weights, in px. Raised roughly 5x — the outlines and the connecting lines were
#: both too fine to register against a large filled node.
#:
#: The base weight is a literal 5x (2 -> 10). The emphasis tiers are not, because 5x on
#: an already-heavy border is 20-25px, which swallows the node it is drawing. They are
#: scaled to keep the hierarchy — ordinary < flagged < entry point — while staying
#: proportionate to it.
STROKE_BASE: Final[int] = 10        # was 2  — concepts, asserted links
STROKE_FLAGGED: Final[int] = 14     # was 4  — negated, ambiguous
STROKE_MISSING: Final[int] = 12     # was 3  — the MISSING placeholder
STROKE_START: Final[int] = 16       # was 5  — the entry concept
EDGE_WIDTH: Final[int] = 10         # mermaid's own default is ~2

#: At :data:`EDGE_WIDTH` a dotted edge's default dash pattern is far shorter than the
#: line is wide, so it reads as solid and the stated/inferred distinction disappears. The
#: dash has to scale with the width or the thickening quietly destroys one of the three
#: things the diagram encodes.
#: A single value, not a `<dash> <gap>` pair: `linkStyle` properties are comma-split
#: and a space inside a value is untested here.
INFERRED_DASH: Final[int] = 18


# ---------------------------------------------------------------------------------
# escaping — where this breaks if it breaks
# ---------------------------------------------------------------------------------

def escape(text: str) -> str:
    r"""Make one piece of arbitrary prose safe inside a quoted Mermaid label.

    **Order is load-bearing.** ``&`` and ``#`` are escaped first, because every
    substitution after them inserts one or the other (``&lt;``, ``#quot;``) and a later pass
    would mangle what an earlier one produced.

    What each rule is for:

    ``&`` -> ``&amp;``    otherwise a literal ``&lt;`` in the source text becomes a tag
    ``#`` -> ``#35;``     ``#`` opens a Mermaid entity code, so a bare one swallows what follows
    ``<`` ``>``           Mermaid renders labels as HTML by default, so ``p < 0.01`` would be
                          read as an unclosed tag and everything after it would vanish
    ``"`` -> ``#quot;``   the label delimiter itself
    ``%%`` -> ``%#37;``   ``%%`` opens a Mermaid comment
    brackets              ``(`` ``)`` ``[`` ``]`` ``{`` ``}`` become entity codes
    newlines              collapsed to spaces; :func:`wrap` re-introduces ``<br/>``

    **The brackets are escaped even though a quoted label ought to protect them.** They
    are the shape delimiters themselves — a ``measure`` renders as ``c1[("…")]`` — and this
    project's own data puts them inside labels routinely (*"parts per million (ppm)"*,
    *"1.5, 95% CI -0.3 to 3.5"*). There is no Mermaid parser in this repo to test against,
    so the entity codes are the conservative choice: they render as the character and they
    cannot terminate a shape early. It costs nothing visually.

    Deliberately not escaped: ``;``. Inside a quoted label Mermaid reads it as text, and
    every entity code this function emits ends in one.
    """
    out = str(text)
    out = out.replace("&", "&amp;")
    out = out.replace("#", "#35;")
    out = out.replace("<", "&lt;").replace(">", "&gt;")
    out = out.replace('"', "#quot;")
    out = out.replace("%%", "%#37;")
    for char, code in (("(", "#40;"), (")", "#41;"), ("[", "#91;"), ("]", "#93;"),
                       ("{", "#123;"), ("}", "#125;")):
        out = out.replace(char, code)
    out = out.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    out = out.replace("\t", " ")
    return out


def _comment(text: str) -> str:
    """Sanitise text for a ``%%`` comment line — not the same job as :func:`escape`.

    A comment is never rendered, so HTML-escaping it only makes the thing a human reads
    harder to read: ``members ['c8', 'c7']`` is the point, ``members #91;'c8'…`` is noise.
    Only two things actually matter here — a newline would end the comment and turn the
    rest into syntax, and a stray ``%%`` is untidy.
    """
    return re.sub(r"\s+", " ", str(text)).replace("%%", "%").strip()


def wrap(text: str, width: int = DEFAULT_WRAP) -> str:
    """Wrap raw text to ``width``, escape each line, and join with ``<br/>``.

    Wrapping happens on the raw text and escaping afterwards, so the visual width is
    right: escaping first would count ``&amp;`` as five characters where the reader sees one.
    Nothing is truncated at any width — see the module docstring.
    """
    raw = re.sub(r"\s+", " ", str(text)).strip()
    if not raw:
        return ""
    lines = textwrap.wrap(raw, width=width, break_long_words=False,
                          break_on_hyphens=False) or [raw]
    return "<br/>".join(escape(line) for line in lines)


# ---------------------------------------------------------------------------------
# node ids
# ---------------------------------------------------------------------------------

class _Ids:
    """Maps a stored id to a Mermaid-safe node id, remembering every substitution."""

    def __init__(self) -> None:
        self.substitutions: list[tuple[str, str]] = []
        self._seen: dict[str, str] = {}

    def of(self, raw: str, fallback_prefix: str) -> str:
        raw = str(raw)
        if raw in self._seen:
            return self._seen[raw]
        if _SAFE_ID.match(raw):
            safe = raw
        else:
            safe = f"{fallback_prefix}{len(self.substitutions)}"
            self.substitutions.append((raw, safe))
        self._seen[raw] = safe
        return safe


# ---------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------

def _concept_label(c: Mapping[str, Any], width: int, *, is_start: bool = False) -> str:
    """Everything the JSON records about one concept, as one Mermaid label."""
    parts: list[str] = []
    if is_start:
        parts.append(f"<b>{escape(START_BADGE)}</b>")
    parts.append(f"<b>{wrap(c.get('name', ''), width)}</b>")
    kind = escape(str(c.get("kind", "?")))
    parts.append(f"<i>{kind}</i> · {escape(str(c.get('id', '?')))}")

    aliases = [a for a in (c.get("aliases") or []) if str(a).strip()]
    if aliases:
        parts.append(_RULE)
        parts.append(f"aka {wrap(' · '.join(str(a) for a in aliases), width)}")

    attributes = [a for a in (c.get("attributes") or []) if isinstance(a, Mapping)]
    if attributes:
        parts.append(_RULE)
        for a in attributes:
            parts.append(wrap(f"{a.get('name', '?')}: {a.get('value', '')}", width))

    definition = c.get("definition")
    if isinstance(definition, Mapping):
        parts.append(_RULE)
        # A `supplementary` definition is the one place outside knowledge may enter a
        # graph, so it is labelled as such and never blends into document content.
        source = str(definition.get("source", "?"))
        tag = ("OUTSIDE KNOWLEDGE" if source == "supplementary"
               else "defined by the document")
        parts.append(f"<i>{escape(tag)} ({escape(source)})</i>")
        parts.append(wrap(definition.get("text", ""), width))
    return "<br/>".join(p for p in parts if p)


def _link_label(l: Mapping[str, Any], width: int) -> str:
    """Everything the JSON records about one link, as one Mermaid label."""
    rationale = l.get("rationale") or {}
    parts: list[str] = []
    parts.append(f"<b>{wrap(l.get('label', ''), width)}</b>")
    strip = [l.get("id", "?"), l.get("polarity", "?"), l.get("attribution", "?")]
    # A slim-schema link has no `rationale` by design, so it has no basis to show;
    # printing `?` there would read as a defect. A full link keeps all four fields.
    if "rationale" in l:
        strip.append(rationale.get("basis", "?"))
    parts.append(" · ".join(escape(str(v)) for v in strip))

    passage = str(rationale.get("passage") or "")
    if passage:
        parts.append(_RULE)
        parts.append(f"<i>passage</i><br/>{wrap(passage, width)}")

    inference = str(rationale.get("inference") or "")
    if inference:
        parts.append(_RULE)
        parts.append(f"<i>inference</i><br/>{wrap(inference, width)}")

    attributes = [a for a in (l.get("attributes") or []) if isinstance(a, Mapping)]
    if attributes:
        parts.append(_RULE)
        for a in attributes:
            parts.append(wrap(f"{a.get('name', '?')}: {a.get('value', '')}", width))
    return "<br/>".join(p for p in parts if p)


def _shaped(node_id: str, label: str, shape: tuple[str, str]) -> str:
    open_, close = shape
    return f'    {node_id}{open_}"{label}"{close}'


# ---------------------------------------------------------------------------------
# the renderer
# ---------------------------------------------------------------------------------

def render_graph(graph: Mapping[str, Any], *, title: str = "", width: int = DEFAULT_WRAP,
                 direction: str = "TD", projection: str = "full") -> str:
    """One stored graph as a complete Mermaid ``flowchart`` script.

    Deterministic: concepts and links are emitted in stored order, no timestamp is
    written, and every style is a literal. The same graph renders byte-identically forever,
    which is what makes a diff between two renders meaningful.

    ``projection`` draws the view a judge was shown (:func:`src.graph.store.canonical_graph`):
    ``lean`` is condition GD's, ``slim`` condition GS's. ``full`` — the default —
    is the stored graph, and renders exactly as before the option existed.
    """
    from src.graph.store import canonical_graph

    canonical = canonical_graph(graph, projection=projection)
    concepts = list(canonical.get("concepts") or [])
    links = list(canonical.get("links") or [])
    ids = _Ids()

    lines: list[str] = []
    notes: list[str] = []

    # The diagram declaration comes first and every comment after it. Whether a `%%`
    # line ahead of `flowchart` parses is not something this repo can check — there is no
    # Mermaid parser here — and putting the comments after costs nothing.
    lines.append(f"flowchart {direction}")
    lines.append("    %% Generated by `python -m src.graph.mermaid`.")
    lines.append("    %% Paste into https://mermaid.live to view.")
    if title:
        lines.append(f"    %% graph for: {title}")
    if projection != "full":
        lines.append(f"    %% {projection} projection: the view of the stored graph the judge "
                     f"was shown, not the stored graph itself.")
    lines.append(f"    %% {len(concepts)} concepts, {len(links)} links.")
    lines.append("    %% Concept SHAPE = kind. Links are DIAMONDS. Node colour = polarity;")
    if links and not any("rationale" in l for l in links):
        lines.append("    %% slim schema: links carry no rationale, so every edge is solid.")
    else:
        lines.append("    %% a dotted edge means rationale.basis is `inferred`, not `stated`.")
    lines.append(f"    %% {START_BADGE} marks the entry concept. Links are UNDIRECTED:")
    lines.append("    %% direction is in each diamond's LABEL, never in the layout.")
    lines.append("")

    # --- concepts -------------------------------------------------------------------
    known: set[str] = set()
    seen_ids: dict[str, int] = {}
    for c in concepts:
        raw = str(c.get("id", ""))
        seen_ids[raw] = seen_ids.get(raw, 0) + 1
        known.add(raw)
        kind = str(c.get("kind", ""))
        shape = KIND_SHAPES.get(kind, UNKNOWN_KIND_SHAPE)
        if kind not in KIND_SHAPES:
            notes.append(f"concept {raw}: kind {kind!r} is not one of "
                         f"{sorted(KIND_SHAPES)} — drawn in the fallback shape")
        # The entry point: the first concept in stored order. See START_BADGE for what
        # that does and does not mean — it is where to start reading, never a direction.
        is_start = c is concepts[0]
        lines.append(_shaped(ids.of(raw, "cx"),
                             _concept_label(c, width, is_start=is_start), shape))
    for raw, n in seen_ids.items():
        if n > 1:
            notes.append(f"concept id {raw!r} appears {n} times — Mermaid will MERGE them "
                         f"into one node; the stored graph really does carry {n}")

    lines.append("")

    # --- links, as diamonds, plus their two edges -------------------------------------
    by_polarity: dict[str, list[str]] = {}
    #: Mermaid indexes edges, and a chained `A --- B --- C` contributes two of them.
    edge_index = 0
    inferred_edges: list[int] = []
    missing_nodes: dict[str, str] = {}
    for l in links:
        raw = str(l.get("id", ""))
        node = ids.of(raw, "lx")
        lines.append(_shaped(node, _link_label(l, width), LINK_SHAPE))
        by_polarity.setdefault(str(l.get("polarity", "?")), []).append(node)

        members = [str(m) for m in (l.get("members") or [])]
        # Rendered as stored, never repaired — the defect is named instead.
        if len(members) == 2:
            a, b = members
            if a == b:
                notes.append(f"link {raw}: both members are {a!r} — a self-link; the "
                             f"stored graph really does say that")
            elif _ascending(a, b) is False:
                notes.append(f"link {raw}: members {members} are NOT in ascending numeric "
                             f"order (rendered as stored, not reordered)")
        else:
            notes.append(f"link {raw}: {len(members)} member(s), must be exactly 2 — "
                         f"drawn with whatever endpoints exist")

        connector = "-.-" if (l.get("rationale") or {}).get("basis") == "inferred" else "---"
        targets: list[str] = []
        for m in members:
            if m not in known:
                # A dangling member would make Mermaid invent an empty node silently.
                # An explicit placeholder is the whole difference between a visible gap
                # and a fabricated one.
                if m not in missing_nodes:
                    placeholder = ids.of(f"missing::{m}", "mx")
                    missing_nodes[m] = placeholder
                    lines.append(_shaped(
                        placeholder,
                        f"<b>MISSING CONCEPT</b><br/>{escape(m)}<br/>"
                        f"<i>referenced by a link, absent from `concepts`</i>",
                        UNKNOWN_KIND_SHAPE))
                notes.append(f"link {raw}: member {m!r} is not in `concepts` — drawn as a "
                             f"MISSING placeholder rather than letting Mermaid invent it")
            targets.append(missing_nodes.get(m) or ids.of(m, "cx"))
        # first member --- link --- second member, so the diamond is drawn between the
        # two concepts it joins rather than hanging off both of them.
        #
        # A chained statement is two edges to Mermaid, not one, and `linkStyle` counts
        # edges rather than statements. Getting this wrong shifts every subsequent index
        # and styles the wrong lines — silently, since a mis-indexed linkStyle still
        # renders something.
        if len(targets) == 2:
            lines.append(f"    {targets[0]} {connector} {node} {connector} {targets[1]}")
            these = [edge_index, edge_index + 1]
            edge_index += 2
        else:
            these = []
            for target in targets:
                lines.append(f"    {node} {connector} {target}")
                these.append(edge_index)
                edge_index += 1
        if connector == "-.-":
            inferred_edges.extend(these)

    # --- styling ----------------------------------------------------------------------
    lines.append("")
    # The fills carry the meaning, not the borders. The first version used three
    # near-white pastels (#eef6ff / #fdecec / #fff8e1) with 1-2px borders, and on
    # mermaid.live's dark ground all three read as "a white diamond" — the distinction
    # the colours exist to make was invisible at diagram scale.
    # These fills are saturated enough to separate at a glance with no border at all;
    # the heavier borders are now reinforcement rather than the whole signal.
    # Every value here is mirrored in the hand-built legend card (graph-legend.html). If
    # one moves and the other does not, the legend starts lying about what you will see.
    # The fills must read as colours, not as tinted white. Deepened twice: the first
    # set were near-white pastels that all resolved to "a white diamond" on
    # mermaid.live's dark ground, and the second were still light enough that `asserted`
    # read as white. Every fill now sits well clear of white while
    # keeping ~6:1 or better against the #0d1117 label ink, so the text stays readable.
    lines.append("    %% polarity — the document's own position on the relationship")
    lines.append(f"    classDef asserted fill:#7db8ec,stroke:#134a80,stroke-width:{STROKE_BASE}px,color:#0d1117")
    lines.append(f"    classDef negated fill:#f98080,stroke:#7b1d1d,stroke-width:{STROKE_FLAGGED}px,color:#0d1117")
    lines.append(f"    classDef ambiguous fill:#f6c453,stroke:#7a4e00,stroke-width:{STROKE_FLAGGED}px,color:#0d1117,stroke-dasharray:16")
    lines.append(f"    classDef concept fill:#dde3ea,stroke:#39424e,stroke-width:{STROKE_BASE}px,color:#0d1117")
    lines.append(f"    classDef missing fill:#ffffff,stroke:#c53030,stroke-width:{STROKE_MISSING}px,color:#c53030,stroke-dasharray:12")
    lines.append(f"    classDef start fill:#68d391,stroke:#1c4532,stroke-width:{STROKE_START}px,color:#0d1117")
    concept_nodes = [ids.of(str(c.get("id", "")), "cx") for c in concepts]
    if concept_nodes:
        lines.append(f"    class {','.join(concept_nodes)} concept")
        # Applied after `concept`, so the entry point's heavier border wins.
        lines.append(f"    class {concept_nodes[0]} start")
    for polarity in ("asserted", "negated", "ambiguous"):
        nodes = by_polarity.get(polarity) or []
        if nodes:
            lines.append(f"    class {','.join(nodes)} {polarity}")
    other = {p: n for p, n in by_polarity.items()
             if p not in {"asserted", "negated", "ambiguous"}}
    for polarity, nodes in sorted(other.items()):
        notes.append(f"polarity {polarity!r} is not one of asserted/negated/ambiguous — "
                     f"left unstyled")
    if missing_nodes:
        lines.append(f"    class {','.join(sorted(missing_nodes.values()))} missing")

    # --- the connecting lines ----------------------------------------------------------
    # Colour is deliberately not set: Mermaid picks an edge colour from the viewer's
    # theme, and pinning one would make the lines vanish on whichever theme it was not
    # chosen for. Only the width is ours.
    if edge_index:
        lines.append("")
        lines.append(f"    linkStyle default stroke-width:{EDGE_WIDTH}px")
        if inferred_edges:
            # Re-dashed at the new width. Mermaid's dotted pattern is a few px long, so
            # at this stroke width it closes up into a solid line and `inferred` becomes
            # indistinguishable from `stated` — the thickening would have quietly deleted
            # one of the three things the diagram encodes.
            lines.append(
                f"    linkStyle {','.join(str(i) for i in inferred_edges)} "
                f"stroke-width:{EDGE_WIDTH}px,stroke-dasharray:{INFERRED_DASH}")

    if notes:
        lines.append("")
        lines.append("    %% ── DEFECTS IN THE STORED GRAPH, rendered as-is, never repaired ──")
        for note in notes:
            lines.append(f"    %% ⚠ {_comment(note)}")
    if ids.substitutions:
        lines.append("")
        lines.append("    %% ── node ids substituted to satisfy Mermaid's identifier rules ──")
        for raw, safe in ids.substitutions:
            lines.append(f"    %% {_comment(raw)} -> {safe}  "
                         f"(the stored id is shown in the label)")

    return "\n".join(lines) + "\n"


def _ascending(a: str, b: str) -> bool | None:
    """Is ``a`` before ``b`` numerically? ``None`` when either id is not ``c<n>``."""
    m1, m2 = re.match(r"^c([0-9]+)$", a), re.match(r"^c([0-9]+)$", b)
    if not (m1 and m2):
        return None
    return int(m1.group(1)) < int(m2.group(1))


# ---------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------

def mermaid_filename(item_id: str) -> str:
    """``mermaid_<slug>.mmd`` — the gitignored prefix is not optional. See the docstring."""
    slug = re.sub(r"[^0-9A-Za-z._-]+", "_", str(item_id)).strip("_")
    return f"{MERMAID_PREFIX}{slug or 'graph'}.mmd"


def _main(argv: list[str] | None = None) -> int:
    from src.artifacts import configure_console

    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=None,
                        help="a graphs_*.jsonl store")
    parser.add_argument("--graph", type=Path, default=None,
                        help="a single JSON file holding one graph "
                             "({\"graph\": {...}} or {\"concepts\": ..., \"links\": ...})")
    parser.add_argument("--item-id", default=None,
                        help="which graph in the store, by its example_item_id")
    parser.add_argument("--all", action="store_true",
                        help="render every graph in the store (needs --out)")
    parser.add_argument("--model-key", default=None,
                        help="disambiguate when one item_id has graphs from more than one "
                             "generator")
    parser.add_argument("--sub-condition", default=None, help="likewise")
    parser.add_argument("--out", type=Path, default=None,
                        help="directory to write mermaid_*.mmd into. Omit and the script "
                             "goes to stdout, ready to copy straight into mermaid.live.")
    parser.add_argument("--wrap", type=int, default=DEFAULT_WRAP,
                        help=f"label wrap width in characters (default {DEFAULT_WRAP})")
    parser.add_argument("--direction", default="TD", choices=["TD", "LR", "BT", "RL"])
    parser.add_argument("--projection", default="full", choices=["full", "lean", "slim"],
                        help="draw the view a judge was shown: lean = condition GD, "
                             "slim = condition GS (default: the full stored graph)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if not args.store and not args.graph:
        parser.error("pass --store or --graph")
    if args.all and not args.out:
        parser.error("--all writes many files; give it --out DIR")

    jobs: list[tuple[str, Mapping[str, Any]]] = []
    if args.graph:
        raw = json.loads(args.graph.read_text(encoding="utf-8"))
        jobs.append((args.graph.stem, raw.get("graph", raw)))
    else:
        from src.graph.store import GraphStore, GraphStoreError

        try:
            store = GraphStore(args.store).load()
        except GraphStoreError as exc:
            print(f"ABORT: {exc}")
            return 1
        records = store.records()
        if args.model_key:
            records = [r for r in records if r.model_key == args.model_key]
        if args.sub_condition:
            records = [r for r in records if r.sub_condition == args.sub_condition]
        if args.all:
            jobs = [(r.example_item_id, r.graph)
                    for r in sorted(records, key=lambda r: r.example_item_id)]
        else:
            if not args.item_id:
                print("ABORT: pass --item-id, or --all with --out. This store holds:")
                for r in sorted(records, key=lambda r: r.example_item_id):
                    print(f"    {r.example_item_id}   "
                          f"({r.model_key}/{r.sub_condition}, "
                          f"{r.n_concepts} concepts, {r.n_links} links)")
                return 1
            matches = [r for r in records if r.example_item_id == args.item_id]
            if not matches:
                print(f"ABORT: no graph for {args.item_id!r} in {args.store}")
                return 1
            if len(matches) > 1:
                # The store keys on the generator, so one item id can carry
                # several graphs. Refusing beats picking one silently.
                print(f"ABORT: {len(matches)} graphs for {args.item_id!r}, from "
                      f"different generators. Add --model-key / --sub-condition:")
                for r in matches:
                    print(f"    {r.model_key} / {r.sub_condition}   "
                          f"schema {r.tool_schema_sha}")
                return 1
            jobs = [(matches[0].example_item_id, matches[0].graph)]

    if not jobs:
        print("nothing to render")
        return 1

    for title, graph in jobs:
        script = render_graph(graph, title=title, width=args.wrap,
                              direction=args.direction, projection=args.projection)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / mermaid_filename(title)
            path.write_text(script, encoding="utf-8", newline="\n")
            print(f"wrote {path}")
        else:
            sys.stdout.write(script)
    if args.out:
        print(f"\nPaste a file's contents into https://mermaid.live to view it.")
        print(f"⛔ {MERMAID_PREFIX}*.mmd is gitignored — a rendered graph is "
              f"source-derived text.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
