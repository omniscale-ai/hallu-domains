"""The stitch pass: the cross-chunk links chunked extraction cannot produce.

Chunked extraction cannot connect concepts from different chunks, so a graph built only
that way misses every long-range relationship the document draws, by construction. This
pass adds those links. Two design points:

1. **The stitch call is shown the whole document.** The document is not too long to show:
   what breaks single-call extraction is the output ceiling — a 20,750-char document
   projects to ~208,000 output tokens against 128,000 — and the same document is only
   ~8,600 tokens of input. A stitch pass emits tens of links rather than hundreds of
   concepts, so it can afford the whole document. The division of labour is:

       chunk extraction   sees one fragment          emits hundreds   output-bound
       stitch             sees the whole document    emits tens       not bound

   Showing the document also removes the caveat a blinded stitcher would carry: it is no
   longer limited to relations the chunk pass happened to record.

2. **A concept may take part in as many cross-chunk links as the document supports.**
   Said in the prompt explicitly, because "add the missing links" reads to a model as one
   per concept.

### The concept index is code, not a model call

:func:`concept_index` is a projection over the merged graph — no API call, nothing
invented, purely a lossy view of concepts already extracted. Since the document is shown
alongside it, the index is an **address book**, not evidence: its job is to say which
concept ids exist and what they are called, so the emitted links point at real nodes. The
grounding comes from the document.

**But it carries epistemic status as well as identity**, so that when the stitcher draws a
link it knows whether it is connecting an assumption rather than something proven. So
`attributes` go through **verbatim** and `definition.source` is kept.

**`attributes` are passed verbatim rather than distilled into an `is_assumption` flag,
and that is deliberate.** Measured on the 10-item store: of 38 `role` values only **3**
say `assumption`; the rest are free text — "caveat on interpretation of the result",
"scenario if the current trend continues", "proposed cause of public doubt in prior work"
— which are epistemically the same thing said differently. `role: assumption` is a
prompt-level convention with no schema backing (one of the rules that must be counted in
code, never trusted), so any boolean derived from it would be right three
times and silently wrong for the rest.

**`definition.source` matters at least as much.** In the same
store, **44 definitions are `supplementary` against 26 `explained`** — over half the
defined concepts carry a gloss from the extractor's own knowledge rather than the
document's. A link drawn between two concepts described only by `supplementary`
definitions would be grounded in general knowledge, which is the one thing this design
exists to prevent, so the stitcher is shown the marker and told what it means.

### What comes back

**Links only, never concepts.** The stitch pass may not introduce nodes: a new concept
would be one the chunk pass never saw in the document, and there would be no way to tell
it from a fabrication. Duplicate concepts across chunks are handled by linking them
(`label` saying they are the same thing), never by merging — merging rewrites ids and
silently rebuilds the graph, while a link is a claim the validator can count and a reader
can inspect.

**Every stitched link is tagged `cross-chunk: true`.** Without it a chunked-plus-stitched
graph is indistinguishable from a whole-document one, which is the distinction the store
design protects.

**`basis` is not forced to `inferred`.** Because the document is visible, a cross-chunk
relation the document states outright is `stated`, and calling it `inferred` would
misdescribe it. (A stitcher blinded to the document would have to force `inferred`; this
one does not.)
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Final, Mapping, Sequence

__all__ = [
    "CROSS_CHUNK_ATTR",
    "STITCH_RESULT_KEY",
    "STITCH_TOOL",
    "STITCH_TOOL_NAME",
    "apply_stitch",
    "concept_index",
    "render_index",
    "stitch_schema_sha",
]

STITCH_TOOL_NAME: Final[str] = "submit_cross_chunk_links"

#: One top-level property, exactly as ``GRAPH_TOOL`` has: nine top-level
#: properties made the CLI emit its own ``$PARAMETER_NAME`` placeholder on 24 of 32 looped
#: calls, and two still looped 5/5. The wrapper looks like dead weight and is not.
STITCH_RESULT_KEY: Final[str] = "stitch"

#: The attribute stamped on every stitched link. See the module docstring.
CROSS_CHUNK_ATTR: Final[str] = "cross-chunk"


def _link_schema() -> dict[str, Any]:
    """The link definition, taken from ``GRAPH_TOOL`` so the two cannot drift.

    Imported rather than restated: a stitched link must obey exactly the rules an
    extracted one obeys, and a second copy of the schema would be free to diverge.
    """
    from src.graph.schema import GRAPH_PARAMETERS

    props = GRAPH_PARAMETERS["properties"]["graph"]["properties"]
    return copy.deepcopy(props["links"]["items"])


def stitch_tool() -> dict[str, Any]:
    """The tool definition sent for a stitch call."""
    parameters = {
        "type": "object",
        "properties": {
            STITCH_RESULT_KEY: {
                "type": "object",
                "description": (
                    "The cross-chunk links. Every `members` pair MUST name two "
                    "concept ids that appear in the CONCEPT INDEX and that sit in "
                    "DIFFERENT chunks."
                ),
                "properties": {
                    "links": {
                        "type": "array",
                        "minItems": 0,
                        "description": (
                            "Relationships the document draws between concepts that "
                            "were extracted from different chunks. A concept may "
                            "appear in AS MANY of these links as the document "
                            "supports -- there is no limit of one per concept."
                        ),
                        "items": _link_schema(),
                    }
                },
                "required": ["links"],
                "additionalProperties": False,
            }
        },
        "required": [STITCH_RESULT_KEY],
        "additionalProperties": False,
    }
    # The OpenAI-shaped envelope `GRAPH_TOOL` uses, not the Anthropic one: the client
    # translates per transport, and a second shape here would be translated twice.
    return {
        "type": "function",
        "function": {
            "name": STITCH_TOOL_NAME,
            "description": (
                "Return the relationships that join a concept in one chunk to a concept "
                "in another. Links only -- you may not introduce concepts."
            ),
            "parameters": parameters,
        },
    }


STITCH_TOOL: Final[dict[str, Any]] = stitch_tool()


def stitch_schema_sha() -> str:
    """12-hex fingerprint of the tool's shape, for the cache and store keys."""
    blob = json.dumps(STITCH_TOOL, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------------
# the concept index — pure code, no model call
# ---------------------------------------------------------------------------------

def _chunk_of(obj: Mapping[str, Any]) -> str | None:
    for a in (obj.get("attributes") or []):
        if a.get("name") == "from chunk":
            return str(a.get("value"))
    return None


def concept_index(graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every concept, projected to identity plus epistemic status.

    ``attributes`` pass through verbatim (minus the bookkeeping ``from chunk``, which
    is lifted to its own field). See the module docstring for why no ``is_assumption``
    boolean is derived.
    """
    out: list[dict[str, Any]] = []
    for c in graph.get("concepts") or []:
        attrs = [a for a in (c.get("attributes") or [])
                 if a.get("name") != "from chunk"]
        row: dict[str, Any] = {
            "id": c.get("id"),
            "chunk": _chunk_of(c),
            "name": c.get("name"),
            "kind": c.get("kind"),
        }
        if c.get("aliases"):
            row["aliases"] = c["aliases"]
        if attrs:
            row["attributes"] = attrs
        d = c.get("definition")
        if isinstance(d, Mapping) and d.get("text"):
            row["definition"] = {"text": d.get("text"), "source": d.get("source")}
        out.append(row)
    return out


def render_index(index: Sequence[Mapping[str, Any]]) -> str:
    """The index as the text the model sees, grouped by chunk."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for row in index:
        by.setdefault(str(row.get("chunk")), []).append(row)
    lines: list[str] = []
    for chunk in sorted(by, key=lambda c: int(c) if c.isdigit() else 0):
        lines.append(f"CHUNK {chunk}")
        for row in by[chunk]:
            lines.append(f"  {row['id']}  {row['name']}   [{row.get('kind')}]")
            if row.get("aliases"):
                lines.append(f"        also called: {', '.join(row['aliases'])}")
            for a in (row.get("attributes") or []):
                lines.append(f"        {a.get('name')}: {a.get('value')}")
            d = row.get("definition")
            if d:
                mark = ("OUTSIDE KNOWLEDGE, not the document"
                        if d.get("source") == "supplementary" else "the document's own")
                lines.append(f"        definition ({mark}): {d.get('text')}")
        lines.append("")
    return "\n".join(lines)


def apply_stitch(graph: Mapping[str, Any],
                 links: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Add stitched links to a merged graph. Returns ``(graph, rejected reasons)``.

    **Refuses** a link that names an unknown concept, that joins two concepts from the
    same chunk, or that is a self-link. Those are the three ways a stitch call can quietly
    stop being a stitch. Rejections are returned, never silently dropped, so a caller can
    report them.
    """
    out = copy.deepcopy(dict(graph))
    known = {str(c.get("id")): _chunk_of(c) for c in out.get("concepts") or []}
    existing = {str(l.get("id")) for l in out.get("links") or []}
    rejected: list[str] = []
    n = len(out.get("links") or [])
    for link in links:
        members = [str(m) for m in (link.get("members") or [])]
        if len(members) != 2 or any(m not in known for m in members):
            rejected.append(f"{link.get('id')}: members {members} not both in the index")
            continue
        if members[0] == members[1]:
            rejected.append(f"{link.get('id')}: self-link on {members[0]}")
            continue
        if known[members[0]] == known[members[1]]:
            rejected.append(
                f"{link.get('id')}: both members are in chunk {known[members[0]]}; a "
                f"stitched link must CROSS a boundary")
            continue
        row = dict(link)
        n += 1
        new_id = f"l{n}"
        while new_id in existing:
            n += 1
            new_id = f"l{n}"
        existing.add(new_id)
        row["id"] = new_id
        # Ascending numeric order, the rule validate.py enforces (int(m[1:])).
        row["members"] = sorted(members,
                                key=lambda m: int(m[1:]) if m[1:].isdigit() else 0)
        attrs = [a for a in (row.get("attributes") or [])
                 if a.get("name") != CROSS_CHUNK_ATTR]
        attrs.append({"name": CROSS_CHUNK_ATTR, "value": "true"})
        row["attributes"] = attrs
        out.setdefault("links", []).append(row)
    return out, rejected
