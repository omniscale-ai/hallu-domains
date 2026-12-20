"""Condition ``GR``'s extraction tool — the JSON Schema that constrains a graph.

**Ported, not authored.** :data:`GRAPH_PARAMETERS` is the schema block in
the graph design's extraction-schema document, transcribed mechanically and pinned by
``tests/graph/test_schema_pin.py``, which re-parses that file and asserts equality. The
schema is a fixed design decision; editing wording, an enum value or a field name here
changes what the experiment measures, and is not a tidy-up.

**Exactly one top-level property (``graph``), and it must stay that way.** On the
``claude-code-cli`` route a schema's top-level properties become the ``StructuredOutput``
tool's parameters, and nine of them were measured producing the CLI's own literal
``$PARAMETER_NAME`` placeholder on 24 of 32 looped calls — **and two top-level properties
still looped 5 of 5**. The ``graph`` wrapper holds nothing else and looks like dead
weight; deleting it reproduces the two-property shape that failed. Pinned by
``test_the_graph_schema_has_exactly_one_top_level_property``.

**On that route the schema's shape is part of the response cache key**
(``KEYS_ON_TOOL_SCHEMA = True``), so editing it re-addresses every graph
written under the old one. Finish iterating before anyone spends a run — and note that
the store keys on :func:`graph_schema_sha` too, so a reshape can never serve a graph
built to a different schema.

**``maxItems`` on ``concepts`` and ``links`` was removed** (the
values were 40 and 60), so a runaway graph has no structural stop. That is deliberate —
the first pilot is meant to report graph size as a free measurement. ``src/graph/validate``
counts it. Re-imposing a cap means editing the schema **and**
the design documents' example checker in the same edit.
"""

from __future__ import annotations

import copy
from typing import Any, Final

from src.client import tool_schema_sha

__all__ = [
    "GRAPH_CONDITION",
    "GRAPH_DOC_CONDITION",
    "GRAPH_FULL_DOC_CONDITION",
    "GRAPH_SLIM_CONDITION",
    "GRAPH_PARAMETERS",
    "GRAPH_RESULT_KEY",
    "GRAPH_TOOL",
    "GRAPH_TOOL_NAME",
    "SLIM_GRAPH_PARAMETERS",
    "SLIM_GRAPH_TOOL",
    "SLIM_GRAPH_TOOL_NAME",
    "slim_graph_schema_sha",
    "graph_schema_sha",
]

#: ``GR`` for graph. Two letters, matching ``AR`` / ``AC`` / ``BR`` / ``RC``, and not
#: ``G`` — the single letters ``B`` and ``C`` are spoken for by the protocol's own conditions and
#: a one-letter condition reads as one of theirs.
GRAPH_CONDITION: Final[str] = "GR"

#: ``GD`` for graph + document. The same stored graph as ``GR``, rendered with
#: each concept cut back to its identity (``id``/``name``/``aliases``/``kind``) and every
#: link kept whole — and the source document restored alongside it, which is what covers
#: the concept detail the projection drops.
#:
#: It sends the same extraction schema and reads the same store as ``GR``: nothing is
#: re-extracted and :func:`graph_schema_sha` does not move. The two arms are separated in
#: the cache key three times over — a different ``prompt_condition``, a different
#: ``prompt_sha256`` (its own template pair), and a different ``#gr:`` fingerprint, since
#: that digests the rendered block and the lean block differs from the full one.
GRAPH_DOC_CONDITION: Final[str] = "GD"

#: ``GS`` for graph slim. ``GD``'s arrangement — graph beside the document —
#: cut further: concepts keep their identity plus any attribute marking them an
#: assumption, and links keep only the relationship and its epistemic status, losing
#: ``rationale`` and their own ``attributes``.
#:
#: Like ``GD`` it re-extracts nothing: same store, same
#: :func:`graph_schema_sha`, a render-time view. Separated from ``GR`` and ``GD`` in
#: the cache key the same three ways — condition, ``prompt_sha256``, and the ``#gr:``
#: fingerprint, which digests the rendered block.
GRAPH_SLIM_CONDITION: Final[str] = "GS"

#: ``GF`` for graph full + document. The complete graph — every stored
#: field, exactly what ``GR`` sends — shown alongside the source document.
#:
#: **It exists to isolate the one variable the other arms confound.** ``GR`` is
#: full-graph-without-document and ``GS`` is slim-graph-with-document, so those two
#: differ on graph size and document presence at once and neither can say which
#: mattered. ``GF`` holds the graph at full and varies only the document: if it
#: matches ``GR``, the graph already carries what the document carries; if it beats
#: ``GR``, the graph is losing information the document still has.
GRAPH_FULL_DOC_CONDITION: Final[str] = "GF"

#: The name we send. On the ``claude-code-cli`` route nothing is *called* this: the CLI
#: delivers ``--json-schema`` through a tool it always names ``StructuredOutput``.
#: This name identifies **which schema object we sent** and joins the cache key (appended
#: only when it is not the default), so a graph response can never be served to an ``A``/``AR``/``AC``/
#: ``BR``/``RC`` request, nor any of theirs to this one.
GRAPH_TOOL_NAME: Final[str] = "submit_graph"

#: The single top-level property everything nests inside. See the module docstring.
GRAPH_RESULT_KEY: Final[str] = "graph"

GRAPH_PARAMETERS = {
    "type": "object",
    "properties": {
        "graph": {
            "type": "object",
            "description": "A graph representation of the supplied document. Build it from the document ALONE. You are not shown any claim, question or verdict, and you must not speculate about what will later be asked of this graph.",
            "properties": {
                "concepts": {
                    "type": "array",
                    "description": "Every distinct concept the document discusses. A concept is any entity, quantity, method, process, condition or event. Methods and measurements are concepts in their own right, not properties of the thing they are applied to: if the document measures water pollution using a particular assay, then water pollution, the assay and the quantity it yields are three concepts joined by links. Assumptions the document relies on are also concepts. Content here MUST come from the document; do not add concepts the document does not mention.",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "pattern": "^c[0-9]+$",
                                "description": "Unique id, c1, c2, c3, ... Used by links to refer to this concept."
                            },
                            "name": {
                                "type": "string",
                                "maxLength": 80,
                                "description": "The concept's clearest name, preferring the document's own wording. Using the document's phrasing rather than your own paraphrase avoids most spurious aliases."
                            },
                            "aliases": {
                                "type": "array",
                                "maxItems": 4,
                                "description": "Other surface forms THE DOCUMENT uses for this same concept: acronyms and their spelled-out form, shortened names introduced after first mention, or a different wording the author switches to in a later section. Only forms that actually appear in the document, never the standard abbreviation you happen to know. An alias must be a genuinely different string: a fragment of the name itself ('peatlands' for 'temperate peatland sites') is not an alias, because anyone searching for one would already find the other. Two mentions that differ in scope, generality or time are not the same concept at all -- make them separate concepts joined by a link.",
                                "items": {
                                    "type": "string",
                                    "maxLength": 80
                                }
                            },
                            "kind": {
                                "enum": [
                                    "entity",
                                    "method",
                                    "measure",
                                    "process",
                                    "condition",
                                    "event",
                                    "other"
                                ],
                                "description": "entity = a thing, person, place, organisation, substance or group of participants. method = a technique, study design, instrument, assay or intervention. measure = a quantity, variable, metric or outcome. process = a mechanism or ongoing change. condition = a circumstance, constraint, assumption, eligibility criterion or scenario. event = a bounded or dated occurrence. other = none of these."
                            },
                            "attributes": {
                                "type": "array",
                                "maxItems": 6,
                                "description": "Properties of this concept that the DOCUMENT states: magnitude, unit, time period, region, population, study size, uncertainty interval, role in the study, and so on. Every attribute must be traceable to the document. Do not put your own knowledge here -- it belongs in `definition` or nowhere.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "name": {
                                            "type": "string",
                                            "maxLength": 40,
                                            "description": "What the attribute is, e.g. 'time period', 'region', 'sample size', 'unit', 'role'."
                                        },
                                        "value": {
                                            "type": "string",
                                            "maxLength": 120,
                                            "description": "The value the document gives, e.g. '1979-2020', 'Arctic', 'n = 1,204', '1.38% (95% CrI 1.23-1.53)', 'primary outcome'."
                                        }
                                    },
                                    "required": [
                                        "name",
                                        "value"
                                    ],
                                    "additionalProperties": False
                                }
                            },
                            "definition": {
                                "type": "object",
                                "description": "A plain-language definition of this concept, for a reader outside the field. Include one only where a non-specialist could genuinely misread the term -- most concepts should not carry one, and at most about 8 concepts in the whole graph should carry a `supplementary` definition, so you must choose the ones that matter most. Define the term and nothing else: never say whether anything is true, likely, well-established or contested, and never add findings, context or commentary.",
                                "properties": {
                                    "text": {
                                        "type": "string",
                                        "maxLength": 300,
                                        "description": "The definition itself, in plain language."
                                    },
                                    "source": {
                                        "enum": [
                                            "explained",
                                            "supplementary"
                                        ],
                                        "description": "explained = the DOCUMENT itself defines or explains this term, and your text restates that explanation. supplementary = the document uses the term without explaining it, and this definition comes from your own knowledge, outside the document. This field is the only record of which information in the graph is not the document's, so it must be exactly right. When the document explains a term only partly and you complete it, that is `supplementary`."
                                    }
                                },
                                "required": [
                                    "text",
                                    "source"
                                ],
                                "additionalProperties": False
                            }
                        },
                        "required": [
                            "id",
                            "name",
                            "kind"
                        ],
                        "additionalProperties": False
                    }
                },
                "links": {
                    "type": "array",
                    "description": "Relationships the document draws between concepts. Links are UNDIRECTED: `members` is an unordered pair, so do not orient the relationship structurally -- any directionality belongs in `label` as wording. Record relationships the document states outright AND relationships you infer by combining separate statements; inferred links are valuable and you are encouraged to make them, provided you declare them in `rationale`. Every concept should take part in at least one link: a concept connected to nothing is almost always a mistake, so if you cannot link one, reconsider whether the document really introduces it.",
                    "minItems": 0,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "pattern": "^l[0-9]+$",
                                "description": "Unique id, l1, l2, l3, ..."
                            },
                            "members": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "description": "Exactly two concept ids, written in ascending numeric order (c3 before c11). The pair is unordered -- the sort is only so the same link always serialises the same way.",
                                "items": {
                                    "type": "string",
                                    "pattern": "^c[0-9]+$"
                                }
                            },
                            "label": {
                                "type": "string",
                                "maxLength": 60,
                                "description": "What the relationship is, in the document's own terms. Put directionality here in words rather than in the structure, e.g. 'reduces sea ice extent', 'is measured by', 'is a subtype of'. Read together with `polarity`."
                            },
                            "polarity": {
                                "enum": [
                                    "asserted",
                                    "negated",
                                    "ambiguous"
                                ],
                                "description": "asserted = the document states this relationship holds. negated = the document states it does NOT hold, e.g. 'no association was found between X and Y', 'the effect was not significant', 'X was not superior to Y'. A stated negative is a finding, not a gap, so record it rather than omitting it. ambiguous = the document raises this relationship but does not settle it: it reports conflicting results, sets out two viewpoints without adjudicating, or calls the evidence mixed or inconclusive. Note that `ambiguous` describes THE DOCUMENT's position, never your own confidence. If you are simply unsure what the document means, that is not `ambiguous` -- re-read, and if the relationship is not really supported, do not create the link at all."
                            },
                            "attribution": {
                                "enum": [
                                    "finding",
                                    "background",
                                    "expectation",
                                    "speculation",
                                    "procedure"
                                ],
                                "description": "Whose position this relationship is, according to the document. finding = a result this study reports. background = prior work or established knowledge the document cites. expectation = a hypothesis, aim or prediction the document sets up, not yet tested. speculation = the authors' interpretation, caveat or suggested implication, including hedges on the strength of their own results. procedure = what the study did rather than what it concluded: what was measured, where, with what instrument, under what assumptions, and how the sample was composed. When the document contrasts a prior belief with its own result, record both as separate links with different attribution values."
                            },
                            "rationale": {
                                "type": "object",
                                "description": "Why this link is here. This is the most important field in the graph, because it is what lets a later reader tell a relationship the document states from one you worked out.",
                                "properties": {
                                    "basis": {
                                        "enum": [
                                            "stated",
                                            "inferred"
                                        ],
                                        "description": "stated = the link can be read off a single passage directly. inferred = you arrived at it by combining two or more statements, or by reasoning about what the document implies. Choose `inferred` whenever the document does not put the relationship in one place; do not label reasoning as `stated`."
                                    },
                                    "passage": {
                                        "type": "string",
                                        "maxLength": 300,
                                        "description": "The document text the link rests on, quoted or closely paraphrased. Required either way: an inferred link still rests on passages, so quote the ones you combined."
                                    },
                                    "inference": {
                                        "type": "string",
                                        "maxLength": 400,
                                        "description": "Required when `basis` is `inferred`, omitted when it is `stated`. Say what you concluded and why: which statements you combined, and what makes the connection between them hold. Say also what you could NOT establish -- a quantity the document leaves unstated, or a reason the conclusion is weaker than it looks. Do not merely restate the label."
                                    }
                                },
                                "required": [
                                    "basis",
                                    "passage"
                                ],
                                "additionalProperties": False
                            },
                            "attributes": {
                                "type": "array",
                                "maxItems": 4,
                                "description": "Properties of the RELATIONSHIP that the document states: strength, magnitude, direction of change, confidence or interval, and the conditions or scope under which it holds. Document-sourced only.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "name": {
                                            "type": "string",
                                            "maxLength": 40,
                                            "description": "e.g. 'magnitude', 'confidence', 'holds under', 'time period', 'status'."
                                        },
                                        "value": {
                                            "type": "string",
                                            "maxLength": 120,
                                            "description": "The value the document gives, e.g. '-13% per decade', 'p < 0.01', '1.5, 95% CI -0.3 to 3.5', 'only in September'."
                                        }
                                    },
                                    "required": [
                                        "name",
                                        "value"
                                    ],
                                    "additionalProperties": False
                                }
                            }
                        },
                        "required": [
                            "id",
                            "members",
                            "label",
                            "polarity",
                            "attribution",
                            "rationale"
                        ],
                        "additionalProperties": False
                    }
                }
            },
            "required": [
                "concepts",
                "links"
            ],
            "additionalProperties": False
        }
    },
    "required": [
        "graph"
    ],
    "additionalProperties": False
}

GRAPH_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": GRAPH_TOOL_NAME,
        "description": (
            "Record the supplied document as a graph of concepts and the links between "
            "them. Build it from the document alone."
        ),
        "parameters": GRAPH_PARAMETERS,
    },
}


#: The slim extraction tool. Its own name, so the response cache and the graph store
#: separate its entries from the full schema's automatically and neither can serve the
#: other's graphs.
SLIM_GRAPH_TOOL_NAME: Final[str] = "submit_graph_slim"

#: Concept fields the slim schema keeps. `attributes` survives for one purpose — the
#: assumption marker — and the prompt says so; a schema cannot express "only assumptions".
_SLIM_CONCEPT_KEEP: Final[tuple[str, ...]] = ("id", "name", "aliases", "kind", "attributes")
#: Link fields the slim schema keeps. `rationale` goes, and it is 34% of a full graph
#: (measured) — the single biggest thing removable.
_SLIM_LINK_KEEP: Final[tuple[str, ...]] = (
    "id", "members", "label", "polarity", "attribution")


def _slim_parameters() -> dict[str, Any]:
    """:data:`GRAPH_PARAMETERS` with the dropped fields projected out.

    **Derived, never re-typed.** Every field the slim schema keeps carries the full
    schema's own description byte-for-byte, so a full-vs-slim comparison measures the
    field set and not two authors' wording. :data:`GRAPH_PARAMETERS` is deep-copied and
    never mutated — it is pinned against the extraction-schema document by test.
    """
    out = copy.deepcopy(GRAPH_PARAMETERS)
    graph = out["properties"]["graph"]["properties"]

    concept = graph["concepts"]["items"]
    concept["properties"] = {k: v for k, v in concept["properties"].items()
                             if k in _SLIM_CONCEPT_KEEP}
    attrs = concept["properties"]["attributes"]
    attrs["maxItems"] = 1
    attrs["description"] = (
        "The assumption marker, and nothing else. A concept the document RELIES ON as an "
        "assumption carries exactly {\"name\": \"role\", \"value\": \"assumption\"}. "
        "This graph records no other properties -- no magnitudes, units, time periods, "
        "regions, populations or intervals. Most concepts carry no attributes at all.")

    link = graph["links"]["items"]
    link["properties"] = {k: v for k, v in link["properties"].items()
                          if k in _SLIM_LINK_KEEP}
    link["required"] = [r for r in link["required"] if r in _SLIM_LINK_KEEP]
    return out


SLIM_GRAPH_PARAMETERS: Final[dict[str, Any]] = _slim_parameters()

SLIM_GRAPH_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": SLIM_GRAPH_TOOL_NAME,
        "description": (
            "Record the supplied document as a graph of concepts and the links between "
            "them. Build it from the document alone."
        ),
        "parameters": SLIM_GRAPH_PARAMETERS,
    },
}


def slim_graph_schema_sha() -> str:
    """Fingerprint of the slim schema. Necessarily different from
    :func:`graph_schema_sha`, which is what keeps the two stores apart."""
    return tool_schema_sha(SLIM_GRAPH_TOOL)


def graph_schema_sha() -> str:
    """A short fingerprint of :data:`GRAPH_TOOL`'s parameter schema.

    Computed by the same helper the client uses, so the store's key component and the
    cache entry's persisted ``tool_schema_sha`` are the same value by construction rather
    than by two implementations agreeing.
    """
    return tool_schema_sha(GRAPH_TOOL)
