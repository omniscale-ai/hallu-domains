"""Validate a graph — the docs' worked examples, and real model output.

    python -m src.graph.validate --store results/graphs/graphs_<...>.jsonl \\
        [--items items/items_pilot.jsonl] [--json-out results/graphs/<...>.json]

Two layers, and the split is the point:

**The structural core** — :func:`check_concept`, :func:`check_link`,
:func:`check_structure`, :func:`collect_from_markdown` — is the check inventory that
the design documents' example checker has always run over them, moved here
verbatim, messages and all. That file now imports it, so **the docs checker and the
runtime validator cannot disagree**: there is one implementation, not two that drift.

**The reporter** — :func:`validate_graph`, :func:`validate_store` — layers the checks a
finished graph makes possible on top: connectivity, grounding, negation coverage, and the
distributions the graph design says the first pilot exists to produce.

**It is a reporter, not a gate.** It never drops, repairs or excludes a graph from a
run. Recording contradictions rather than smoothing them over is a standing convention
here, and a validator that quietly removed the graphs it disliked would make every
downstream number a measurement of the validator.

Three severities, kept apart and never summed into one "problems" count:

``ERROR``
    Structural. The graph cannot be trusted: a dangling member, a value outside an enum,
    a relational concept that links to nothing. Exit code 1.
``WARN``
    A ceiling with no structural backing was exceeded, or a shape is suspicious. Every
    one of these is *expected* to fire sometimes — a numeric ceiling stated in prose was
    measured to be simply ignored — so a WARN is a thing to read, not a defect.
``MEASUREMENT``
    A distribution to read. Not a failure at any value.

**Two of the checks bound a failure, they do not detect it.** :func:`grounding` scores
how much of a quoted ``passage`` actually appears in the source, which catches a
fabricated passage and cannot catch a plausible one; and the negation check asks whether
a source carrying stated negatives produced any ``negated`` link at all, which catches a
graph that ignored them wholesale and cannot catch one that missed the third of four.
The graph design says so outright: *"Nothing prevents an invented link."*

**Every threshold below is a first guess, not a measurement.** They are named constants
with their provenance in the docstring precisely so the first pilot can re-set them from
data rather than from argument.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    "ERROR", "WARN", "MEASUREMENT",
    "Finding", "GraphReport", "StoreReport",
    "CONCEPT_KINDS", "POLARITIES", "ATTRIBUTIONS", "BASES", "DEFINITION_SOURCES",
    "RELATIONAL_KINDS", "MAX",
    "cap", "check_concept", "check_link", "check_structure", "collect_from_markdown",
    "components", "enum_ok", "validate_graph", "validate_store",
]

# ---------------------------------------------------------------------------------
# the vocabulary and the caps — the schema's, restated so a stored graph can be checked
# ---------------------------------------------------------------------------------
# Deliberately duplicated from `src/graph/schema.py` rather than derived from it. A
# stored graph may predate a schema change, and the question this module answers is
# "does this graph obey the rules", which needs a fixed statement of the rules rather
# than whatever the schema currently says. `tests/graph/test_schema_and_prompt_pin.py` asserts the
# two agree today, so the duplication cannot drift silently.

CONCEPT_KINDS: Final[set[str]] = {"entity", "method", "measure", "process", "condition",
                                  "event", "other"}
POLARITIES: Final[set[str]] = {"asserted", "negated", "ambiguous"}
ATTRIBUTIONS: Final[set[str]] = {"finding", "background", "expectation", "speculation",
                                 "procedure"}
BASES: Final[set[str]] = {"stated", "inferred"}
DEFINITION_SOURCES: Final[set[str]] = {"explained", "supplementary"}

#: The four kinds the prompt declares relational by definition: a method is defined by
#: what it is applied to and what it yields, a measure is a quantity of something, a
#: process is defined by what it changes, a condition by what it constrains. So an orphan
#: among these four is always an omission rather than a judgement call — which is what
#: makes it mechanical enough to be an ERROR while an orphan ``entity`` is only a WARN.
RELATIONAL_KINDS: Final[set[str]] = {"method", "measure", "process", "condition"}

MAX: Final[dict[str, int]] = {
    "concept_name": 80,
    "alias": 80,
    "aliases_items": 4,
    "attr_name": 40,
    "attr_value": 120,
    "concept_attributes": 6,
    "definition_text": 300,
    "link_label": 60,
    "link_attributes": 4,
    "passage": 300,
    "inference": 400,
}

JSON_BLOCK: Final[re.Pattern[str]] = re.compile(r"```json\n(.*?)```", re.DOTALL)
CONCEPT_ID: Final[re.Pattern[str]] = re.compile(r"^c[0-9]+$")
LINK_ID: Final[re.Pattern[str]] = re.compile(r"^l[0-9]+$")

# ---------------------------------------------------------------------------------
# thresholds — every one a first guess, to be re-set from the first pilot's data
# ---------------------------------------------------------------------------------

#: The doc's own ceiling: *"at most about 8 concepts should carry a `supplementary`
#: definition"*. A cross-field count over an array of objects nested inside another
#: array, which JSON Schema cannot express at all — so it is counted here or nowhere.
MAX_SUPPLEMENTARY: Final[int] = 8

#: The prompt's guide: *"KEEP IT UNDER 50 WORDS."* The schema caps `inference` at 400
#: characters, roughly 60-70 words, so it permits materially more than the prompt asks
#: for and cannot catch an overrun.
MAX_INFERENCE_WORDS: Final[int] = 50

#: The schema doc's own reading: *"Above roughly 10-15%, `ambiguous` is absorbing model
#: uncertainty rather than recording document hedging."* The upper end is taken, so the
#: flag means "past the range the design already called high".
AMBIGUOUS_SHARE_WARN: Final[float] = 0.15

#: Arbitrary, and the one threshold with no support anywhere in the graph design. A graph in which
#: half of all possible concept pairs are linked has stopped discriminating: the
#: "is there a path?" question then always answers yes, which the schema doc names as the
#: failure to watch for. Applied only from `DENSITY_MIN_CONCEPTS` up, because density is
#: meaningless on a graph of three nodes.
DENSITY_NEAR_COMPLETE: Final[float] = 0.5
DENSITY_MIN_CONCEPTS: Final[int] = 5

#: Arbitrary. A spanning tree needs N-1 links, so below 1.0 links per concept a graph
#: is necessarily disconnected; 0.75 flags a graph well under that rather than one
#: marginally under it. `components` reports the disconnection itself, which is the fact;
#: this is the cheap screening number beside it.
LINKS_PER_CONCEPT_SPARSE: Final[float] = 0.75

#: Arbitrary, and deliberately low — the design asks for *"flagging only passages with
#: near-zero overlap as candidate fabrications"*. `rationale.passage` is specified as
#: "quoted or closely paraphrased", so an exact-substring test would false-positive on
#: every honest paraphrase; this is the share of the passage's content words that occur
#: anywhere in the source, which a paraphrase keeps and an invention does not.
GROUNDING_MIN_CONTAINMENT: Final[float] = 0.25

#: The same test for a concept `name`, at the floor: a name sharing no content word with
#: the source is the only case flagged, because the prompt asks for the document's own
#: wording but a defensible name can still be a paraphrase.
GROUNDING_NAME_MIN_CONTAINMENT: Final[float] = 0.0

#: Token-set Jaccard at or above which two link labels on the same pair count as
#: "near-identical" rather than as two genuinely different relationships.
DUPLICATE_LABEL_JACCARD: Final[float] = 0.8

#: The negation cues, split by strength, and the split is what makes the check usable.
#: The prompt's own list is *"no", "not", "did not", "no significant", "failed to", "was
#: not associated with"* — but bare "no" and "not" occur in almost every abstract, so a
#: flag on those fires everywhere and says nothing. Strong cues are the multi-word forms
#: that signal a stated negative finding; weak cues are counted and reported, never
#: flagged on.
STRONG_NEGATION_CUES: Final[tuple[str, ...]] = (
    r"\bdid not\b", r"\bdo(es)? not\b", r"\bwas not\b", r"\bwere not\b",
    r"\bno significant\b", r"\bnot significant\b", r"\bfailed to\b",
    r"\bnot associated\b", r"\bno association\b", r"\bno evidence\b",
    r"\bno difference\b", r"\bno effect\b", r"\bno relationship\b",
    r"\bnot superior\b", r"\bnot differ\b", r"\bnon-?significant\b",
    r"\bno correlation\b", r"\bcould not\b", r"\bnot detect(ed)?\b",
)
WEAK_NEGATION_CUES: Final[tuple[str, ...]] = (
    r"\bno\b", r"\bnot\b", r"\bnone\b", r"\bneither\b", r"\bnor\b", r"n't\b",
)

_STRONG_RE: Final[re.Pattern[str]] = re.compile("|".join(STRONG_NEGATION_CUES), re.I)
_WEAK_RE: Final[re.Pattern[str]] = re.compile("|".join(WEAK_NEGATION_CUES), re.I)

#: Words carried by every English sentence, excluded from the grounding overlap so that
#: "the of and in" cannot make an invented passage look grounded.
_STOPWORDS: Final[frozenset[str]] = frozenset("""
a an the and or but if then than that this these those of in on at to for from with
without by as is are was were be been being it its it's they them their there here
we our us you your he she his her which who whom whose what when where why how all any
both each few more most other some such no nor not only own same so too very can will
just should now do does did doing have has had having i me my not into over under again
further once during before after above below between out off up down
""".split())

_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")


# =================================================================================
# The structural core — moved verbatim from the design documents' example checker
# =================================================================================
# Messages are byte-identical to what that script printed, deliberately: it imports
# these now, and a reworded message would be a silent change to output that has been
# read and trusted. Behaviour changes here change both callers, which is the point.

def cap(problems: list[str], where: str, field_name: str, value: str,
        limit_key: str) -> None:
    limit = MAX[limit_key]
    if len(value) > limit:
        problems.append(
            f"{where}: {field_name} is {len(value)} chars, cap {limit} -- {value[:60]!r}..."
        )


def enum_ok(value: Any, allowed: set[str], template: bool) -> bool:
    """In a template, ``"a | b | c"`` stands for the whole option list rather than a value."""
    if value in allowed:
        return True
    if template and isinstance(value, str) and "|" in value:
        return {p.strip() for p in value.split("|")} == allowed
    return False


def check_concept(c: dict, where: str, problems: list[str],
                  template: bool = False, *,
                  include_fragment_aliases: bool = True) -> None:
    """Every per-concept rule.

    ``include_fragment_aliases=False`` is used by :func:`validate_graph`, which reports a
    fragment alias as a WARN rather than an ERROR — it is a hygiene defect, not a graph
    that cannot be trusted — and would otherwise report each one twice, once at each
    severity. The design documents' example checker takes the default, so its output is
    unchanged: in a documentation example, a fragment alias is a defect to fix.
    """
    for field_name in ("id", "name", "kind"):
        if field_name not in c:
            problems.append(f"{where}: concept missing required field {field_name!r}")
    cid = c.get("id", "")
    if not CONCEPT_ID.match(cid):
        problems.append(f"{where}: concept id {cid!r} does not match ^c[0-9]+$")
    cap(problems, where, "concept name", c.get("name", ""), "concept_name")
    if not enum_ok(c.get("kind"), CONCEPT_KINDS, template):
        problems.append(f"{where}: kind {c.get('kind')!r} not in {sorted(CONCEPT_KINDS)}")

    aliases = c.get("aliases", [])
    if len(aliases) > MAX["aliases_items"]:
        problems.append(f"{where}: {len(aliases)} aliases, cap {MAX['aliases_items']}")
    name_lower = c.get("name", "").lower()
    for a in aliases:
        cap(problems, where, "alias", a, "alias")
        if (include_fragment_aliases and not template
                and (a.lower() in name_lower or name_lower in a.lower())):
            problems.append(
                f"{where}: alias {a!r} is a fragment of its own name {c.get('name')!r}"
            )

    attrs = c.get("attributes", [])
    if len(attrs) > MAX["concept_attributes"]:
        problems.append(
            f"{where}: {len(attrs)} concept attributes, cap {MAX['concept_attributes']}"
        )
    for a in attrs:
        cap(problems, where, "attribute name", a.get("name", ""), "attr_name")
        cap(problems, where, "attribute value", a.get("value", ""), "attr_value")

    d = c.get("definition")
    if d is not None:
        cap(problems, where, "definition text", d.get("text", ""), "definition_text")
        if not enum_ok(d.get("source"), DEFINITION_SOURCES, template):
            problems.append(f"{where}: definition.source {d.get('source')!r} not in enum")
        for extra in set(d) - {"text", "source"}:
            problems.append(f"{where}: definition has undeclared field {extra!r}")

    for extra in set(c) - {"id", "name", "aliases", "kind", "attributes", "definition"}:
        problems.append(f"{where}: concept has undeclared field {extra!r}")


def check_link(l: dict, where: str, problems: list[str],
               template: bool = False, slim: bool = False) -> None:
    """``slim=True`` is the slim schema, where `rationale` and link `attributes` do not
    exist by design.

    Without this the validator reports every slim link as structurally broken — 201
    ERRORs on the first slim graph ever produced, none of them a defect. A validator that
    cries wolf on a whole arm is worse than none, because the real errors are then invisible
    among the false ones.
    """
    required = ["id", "members", "label", "polarity", "attribution"]
    if not slim:
        required.append("rationale")
    for field_name in required:
        if field_name not in l:
            problems.append(f"{where}: link missing required field {field_name!r}")
    lid = l.get("id", "")
    if not LINK_ID.match(lid):
        problems.append(f"{where}: link id {lid!r} does not match ^l[0-9]+$")
    cap(problems, where, "link label", l.get("label", ""), "link_label")

    if not enum_ok(l.get("polarity"), POLARITIES, template):
        problems.append(f"{where}: polarity {l.get('polarity')!r} not in {sorted(POLARITIES)}")
    if not enum_ok(l.get("attribution"), ATTRIBUTIONS, template):
        problems.append(
            f"{where}: attribution {l.get('attribution')!r} not in {sorted(ATTRIBUTIONS)}"
        )

    members = l.get("members", [])
    if len(members) != 2:
        problems.append(f"{where}: members has {len(members)} entries, must be exactly 2")
    for m in members:
        if not CONCEPT_ID.match(m):
            problems.append(f"{where}: member {m!r} does not match ^c[0-9]+$")
    if len(members) == 2 and all(CONCEPT_ID.match(m) for m in members):
        a, b = (int(m[1:]) for m in members)
        if a >= b:
            problems.append(f"{where}: members {members} not in ascending numeric order")

    if slim:
        # The slim schema declares neither field; anything present is undeclared.
        for extra in set(l) - {"id", "members", "label", "polarity", "attribution"}:
            problems.append(f"{where}: link has undeclared field {extra!r} "
                            f"(the slim schema does not carry it)")
        return

    r = l.get("rationale", {})
    if not enum_ok(r.get("basis"), BASES, template):
        problems.append(f"{where}: rationale.basis {r.get('basis')!r} not in {sorted(BASES)}")
    if not r.get("passage"):
        problems.append(f"{where}: rationale.passage is missing or empty")
    cap(problems, where, "rationale.passage", r.get("passage", ""), "passage")
    cap(problems, where, "rationale.inference", r.get("inference", ""), "inference")
    if not template and r.get("basis") == "inferred" and not r.get("inference"):
        problems.append(f"{where}: basis is 'inferred' but no inference given")
    if not template and r.get("basis") == "stated" and r.get("inference"):
        problems.append(f"{where}: basis is 'stated' but an inference is present")
    for extra in set(r) - {"basis", "passage", "inference"}:
        problems.append(f"{where}: rationale has undeclared field {extra!r}")

    attrs = l.get("attributes", [])
    if len(attrs) > MAX["link_attributes"]:
        problems.append(f"{where}: {len(attrs)} link attributes, cap {MAX['link_attributes']}")
    for a in attrs:
        cap(problems, where, "attribute name", a.get("name", ""), "attr_name")
        cap(problems, where, "attribute value", a.get("value", ""), "attr_value")

    declared = {"id", "members", "label", "polarity", "attribution", "rationale",
                "attributes"}
    for extra in set(l) - declared:
        problems.append(f"{where}: link has undeclared field {extra!r}")


def check_structure(concepts: list[dict], links: list[dict], name: str,
                    problems: list[str], *, include_orphans: bool = True) -> None:
    """Whole-graph rules JSON Schema cannot express.

    ``include_orphans=False`` is used by :func:`validate_graph`, which splits orphans by
    kind — a relational orphan is an ERROR and any other orphan is a WARN — and would
    otherwise report each one twice. The design documents' example checker takes the default,
    so its output is unchanged.
    """
    ids = [c.get("id") for c in concepts]
    for dup in {i for i in ids if ids.count(i) > 1}:
        problems.append(f"{name}: duplicate concept id {dup!r}")
    lids = [l.get("id") for l in links]
    for dup in {i for i in lids if lids.count(i) > 1}:
        problems.append(f"{name}: duplicate link id {dup!r}")

    known = set(ids)
    linked: set[str] = set()
    for l in links:
        for m in l.get("members", []):
            linked.add(m)
            if m not in known:
                problems.append(f"{name}: link {l.get('id')} references unknown concept {m!r}")

    if include_orphans and len(concepts) > 1:
        for orphan in sorted(known - linked):
            problems.append(f"{name}: concept {orphan!r} appears in no link")

    # No cap on concepts or links. `maxItems` was removed from the schema
    # (was 40 / 60) so graph size is measured rather than bounded; re-impose
    # one here and in the schema together, never in only one of them.


def collect_from_markdown(path: Path, problems: list[str]) -> tuple[list[dict], list[dict]]:
    """Pull every concept and link out of a file's fenced JSON blocks."""
    concepts: list[dict] = []
    links: list[dict] = []
    for i, raw in enumerate(JSON_BLOCK.findall(path.read_text(encoding="utf-8")), start=1):
        where = f"{path.name} block {i}"
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            problems.append(f"{where}: not valid JSON -- {exc}")
            continue
        if "graph" in obj:
            concepts.extend(obj["graph"].get("concepts", []))
            links.extend(obj["graph"].get("links", []))
        elif "type" in obj and "properties" in obj:
            continue  # the JSON Schema itself, not an instance
        elif str(obj.get("id", "")).startswith("c"):
            concepts.append(obj)
        elif str(obj.get("id", "")).startswith("l"):
            links.append(obj)
    return concepts, links


# =================================================================================
# The reporter
# =================================================================================

ERROR: Final[str] = "ERROR"
WARN: Final[str] = "WARN"
MEASUREMENT: Final[str] = "MEASUREMENT"

_SEVERITY_ORDER: Final[dict[str, int]] = {ERROR: 0, WARN: 1, MEASUREMENT: 2}


@dataclass(frozen=True)
class Finding:
    """One thing the validator noticed, and how seriously to take it."""

    severity: str
    check: str
    message: str
    #: Which concepts or links the finding is about, for a caller that wants to look.
    ids: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"severity": self.severity, "check": self.check,
                "message": self.message, "ids": list(self.ids)}


@dataclass
class GraphReport:
    """One graph's findings and measurements."""

    key: str
    findings: list[Finding] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)
    #: True when a source document was available, so the grounding and negation checks
    #: actually ran. False means they were skipped, never that they passed.
    grounded: bool = False

    def of(self, severity: str) -> list[Finding]:
        return [f for f in self.findings if f.severity == severity]

    @property
    def n_errors(self) -> int:
        return len(self.of(ERROR))

    @property
    def n_warns(self) -> int:
        return len(self.of(WARN))

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "n_errors": self.n_errors,
            "n_warns": self.n_warns,
            "grounded": self.grounded,
            "findings": [f.to_json() for f in self.findings],
            "measurements": self.measurements,
        }


@dataclass
class StoreReport:
    """Every graph in a store, plus the aggregate distributions."""

    store_path: str
    graphs: list[GraphReport] = field(default_factory=list)
    aggregate: dict[str, Any] = field(default_factory=dict)
    #: Graphs whose source text was not available, so grounding/negation were skipped.
    n_ungrounded: int = 0

    @property
    def n_errors(self) -> int:
        return sum(g.n_errors for g in self.graphs)

    @property
    def n_warns(self) -> int:
        return sum(g.n_warns for g in self.graphs)

    def to_json(self) -> dict[str, Any]:
        return {
            "store_path": self.store_path,
            "n_graphs": len(self.graphs),
            "n_errors": self.n_errors,
            "n_warns": self.n_warns,
            "n_ungrounded": self.n_ungrounded,
            "aggregate": self.aggregate,
            "graphs": [g.to_json() for g in self.graphs],
        }


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------

def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOPWORDS]


def _normalise(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def containment(needle: str, haystack_words: set[str]) -> float:
    """Share of ``needle``'s content words that occur anywhere in the source.

    **This bounds fabrication; it does not detect it.** A passage assembled from words
    that all appear in the source scores 1.0 while saying something the source never
    said. What it catches is the passage built out of material that is not there at all,
    which is the failure mode worth screening for mechanically. `rationale.passage` is
    specified as *"quoted or closely paraphrased"*, so an exact-substring test would
    false-positive on every honest paraphrase and was rejected for that reason.
    """
    words = _content_words(needle)
    if not words:
        return 1.0
    return sum(1 for w in words if w in haystack_words) / len(words)


def ngram_containment(needle: str, haystack: str, n: int = 3) -> float:
    """Share of ``needle``'s word ``n``-grams that occur in ``haystack``.

    Reported beside :func:`containment` as the stricter of the two — a near-verbatim
    quote scores high here, a heavy paraphrase does not — and never flagged on, because
    the schema explicitly permits paraphrase.
    """
    a = _WORD_RE.findall((needle or "").lower())
    b = _WORD_RE.findall((haystack or "").lower())
    if len(a) < n:
        return containment(needle, set(b))
    grams_b = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    grams_a = [tuple(a[i:i + n]) for i in range(len(a) - n + 1)]
    if not grams_a:
        return 1.0
    return sum(1 for g in grams_a if g in grams_b) / len(grams_a)


def components(concept_ids: Sequence[str],
               links: Iterable[Mapping[str, Any]]) -> list[list[str]]:
    """The graph's connected components, largest first, each sorted by numeric id.

    Not just orphans: a coherent document generally yields one
    component, so a second one says the extraction split a subject in two and — unlike a
    bare orphan count — says exactly which concepts went with it.
    """
    parent: dict[str, str] = {cid: cid for cid in concept_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for link in links:
        members = [m for m in (link.get("members") or []) if m in parent]
        if len(members) == 2:
            a, b = find(members[0]), find(members[1])
            if a != b:
                parent[a] = b

    groups: dict[str, list[str]] = {}
    for cid in concept_ids:
        groups.setdefault(find(cid), []).append(cid)

    def numeric(cid: str) -> int:
        m = re.match(r"^c([0-9]+)$", cid)
        return int(m.group(1)) if m else 10 ** 9

    out = [sorted(g, key=numeric) for g in groups.values()]
    out.sort(key=lambda g: (-len(g), numeric(g[0]) if g else 0))
    return out


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_WORD_RE.findall(a.lower())), set(_WORD_RE.findall(b.lower()))
    if not sa or not sb:
        return 1.0 if sa == sb else 0.0
    return len(sa & sb) / len(sa | sb)


def _dist(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": round(ordered[0], 4),
        "p10": round(ordered[max(0, int(0.10 * (len(ordered) - 1)))], 4),
        "median": round(statistics.median(ordered), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "max": round(ordered[-1], 4),
    }


# ---------------------------------------------------------------------------------
# one graph
# ---------------------------------------------------------------------------------

def validate_graph(graph: Mapping[str, Any], *, key: str = "graph",
                   source: str | None = None, slim: bool = False) -> GraphReport:
    """Every check, over one graph. ``source`` enables grounding and negation coverage.

    ``slim`` selects the slim schema, in which links carry no ``rationale`` and no
    ``attributes``. Callers that read a store should derive it from the record's own
    ``tool_schema_sha`` rather than passing a flag by hand — the record knows which schema
    produced it, and a hand-passed flag is one more thing to get wrong.
    """
    report = GraphReport(key=key)
    add = report.findings.append

    concepts = list(graph.get("concepts") or [])
    links = list(graph.get("links") or [])

    # --- ERROR: the structural core, through the shared implementation ---------------
    problems: list[str] = []
    for c in concepts:
        # `include_fragment_aliases=False`: a fragment alias is hygiene, reported
        # below as a WARN. Left on, it would appear once at each severity.
        check_concept(c, f"{key} {c.get('id', '?')}", problems,
                      include_fragment_aliases=False)
    for l in links:
        check_link(l, f"{key} {l.get('id', '?')}", problems, slim=slim)
    check_structure(concepts, links, key, problems, include_orphans=False)
    for message in problems:
        add(Finding(ERROR, "structural", message))

    # --- ERROR: members must be two distinct ids -------------------------------------
    # Not in the shared core, and not in the schema either: `minItems`/`maxItems` of 2
    # permits ["c3", "c3"], and the ascending-order rule reports a self-link as
    # "not in ascending numeric order", which is true but names the wrong defect.
    for l in links:
        members = list(l.get("members") or [])
        if len(members) == 2 and members[0] == members[1]:
            add(Finding(ERROR, "self_link",
                        f"{key} {l.get('id', '?')}: members {members} are the same "
                        f"concept; a link joins two DISTINCT concepts",
                        (str(l.get("id", "")),)))

    # --- connectivity -----------------------------------------------------------------
    ids = [str(c.get("id")) for c in concepts if c.get("id")]
    known = set(ids)
    linked = {m for l in links for m in (l.get("members") or []) if m in known}
    parts = components(ids, links)
    report.measurements["n_components"] = len(parts)
    report.measurements["component_sizes"] = [len(p) for p in parts]
    report.measurements["largest_component_share"] = (
        round(len(parts[0]) / len(ids), 4) if ids and parts else 0.0)

    if len(parts) > 1:
        small = [p for p in parts[1:]]
        add(Finding(
            WARN, "disconnected",
            f"{key}: {len(parts)} connected components, sizes "
            f"{[len(p) for p in parts]}; {len(parts[0])}/{len(ids)} concepts are in the "
            f"largest. A coherent document generally yields one. Outside it: "
            f"{[cid for p in small for cid in p]}",
            tuple(cid for p in small for cid in p)))

    # --- ERROR: a relational concept that links to nothing ---------------------------
    orphans = sorted(known - linked, key=lambda c: int(c[1:]) if c[1:].isdigit() else 0)
    relational_orphans = [c for c in orphans
                          if (next((x for x in concepts if x.get("id") == c), {})
                              .get("kind") in RELATIONAL_KINDS)]
    other_orphans = [c for c in orphans if c not in relational_orphans]
    report.measurements["n_orphans"] = len(orphans)
    report.measurements["n_relational_orphans"] = len(relational_orphans)

    if len(concepts) > 1:
        for cid in relational_orphans:
            kind = next((x.get("kind") for x in concepts if x.get("id") == cid), "?")
            add(Finding(
                ERROR, "relational_orphan",
                f"{key}: concept {cid!r} has kind {kind!r} and appears in no link. "
                f"method / measure / process / condition are RELATIONAL BY DEFINITION — "
                f"a method that measures nothing and a condition that constrains nothing "
                f"are incomplete extractions, so this is always an omission rather than "
                f"a judgement call", (cid,)))
        for cid in other_orphans:
            kind = next((x.get("kind") for x in concepts if x.get("id") == cid), "?")
            add(Finding(
                WARN, "orphan",
                f"{key}: concept {cid!r} ({kind}) appears in no link. Almost always a "
                f"mistake: either the document says how it relates to something and that "
                f"was not recorded, or it should not be a concept", (cid,)))

    # --- WARN: duplicate links --------------------------------------------------------
    by_pair: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for l in links:
        pair = tuple(sorted(str(m) for m in (l.get("members") or [])))
        by_pair.setdefault(pair, []).append(l)
    for pair, group in sorted(by_pair.items()):
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                la, lb = str(a.get("label", "")), str(b.get("label", ""))
                same = _normalise(la) == _normalise(lb)
                near = _jaccard(la, lb) >= DUPLICATE_LABEL_JACCARD
                if same or near:
                    add(Finding(
                        WARN, "duplicate_link",
                        f"{key}: links {a.get('id')} and {b.get('id')} join the same "
                        f"pair {list(pair)} with "
                        f"{'the same' if same else 'a near-identical'} label "
                        f"({la!r} / {lb!r})",
                        (str(a.get("id", "")), str(b.get("id", "")))))

    # --- WARN: duplicate concepts (a merge failure) ----------------------------------
    by_name: dict[str, list[str]] = {}
    alias_owner: dict[str, list[str]] = {}
    for c in concepts:
        by_name.setdefault(_normalise(str(c.get("name", ""))), []).append(
            str(c.get("id")))
        for a in (c.get("aliases") or []):
            alias_owner.setdefault(_normalise(str(a)), []).append(str(c.get("id")))
    for norm, owners in sorted(by_name.items()):
        if norm and len(owners) > 1:
            add(Finding(WARN, "duplicate_concept",
                        f"{key}: concepts {owners} share the name {norm!r} after "
                        f"normalisation — a merge that did not happen",
                        tuple(owners)))
    for norm, owners in sorted(by_name.items()):
        others = [o for o in alias_owner.get(norm, []) if o not in owners]
        if norm and others:
            add(Finding(WARN, "name_is_anothers_alias",
                        f"{key}: {owners}'s name {norm!r} is also listed as an alias on "
                        f"{others} — the same concept twice",
                        tuple(owners + others)))

    # --- WARN: alias hygiene ----------------------------------------------------------
    for c in concepts:
        cid, name = str(c.get("id")), str(c.get("name", ""))
        aliases = [str(a) for a in (c.get("aliases") or [])]
        name_norm = _normalise(name)
        seen: set[str] = set()
        for a in aliases:
            a_norm = _normalise(a)
            if a_norm and (a_norm in name_norm or name_norm in a_norm):
                add(Finding(WARN, "fragment_alias",
                            f"{key} {cid}: alias {a!r} is a fragment of its own name "
                            f"{name!r} — anyone searching for one already finds the "
                            f"other", (cid,)))
            if a_norm in seen:
                add(Finding(WARN, "duplicate_alias",
                            f"{key} {cid}: alias {a!r} is listed twice", (cid,)))
            seen.add(a_norm)

    # --- WARN: the ceilings with no structural backing --------------------------------
    supplementary = [str(c.get("id")) for c in concepts
                     if (c.get("definition") or {}).get("source") == "supplementary"]
    report.measurements["n_supplementary_definitions"] = len(supplementary)
    if len(supplementary) > MAX_SUPPLEMENTARY:
        add(Finding(WARN, "supplementary_over_cap",
                    f"{key}: {len(supplementary)} supplementary definitions, guide is "
                    f"about {MAX_SUPPLEMENTARY}. A cross-field count JSON Schema cannot "
                    f"express, so it is stated in prose — and prose ceilings have been "
                    f"measured to be ignored, so this is expected to fire",
                    tuple(supplementary)))

    long_inferences: list[str] = []
    for l in links:
        inference = str((l.get("rationale") or {}).get("inference") or "")
        if inference and len(inference.split()) > MAX_INFERENCE_WORDS:
            long_inferences.append(str(l.get("id")))
            add(Finding(WARN, "inference_over_word_guide",
                        f"{key} {l.get('id')}: inference is {len(inference.split())} "
                        f"words, guide is under {MAX_INFERENCE_WORDS}. The schema caps "
                        f"CHARACTERS at {MAX['inference']} (~60-70 words), so it permits "
                        f"more than the prompt asks for", (str(l.get("id", "")),)))
    report.measurements["n_inferences_over_word_guide"] = len(long_inferences)

    # --- WARN: assumption marking, and its near misses --------------------------------
    marked, near_miss = [], []
    for c in concepts:
        cid = str(c.get("id"))
        attrs = [a for a in (c.get("attributes") or []) if isinstance(a, Mapping)]
        exact = any(str(a.get("name", "")).strip().lower() == "role"
                    and str(a.get("value", "")).strip().lower() == "assumption"
                    for a in attrs)
        looks = any("assum" in f"{a.get('name','')} {a.get('value','')}".lower()
                    for a in attrs)
        if c.get("kind") == "condition" and exact:
            marked.append(cid)
        elif looks and not exact:
            near_miss.append(cid)
            add(Finding(
                WARN, "assumption_marking_near_miss",
                f"{key} {cid}: an attribute mentions an assumption but is not exactly "
                f"{{'name': 'role', 'value': 'assumption'}} with kind 'condition'. "
                f"`attributes` is an open name/value array, so nothing in the schema "
                f"requires the attribute, spells it, or stops a synonym — the convention "
                f"is prompt-level only", (cid,)))
        elif exact and c.get("kind") != "condition":
            near_miss.append(cid)
            add(Finding(
                WARN, "assumption_marking_near_miss",
                f"{key} {cid}: carries role/assumption but kind is {c.get('kind')!r}, "
                f"not 'condition'. The prompt requires both", (cid,)))
    report.measurements["n_assumptions_marked"] = len(marked)
    report.measurements["n_assumption_marking_near_misses"] = len(near_miss)

    # --- MEASUREMENT: size, density, distributions ------------------------------------
    n, m = len(concepts), len(links)
    report.measurements["n_concepts"] = n
    report.measurements["n_links"] = m
    report.measurements["links_per_concept"] = round(m / n, 4) if n else 0.0
    density = (2 * m / (n * (n - 1))) if n > 1 else 0.0
    report.measurements["density"] = round(density, 4)
    report.measurements["kind_distribution"] = _dist(
        str(c.get("kind")) for c in concepts)
    report.measurements["polarity_distribution"] = _dist(
        str(l.get("polarity")) for l in links)
    report.measurements["attribution_distribution"] = _dist(
        str(l.get("attribution")) for l in links)
    report.measurements["basis_distribution"] = _dist(
        str((l.get("rationale") or {}).get("basis")) for l in links)
    report.measurements["definition_source_distribution"] = _dist(
        str((c.get("definition") or {}).get("source")) for c in concepts
        if c.get("definition"))
    report.measurements["attribute_name_vocabulary"] = _dist(
        str(a.get("name", "")).strip().lower()
        for c in concepts for a in (c.get("attributes") or [])
        if isinstance(a, Mapping))
    report.measurements["link_attribute_name_vocabulary"] = _dist(
        str(a.get("name", "")).strip().lower()
        for l in links for a in (l.get("attributes") or [])
        if isinstance(a, Mapping))

    n_ambiguous = sum(1 for l in links if l.get("polarity") == "ambiguous")
    n_negated = sum(1 for l in links if l.get("polarity") == "negated")
    n_inferred = sum(1 for l in links
                     if (l.get("rationale") or {}).get("basis") == "inferred")
    n_inferred_with = sum(
        1 for l in links
        if (l.get("rationale") or {}).get("basis") == "inferred"
        and str((l.get("rationale") or {}).get("inference") or "").strip())
    report.measurements["n_negated_links"] = n_negated
    report.measurements["ambiguous_share"] = round(n_ambiguous / m, 4) if m else 0.0
    report.measurements["inferred_share"] = round(n_inferred / m, 4) if m else 0.0
    report.measurements["inferred_with_inference_share"] = (
        round(n_inferred_with / n_inferred, 4) if n_inferred else None)

    if m and n_ambiguous / m > AMBIGUOUS_SHARE_WARN:
        add(Finding(WARN, "ambiguous_share_high",
                    f"{key}: {n_ambiguous}/{m} links are `ambiguous` "
                    f"({n_ambiguous / m:.1%}), above {AMBIGUOUS_SHARE_WARN:.0%}. "
                    f"`ambiguous` describes THE DOCUMENT's position; above this it is "
                    f"more likely absorbing model uncertainty"))
    if n >= DENSITY_MIN_CONCEPTS and density >= DENSITY_NEAR_COMPLETE:
        add(Finding(WARN, "near_complete",
                    f"{key}: density {density:.2f} over {n} concepts and {m} links. If "
                    f"everything connects to everything, 'is there a path?' always "
                    f"answers yes and the graph has lost its signal"))
    if n >= DENSITY_MIN_CONCEPTS and (m / n) < LINKS_PER_CONCEPT_SPARSE:
        add(Finding(WARN, "sparse",
                    f"{key}: {m} links over {n} concepts ({m / n:.2f} per concept). A "
                    f"connected graph needs at least {n - 1}"))

    # --- source-dependent checks ------------------------------------------------------
    if source is None:
        report.measurements["grounding"] = None
        report.measurements["negation"] = None
        return report

    report.grounded = True
    source_words = set(_content_words(source))

    passage_scores: list[float] = []
    passage_ngram: list[float] = []
    for l in links:
        passage = str((l.get("rationale") or {}).get("passage") or "")
        if not passage:
            continue
        score = containment(passage, source_words)
        passage_scores.append(score)
        passage_ngram.append(ngram_containment(passage, source))
        if score < GROUNDING_MIN_CONTAINMENT:
            add(Finding(
                WARN, "passage_ungrounded",
                f"{key} {l.get('id')}: only {score:.0%} of the passage's content words "
                f"occur in the source — a candidate fabrication. ⚠️ This BOUNDS "
                f"fabrication, it does not detect it: a passage built from words that "
                f"are all in the source scores 100% while saying something the source "
                f"never said", (str(l.get("id", "")),)))

    name_scores: list[float] = []
    for c in concepts:
        name = str(c.get("name") or "")
        if not name:
            continue
        score = containment(name, source_words)
        name_scores.append(score)
        if score <= GROUNDING_NAME_MIN_CONTAINMENT:
            add(Finding(
                WARN, "concept_name_ungrounded",
                f"{key} {c.get('id')}: no content word of the name {name!r} occurs in "
                f"the source. The prompt asks for the document's own wording",
                (str(c.get("id", "")),)))

    report.measurements["grounding"] = {
        "passage_containment": _stats(passage_scores),
        "passage_3gram_containment": _stats(passage_ngram),
        "concept_name_containment": _stats(name_scores),
        "n_passages_below_threshold": sum(
            1 for s in passage_scores if s < GROUNDING_MIN_CONTAINMENT),
        "threshold": GROUNDING_MIN_CONTAINMENT,
    }

    strong = _STRONG_RE.findall(source)
    weak = _WEAK_RE.findall(source)
    report.measurements["negation"] = {
        "n_strong_cues": len(strong),
        "n_weak_cues": len(weak),
        "n_negated_links": n_negated,
    }
    if strong and n_negated == 0:
        add(Finding(
            WARN, "negation_cues_no_negated_link",
            f"{key}: the source carries {len(strong)} strong negation cue(s) and the "
            f"graph has ZERO `negated` links. Recording stated negatives is the single "
            f"behaviour this condition exists for: a judge that sees no link concludes "
            f"the document is silent and answers not_mentioned, when the document in "
            f"fact denies the relationship outright"))

    return report


# ---------------------------------------------------------------------------------
# a store
# ---------------------------------------------------------------------------------

def validate_store(store_path: Path | str, *,
                   sources: Mapping[str, str] | None = None) -> StoreReport:
    """Validate every graph in a store. ``sources`` maps ``source_sha256`` -> document."""
    from src.graph.schema import slim_graph_schema_sha
    from src.graph.store import GraphStore

    store = GraphStore(store_path).load()
    sources = sources or {}
    report = StoreReport(store_path=str(store_path))
    for record in sorted(store.records(), key=lambda r: (r.example_item_id,
                                                         r.source_sha256)):
        source = sources.get(record.source_sha256)
        if source is None:
            report.n_ungrounded += 1
        # The record says which schema produced it, so the validator reads that
        # rather than being told. A store may honestly hold both kinds.
        report.graphs.append(validate_graph(
            record.graph, key=record.example_item_id or record.source_sha256[:12],
            source=source, slim=(record.tool_schema_sha == slim_graph_schema_sha())))
    report.aggregate = _aggregate(report.graphs, store)
    return report


def _aggregate(graphs: list[GraphReport], store: Any) -> dict[str, Any]:
    """The distributions the graph design says the first pilot exists to produce."""
    if not graphs:
        return {}
    def gather(name: str) -> list[float]:
        return [g.measurements[name] for g in graphs
                if isinstance(g.measurements.get(name), (int, float))]

    kinds: Counter[str] = Counter()
    polarity: Counter[str] = Counter()
    attribution: Counter[str] = Counter()
    basis: Counter[str] = Counter()
    defsource: Counter[str] = Counter()
    attr_names: Counter[str] = Counter()
    link_attr_names: Counter[str] = Counter()
    checks: Counter[str] = Counter()
    for g in graphs:
        kinds.update(g.measurements.get("kind_distribution") or {})
        polarity.update(g.measurements.get("polarity_distribution") or {})
        attribution.update(g.measurements.get("attribution_distribution") or {})
        basis.update(g.measurements.get("basis_distribution") or {})
        defsource.update(g.measurements.get("definition_source_distribution") or {})
        attr_names.update(g.measurements.get("attribute_name_vocabulary") or {})
        link_attr_names.update(g.measurements.get("link_attribute_name_vocabulary") or {})
        for f in g.findings:
            checks[f"{f.severity}:{f.check}"] += 1

    total_links = sum(polarity.values())
    graph_chars = []
    source_chars = []
    try:
        for record in store.records():
            graph_chars.append(len(record.rendered()))
            source_chars.append(record.source_chars)
    except Exception:                                    # noqa: BLE001 — best effort
        pass

    out: dict[str, Any] = {
        "n_graphs": len(graphs),
        "n_errors": sum(g.n_errors for g in graphs),
        "n_warns": sum(g.n_warns for g in graphs),
        "findings_by_check": dict(sorted(checks.items())),
        "concepts": _stats(gather("n_concepts")),
        "links": _stats(gather("n_links")),
        "links_per_concept": _stats(gather("links_per_concept")),
        "density": _stats(gather("density")),
        "n_components": _stats(gather("n_components")),
        "largest_component_share": _stats(gather("largest_component_share")),
        "supplementary_definitions": _stats(gather("n_supplementary_definitions")),
        "kind_distribution": dict(sorted(kinds.items())),
        "polarity_distribution": dict(sorted(polarity.items())),
        "attribution_distribution": dict(sorted(attribution.items())),
        "basis_distribution": dict(sorted(basis.items())),
        "definition_source_distribution": dict(sorted(defsource.items())),
        "attribute_name_vocabulary": dict(attr_names.most_common()),
        "link_attribute_name_vocabulary": dict(link_attr_names.most_common()),
        "ambiguous_share_overall": (round(polarity.get("ambiguous", 0) / total_links, 4)
                                    if total_links else None),
        "negated_share_overall": (round(polarity.get("negated", 0) / total_links, 4)
                                  if total_links else None),
        "inferred_share_overall": (round(basis.get("inferred", 0) / total_links, 4)
                                   if total_links else None),
        "graph_chars": _stats(graph_chars),
        "source_chars": _stats(source_chars),
    }
    if graph_chars and source_chars and len(graph_chars) == len(source_chars):
        ratios = [g / s for g, s in zip(graph_chars, source_chars) if s]
        out["graph_over_source_chars"] = _stats(ratios)
    return out


# ---------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------

def _load_sources(items_path: Path) -> dict[str, str]:
    """``source_sha256`` -> document text, hydrated from the item file."""
    from src.artifacts import read_items
    from src.graph.store import source_sha256
    from src.graph.prompts import GraphPromptError, document_input
    from src.hydrate import hydrate

    out: dict[str, str] = {}
    for item in hydrate(read_items(items_path)):
        try:
            source = document_input(item)
        except GraphPromptError:
            continue
        out[source_sha256(source)] = source.document
    return out


def _print_report(report: StoreReport, *, show: int) -> None:
    print(f"store             : {report.store_path}")
    print(f"graphs            : {len(report.graphs)}")
    print(f"ERRORS            : {report.n_errors}   "
          f"(structural — the graph cannot be trusted)")
    print(f"WARNINGS          : {report.n_warns}   "
          f"(a prose ceiling exceeded, or a suspicious shape)")
    if report.n_ungrounded:
        print(f"⚠️  {report.n_ungrounded} graph(s) had NO source text, so the grounding "
              f"and negation checks were SKIPPED, not passed. Pass --items to run them.")
    agg = report.aggregate
    if agg:
        print("\nMEASUREMENTS (not failures at any value)")
        for name in ("concepts", "links", "links_per_concept", "density",
                     "n_components", "largest_component_share",
                     "supplementary_definitions", "graph_chars", "source_chars",
                     "graph_over_source_chars"):
            row = agg.get(name)
            if row:
                print(f"  {name:26s} " + "  ".join(
                    f"{k}={v}" for k, v in row.items()))
        for name in ("kind_distribution", "polarity_distribution",
                     "attribution_distribution", "basis_distribution",
                     "definition_source_distribution"):
            if agg.get(name):
                print(f"  {name:26s} {agg[name]}")
        for name in ("ambiguous_share_overall", "negated_share_overall",
                     "inferred_share_overall"):
            print(f"  {name:26s} {agg.get(name)}")
        vocab = agg.get("attribute_name_vocabulary") or {}
        if vocab:
            print(f"  {'attribute names (top 15)':26s} "
                  f"{dict(list(vocab.items())[:15])}")
        if agg.get("findings_by_check"):
            print("\nFINDINGS BY CHECK")
            for check, n in agg["findings_by_check"].items():
                print(f"  {n:6d}  {check}")

    shown = 0
    for graph in report.graphs:
        rows = graph.of(ERROR) + graph.of(WARN)
        if not rows:
            continue
        if shown >= show:
            print(f"\n... {len(report.graphs) - shown} more graph(s) not printed "
                  f"(--show N, or --json-out for all)")
            break
        print(f"\n{graph.key}  ({graph.n_errors} error, {graph.n_warns} warn)")
        for finding in rows:
            print(f"  {finding.severity:11s} {finding.check:32s} {finding.message}")
        shown += 1


def main(argv: list[str] | None = None) -> int:
    from src.artifacts import configure_console

    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=None,
                        help="a graphs_*.jsonl store to validate")
    parser.add_argument("--graph", type=Path, default=None,
                        help="a single JSON file holding one graph object "
                             "({\"graph\": {...}} or {\"concepts\": ..., \"links\": ...})")
    parser.add_argument("--items", type=Path, default=None,
                        help="item file used to hydrate SOURCE TEXT, which the grounding "
                             "and negation checks need. Without it they are SKIPPED and "
                             "the report says so — never silently passed.")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--show", type=int, default=20,
                        help="how many graphs' findings to print")
    parser.add_argument("--fail-on", choices=["error", "warn", "never"], default="error",
                        help="⛔ this is a REPORTER, not a gate: it never drops or "
                             "repairs a graph. --fail-on only decides the exit code.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if not args.store and not args.graph:
        parser.error("pass --store or --graph")

    if args.graph:
        raw = json.loads(args.graph.read_text(encoding="utf-8"))
        graph = raw.get("graph", raw)
        report = StoreReport(store_path=str(args.graph))
        report.graphs.append(validate_graph(graph, key=args.graph.stem))
        report.n_ungrounded = 1
        report.aggregate = _aggregate(report.graphs, _EmptyStore())
    else:
        sources: dict[str, str] = {}
        if args.items:
            try:
                sources = _load_sources(args.items)
                print(f"hydrated {len(sources)} distinct source document(s) from "
                      f"{args.items}")
            except Exception as exc:                     # noqa: BLE001 — reported
                print(f"⚠️  could not hydrate {args.items}: {exc}")
                print("    grounding and negation checks will be SKIPPED, not passed")
        else:
            print("⚠️  no --items given: the grounding and negation checks need the "
                  "source text and will be SKIPPED, not passed")
        report = validate_store(args.store, sources=sources)

    _print_report(report, show=args.show)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        print(f"\nwrote {args.json_out}")

    if args.fail_on == "never":
        return 0
    if args.fail_on == "warn":
        return 1 if (report.n_errors or report.n_warns) else 0
    return 1 if report.n_errors else 0


class _EmptyStore:
    """Stands in for a store when a single graph file was validated."""

    def records(self) -> list[Any]:
        return []


if __name__ == "__main__":
    sys.exit(main())
