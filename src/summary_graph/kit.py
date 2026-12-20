"""The summary graph's v2final kit: what the model is shown, and the checks on what it returns.

Ported from the original runners in ``src/summary_graph_runners/`` (``probe_summary_graph.py`` (v1's helpers that v2
reuses), ``probe_summary_graph_v2.py`` and ``run_summary_graph_50.version_kit("v2final")``), so a copy of
this repository can run the configuration on the API routes. Everything the model is shown is
byte-identical to the original runners'; ``tests/test_summary_graph_port.py`` compares the two, and
pins the fingerprints the CLI runs recorded:

    extraction prompt   d556bd8bf703…   the system prompt with the template filled, the user prompt, the
                                        query block, all read from the files named below
    envelope schema     530633beb3fd    the tool's parameters, ``summary_graph_v2_schema.json``
    judges (original)   SGD 5125ed197b6f… · SGO 1a023cace962…   condition A's system prompt, receive
                                        block swapped, a graph-reading block appended
    judges (lenient)    the same on condition AN's prompt with three declared edits; not pinned
                        here, because AN may change by a declared edit and these judges follow it

**The extraction prompt is read from files in ``src/prompts/``** (``summary_graph_v2_*``), copied byte for
byte from the blocks of the v2 design document the prompt was written in: the system prompt with its
``{{SUMMARY_GRAPH_TEMPLATE}}`` slot, the template, the user prompt, the question block, and the graph's
schema block. Editing one of them edits what the model is shown, and so moves the prompt's fingerprint and
every cache key built on it. The schema file sent must be the envelope of the graph block (or that block
itself), or nothing runs.

**One route difference, forced by the API.** On the CLI and OpenRouter routes the
extraction tool's parameters are the tolerant envelope: the graph accepted under ``summary_graph`` or one
other name, with or without one extra ``summary_graph`` layer, beside at most one text entry. It exists
for one reason: the CLI checks an answer against the schema and makes the model write the whole graph
again when the wrapper is wrong, which effort_medium did on 7-16 of 50 graphs. The Anthropic
API's structured output (``output_config.format``, how Sonnet 5.5 and Opus 5.5 answer there: a forced
``tool_choice`` is a 400) cannot carry it: it accepts ``additionalProperties`` only as ``false`` and no
``minProperties`` / ``maxProperties``, and returns a 400 otherwise. So on that one channel the schema sent
is :func:`strict_schema`: the graph in its canonical one-key wrapping, ``{"summary_graph": <graph>}``,
which is the envelope's own second branch and exactly what the prompt asks for ("The tool takes exactly
one parameter, named `summary_graph`"). Nothing about the graph changes (same fields, same choices, same
``required``); only the wrong wrappers become impossible, and constrained decoding is what makes them
impossible rather than a rewrite. :func:`structured_output_problems` checks a schema against the
channel's documented limits before any call. GPT-6 Luna answers through
OpenAI's structured output too (``text.format``, strict) and gets the same strict wrapping; OpenAI's
client then sends each summary's optional ``aliases`` as required-and-nullable (strict mode's rule) and
removes a ``null`` from the reply again. Every other route (the Anthropic forced-tool channel
(``claude-sonnet-5``), OpenRouter, the CLI) sends the envelope unchanged. (The envelope itself could
never be strict on OpenAI: its ``additionalProperties`` is a schema.)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Iterable

from src.client import ClientError, tool_schema_sha
from src.graph.prompts import GraphDocJudgePromptSet, GraphJudgePromptSet
from src.models import ModelSpec
from src.parse import tool_input_of, was_truncated

__all__ = [
    "EXTRACT_CONDITION",
    "EXTRACT_SUFFIX",
    "JUDGE_CONDITIONS",
    "JUDGE_TAG",
    "Kit",
    "KitError",
    "MAX_EMPTY_RETRIES",
    "RECORDED_PROMPT_DOC",
    "RECORDED_SCHEMA",
    "RESULT_KEY",
    "SCHEMA",
    "TOOL_NAME",
    "VERSION",
    "check_graph",
    "envelope_schema",
    "extraction_prompts",
    "generate_graph",
    "graph_part",
    "judge_prompts",
    "load_kit",
    "render_extraction",
    "sha256",
    "strict_schema",
    "structured_output_problems",
    "summary_graph_prefix",
    "unwrap_envelope",
    "uses_structured_output",
]

#: The repository root: this file is ``src/summary_graph/kit.py``.
ROOT: Final[Path] = Path(__file__).resolve().parents[2]
#: The judges' base prompts and user templates (condition A / AN, and the graph conditions' user turns), and
#: the extraction prompt's files.
PROMPTS_DIR: Final[Path] = ROOT / "src" / "prompts"
#: The extraction prompt's files in :data:`PROMPTS_DIR`: the system prompt (with its template slot), the
#: template it is filled with, the user prompt, the question block, and the graph's schema block.
EXTRACT_SYSTEM_FILE: Final[str] = "summary_graph_v2_extract_system.txt"
EXTRACT_TEMPLATE_FILE: Final[str] = "summary_graph_v2_extract_template.txt"
EXTRACT_USER_FILE: Final[str] = "summary_graph_v2_extract_user.txt"
EXTRACT_QUERY_BLOCK_FILE: Final[str] = "summary_graph_v2_extract_query_block.txt"
GRAPH_BLOCK_FILE: Final[str] = "summary_graph_v2_graph_block.json"
#: The schema file sent as the extraction tool's parameters (the tolerant envelope).
SCHEMA: Final[Path] = PROMPTS_DIR / "summary_graph_v2_schema.json"
#: How a run record names the prompt's source and its schema: the extraction prompt's files and the schema file
#: in :data:`PROMPTS_DIR`. Nothing reads these paths.
RECORDED_PROMPT_DOC: Final[str] = "src/prompts/summary_graph_v2_extract_*.txt"
RECORDED_SCHEMA: Final[str] = "src/prompts/summary_graph_v2_schema.json"

#: The version every summary-graph run used: v2 with the tolerant envelope as its schema
#: (the original runners' ``v2final``).
VERSION: Final[str] = "v2final"
#: The tool's one parameter, and the key the graph sits under in the canonical wrapping.
RESULT_KEY: Final[str] = "summary_graph"
TOOL_NAME: Final[str] = "submit_summary_graph_v2"
TOOL_DESCRIPTION: Final[str] = ("Record the parts of the supplied document that bear on the supplied "
                                "statement as a summary graph. Do not decide whether the statement is true.")
#: A graph call that returned no usable graph is evicted and asked again this many times.
MAX_EMPTY_RETRIES: Final[int] = 2
#: The extraction call's cache-key components: its condition, and the suffix on the statement's id.
EXTRACT_CONDITION: Final[str] = "SG2"
EXTRACT_SUFFIX: Final[str] = "#sg2:extract"
#: The judges: ``<item id>#sg2:<graph fingerprint>``, and the condition each is keyed under.
JUDGE_TAG: Final[str] = "sg2"
JUDGE_CONDITIONS: Final[dict[str, str]] = {"SGD": "SGD2", "SGO": "SGO2"}

#: Rule 7 of the v2 prompt. Measured by :func:`check_graph`, never used to reject a graph.
RULE7: Final[dict[str, int]] = {"summaries": 8, "links": 12, "gist": 80, "text": 400, "label": 60}
RULE7_TEXT: Final[tuple[str, str]] = (
    "AT MOST 8 summaries and 12 links",
    "a `gist` about 80 characters, a summary `text` about 400, a `label` about 60")


class KitError(RuntimeError):
    """An extraction prompt file, the schema file or a base prompt is not what the kit is built from."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------
# the schema: the envelope (sent everywhere but structured output) and the strict wrapping
# ---------------------------------------------------------------------------------------
def envelope_schema(graph: dict[str, Any]) -> dict[str, Any]:
    """The schema sent on every route but structured output: ``graph`` accepted however the model wraps it.

    At medium effort the model often sends a complete graph in the wrong wrapper -- wrapped twice, under
    the CLI's ``$PARAMETER_NAME`` placeholder, or as the literal template fill ``{"$PARAMETER_NAME":
    "summary_graph", "$PARAMETER_VALUE": graph}`` -- and a strict schema makes the CLI send it back for a
    full rewrite. So: one entry carries the graph, itself or inside one extra ``summary_graph`` layer; at
    most one other entry, and only text. A mistake inside the graph (a wrong value, an unlisted field) is
    still rejected. Built in code from the document's single graph block, so the graph is written down once.
    """
    wrapped = {"type": "object", "properties": {RESULT_KEY: graph}, "required": [RESULT_KEY],
               "additionalProperties": False}
    return {"type": "object", "properties": {RESULT_KEY: {"anyOf": [graph, wrapped]}},
            "additionalProperties": {"anyOf": [graph, wrapped, {"type": "string"}]},
            "minProperties": 1, "maxProperties": 2}


def strict_schema(graph: dict[str, Any]) -> dict[str, Any]:
    """The graph in its canonical one-key wrapping: the schema sent on the structured-output channel.

    Exactly the envelope's second branch (:func:`envelope_schema`'s ``wrapped``), so every answer valid
    here is valid under the envelope too, and :func:`unwrap_envelope` reads it as ``plain``.
    """
    return {"type": "object", "properties": {RESULT_KEY: graph}, "required": [RESULT_KEY],
            "additionalProperties": False}


def graph_part(schema: dict[str, Any]) -> dict[str, Any]:
    """The graph object's own schema, from a sent schema of any of the three forms (bare graph,
    envelope, strict wrapping)."""
    if RESULT_KEY not in (schema.get("properties") or {}):
        return schema
    top = schema["properties"][RESULT_KEY]
    return top["anyOf"][0] if "anyOf" in top else top


def unwrap_envelope(payload: Any) -> tuple[Any, str]:
    """The graph out of however the model wrapped it, and the name of that wrapping.

    Exactly one entry may carry the graph (itself, or inside one extra ``summary_graph`` layer); any other
    entry may only be text. Anything else is unusable.
    """
    if not isinstance(payload, dict) or not 1 <= len(payload) <= 2:
        return None, "unusable"
    graphs, texts = [], []
    for key, value in payload.items():
        twice = isinstance(value, dict) and set(value) == {RESULT_KEY}
        inner = value[RESULT_KEY] if twice else value
        if isinstance(inner, dict):
            graphs.append((key, inner, twice))
        elif isinstance(value, str):
            texts.append(key)
        else:
            return None, "unusable"
    if len(graphs) != 1:
        return None, "unusable"
    key, graph, twice = graphs[0]
    shape = ("plain" if key == RESULT_KEY else f"key {key!r}") + (" + wrapped twice" if twice else "")
    return graph, shape + (f" + text {texts}" if texts else "")


#: What the Anthropic API's structured output accepts in a schema (its documented limits, read
#: 2026-10-15): anything else (``minProperties``, ``maxProperties``, ``maxItems``, ``minLength``,
#: ``pattern``, ``minimum`` ...) is a 400 before any token is generated.
_STRUCTURED_OUTPUT_KEYWORDS: Final[frozenset[str]] = frozenset({
    "type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "allOf",
    "$ref", "$defs", "definitions", "default", "description", "title", "format", "minItems",
})
_STRUCTURED_OUTPUT_FORMATS: Final[frozenset[str]] = frozenset({
    "date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid",
})
#: The documented complexity limits ("Schema is too complex for compilation" past them).
_STRUCTURED_OUTPUT_MAX_OPTIONAL: Final[int] = 24
_STRUCTURED_OUTPUT_MAX_UNIONS: Final[int] = 16


def structured_output_problems(schema: dict[str, Any]) -> list[str]:
    """Why ``schema`` cannot be sent as ``output_config.format`` on the Anthropic API, or ``[]``.

    The documented limits: every object needs ``additionalProperties: false`` (nothing else is accepted
    there); no numeric, string-length or array-count constraint beyond ``minItems`` 0 or 1; no keyword
    outside the supported set; ``enum`` values scalars only; at most 24 optional properties and 16 union
    parameters in all. Checked before any call, so a schema the channel cannot take stops the run instead
    of turning every statement into a 400.
    """
    problems: list[str] = []
    counts = {"optional": 0, "unions": 0}

    def walk(node: Any, where: str) -> None:
        if not isinstance(node, dict):
            problems.append(f"{where}: not a schema object")
            return
        for key in node:
            if key not in _STRUCTURED_OUTPUT_KEYWORDS:
                problems.append(f"{where}: unsupported keyword {key!r}")
        is_object = node.get("type") == "object" or "properties" in node
        if "additionalProperties" in node and node["additionalProperties"] is not False:
            problems.append(f"{where}: additionalProperties must be false, got "
                            f"{json.dumps(node['additionalProperties'])[:60]}")
        elif is_object and "additionalProperties" not in node:
            problems.append(f"{where}: an object without additionalProperties: false")
        if "minItems" in node and node["minItems"] not in (0, 1):
            problems.append(f"{where}: minItems {node['minItems']} (only 0 or 1)")
        if "format" in node and node["format"] not in _STRUCTURED_OUTPUT_FORMATS:
            problems.append(f"{where}: unsupported format {node['format']!r}")
        if "enum" in node and any(isinstance(v, (dict, list)) for v in node["enum"]):
            problems.append(f"{where}: an enum with complex values")
        if isinstance(node.get("type"), list) or "anyOf" in node:
            counts["unions"] += 1
        properties = node.get("properties") or {}
        required = set(node.get("required") or [])
        counts["optional"] += sum(1 for name in properties if name not in required)
        for name, sub in properties.items():
            walk(sub, f"{where}.{name}")
        if isinstance(node.get("items"), dict):
            walk(node["items"], f"{where}[]")
        for combinator in ("anyOf", "allOf"):
            for i, sub in enumerate(node.get(combinator) or []):
                walk(sub, f"{where}.{combinator}[{i}]")
        for defs in ("$defs", "definitions"):
            for name, sub in (node.get(defs) or {}).items():
                walk(sub, f"{where}.{defs}.{name}")

    walk(schema, "$")
    if counts["optional"] > _STRUCTURED_OUTPUT_MAX_OPTIONAL:
        problems.append(f"{counts['optional']} optional properties > {_STRUCTURED_OUTPUT_MAX_OPTIONAL}")
    if counts["unions"] > _STRUCTURED_OUTPUT_MAX_UNIONS:
        problems.append(f"{counts['unions']} union parameters > {_STRUCTURED_OUTPUT_MAX_UNIONS}")
    return problems


def uses_structured_output(spec: ModelSpec) -> bool:
    """Does this model answer through structured output (no tool sent at all)? The Anthropic API's
    (``output_config.format``) or OpenAI's (``text.format``, strict). The registry refuses
    the channel on any route whose client does not implement it."""
    return spec.answer_channel == "structured_output"


# ---------------------------------------------------------------------------------------
# the extraction prompt, read from its files
# ---------------------------------------------------------------------------------------
def extraction_prompts(prompts_dir: Path = PROMPTS_DIR,
                       schema_file: Path = SCHEMA) -> tuple[str, str, str, str]:
    """(system, user template, query block template, prompt_sha256), from the extraction prompt's files.

    The schema file must be built from the graph's schema block (its envelope, or the block itself), and
    rule 7 must still say what :data:`RULE7` measures, or this refuses.
    """
    def read(name: str) -> str:
        return (prompts_dir / name).read_text(encoding="utf-8")

    doc_graph, sent = json.loads(read(GRAPH_BLOCK_FILE)), json.loads(schema_file.read_text(encoding="utf-8"))
    if sent not in (envelope_schema(doc_graph), doc_graph):
        raise KitError(f"{schema_file.name} is not built from {GRAPH_BLOCK_FILE}")
    template, system = read(EXTRACT_TEMPLATE_FILE), read(EXTRACT_SYSTEM_FILE)
    user, query_block = read(EXTRACT_USER_FILE), read(EXTRACT_QUERY_BLOCK_FILE)
    if system.count("{{SUMMARY_GRAPH_TEMPLATE}}") != 1:
        raise KitError("system prompt has no {{SUMMARY_GRAPH_TEMPLATE}} slot")
    system = system.replace("{{SUMMARY_GRAPH_TEMPLATE}}", template.rstrip("\n"))
    flat = " ".join(system.split())
    for phrase in RULE7_TEXT:
        if phrase not in flat:
            raise KitError(f"rule 7 no longer says {phrase!r}; update RULE7 to match the prompt")
    return system, user, query_block, sha256(f"{system}\x00{user}\x00{query_block}")


def render_extraction(system: str, user: str, query_block: str, *, document: str,
                      claim: str, query: str | None) -> list[dict[str, str]]:
    """The extraction call's messages. ``str.replace``, never ``str.format``: the prompt embeds
    brace-dense JSON. A missing or blank question drops the whole query block."""
    if query is not None and query.strip():
        text = user.replace("{{QUERY_BLOCK}}", query_block.rstrip("\n").replace("{{QUERY}}", query))
    else:
        text = user.replace("{{QUERY_BLOCK}}\n\n", "")
    text = text.replace("{{CLAIM}}", claim).replace("{{DOCUMENT}}", document)
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


#: The document cache. The summary-graph turns that open with the document, and how much of the text after the
#: document still belongs to the shared part: the extraction (``# The document`` ... ``</document>``, then
#: the statement) and the graph + document judge (``SOURCE:`` ..., then the statement's graph). The
#: graph-only judge carries no document.
_DOCUMENT_SPANS: Final[tuple[tuple[str, str, int], ...]] = (
    ("# The document\n\n<document>\n", "\n</document>\n\n", len("\n</document>\n\n")),
    ("SOURCE:\n", "\n\nSOURCE_GRAPH:\n", 2),
)


def summary_graph_prefix(messages: list[dict[str, Any]]) -> str | None:
    """A summary-graph turn's start through its document (the same for every statement about that
    document), or None. Handed to the client as ``cache_prefix``: the Anthropic client marks it for
    the prompt cache, the OpenAI client keys ``prompt_cache_key`` on it; neither sends other text."""
    turns = [m.get("content") for m in messages if m.get("role") != "system"]
    if len(turns) != 1 or not isinstance(turns[0], str):
        return None
    text = turns[0]
    for opener, closer, keep in _DOCUMENT_SPANS:
        end = text.find(closer)
        if text.startswith(opener) and end > len(opener):
            return text[:end + keep]
    return None


# ---------------------------------------------------------------------------------------
# the judges: condition A's (or AN's) prompt with the receive block swapped and a reading block appended
# ---------------------------------------------------------------------------------------
A_RECEIVE: Final[str] = """You will receive:
  SOURCE    — a document.
  QUERY     — the question the candidate responded to. May be absent.
  CANDIDATE — the statement you must judge.
"""

SGD_RECEIVE: Final[str] = """You will receive:
  SOURCE       — the source document, as prose. This is the SOURCE: wherever a
                 verdict below refers to the SOURCE, judge against this text.
  SOURCE_GRAPH — a summary graph of the parts of that same document that bear on
                 the CANDIDATE. It adds nothing the SOURCE does not already
                 contain. It is an aid to reading the SOURCE, never a
                 replacement for it and never an authority over it.
  QUERY        — the question the candidate responded to. May be absent.
  CANDIDATE    — the statement you must judge.
"""

SGO_RECEIVE: Final[str] = """You will receive:
  SOURCE_GRAPH — the source document, supplied as a summary graph of the parts
                 of it that bear on the CANDIDATE, instead of as prose. It IS the
                 SOURCE: wherever a verdict below refers to the SOURCE, judge
                 against this graph. You will not see the original text.
  QUERY        — the question the candidate responded to. May be absent.
  CANDIDATE    — the statement you must judge.
"""

READING_COMMON: Final[str] = """
Reading the SOURCE_GRAPH:
  - It was built by an assistant that was shown the source document together
    with the CANDIDATE and the QUERY, and told to record only what the document
    says that bears on the CANDIDATE, in any direction: what would support it,
    what would contradict it, and what qualifies it. It was forbidden to decide
    the verdict and records none.
  - `summaries` are those parts of the document, each gathered into one node
    with a short `gist`, any `aliases` the document uses for it, and a `text`
    summarizing what the document says about it. The text says, in its own
    wording, who is speaking for each point -- the document itself, a work it
    cites, a person or body it quotes, or a view it reports without saying
    whose -- and what kind of statement each point is: a result, prior work
    cited as background, an untested expectation, an interpretation or caveat,
    or a description of what was done. A CANDIDATE that states as fact what the
    document only reports someone else saying, or reports an expectation as an
    established result, is not saying what the document said.
  - `links` join two summaries. They are undirected, so a link's `label`
    carries the direction in words. `polarity` decides what a link means.
    `asserted` = the document states the relationship holds. `negated` = the
    document states it does NOT hold; that is a stated finding and it is
    grounds for contradicted, never for not_mentioned. `ambiguous` = the
    document raises the relationship and declines to settle it, which is the
    document's position rather than the graph author's confidence.
    `attribution` says what kind of statement the link is: `finding`,
    `background`, `expectation`, `speculation` or `procedure`, as above.
"""

READING_SGD: Final[str] = """  - `basis: stated` means a link can be read directly off the document;
    `basis: inferred` means the graph author combined separate statements. An
    inferred link is the graph author's step, not the document's words, so check
    it against the SOURCE before relying on it.
  - The graph may be incomplete, and its incompleteness means nothing. Silence
    is a property of the SOURCE and of nothing else: before answering
    not_mentioned, satisfy yourself that the SOURCE itself does not carry the
    content, and never infer an absence from the graph.
  - Where the graph and the SOURCE appear to disagree, the SOURCE wins.
"""

READING_SGO: Final[str] = """  - `basis: stated` means a link can be read directly off the document;
    `basis: inferred` means the graph author combined separate statements. An
    inferred link is still about the document, but the step is the graph
    author's, so weigh it as such.
  - The graph was built to hold every part of the document that bears on the
    CANDIDATE, and you will not see the document, so an absence in the graph is
    the SOURCE's silence. If nothing in the graph carries the specific content
    the CANDIDATE asserts, and nothing is incompatible with it, the verdict is
    not_mentioned.
"""

#: The judges on the lenient + list prompt. The base is condition AN's system
#: prompt in place of condition A's, with the same receive blocks and graph-reading guidance,
#: and these three declared edits where the guidance restated the original prompt's strict reading. The
#: original judges are kept unchanged; the runner picks the lenient ones on the final benchmark and its pilot.
LENIENT_READING_EDITS: Final[dict[str, tuple[str, str]]] = {
    # The rule this sentence stood for now lives in the lenient prompt's own guidance
    # ("Match the CANDIDATE to whose point it is", condition_an_system.txt), which these judges carry word for
    # word; here it becomes a pointer, so the rule is stated once
    "common": ("    or a description of what was done. A CANDIDATE that states as fact what the\n"
               "    document only reports someone else saying, or reports an expectation as an\n"
               "    established result, is not saying what the document said.\n",
               "    or a description of what was done. Use who is speaking for each point to\n"
               "    apply the rule above: match the CANDIDATE to whose point it is.\n"),
    "SGD": ("    not_mentioned, satisfy yourself that the SOURCE itself does not carry the\n"
            "    content, and never infer an absence from the graph.\n",
            "    not_mentioned, satisfy yourself that the SOURCE itself gives no evidence\n"
            "    either way on the central claim, and never infer an absence from the graph.\n"),
    "SGO": ("    the SOURCE's silence. If nothing in the graph carries the specific content\n"
            "    the CANDIDATE asserts, and nothing is incompatible with it, the verdict is\n"
            "    not_mentioned.\n",
            "    the SOURCE's silence. If nothing in the graph gives evidence either way on\n"
            "    the central claim, the verdict is not_mentioned.\n"),
}


def _edited(text: str, key: str) -> str:
    old, new = LENIENT_READING_EDITS[key]
    if text.count(old) != 1:
        raise KitError(f"the {key} graph-reading text no longer holds the sentence its lenient edit replaces")
    return text.replace(old, new)


def judge_prompts(lenient: bool = False, *,
                  prompts_dir: Path = PROMPTS_DIR) -> tuple[GraphDocJudgePromptSet, GraphJudgePromptSet]:
    """The two judges' prompt sets: SGD (graph + document) and SGO (graph only).

    Condition A's system prompt (``lenient``: condition AN's) with its receive block swapped and a
    reading block appended: the derivation the concept-graph judges GF and GR use. Refuses unless the
    base prompt's verdicts and guidance survive verbatim.
    """
    base = (prompts_dir / ("condition_an_system.txt" if lenient else "condition_a_system.txt")
            ).read_text(encoding="utf-8")
    if base.count(A_RECEIVE) != 1:
        raise KitError("the base prompt's receive block not found verbatim")
    tail = base.split(A_RECEIVE, 1)[1]
    common, sgd, sgo = READING_COMMON, READING_SGD, READING_SGO
    if lenient:
        common, sgd, sgo = _edited(common, "common"), _edited(sgd, "SGD"), _edited(sgo, "SGO")

    def derive(receive: str, reading: str) -> str:
        text = base.replace(A_RECEIVE, receive) + common + reading
        if tail not in text:
            raise KitError("the base prompt's verdicts and guidance must survive verbatim")
        return text

    return (GraphDocJudgePromptSet(derive(SGD_RECEIVE, sgd),
                                   (prompts_dir / "condition_gf_user.txt").read_text(encoding="utf-8")),
            GraphJudgePromptSet(derive(SGO_RECEIVE, sgo),
                                (prompts_dir / "condition_gr_user.txt").read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------------------
# checks on a returned graph: a reporter, never a repair
# ---------------------------------------------------------------------------------------
VERDICT_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(supports? the (statement|claim)|contradicts? the (statement|claim)|the (statement|claim) is"
    r"|consistent with the (statement|claim)|confirms?|refutes?)\b", re.I)


def _count(values: Iterable[Any]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[str(v)] += 1
    return dict(out)


def sentences(text: str | None) -> int:
    """Approximate: a boundary is . ! or ? followed by space and a capital letter."""
    return len([x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", (text or "").strip()) if x])


def copied_share(texts: list[str], document: str, n: int = 8) -> float:
    """Share of summary words inside a run of >= n consecutive words also in the document."""
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731
    d = tok(document)
    grams = {tuple(d[i:i + n]) for i in range(len(d) - n + 1)}
    covered = total = 0
    for t in texts:
        w = tok(t)
        hit = [False] * len(w)
        for i in range(len(w) - n + 1):
            if tuple(w[i:i + n]) in grams:
                hit[i:i + n] = [True] * n
        covered += sum(hit)
        total += len(w)
    return covered / total if total else 0.0


def check_graph(graph: dict[str, Any], schema: dict[str, Any], document: str) -> dict[str, Any]:
    """A reporter, never a repair. Rule 7 overruns are measurements, not problems."""
    P = graph_part(schema)["properties"]
    SP, LP = P["summaries"]["items"]["properties"], P["links"]["items"]["properties"]
    sums, links = graph.get("summaries") or [], graph.get("links") or []
    problems, overruns = [], []

    def over(where: str, value: Any, limit: int) -> None:
        if isinstance(value, str) and len(value) > limit:
            overruns.append(f"{where}: {len(value)} chars > {limit}")

    for what in ("summaries", "links"):
        n = len(sums if what == "summaries" else links)
        if n > RULE7[what]:
            overruns.append(f"{n} {what} > {RULE7[what]}")
    ids = set()
    for s in sums:
        sid = s.get("id", "?")
        ids.add(sid)
        over(f"{sid}.gist", s.get("gist"), RULE7["gist"])
        if "text" in RULE7:
            over(f"{sid}.text", s.get("text"), RULE7["text"])
        if "sentences" in RULE7 and sentences(s.get("text")) > RULE7["sentences"]:
            overruns.append(f"{sid}.text: {sentences(s.get('text'))} sentences > {RULE7['sentences']}")
        if set(s) - set(SP):
            problems.append(f"{sid}: unexpected keys {sorted(set(s) - set(SP))}")
    for ln in links:
        lid, m = ln.get("id", "?"), ln.get("members") or []
        over(f"{lid}.label", ln.get("label"), RULE7["label"])
        if set(ln) - set(LP):
            problems.append(f"{lid}: unexpected keys {sorted(set(ln) - set(LP))}")
        if len(m) != 2 or m[0] == m[1]:
            problems.append(f"{lid}: members {m}")
        problems += [f"{lid}: dangling member {x}" for x in m if x not in ids]
    texts = [(s.get("id"), s.get("gist", "")) for s in sums] + \
            [(s.get("id"), s.get("text", "")) for s in sums] + \
            [(ln.get("id"), ln.get("label", "")) for ln in links]
    words = sum(len((s.get("text") or "").split()) for s in sums)
    return {
        "n_summaries": len(sums), "n_links": len(links), "text_words": words,
        "text_chars": [len(s.get("text") or "") for s in sums],
        "text_sentences": [sentences(s.get("text")) for s in sums],
        "copied_share": round(copied_share([s.get("text") or "" for s in sums], document), 3),
        "polarity": dict(sorted(_count(ln.get("polarity") for ln in links).items())),
        "link_attribution": dict(sorted(_count(ln.get("attribution") for ln in links).items())),
        "link_basis": dict(sorted(_count((ln.get("rationale") or {}).get("basis") for ln in links).items())),
        "verdict_word_hits": [f"{w}: {m.group(0)!r}" for w, t in texts
                              for m in [VERDICT_WORDS.search(t or "")] if m],
        "problems": problems, "rule7_overruns": overruns,
    }


# ---------------------------------------------------------------------------------------
# the kit, and the extraction call
# ---------------------------------------------------------------------------------------
def _tool(parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION,
                                             "parameters": parameters}}


@dataclass(frozen=True)
class Kit:
    """Everything one summary-graph run shows the model, for one judge prompt (original or lenient).

    ``schema`` is the schema file (the envelope): what :func:`check_graph` reads and what every route but
    structured output sends. ``tool`` carries it; ``strict_tool`` carries :func:`strict_schema` instead.
    Send :meth:`tool_for`, never pick one by hand.
    """

    schema: dict[str, Any]
    tool: dict[str, Any]
    strict_tool: dict[str, Any]
    #: (system, user template, query block template, prompt_sha256)
    prompts: tuple[str, str, str, str]
    sgd: GraphDocJudgePromptSet
    sgo: GraphJudgePromptSet
    #: "lenient" or "original"
    judge_prompt: str
    judge_tag: str = JUDGE_TAG
    cond: tuple[str, str] = field(default=(JUDGE_CONDITIONS["SGD"], JUDGE_CONDITIONS["SGO"]))

    def tool_for(self, spec: ModelSpec) -> dict[str, Any]:
        """The extraction tool to send on ``spec``'s route: the strict wrapping on structured output, the
        envelope everywhere else (see the module docstring for why)."""
        return self.strict_tool if uses_structured_output(spec) else self.tool

    def schema_sha12(self, spec: ModelSpec) -> str:
        """The client's own fingerprint of the schema ``spec``'s route is sent: what every extraction
        cache entry records as ``tool_schema_sha`` and the report asserts."""
        return tool_schema_sha(self.tool_for(spec))

    def check(self, graph: dict[str, Any], document: str) -> dict[str, Any]:
        return check_graph(graph, self.schema, document)


def load_kit(lenient: bool = False, *, schema_file: Path = SCHEMA, prompts_dir: Path = PROMPTS_DIR) -> Kit:
    """The v2final kit, read from the extraction prompt's files, the schema file and the judges' base prompts.

    Refuses (:class:`KitError`) when the strict wrapping would not pass the structured-output limits, so a
    schema edit that breaks the API channel stops before a run rather than on its first call.
    """
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    prompts = extraction_prompts(prompts_dir, schema_file)
    sgd, sgo = judge_prompts(lenient, prompts_dir=prompts_dir)
    strict = strict_schema(graph_part(schema))
    problems = structured_output_problems(strict)
    if problems:
        raise KitError(f"the strict wrapping of {schema_file.name} cannot be sent as structured output: "
                       f"{problems[:5]}")
    return Kit(schema=schema, tool=_tool(schema), strict_tool=_tool(strict), prompts=prompts,
               sgd=sgd, sgo=sgo, judge_prompt="lenient" if lenient else "original")


def generate_graph(client: Any, sub: Any, tool: dict[str, Any], prompts: tuple[str, str, str, str],
                   item: dict[str, Any], *, say: Any = print) -> tuple[dict[str, Any], Any, str]:
    """One statement's graph: ``(graph, CallResult, wrapping)``. The original runners' ``generate_tolerant``.

    The call carries the arm's own payloads (``SubCondition.call_kwargs``) and ``tool``. An answer that is
    truncated, or holds no graph with summaries in any wrapping, is evicted and asked again, up to
    :data:`MAX_EMPTY_RETRIES` times; then :class:`ClientError` ("no usable summary graph"): a failure,
    never an empty graph.
    """
    system, user, qb, psha = prompts
    messages = render_extraction(system, user, qb, document=item["evidence"],
                                 claim=item["candidate"], query=item.get("query"))
    shared = dict(item_id=f"{item['item_id']}{EXTRACT_SUFFIX}", prompt_condition=EXTRACT_CONDITION,
                  sub_condition=sub.name, prompt_sha256=psha,
                  system_prefix=sub.system_prefix, tool_choice=sub.tool_choice)
    kwargs = {**shared, "messages": messages, "max_tokens": sub.max_tokens,
              "reasoning": sub.reasoning, "omit_reasoning": sub.reasoning is None,
              "extra_body": sub.extra_body or None, "tool": tool, **sub.call_kwargs()}
    for attempt in range(MAX_EMPTY_RETRIES + 1):
        result = client.call(**kwargs)
        payload, _ = tool_input_of(result.body, client.spec.response_tool_name(tool))
        graph, shape = unwrap_envelope(payload)
        if not was_truncated(result.body) and isinstance(graph, dict) and graph.get("summaries"):
            return graph, result, shape
        say(f"    no usable graph (attempt {attempt + 1}) -- evicting and re-calling", flush=True)
        client.evict(**shared, tool=tool)
    raise ClientError(f"{item['item_id']}: no usable summary graph after "
                      f"{MAX_EMPTY_RETRIES} retries -- a failure, never an empty graph")
