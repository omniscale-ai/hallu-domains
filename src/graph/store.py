"""The graph store: content-addressed, append-only, and keyed on the generator too.

**A graph is source-derived text.** A graph over a TRIVIA+ article is a derivative of a
CC BY-NC-ND work exactly as a reasoning chain, an extracted triplet, an audit record and a
brief are — and a graph is a strong case, since its stated purpose is to carry everything
the document establishes. The store is gitignored by the ``graphs_`` filename prefix, so the protection travels with the file wherever
``--out`` puts it, and committed prediction rows and reports carry counts, character
lengths and digests only.

**The key carries the generator.** The brief store keys on
``(kind, source_sha256, prompt_sha256)`` and *records* ``model_key``/``sub_condition``
without keying on them, so pointing a differently configured run at an existing store
silently serves the previous generator's output. This store does not repeat that. So the
address here is

    (source_sha256, prompt_sha256, model_key, sub_condition, tool_schema_sha)

``tool_schema_sha`` is in the key for a reason the briefs did not have: the graph
arrives through a **tool schema**, and on the ``claude-code-cli`` route reshaping that
schema already re-addresses the response cache entry (``KEYS_ON_TOOL_SCHEMA = True``).
Without it in the store key, a store written under an older schema would keep
being served to a run sending a newer one — a graph built to different rules, indexed as
though it were the current one.

**Deduplication is free and needs no index.** A graph is a function of one document, so
the store is content-addressed on that text and the item → graph mapping is *derived*
(:func:`store_key`) rather than recorded. There is no index file to drift, and a resumed
generation recomputes the same addresses.

**Append-only, so a killed generation resumes for nothing.** Re-invoking reads back
every finished graph and calls only for the rest, exactly as ``predictions_*.jsonl`` and
the brief store do. A later row for the same address wins on read, so a deliberate
regeneration can be appended without rewriting history and the superseded row survives as
a record of what was there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

from src.graph.prompts import DocumentInput, GraphPromptError

logger = logging.getLogger(__name__)

__all__ = [
    "GRAPHS_PREFIX",
    "GraphRecord",
    "GraphStore",
    "GraphStoreError",
    "GraphView",
    "canonical_graph_json",
    "extract_cache_item_id",
    "graph_fingerprint",
    "graph_view",
    "LEAN_CONCEPT_FIELD_ORDER",
    "PROJECTIONS",
    "SLIM_CONCEPT_FIELD_ORDER",
    "SLIM_LINK_FIELD_ORDER",
    "is_assumption_attribute",
    "prediction_extras",
    "score_cache_item_id",
    "store_filename",
    "store_key",
    "unpaired_items",
]

#: The gitignored filename prefix, exactly as ``reasoning_``, ``claims_``,
#: ``rationales_`` and ``briefs_`` are, and load-bearing for the
#: same reason: a store may be written next to a run's tables, which is a *committable*
#: directory, so the protection has to travel with the filename rather than the folder.
GRAPHS_PREFIX: Final[str] = "graphs_"

#: The field order a stored graph is rendered in — the schema's own order, which is
#: also the template's. Deterministic (so the rendered block, and therefore the cache-key
#: fingerprint, is stable whatever order the model emitted) and readable (which
#: ``sort_keys=True`` is not: it would put ``attributes`` and ``definition`` ahead of
#: ``id`` and ``name``). Keys not listed are appended in sorted order rather than
#: dropped, so a schema addition degrades to "rendered last", never to "silently gone".
CONCEPT_FIELD_ORDER: Final[tuple[str, ...]] = (
    "id", "name", "aliases", "kind", "attributes", "definition")

#: Condition ``GD``'s concept projection: everything a link needs in order to
#: name its endpoints, and nothing else. ``attributes`` and ``definition`` are dropped —
#: the two fields that carry the document's *content* about a concept rather than its
#: identity — because ``GD`` restores the document itself alongside the graph, so that
#: content is present in its original form and the graph need not restate it.
#:
#: **A strict whitelist, unlike :data:`CONCEPT_FIELD_ORDER`.** The full renderer
#: appends unlisted keys rather than dropping them, so a schema addition degrades to
#: "rendered last". Here the same behaviour would be a leak: a new content field would
#: quietly re-enter the lean view and the arm would stop being lean without anything
#: failing. Adding a field to the schema must be a deliberate decision about this tuple.
LEAN_CONCEPT_FIELD_ORDER: Final[tuple[str, ...]] = ("id", "name", "aliases", "kind")

#: Condition ``GS``'s concept projection: ``lean`` plus ``attributes``, but
#: only the attributes that say the concept is an assumption. Everything else a
#: concept's attributes carry — magnitudes, regions, time periods, and the ``from
#: chunk`` bookkeeping a chunked graph adds — is content the document states in its own
#: words, and ``GS`` is shown the document.
SLIM_CONCEPT_FIELD_ORDER: Final[tuple[str, ...]] = (
    "id", "name", "aliases", "kind", "attributes")

#: Condition ``GS``'s link projection: the relationship and its epistemic
#: status, without ``rationale`` or the link's own ``attributes``.
#: ``rationale`` is 28.5% of a graph (measured) and is the single biggest
#: thing that can be removed. Dropping it is only defensible because the document is
#: shown: ``rationale.passage`` is a quotation from the document, so the judge can
#: still reach every passage — it just has to find it. On an arm with no document this
#: projection would delete the evidence for every link and leave bare assertions.
SLIM_LINK_FIELD_ORDER: Final[tuple[str, ...]] = (
    "id", "members", "label", "polarity", "attribution")

#: The three views a stored graph can be rendered in. ``full`` is what ``GR`` has
#: always sent and is the default everywhere.
PROJECTIONS: Final[tuple[str, ...]] = ("full", "lean", "slim")

#: **A deliberately loose match.** Of 38 real ``role`` values measured, only 3 said
#: ``assumption`` outright and the rest were free text meaning the same thing — which is
#: exactly why the stitch pass declines to derive an ``is_assumption`` boolean. This is
#: not that boolean: it is a rendering filter, so a miss costs a few
#: characters rather than a wrong label, and matching the wording rather than one exact
#: string is the safer error. Measured on the 11-graph set: 6 of 732 attributes match,
#: all of them ``role: assumption``, with no false positive.
#: Do not add ``posit`` to this pattern — it matches inside ``composition`` and
#: ``position``, which is how a first attempt kept 15 attributes instead of 6.
_ASSUMPTION_RE: Final[re.Pattern[str]] = re.compile(
    r"assum|presuppos|stipulat|taken as given|for the purposes of", re.I)


def is_assumption_attribute(attribute: Mapping[str, Any]) -> bool:
    """Whether an attribute says its concept is an assumption. See :data:`_ASSUMPTION_RE`."""
    if not isinstance(attribute, Mapping):
        return False
    return bool(_ASSUMPTION_RE.search(
        f"{attribute.get('name', '')} {attribute.get('value', '')}"))
LINK_FIELD_ORDER: Final[tuple[str, ...]] = (
    "id", "members", "label", "polarity", "attribution", "rationale", "attributes")
RATIONALE_FIELD_ORDER: Final[tuple[str, ...]] = ("basis", "passage", "inference")
ATTRIBUTE_FIELD_ORDER: Final[tuple[str, ...]] = ("name", "value")
DEFINITION_FIELD_ORDER: Final[tuple[str, ...]] = ("text", "source")


class GraphStoreError(RuntimeError):
    """A graph store is missing, malformed, or inconsistent with what is being asked."""


# ---------------------------------------------------------------------------------
# addressing
# ---------------------------------------------------------------------------------

def store_key(source: DocumentInput, *, prompt_sha256: str, model_key: str,
              sub_condition: str, tool_schema_sha: str) -> tuple[str, str, str, str, str]:
    """The full address of one graph.

    Five components, and every one of them changes what the graph is:

    ``source_sha256``    the document it was built from — the content address proper
    ``prompt_sha256``    the instructions it was built under
    ``model_key``        which model built it
    ``sub_condition``    at what effort
    ``tool_schema_sha``  under which schema shape

    The last three are what the brief store leaves out. See the module docstring.
    """
    if not isinstance(source, DocumentInput):
        raise GraphStoreError(
            f"cannot address a {type(source).__name__}; the store is keyed on the "
            f"DOCUMENT, and DocumentInput is the only thing that carries one"
        )
    return (source_sha256(source), prompt_sha256, model_key, sub_condition,
            tool_schema_sha)


def source_sha256(source: DocumentInput) -> str:
    """The digest of exactly the text the graph was built from."""
    return hashlib.sha256(source.document.encode("utf-8")).hexdigest()


def extract_cache_item_id(item_id: str) -> str:
    """The response cache key's ``item_id`` component for one graph-extraction call.

    Composes inside ``item_id`` exactly as RefChecker's stages do (``#extract``), the
    critic does (``#ac:<hash>``) and brief generation does (``#brief:<kind>``), so
    ``client.cache_key`` is not modified and not one pre-existing key moves.

    The **item id**, not the text hash. Two items sharing a document still make two
    distinct cache addresses, and that is correct: the cache answers *"has this request
    been made"*, the store answers *"has this text been graphed"*. Deduplication happens
    above the client, by not issuing the second call at all.
    """
    return f"{item_id}#graph:extract"


def score_cache_item_id(item_id: str, fingerprint: str) -> str:
    """The response cache key's ``item_id`` component for one ``GR`` **judgement** call."""
    return f"{item_id}#gr:{fingerprint}"


def graph_fingerprint(rendered: str) -> str:
    """A 12-hex digest of exactly what the graph contributes to the judgement prompt.

    **This is what stops a re-generation from serving stale verdicts.** The cache key has no
    component for "another artifact's output", so without this a ``GR`` run against a
    *regenerated* store would hand back verdicts written about different graphs, which
    would look exactly like the arm being reassuringly stable. Same
    mechanism, same reason and the same 12 hex digits as
    :func:`src.critic.first_pass_fingerprint` and :func:`src.briefs.brief_fingerprint`.

    Digests the rendered block rather than the stored row, because the block is what the
    model actually sees: a change to a field the judge is not shown must not cost a
    re-run, and a change to one it is shown must.
    """
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]


def store_filename(items_path: Path | str, model_key: str, sub_condition: str) -> str:
    """The conventional store name: ``graphs_<items stem>_<model>_<arm>.jsonl``.

    The prompt and schema hashes are deliberately **not** in the filename and are
    per-row instead, so a revision to either can be appended to an existing store without
    orphaning what is already in it — :meth:`GraphStore.get` matches on the full
    five-part address exactly. The model and the arm are in the filename as well as in
    the key, purely as a convenience: two differently configured generations can share one
    file safely, but keeping them apart makes a store's provenance readable at a glance.
    """
    stem = Path(items_path).stem
    return f"{GRAPHS_PREFIX}{_slug(stem)}_{_slug(model_key)}_{_slug(sub_condition)}.jsonl"


def _slug(s: str) -> str:
    out = re.sub(r"[^0-9a-zA-Z_.-]+", "_", s.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


# ---------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------

def _ordered(obj: Mapping[str, Any], order: tuple[str, ...]) -> dict[str, Any]:
    """``obj`` with ``order``'s keys first, in that order, then anything else sorted."""
    out = {k: obj[k] for k in order if k in obj}
    out.update({k: obj[k] for k in sorted(obj) if k not in out})
    return out


def canonical_graph(graph: Mapping[str, Any], *,
                    projection: str = "full") -> dict[str, Any]:
    """One graph with every object's fields in the schema's own order.

    Deterministic and readable — see :data:`CONCEPT_FIELD_ORDER`. Determinism is not
    cosmetic here: the rendered block is what :func:`graph_fingerprint` digests, and that
    fingerprint is in the response cache key, so a rendering that depended on ``dict`` insertion
    order would re-address every judgement whenever a store was rewritten.

    Three views, and the stored graph is never modified by any of them — this is taken
    at render time, so one store serves every arm and no graph is re-extracted or
    re-addressed:

    ``full``
        every stored field. What condition ``GR`` has always sent.
    ``lean``
        condition ``GD``: concepts keep :data:`LEAN_CONCEPT_FIELD_ORDER`,
        links untouched.
    ``slim``
        condition ``GS``: concepts keep :data:`SLIM_CONCEPT_FIELD_ORDER` with
        ``attributes`` filtered to assumption markers alone, and links keep
        :data:`SLIM_LINK_FIELD_ORDER` — no ``rationale``, no link ``attributes``.
    """
    if projection not in PROJECTIONS:
        raise ValueError(
            f"unknown graph projection {projection!r}; expected one of "
            f"{PROJECTIONS}")
    lean = projection in ("lean", "slim")
    slim = projection == "slim"
    concept_order = (SLIM_CONCEPT_FIELD_ORDER if slim else
                     LEAN_CONCEPT_FIELD_ORDER if lean else CONCEPT_FIELD_ORDER)
    concepts = []
    for c in graph.get("concepts") or []:
        if lean:
            # Whitelist, not "order then append the rest" — see the tuple's note.
            row = {k: c[k] for k in concept_order if k in c}
            if slim:
                kept = [a for a in (row.get("attributes") or [])
                        if is_assumption_attribute(a)]
                # An empty list is dropped, not rendered: `"attributes": []` on
                # every concept would cost more than the six real ones save.
                if kept:
                    row["attributes"] = [_ordered(a, ATTRIBUTE_FIELD_ORDER)
                                          for a in kept]
                else:
                    row.pop("attributes", None)
            concepts.append(row)
            continue
        row = _ordered(c, concept_order)
        if isinstance(row.get("attributes"), list):
            row["attributes"] = [_ordered(a, ATTRIBUTE_FIELD_ORDER)
                                 if isinstance(a, Mapping) else a
                                 for a in row["attributes"]]
        if isinstance(row.get("definition"), Mapping):
            row["definition"] = _ordered(row["definition"], DEFINITION_FIELD_ORDER)
        concepts.append(row)
    links = []
    for l in graph.get("links") or []:
        if slim:
            # Whitelist again — a future link field must not drift back in silently.
            links.append({k: l[k] for k in SLIM_LINK_FIELD_ORDER if k in l})
            continue
        row = _ordered(l, LINK_FIELD_ORDER)
        if isinstance(row.get("rationale"), Mapping):
            row["rationale"] = _ordered(row["rationale"], RATIONALE_FIELD_ORDER)
        if isinstance(row.get("attributes"), list):
            row["attributes"] = [_ordered(a, ATTRIBUTE_FIELD_ORDER)
                                 if isinstance(a, Mapping) else a
                                 for a in row["attributes"]]
        links.append(row)
    out = {"concepts": concepts, "links": links}
    out.update({k: graph[k] for k in sorted(graph) if k not in out})
    return out


def canonical_graph_json(graph: Mapping[str, Any], *,
                         projection: str = "full") -> str:
    """The exact text a graph contributes to the judge's prompt."""
    return json.dumps(canonical_graph(graph, projection=projection),
                      indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------------
# the record and the store
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphRecord:
    """One graph, as it sits on disk.

    ``graph`` is source-derived text and this record is written only to the gitignored
    ``graphs_*.jsonl`` store. ``source_sha256`` is a digest, never the text.
    """

    source_sha256: str
    prompt_sha256: str
    model_key: str
    sub_condition: str
    tool_schema_sha: str
    graph: dict[str, Any]
    source_chars: int
    benchmark: str
    run_id: str
    example_item_id: str
    #: What this one graph cost, so the arm's generation bill is attributable per graph
    #: rather than only per run. ``None`` on a row written before these fields existed.
    #: A graph served from cache carries the tokens of the call that originally
    #: produced it — the distinction ``cli_usage`` draws between ``fresh`` and
    #: ``total_including_cached``, and the reason both buckets exist.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    #: How this graph was built — ``"whole"`` (one call over the whole document),
    #: ``"chunked"`` (stitched together from fragments) or ``"chunked+stitched"``
    #: (chunked, then given its cross-chunk links by the stitch pass).
    #: A per-record marker rather than a filename convention, because a chunked graph
    #: sits at the document's own address and is otherwise indistinguishable from one
    #: read whole — and the difference is load-bearing: no link in a purely ``chunked``
    #: graph can span a chunk boundary. Defaults to ``"whole"`` so every record written
    #: before this field existed reads correctly.
    provenance: str = "whole"
    #: How many chunks it was built from. ``None`` when ``provenance == "whole"``.
    n_chunks: int | None = None

    @property
    def address(self) -> tuple[str, str, str, str, str]:
        return (self.source_sha256, self.prompt_sha256, self.model_key,
                self.sub_condition, self.tool_schema_sha)

    @property
    def n_concepts(self) -> int:
        return len(self.graph.get("concepts") or [])

    @property
    def n_links(self) -> int:
        return len(self.graph.get("links") or [])

    def rendered(self, *, projection: str = "full") -> str:
        """This graph as the judge sees it. See :func:`canonical_graph`."""
        return canonical_graph_json(self.graph, projection=projection)

    def to_json(self) -> dict[str, Any]:
        rendered = self.rendered()
        return {
            "source_sha256": self.source_sha256,
            "prompt_sha256": self.prompt_sha256,
            "model_key": self.model_key,
            "sub_condition": self.sub_condition,
            "tool_schema_sha": self.tool_schema_sha,
            "graph": self.graph,
            "n_concepts": self.n_concepts,
            "n_links": self.n_links,
            "graph_chars": len(rendered),
            "source_chars": self.source_chars,
            "benchmark": self.benchmark,
            "run_id": self.run_id,
            "example_item_id": self.example_item_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "provenance": self.provenance,
            "n_chunks": self.n_chunks,
        }

    @classmethod
    def from_json(cls, row: Mapping[str, Any]) -> "GraphRecord":
        try:
            graph = row["graph"]
            if not isinstance(graph, dict):
                raise GraphStoreError(
                    f"graph store row for {row.get('source_sha256')!r} carries a "
                    f"{type(graph).__name__}, not an object")
            return cls(
                source_sha256=str(row["source_sha256"]),
                prompt_sha256=str(row["prompt_sha256"]),
                model_key=str(row["model_key"]),
                sub_condition=str(row["sub_condition"]),
                tool_schema_sha=str(row["tool_schema_sha"]),
                graph=graph,
                source_chars=int(row.get("source_chars") or 0),
                benchmark=str(row.get("benchmark") or ""),
                run_id=str(row.get("run_id") or ""),
                example_item_id=str(row.get("example_item_id") or ""),
                prompt_tokens=row.get("prompt_tokens"),
                completion_tokens=row.get("completion_tokens"),
                # Defaults keep every older row readable: a record written before
                # chunking existed was read whole, so "whole" is the correct reading.
                provenance=str(row.get("provenance") or "whole"),
                n_chunks=row.get("n_chunks"),
            )
        except KeyError as exc:
            raise GraphStoreError(f"graph store row missing {exc}") from None


class GraphStore:
    """A content-addressed, append-only JSONL store of graphs."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.name.startswith(GRAPHS_PREFIX):
            raise GraphStoreError(
                f"a graph store is named {GRAPHS_PREFIX}*.jsonl, got "
                f"{self.path.name!r}. The PREFIX is what .gitignore matches — a graph is "
                f"source-derived text and a graph over a TRIVIA+ article is a derivative "
                f"of a CC BY-NC-ND work. Renaming it silently removes "
                f"the only thing standing between the store and a licence breach."
            )
        self._rows: dict[tuple[str, str, str, str, str], GraphRecord] = {}
        self._loaded = False

    # -- reading -------------------------------------------------------------------
    def load(self) -> "GraphStore":
        """Read the store from disk. A missing file is an empty store, not an error."""
        self._rows.clear()
        self._loaded = True
        if not self.path.exists():
            return self
        n = 0
        with open(self.path, encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise GraphStoreError(
                        f"{self.path}:{lineno} is not valid JSON: {exc}") from exc
                record = GraphRecord.from_json(row)
                self._rows[record.address] = record
                n += 1
        logger.info("loaded %d graph row(s) from %s (%d distinct addresses)",
                    n, self.path, len(self._rows))
        return self

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise GraphStoreError(f"{self.path} was never loaded; call .load() first")

    def get(self, source: DocumentInput, *, prompt_sha256: str, model_key: str,
            sub_condition: str, tool_schema_sha: str) -> GraphRecord | None:
        self._require_loaded()
        return self._rows.get(store_key(
            source, prompt_sha256=prompt_sha256, model_key=model_key,
            sub_condition=sub_condition, tool_schema_sha=tool_schema_sha))

    def has(self, source: DocumentInput, **address: str) -> bool:
        return self.get(source, **address) is not None

    def __len__(self) -> int:
        self._require_loaded()
        return len(self._rows)

    def records(self) -> list[GraphRecord]:
        self._require_loaded()
        return list(self._rows.values())

    def generators(self) -> dict[str, int]:
        """How many graphs each ``model_key/sub_condition`` produced.

        A store can hold more than one generator's work — the address keeps them
        apart. This is how you find out that it does, which the brief store cannot tell
        you at all.
        """
        self._require_loaded()
        out: dict[str, int] = {}
        for record in self._rows.values():
            label = f"{record.model_key}/{record.sub_condition}"
            out[label] = out.get(label, 0) + 1
        return dict(sorted(out.items()))

    # -- writing -------------------------------------------------------------------
    def append(self, record: GraphRecord) -> None:
        """Append one graph, immediately, so a killed generation loses nothing."""
        self._require_loaded()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_json(), ensure_ascii=False,
                                    sort_keys=True) + "\n")
        self._rows[record.address] = record


# ---------------------------------------------------------------------------------
# the judgement side
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphView:
    """One item's graph, and the only channel from the store to the judge's prompt.

    It carries no gold label, no verdict and no metric — there is nothing for a
    projection test to have to exclude, because nothing of that kind was ever put in.
    """

    item_id: str
    rendered: str
    source_sha256: str
    n_concepts: int
    n_links: int

    @property
    def present(self) -> bool:
        return bool(self.rendered)

    @property
    def fingerprint(self) -> str:
        return graph_fingerprint(self.rendered)


def graph_view(item: Mapping[str, Any], store: GraphStore, *, prompt_sha256: str,
               model_key: str, sub_condition: str, tool_schema_sha: str,
               projection: str = "full") -> GraphView:
    """Resolve one hydrated item's graph out of the store.

    ``projection`` selects the view (see :func:`canonical_graph`). It changes only what
    is rendered, never the address — one stored graph serves every arm, so nothing is
    re-extracted. It does change :attr:`GraphView.fingerprint`, which digests the
    rendered block, and that is what keeps any one arm's verdicts from being served to
    another's request.
    """
    from src.graph.prompts import document_input

    source = document_input(item)
    record = store.get(source, prompt_sha256=prompt_sha256, model_key=model_key,
                       sub_condition=sub_condition, tool_schema_sha=tool_schema_sha)
    return GraphView(
        item_id=str(item["item_id"]),
        rendered=(record.rendered(projection=projection) if record else ""),
        source_sha256=source_sha256(source),
        n_concepts=(record.n_concepts if record else 0),
        n_links=(record.n_links if record else 0),
    )


def unpaired_items(items: Iterable[Mapping[str, Any]], store: GraphStore,
                   **address: str) -> list[str]:
    """Item ids with no graph, so a run can refuse before it calls.

    A graph arm scored on a half-graphed item set is not a graph arm: the items with
    no graph would fall back to nothing at all, and the predictions file would be
    indistinguishable from a complete one.
    """
    missing: list[str] = []
    for item in items:
        try:
            view = graph_view(item, store, **address)
        except GraphPromptError:
            missing.append(str(item.get("item_id")))
            continue
        if not view.present:
            missing.append(str(item["item_id"]))
    return missing


def prediction_extras(view: GraphView, *, store_path: Path | str,
                      prompt_sha256: str, tool_schema_sha: str) -> dict[str, Any]:
    """Condition ``GR``'s fields on the committed prediction row.

    **Every value is a count, a hash or a path** — no graph text and no source text —
    so this arm needs no gitignored prediction sidecar and the whole of its committed
    output is safe under either licence. The digests are what make a row traceable back
    to the exact graph it was judged against.

    ``report.join_predictions`` carries a fixed handful of keys and drops the rest, so
    none of these reach a table. They are for ``analysis/`` and for the run summary,
    which is where the rationale, critic and briefs conditions' extras live too.
    """
    return {
        "graphs_store": str(store_path),
        "graph_source_sha256": view.source_sha256,
        "graph_prompt_sha256": prompt_sha256,
        "graph_tool_schema_sha": tool_schema_sha,
        "graph_fingerprint": view.fingerprint,
        "graph_chars": len(view.rendered),
        "graph_n_concepts": view.n_concepts,
        "graph_n_links": view.n_links,
    }
