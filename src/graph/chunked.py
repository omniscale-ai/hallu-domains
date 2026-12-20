"""Graph a document too long for one call, one chunk at a time.

Chunking makes a long document graphable at all, and a run that does not finish still
leaves a partial result.

### Why a long document cannot be graphed in one call

Measured on the pilot's own graphs. A 4,310-character TRIVIA+ document
produced **43,241 output tokens** (64 concepts, 78 links). At that per-character rate a
20,750-character document projects to **~208,000 output tokens against this model's
128,000-token output ceiling** — so the call truncates rather than merely running slow.
Wall clock projects to ~46 minutes, comfortably inside the 92-minute per-attempt timeout,
so the ceiling binds first. And a truncated extraction is not a small graph, it is
**missing data**: :func:`src.generate_graphs._generate_one` raises on truncation rather
than storing a partial object, precisely because an empty or clipped graph reads to the
judge as a silent document and would score ``not_mentioned`` on every item.

### This departs from the graph design and must be labelled wherever it is scored

The design shows the extractor **the document**. Here it sees a **fragment** of one, and three
consequences follow that no amount of merging removes:

1. **No link can span two chunks.** A relationship the document draws between something
   in its first paragraph and something in its last is unreachable — not missed by the
   model, but structurally impossible for it to state. This is the real cost, and it
   falls hardest on exactly the long documents chunking exists to serve.
2. **Concepts recur across chunks.** The same entity discussed in three chunks yields
   three concepts. :func:`merge_chunk_graphs` folds exact case-insensitive name matches
   and nothing cleverer, because a fuzzy merge would silently assert an identity the
   document never stated.
3. **Chunk boundaries are ours, not the document's.** Splitting is at paragraph, then
   sentence, then whitespace boundaries, but a mid-argument break still changes what any
   one call can see.

**The blindness guarantee is untouched.** A chunk is text from the document and
nothing else; the extractor still never sees the candidate, the query or a verdict, and
it still reaches the model through :class:`~src.graph.prompts.DocumentInput`, whose three
fields make the withheld ones unreachable rather than merely unused.

### How partial results are guaranteed

Each chunk is its own store record, addressed on **the chunk's own text hash**, and it is
appended the moment it returns. So a run killed at chunk 4 of 7 keeps four graphs, and
re-invoking calls only for the rest — the same append-only, content-addressed resume the
whole-document path already has. Nothing is written under the full document's hash:
that address means "a graph built from the whole document in one call", and quietly
filling it with a stitched-together object would make a chunked run indistinguishable
from an unchunked one in every downstream table.

:func:`merge_chunk_graphs` builds the whole-document view on demand, from whatever chunks
exist. It is a **reporting** step, never a store write.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from src.graph.prompts import DocumentInput

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CHUNK_CHARS",
    "OUTPUT_TOKENS_PER_SOURCE_CHAR_P90",
    "projected_output_tokens",
    "should_chunk",
    "Chunk",
    "chunk_document",
    "chunk_item_id",
    "merge_chunk_graphs",
]

#: Sized from measurement, not from a guess. The largest single-call graph on record
#: came from a 4,310-character document and cost 43,241 output tokens — a third of the
#: 128,000 ceiling. 3,500 characters keeps a chunk comfortably inside that with room for
#: a document whose density is higher than any seen so far, and keeps each call near the
#: ~4 minutes per graph the pilot measured, so a stop loses at most one chunk's work.
DEFAULT_CHUNK_CHARS: int = 3_500

#: Measured, n=34, over every stored graph that records its own token cost:
#: output tokens per source character, p90 of the observed distribution.
#: min 10.03 · median 15.32 · p90 24.95 · max 125.23. The max is one pathological
#: `sonnet/effort_xhigh` call that spent 97% of its output deliberating; the p90 is the
#: honest planning figure, and the truncation retry in `_generate_one` catches the tail.
OUTPUT_TOKENS_PER_SOURCE_CHAR_P90: float = 24.95


def projected_output_tokens(source_chars: int,
                            rate: float = OUTPUT_TOKENS_PER_SOURCE_CHAR_P90) -> int:
    """What graphing ``source_chars`` in one call is likely to cost in output tokens."""
    return int(source_chars * rate)


def should_chunk(source_chars: int, output_ceiling: int,
                 rate: float = OUTPUT_TOKENS_PER_SOURCE_CHAR_P90) -> bool:
    """Whether a document must be chunked, derived rather than a magic number.

    A single call fails when the graph it wants to emit exceeds the model's output
    ceiling — and a truncated extraction is not a small graph, it is missing data
    (:func:`src.generate_graphs._generate_one` raises rather than storing a clipped
    object). So the test is the projection against that model's own ceiling, which means
    the threshold follows a model change instead of going stale.

    At the p90 rate and a 128,000-token ceiling this trips at **~5,131 characters**. Every
    document graphed whole so far is at most 4,310 chars and succeeded; the longest
    observed single-call cost is 75,503 tokens at 4,310 chars, already 59% of the ceiling.

    It is a probabilistic guard, not a proof. At the observed maximum rate even 1,022
    characters would exceed the ceiling. Documents under the threshold that still truncate
    are caught by the existing retry-then-fail path; this only stops the predictable
    failures from happening at all.
    """
    return projected_output_tokens(source_chars, rate) > output_ceiling


#: Paragraph first, then sentence, then any whitespace. A chunk boundary is ours rather
#: than the document's, so it is placed at the largest structural unit that fits.
_PARA = re.compile(r"\n\s*\n")
_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """One piece of a document, and where it sat."""

    index: int
    total: int
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def chars(self) -> int:
        return len(self.text)


def chunk_item_id(item_id: str, index: int, total: int) -> str:
    """The item id a chunk is addressed by.

    Composed as a suffix, the way every other multi-call path in this project composes
    inside ``item_id`` — RefChecker's ``#extract`` / ``#check:<n>``, the critic's
    ``#ac:<hash>``, the briefs' ``#br:<hash>``. So no pre-existing cache key
    moves, and a chunk can never collide with its own whole-document call.
    """
    return f"{item_id}#chunk:{index}/{total}"


def _split_on(text: str, pattern: re.Pattern[str], limit: int) -> list[str]:
    """Greedily pack ``pattern``-delimited pieces into runs of at most ``limit``."""
    pieces = [p for p in pattern.split(text) if p.strip()]
    out: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if current and len(candidate) > limit:
            out.append(current)
            current = piece
        else:
            current = candidate
    if current:
        out.append(current)
    return out


def chunk_document(text: str, *, limit: int = DEFAULT_CHUNK_CHARS) -> list[Chunk]:
    """Split ``text`` into chunks of at most ``limit`` characters.

    Paragraph boundaries first; any run still over the limit is re-split on sentences,
    and anything still over is cut on whitespace. **No character is ever dropped and
    none is duplicated** — the concatenation of the chunks' text equals the input's, up
    to the whitespace collapsed at the boundaries, which
    ``test_no_text_is_lost_or_duplicated`` asserts directly.
    """
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [Chunk(index=1, total=1, text=text)]

    runs = _split_on(text, _PARA, limit)
    refined: list[str] = []
    for run in runs:
        if len(run) <= limit:
            refined.append(run)
            continue
        for part in _split_on(run, _SENT, limit):
            if len(part) <= limit:
                refined.append(part)
                continue
            # Last resort: a single sentence longer than the limit. Cut on whitespace so
            # a word is never split in half.
            words = part.split()
            cur = ""
            for w in words:
                cand = f"{cur} {w}" if cur else w
                if cur and len(cand) > limit:
                    refined.append(cur)
                    cur = w
                else:
                    cur = cand
            if cur:
                refined.append(cur)
    total = len(refined)
    return [Chunk(index=n, total=total, text=t) for n, t in enumerate(refined, start=1)]


def chunk_inputs(source: DocumentInput, *,
                 limit: int = DEFAULT_CHUNK_CHARS) -> list[tuple[Chunk, DocumentInput]]:
    """Each chunk, paired with the :class:`DocumentInput` that will be sent for it.

    The blindness guarantee rides along unchanged: a chunk's ``DocumentInput`` carries
    the chunk text and the same two labels, and the labels are never rendered.
    """
    return [(c, DocumentInput(item_id=chunk_item_id(source.item_id, c.index, c.total),
                              benchmark=source.benchmark, document=c.text))
            for c in chunk_document(source.document, limit=limit)]


def merge_chunk_graphs(graphs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stitch per-chunk graphs into one whole-document view. A report, never a store row.

    Ids are renumbered ``c1..`` / ``l1..`` across the whole result, because each chunk
    numbers from 1 and a naive concatenation would collide on every id.

    **Concepts fold only on an exact, case-insensitive name match.** A fuzzy merge
    would assert an identity the document never stated, which is the one thing a graph
    must not invent. Two chunks that name the same thing differently therefore stay two
    concepts, and that under-merging is visible and safe rather than silent and wrong.

    **Links are never invented across chunks.** Every link in the result came from one
    chunk; a relationship the document draws across a boundary is absent, and no merge
    can recover it. Each surviving link records the chunk it came from in an attribute so
    the boundary effect stays auditable.
    """
    concepts: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    by_name: dict[str, str] = {}

    for n, graph in enumerate(graphs, start=1):
        local: dict[str, str] = {}
        for c in (graph.get("concepts") or []):
            name = str(c.get("name") or "").strip()
            key = name.casefold()
            old = str(c.get("id") or "")
            if key and key in by_name:
                local[old] = by_name[key]
                continue
            new_id = f"c{len(concepts) + 1}"
            local[old] = new_id
            if key:
                by_name[key] = new_id
            row = dict(c)
            row["id"] = new_id
            attrs = list(row.get("attributes") or [])
            attrs.append({"name": "from chunk", "value": str(n)})
            row["attributes"] = attrs
            concepts.append(row)
        for l in (graph.get("links") or []):
            members = [local.get(str(m), str(m)) for m in (l.get("members") or [])]
            if len(members) != 2 or members[0] == members[1]:
                # A self-link created by folding two names onto one concept. Dropping it
                # is the honest outcome: the document related two things the merge has
                # just declared identical, and keeping it would assert a self-relation
                # the document never drew.
                logger.info("merge: dropping link %r — members collapsed to one concept",
                            l.get("id"))
                continue
            row = dict(l)
            row["id"] = f"l{len(links) + 1}"
            # Ascending numeric order, the rule `src/graph/validate.py` enforces
            # (`int(m[1:])`), not lexicographic — 'c8' precedes 'c10'.
            row["members"] = sorted(members, key=lambda m: int(m[1:]) if m[1:].isdigit()
                                    else 0)
            attrs = list(row.get("attributes") or [])
            attrs.append({"name": "from chunk", "value": str(n)})
            row["attributes"] = attrs
            links.append(row)
    return {"concepts": concepts, "links": links}
