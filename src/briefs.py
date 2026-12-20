"""Condition ``BR``: two pre-generated, mutually blind briefs beside the source.

Every item gets two short documents, written ahead of the judgement call by the same
model through the same client:

    evidence brief   written from the item's ``evidence`` alone
    claim brief      written from the item's ``candidate`` (+ ``query``) alone

At judgement time both are supplied to the detector alongside the prompt's SOURCE / QUERY /
CANDIDATE blocks. The question the arm exists to answer is whether pre-digested framing
helps a detector that already has the raw material.

**The two generators are mutually blind, and that is enforced here rather than
promised in prose.** It is the whole methodological point: if the evidence brief could
see the claim, or the claim brief the evidence, either one could quietly *do the
judging* and encode the verdict, and any accuracy gain would measure the summariser
rather than the framing. Three independent mechanisms hold the property, and each one
alone would be enough:

1. **The input types.** :class:`EvidenceInput` has exactly three fields and none of
   them is the candidate; :class:`ClaimInput` has exactly four and none of them is the
   evidence. The renderers accept *only* these types, so an item's other text is not
   merely unused — it is unreachable from the call path.
2. **The templates.** ``brief_evidence_user.txt`` is refused at load if it contains
   ``{candidate}`` or ``{query}``; ``brief_claim_user.txt`` is refused if it contains
   ``{evidence}``. A prompt edit cannot open the channel.
3. **The rendered request.** ``tests/test_briefs_arm.py`` renders both sides for items
   differing only in the withheld field and asserts the messages are byte-identical,
   and separately asserts a sentinel present only in the withheld field never appears.

**A brief is source-derived text.** A brief over a TRIVIA+ article is a derivative of
a CC BY-NC-ND work exactly as a reasoning chain or an extracted triplet is — arguably
more so, since the brief's whole job is to restate the source. The store is gitignored
by the ``briefs_`` filename prefix, so the protection travels with the
file wherever it is written, and committed prediction rows carry counts and hashes only.

**Deduplication is free and needs no index.** A brief is a function of one text, so
the store is content-addressed on that text and the item → brief mapping is *derived*
(``store_key``) rather than recorded. There is no index file that can drift out of
step with the store, and a resumed generation recomputes the same addresses.

**The brief joins the response cache key**, composed inside ``item_id`` as
``#br:<12 hex>`` exactly as the critic's first pass and RefChecker's stages are. So
``client.cache_key`` is untouched, not one pre-existing key moves, and re-generating the
briefs can never re-serve detector answers written about different ones (a stale cached
answer would look like a reassuringly stable result).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

logger = logging.getLogger(__name__)

__all__ = [
    "BRIEF_CONDITION",
    "BRIEF_CONDITIONS",
    "BRIEF_LENIENT_CONDITION",
    "NO_SCAFFOLDING",
    "is_no_scaffolding",
    "BRIEF_KINDS",
    "BRIEFS_PREFIX",
    "BriefError",
    "BriefInputs",
    "BriefPromptSet",
    "BriefRecord",
    "BriefStore",
    "BriefView",
    "CLAIM_KIND",
    "EVIDENCE_KIND",
    "ClaimInput",
    "EvidenceInput",
    "brief_blocks",
    "brief_fingerprint",
    "brief_view",
    "cache_item_id",
    "claim_input",
    "evidence_input",
    "load_brief_prompts",
    "prediction_extras",
    "seed_mismatches",
    "store_filename",
    "store_key",
]

# ---------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------

#: `BR` for briefed. Not `B` — that letter is reserved for the protocol's own condition B,
#: whose wording the protocol describes but does not give verbatim — and not `AB`, which
#: reads as "A or B". Two letters, mnemonic, matching `AR` / `AC` / `RC`.
BRIEF_CONDITION: Final[str] = "BR"

#: The same briefed judge on the lenient + list prompt: AN's system prompt with BR's widened receive list and BR's
#: appended "Using SOURCE_BRIEF and CLAIM_NOTE" block, nothing reworded (that block restates none of the original
#: prompt's strict rules). Same user turn, briefs, store and optional blocks; the brief writers' prompts are not the
#: judge's and do not change. An addition: BR's files are untouched.
BRIEF_LENIENT_CONDITION: Final[str] = "BRN"

#: Every condition that judges with the two briefs beside the source.
BRIEF_CONDITIONS: Final[frozenset[str]] = frozenset({BRIEF_CONDITION, BRIEF_LENIENT_CONDITION})

EVIDENCE_KIND: Final[str] = "evidence"
CLAIM_KIND: Final[str] = "claim"
BRIEF_KINDS: Final[tuple[str, str]] = (EVIDENCE_KIND, CLAIM_KIND)

#: The gitignored filename prefix, exactly as ``reasoning_``, ``claims_`` and
#: ``rationales_`` are, and load-bearing for the same reason: a store
#: may be written next to a run's tables, which is a *committable* directory, so the
#: protection has to travel with the filename rather than with the folder.
BRIEFS_PREFIX: Final[str] = "briefs_"

PROMPT_DIR: Final[Path] = Path(__file__).parent / "prompts"

_PROMPT_FILES: Final[dict[str, tuple[str, str]]] = {
    EVIDENCE_KIND: ("brief_evidence_system.txt", "brief_evidence_user.txt"),
    CLAIM_KIND: ("brief_claim_system.txt", "brief_claim_user.txt"),
}

#: **The blindness rule, as data.** Per kind: the placeholders the template must have,
#: and the placeholders it must not have. The forbidden list is the enforcement — a
#: prompt edit that reached for the other side's text would fail at load rather than
#: quietly producing briefs that had seen it.
_TEMPLATE_RULES: Final[dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    EVIDENCE_KIND: (("{evidence}",), ("{candidate}", "{query}")),
    CLAIM_KIND: (("{candidate}",), ("{evidence}",)),
}

#: The user-template block headers condition BR adds, and the values that fill them.
#: Order matters only for readability; the omission rule is keyed on the header.
EVIDENCE_BRIEF_BLOCK: Final[str] = "SOURCE_BRIEF:"
CLAIM_BRIEF_BLOCK: Final[str] = "CLAIM_NOTE:"

_QUERY_BLOCK_PREFIX: Final[str] = "QUERY:"

#: Both shipped brief prompts offer this exact escape, on deliberately asymmetric
#: conditions: the evidence prompt takes it where the document *"presupposes no training
#: a general reader is unlikely to have"*, the claim prompt only where the claim is
#: *"already a complete, self-contained proposition"*.
#: The asymmetry is measured, not stylistic. **49% of the pilot's TRIVIA+ candidates
#: are under 40 characters** (median 41, minimum 1) — answer fragments that only become
#: propositions when read with the QUERY. So a general-domain claim usually still needs
#: resolving even where a general-domain document needs no glossary at all, and a claim
#: prompt that defaulted to this escape would silently drop that resolution.
#:
#: **It is a decision, not a dropped response, and must never be retried.** That is
#: RefChecker's rule for `Abstain` and the reason is the same: re-calling until the
#: model says something else is fishing for a different answer rather than recovering a
#: lost one. It is 21 characters, so the empty-response floor would otherwise have
#: re-rolled every one of them twice.
NO_SCAFFOLDING: Final[str] = "NO SCAFFOLDING NEEDED"


def is_no_scaffolding(brief: str) -> bool:
    """Did this pass decide the material needs no scaffolding at all?"""
    return (brief or "").strip().rstrip(".").upper() == NO_SCAFFOLDING


class BriefError(RuntimeError):
    """A brief prompt, store or pairing is missing, malformed, or inconsistent."""


# ---------------------------------------------------------------------------------
# 1. the input projections — mechanism one of three
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class EvidenceInput:
    """Everything the evidence-brief generator is allowed to see. Nothing else exists.

    Three fields, and the candidate is not one of them. ``item_id`` and ``benchmark``
    are labels, never text — they are carried for logging and for the store's own
    bookkeeping, and neither reaches the prompt (``render`` uses ``evidence`` alone).
    """

    item_id: str
    benchmark: str
    evidence: str


@dataclass(frozen=True)
class ClaimInput:
    """Everything the claim-note generator is allowed to see. Nothing else exists.

    **The QUERY is here, and only the QUERY.** A TRIVIA+ candidate is one sentence lifted out of a longer response, so
    without the question a pronoun has no referent and a bare figure cannot be read at
    all — the note would spend itself recording unresolvables instead of parsing the
    claim. It is ``None`` on every ClimateCheck item, where the QUESTION block is omitted
    entirely rather than emitted empty, exactly as the judgement prompt does for QUERY.

    **The question is context, never evidence, and the prompt says so in terms**: it
    asks, it does not assert, so nothing in it is a proposition the claim inherits and it
    cannot carry the verdict. RefChecker's extraction stage makes the same call for the
    same reason. The evidence side is still refused the question outright — its
    own prompt says *"You will never see the claim, question, or answer"* — so the two
    passes remain mutually blind, which is the property the arm rests on.
    """

    item_id: str
    benchmark: str
    candidate: str
    query: str | None


def evidence_input(item: Mapping[str, Any]) -> EvidenceInput:
    """Project a hydrated item down to the evidence generator's whole world."""
    evidence = item.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise BriefError(
            f"{item.get('item_id')!r}: no evidence text. Hydrate the item first "
            f"(src/hydrate.py) — committed item files carry no source text."
        )
    return EvidenceInput(item_id=str(item["item_id"]),
                         benchmark=str(item["benchmark"]), evidence=evidence)


def claim_input(item: Mapping[str, Any]) -> ClaimInput:
    """Project a hydrated item down to the claim generator's whole world."""
    candidate = item.get("candidate")
    if not isinstance(candidate, str) or not candidate.strip():
        raise BriefError(
            f"{item.get('item_id')!r}: no candidate text. Hydrate the item first "
            f"(src/hydrate.py) — committed item files carry no source text."
        )
    query = item.get("query")
    return ClaimInput(item_id=str(item["item_id"]), benchmark=str(item["benchmark"]),
                      candidate=candidate,
                      query=query if isinstance(query, str) and query.strip() else None)


#: The one place the two projections are named together, so a caller that wants both
#: cannot accidentally build one from the other's fields.
BriefInputs = tuple[EvidenceInput, ClaimInput]


# ---------------------------------------------------------------------------------
# 2. the prompts — mechanism two of three
# ---------------------------------------------------------------------------------

class BriefPromptSet:
    """One brief kind's system and user templates, with their hash.

    Deliberately **not** a :class:`src.prompting.PromptSet`. That class asserts both
    ``{evidence}`` and ``{candidate}`` are present, which is exactly the property a
    brief template must not have — reusing it would have meant relaxing an assertion to
    accommodate a new path, which this project does not do.
    """

    def __init__(self, kind: str, system: str, user_template: str) -> None:
        self.kind = kind
        self.system = system
        self.user_template = user_template

    @property
    def prompt_sha256(self) -> str:
        """Covers both files, so editing either invalidates this kind's cached briefs.

        Joined with ``\\x00`` exactly as :attr:`src.prompting.PromptSet.prompt_sha256`
        joins system and user, so the two hashes mean the same thing.
        """
        joined = f"{self.system}\x00{self.user_template}".encode("utf-8")
        return hashlib.sha256(joined).hexdigest()

    def render(self, source: EvidenceInput | ClaimInput) -> list[dict[str, str]]:
        """Build the ``messages`` array for one brief call.

        **Dispatches on the input type, not on a string.** Handing the evidence
        renderer a :class:`ClaimInput` is a ``BriefError``, not a silently different
        prompt, and the type it accepts has no field for the other side's text.
        """
        if self.kind == EVIDENCE_KIND:
            if not isinstance(source, EvidenceInput):
                raise BriefError(
                    f"the evidence brief renders an EvidenceInput, got "
                    f"{type(source).__name__}. The types are the blindness guarantee."
                )
            user = self.user_template.format(evidence=source.evidence)
        elif self.kind == CLAIM_KIND:
            if not isinstance(source, ClaimInput):
                raise BriefError(
                    f"the claim brief renders a ClaimInput, got "
                    f"{type(source).__name__}. The types are the blindness guarantee."
                )
            user = _fill_claim_template(self.user_template, source)
        else:  # pragma: no cover — construction refuses an unknown kind
            raise BriefError(f"unknown brief kind {self.kind!r}")
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": user}]

    def __repr__(self) -> str:
        return (f"BriefPromptSet(kind={self.kind!r}, "
                f"prompt_sha256={self.prompt_sha256[:12]}...)")



def _fill_claim_template(template: str, source: ClaimInput) -> str:
    """Fill the claim template, dropping the ``<question>`` block when there is none.

    The judgement prompt's rule for QUERY, applied one layer up and for the same reason: ClimateCheck
    items have no question, and an empty ``<question></question>`` asks the model to
    account for a tag with nothing in it. Same block-splitting mechanism as
    :func:`src.prompting.build_user_message`, so the surrounding spacing and the trailing
    newline survive unchanged.
    """
    if source.query is not None:
        return template.format(candidate=source.candidate, query=source.query)
    blocks = template.split("\n\n")
    kept = [b for b in blocks if not b.lstrip().startswith("<question>")]
    if len(kept) == len(blocks):
        raise BriefError(
            "no '<question>' block found in brief_claim_user.txt; refusing to render a "
            "ClimateCheck item against a template that may emit an empty question"
        )
    stripped = "\n\n".join(kept)
    if "{query}" in stripped:
        raise BriefError("failed to strip the <question> block from the claim template")
    return stripped.format(candidate=source.candidate)


def load_brief_prompts(kind: str, *, prompt_dir: Path = PROMPT_DIR) -> BriefPromptSet:
    """Load one brief kind's prompt files, enforcing the blindness rule on the template.

    The ``forbidden`` check is mechanism two of three. A template that reached for
    the other side's text would produce briefs that had seen it, and nothing downstream
    would ever reveal that — the accuracy gain would look like framing and would be
    summarisation. So it fails here, at load, before a single call.
    """
    if kind not in _PROMPT_FILES:
        raise BriefError(f"unknown brief kind {kind!r}; expected one of {BRIEF_KINDS}")
    system_name, user_name = _PROMPT_FILES[kind]
    system_path, user_path = prompt_dir / system_name, prompt_dir / user_name
    for path in (system_path, user_path):
        if not path.exists():
            raise BriefError(f"brief prompt file missing: {path}")

    system = system_path.read_text(encoding="utf-8")
    user_template = user_path.read_text(encoding="utf-8")
    if not system.strip():
        raise BriefError(f"{system_path} is empty")

    required, forbidden = _TEMPLATE_RULES[kind]
    for field in required:
        if field not in user_template:
            raise BriefError(f"{user_path} is missing the {field} placeholder")
    for field in forbidden:
        if field in user_template or field in system:
            other = CLAIM_KIND if kind == EVIDENCE_KIND else EVIDENCE_KIND
            raise BriefError(
                f"{user_path if field in user_template else system_path} contains "
                f"{field}, which belongs to the {other} brief. The two generators are "
                f"MUTUALLY BLIND by design: a brief that had seen the other "
                f"side's text could encode the verdict, and any accuracy gain would "
                f"then measure the summariser rather than the framing. Refusing to "
                f"load rather than opening the channel."
            )
    return BriefPromptSet(kind, system, user_template)


# ---------------------------------------------------------------------------------
# addressing: the store key, the cache key, the fingerprint
# ---------------------------------------------------------------------------------

def store_key(source: EvidenceInput | ClaimInput) -> str:
    """The content address of one brief: a digest of exactly the text it is written from.

    This is what makes deduplication free and an index unnecessary. Two items whose
    evidence is the same string share one evidence brief by construction, and the
    mapping item → brief is a pure function rather than a recorded fact that could drift.

    The claim side digests candidate and question together, because both are inputs:
    the same sentence answering a different question is a different note. Measured on the
    pilot, that distinction is real — 290 distinct candidates but 299 distinct
    (candidate, question) pairs on the TRIVIA+ half.
    """
    if isinstance(source, EvidenceInput):
        material = source.evidence
    elif isinstance(source, ClaimInput):
        material = f"{source.candidate}\x00{source.query or ''}"
    else:  # pragma: no cover
        raise BriefError(f"cannot address a {type(source).__name__}")
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def cache_item_id(item_id: str, kind: str) -> str:
    """The response cache key's ``item_id`` component for one brief-generation call.

    Composes inside ``item_id`` exactly as RefChecker's stages do (``#extract``,
    ``#check:<n>``) and the critic does (``#ac:<hash>``), so ``client.cache_key`` is not
    modified and not one pre-existing key moves.

    The **item id**, not the text hash. Two items sharing an evidence text still make
    two distinct cache addresses, and that is correct: the cache answers "has this
    request been made", the store answers "has this text been briefed". Deduplication
    happens above the client, by not issuing the second call at all, which is why the
    measured call count is the store's unique-text count rather than the item count.
    """
    if kind not in _PROMPT_FILES:
        raise BriefError(f"unknown brief kind {kind!r}; expected one of {BRIEF_KINDS}")
    return f"{item_id}#brief:{kind}"


def brief_fingerprint(blocks: Mapping[str, str]) -> str:
    """A 12-hex digest of exactly what the briefs contribute to the judgement prompt.

    **This is what stops a re-generation from serving stale detector answers.** The cache
    key has no component for "another artifact's output", so without this a BR run
    against a *regenerated* store would hand back verdicts written about different
    briefs, which would look exactly like the arm being reassuringly stable. Same mechanism, same reason and the same 12 hex digits as
    :func:`src.critic.first_pass_fingerprint`.

    Digests the rendered blocks rather than the store rows, because the blocks are what
    the model actually sees: a change to a field the detector is not shown must not cost
    a re-run, and a change to one it is shown must.
    """
    material = json.dumps(dict(sorted(blocks.items())), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


def score_cache_item_id(item_id: str, fingerprint: str) -> str:
    """The response cache key's ``item_id`` component for one BR **judgement** call."""
    return f"{item_id}#br:{fingerprint}"


def store_filename(items_path: Path | str, model_key: str, sub_condition: str) -> str:
    """The conventional store name: ``briefs_<items stem>_<model>_<arm>.jsonl``.

    The prompt hash is deliberately **not** in the filename, and per-row instead. The
    two kinds have independent prompts, so a revision to one must not orphan the other's
    briefs; the store therefore holds rows from more than one prompt generation and
    :meth:`BriefStore.get` matches on ``(kind, text hash, prompt hash)`` exactly. A file
    keyed on a combined hash would have thrown away work that was still valid.
    """
    stem = Path(items_path).stem
    return f"{BRIEFS_PREFIX}{_slug(stem)}_{_slug(model_key)}_{_slug(sub_condition)}.jsonl"


def _slug(s: str) -> str:
    out = re.sub(r"[^0-9a-zA-Z_.-]+", "_", s.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


# ---------------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class BriefRecord:
    """One brief, as it sits on disk.

    ``brief`` is source-derived text and this record is written only to the
    gitignored ``briefs_*.jsonl`` store. ``source_sha256`` is a digest, never the text.
    """

    kind: str
    source_sha256: str
    prompt_sha256: str
    brief: str
    source_chars: int
    benchmark: str
    model_key: str
    sub_condition: str
    run_id: str
    example_item_id: str
    #: What this one brief cost to produce, so the arm's generation bill is
    #: attributable per brief rather than only per run. `None` on a row written before
    #: these fields existed. A brief served from cache carries the tokens of the call
    #: that originally produced it — the same distinction `cli_usage` draws between
    #: `fresh` and `total_including_cached`, and the reason both buckets exist.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    from_cache: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source_sha256": self.source_sha256,
            "prompt_sha256": self.prompt_sha256,
            "brief": self.brief,
            "brief_chars": len(self.brief),
            "source_chars": self.source_chars,
            "benchmark": self.benchmark,
            "model_key": self.model_key,
            "sub_condition": self.sub_condition,
            "run_id": self.run_id,
            "example_item_id": self.example_item_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }

    @classmethod
    def from_json(cls, row: Mapping[str, Any]) -> "BriefRecord":
        try:
            return cls(
                kind=str(row["kind"]), source_sha256=str(row["source_sha256"]),
                prompt_sha256=str(row["prompt_sha256"]), brief=str(row["brief"]),
                source_chars=int(row.get("source_chars") or 0),
                benchmark=str(row.get("benchmark") or ""),
                model_key=str(row.get("model_key") or ""),
                sub_condition=str(row.get("sub_condition") or ""),
                run_id=str(row.get("run_id") or ""),
                example_item_id=str(row.get("example_item_id") or ""),
                prompt_tokens=row.get("prompt_tokens"),
                completion_tokens=row.get("completion_tokens"),
            )
        except KeyError as exc:
            raise BriefError(f"brief store row missing {exc}") from None


class BriefStore:
    """A content-addressed, append-only JSONL store of briefs.

    Addressed by ``(kind, source_sha256, prompt_sha256)``. Appending rather than
    rewriting is what makes a generation resumable: a run killed part-way keeps every
    brief it finished, and re-invoking reads them back and calls only for the rest —
    the same property ``predictions_*.jsonl`` has, for the same reason.

    A later row for the same address wins on read, so a deliberate regeneration can
    be appended without rewriting history. That is also why the file is not a set: the
    superseded row stays as a record of what was there.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.name.startswith(BRIEFS_PREFIX):
            raise BriefError(
                f"a brief store is named {BRIEFS_PREFIX}*.jsonl, got "
                f"{self.path.name!r}. The PREFIX is what .gitignore matches — a brief "
                f"is source-derived text and a brief over a TRIVIA+ article is a "
                f"derivative of a CC BY-NC-ND work. Renaming it silently "
                f"removes the only thing standing between the store and a licence "
                f"breach."
            )
        self._rows: dict[tuple[str, str, str], BriefRecord] = {}
        self._loaded = False

    # -- reading -------------------------------------------------------------------
    def load(self) -> "BriefStore":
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
                    raise BriefError(
                        f"{self.path}:{lineno} is not valid JSON: {exc}") from exc
                record = BriefRecord.from_json(row)
                self._rows[(record.kind, record.source_sha256,
                            record.prompt_sha256)] = record
                n += 1
        logger.info("loaded %d brief row(s) from %s (%d distinct addresses)",
                    n, self.path, len(self._rows))
        return self

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise BriefError(f"{self.path} was never loaded; call .load() first")

    def get(self, source: EvidenceInput | ClaimInput, kind: str,
            prompt_sha256: str) -> BriefRecord | None:
        self._require_loaded()
        return self._rows.get((kind, store_key(source), prompt_sha256))

    def has(self, source: EvidenceInput | ClaimInput, kind: str,
            prompt_sha256: str) -> bool:
        return self.get(source, kind, prompt_sha256) is not None

    def __len__(self) -> int:
        self._require_loaded()
        return len(self._rows)

    def counts_by_kind(self) -> dict[str, int]:
        self._require_loaded()
        out: dict[str, int] = {k: 0 for k in BRIEF_KINDS}
        for kind, _, _ in self._rows:
            out[kind] = out.get(kind, 0) + 1
        return out

    def records(self) -> list[BriefRecord]:
        """Every distinct brief (a later row for the same address having won)."""
        self._require_loaded()
        return list(self._rows.values())

    # -- writing -------------------------------------------------------------------
    def append(self, record: BriefRecord) -> None:
        """Append one brief, immediately, so a killed generation loses nothing."""
        self._require_loaded()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_json(), ensure_ascii=False,
                                    sort_keys=True) + "\n")
        self._rows[(record.kind, record.source_sha256, record.prompt_sha256)] = record

    def seed_from(self, seed: "BriefStore", sources: Iterable[tuple[str, "EvidenceInput | ClaimInput"]],
                  prompt_by_kind: Mapping[str, str], *, write: bool = True,
                  by_writer: Counter | None = None) -> dict[str, int]:
        """Copy into this store the seed's brief for every ``(kind, source)`` this store lacks and the seed
        holds at the same address (kind, text, generation prompt). The seed is only read. ``write=False`` (a dry run)
        adopts them in memory only, so a plan counts them as stored without a line written. Check the seed with
        ``seed_mismatches`` first: this copies by address and trusts the writer and effort to match. ``by_writer``,
        when given, counts the copied briefs by the model key that wrote them (a seed may come from another route),
        so the caller can say who wrote what it copied."""
        self._require_loaded()
        seed._require_loaded()
        copied: dict[str, int] = {}
        for kind, source in sources:
            address = (kind, store_key(source), prompt_by_kind[kind])
            record = seed._rows.get(address)
            if record is None or address in self._rows:
                continue
            if write:
                self.append(record)
            else:
                self._rows[address] = record
            copied[kind] = copied.get(kind, 0) + 1
            if by_writer is not None:
                by_writer[record.model_key] += 1
        return copied


def same_model_other_route(stored_key: str | None, run_key: str) -> bool:
    """True when the model key that wrote a brief and the run's model key are two registry entries for the same model
    reached through two different routes (cross-route seeding is allowed) (e.g.
    ``claude-sonnet-5-5-cc``, the Claude Code CLI, and ``claude-sonnet-5-5-api``, the Anthropic API): one ``model_id``,
    two ``provider_api`` values, the same decoding. Two entries on one route that share a model id differ in something
    else (``nemotron`` and ``nemotron-sampled``: the decoding), so they are not the same writer. An unregistered key
    is never the same writer."""
    from src.models import MODELS

    stored, run = MODELS.get(stored_key or ""), MODELS.get(run_key)
    if stored is None or run is None or stored.key == run.key:
        return False
    return (stored.model_id == run.model_id and stored.provider_api != run.provider_api
            and stored.temperature == run.temperature and stored.top_p == run.top_p)


def seed_writers(seed: BriefStore, kinds: Iterable[str]) -> Counter:
    """The seed's briefs of ``kinds`` counted by the model key that wrote them."""
    seed._require_loaded()
    wanted = set(kinds)
    return Counter(r.model_key for r in seed.records() if r.kind in wanted)


def seed_mismatches(seed: BriefStore, *, model_key: str, sub_by_kind: Mapping[str, str],
                    prompt_by_kind: Mapping[str, str]) -> list[str]:
    """Why ``seed`` may not seed a run, or ``[]``: every brief in it of a kind in ``sub_by_kind`` must have been
    written by ``model_key`` (or by the same model through another route: ``same_model_other_route``) at that kind's
    effort with that kind's generation prompt. A store holding any brief written otherwise is refused whole, never
    seeded in part (stop and ask before using a store whose briefs do not all match). A brief of a kind this check is not given is not its business (a one-kind stage checks its own)."""
    seed._require_loaded()
    problems: Counter = Counter()
    for record in seed.records():
        if record.kind not in sub_by_kind:
            continue
        if record.model_key != model_key and not same_model_other_route(record.model_key, model_key):
            problems[f"{record.kind} written by {record.model_key or 'an unrecorded model'}, not {model_key}"] += 1
        if record.sub_condition != sub_by_kind[record.kind]:
            problems[f"{record.kind} at {record.sub_condition or 'an unrecorded effort'}, not "
                     f"{sub_by_kind[record.kind]}"] += 1
        if record.prompt_sha256 != prompt_by_kind[record.kind]:
            problems[f"{record.kind} from prompt {record.prompt_sha256[:12]}, not "
                     f"{prompt_by_kind[record.kind][:12]}"] += 1
    return [f"{n} brief(s): {what}" for what, n in sorted(problems.items())]


def describe_writers(by_writer: Mapping[str, int], run_key: str) -> str:
    """``"claude-sonnet-5-5-cc (Claude Code CLI): 4"``, each writer with its route, and a warning when one is not the
    run's own model key: the same model through another route, whose briefs carry that route's request around the
    same prompt, so a run seeded from it mixes two routes at the brief stage (the routes are not byte-comparable)."""
    from src.final_benchmark import route_of

    parts = [f"{route_of(key)}: {n:,}" for key, n in sorted(by_writer.items(), key=lambda kv: str(kv[0]))]
    other = sorted(k for k in by_writer if k != run_key)
    text = ", ".join(parts) if parts else "none"
    if other:
        text += (f" ⚠️ {', '.join(other)} is the same model through another route than this run's {run_key} "
                 "(allowed): its briefs carry that route's request around the same prompt, so this run "
                 "mixes two routes at the brief stage (not byte-comparable)")
    return text


# ---------------------------------------------------------------------------------
# the judgement side
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class BriefView:
    """The two briefs for one item, and the only channel from the store to the prompt.

    Everything the detector learns from the brief-generation step passes through
    here. It carries no gold label, no first-pass verdict and no metric — there is
    nothing for a projection test to have to exclude, because nothing of that kind was
    ever put in. Both fields may be ``""``: a missing brief omits its block rather than
    sending an empty one, which is the judgement prompt's own rule for QUERY.
    """

    item_id: str
    evidence_brief: str
    claim_brief: str
    evidence_sha256: str
    claim_sha256: str
    #: Whether each brief was found in the store at all (``None``: not looked up, e.g. a view
    #: built by hand; a non-empty text then counts as found). A stored brief may be empty:
    #: the writer is asked up to three times and whatever comes back is stored, so a call the
    #: model refused every time (Sonnet 5.5's safeguards on one CovidQA claim note) is an
    #: empty brief. It is shown as an absent block, as an opt-out is, and it is not missing.
    evidence_stored: bool | None = None
    claim_stored: bool | None = None

    @property
    def n_present(self) -> int:
        return int(bool(self.evidence_brief)) + int(bool(self.claim_brief))

    @property
    def n_stored(self) -> int:
        """Briefs found in the store, empty or not."""
        ev = self.evidence_stored if self.evidence_stored is not None else bool(self.evidence_brief)
        cl = self.claim_stored if self.claim_stored is not None else bool(self.claim_brief)
        return int(ev) + int(cl)

    @property
    def empty_kinds(self) -> list[str]:
        """The kinds stored but empty (a refused or empty reply kept after its re-asks)."""
        return [kind for kind, stored, text in
                ((EVIDENCE_KIND, self.evidence_stored, self.evidence_brief),
                 (CLAIM_KIND, self.claim_stored, self.claim_brief)) if stored and not text]


def brief_view(item: Mapping[str, Any], store: BriefStore, *,
               evidence_prompt_sha256: str, claim_prompt_sha256: str) -> BriefView:
    """Resolve one hydrated item's two briefs out of the store."""
    ev_src, cl_src = evidence_input(item), claim_input(item)
    ev = store.get(ev_src, EVIDENCE_KIND, evidence_prompt_sha256)
    cl = store.get(cl_src, CLAIM_KIND, claim_prompt_sha256)
    return BriefView(
        item_id=str(item["item_id"]),
        evidence_brief=(ev.brief if ev else ""),
        claim_brief=(cl.brief if cl else ""),
        evidence_sha256=store_key(ev_src),
        claim_sha256=store_key(cl_src),
        evidence_stored=ev is not None,
        claim_stored=cl is not None,
    )


def writers_by_kind(items: Iterable[Mapping[str, Any]], store: BriefStore, *,
                    evidence_prompt_sha256: str, claim_prompt_sha256: str) -> dict[str, dict[str, int]]:
    """The distinct briefs ``items`` are judged with, by kind, counted by the model key that wrote them
    (``brief_view``'s lookups, each brief once however many statements share it). A seeded store may hold the same
    model's briefs written through another route; this is what the judge's manifest records so T9 can say so."""
    used: dict[tuple[str, str], str] = {}
    for item in items:
        for kind, source, sha in ((EVIDENCE_KIND, evidence_input(item), evidence_prompt_sha256),
                                  (CLAIM_KIND, claim_input(item), claim_prompt_sha256)):
            record = store.get(source, kind, sha)
            if record is not None:
                used[(kind, record.source_sha256)] = record.model_key
    return {kind: dict(sorted(Counter(key for (k, _), key in used.items() if k == kind).items(), key=str))
            for kind in (EVIDENCE_KIND, CLAIM_KIND)}


def brief_blocks(view: BriefView) -> dict[str, str]:
    """The two extra user-template values condition BR supplies.

    An absent brief is the empty string, and ``src/prompting.py`` then omits the
    whole block — header and all — rather than emitting a heading with nothing under it.
    That is the judgement prompt's QUERY rule applied to a second pair of optional blocks, not a new
    idea, and the omission list is consulted with ``.get(condition, ())`` so every
    condition that predates BR takes the identical code path it always did.
    """
    return {"source_brief": _block_value(view.evidence_brief),
            "claim_note": _block_value(view.claim_brief)}


def _block_value(brief: str) -> str:
    """What the judge is shown for one note — empty when there is nothing to show.

    ``NO SCAFFOLDING NEEDED`` renders as **absent**, and the judge's own prompt is
    written for that: it lists both notes as *"May be absent"*. Showing the sentinel
    would spend tokens on a heading under which the brief writer said there is nothing
    worth saying, and would invite the judge to read meaning into it — which the prompt
    explicitly forbids (*"Never infer anything from what a note omits"*).
    """
    return "" if is_no_scaffolding(brief) else (brief or "")


def prediction_extras(view: BriefView, *, store_path: Path | str,
                      evidence_prompt_sha256: str,
                      claim_prompt_sha256: str) -> dict[str, Any]:
    """Condition BR's fields on the committed prediction row.

    **Every value is a count, a hash or a path** — no brief text and no source text,
    so unlike the audit record (condition AR) this arm needs no gitignored prediction sidecar
    and the whole of its committed output is safe under either licence. The digests are
    what make a row traceable back to the exact briefs it was judged with.

    ``report.join_predictions`` carries a fixed handful of keys and drops the rest,
    so none of these reach a table. They are for ``analysis/`` and for the run summary,
    which is where the rationale and critic conditions' extras live too.
    """
    return {
        "briefs_store": str(store_path),
        "briefs_evidence_sha256": view.evidence_sha256,
        "briefs_claim_sha256": view.claim_sha256,
        "briefs_evidence_prompt_sha256": evidence_prompt_sha256,
        "briefs_claim_prompt_sha256": claim_prompt_sha256,
        "briefs_evidence_chars": len(view.evidence_brief),
        "briefs_claim_chars": len(view.claim_brief),
        "briefs_n_present": view.n_present,
        # only on a row judged with a stored-but-empty brief, so every other row is unchanged
        **({"briefs_empty": view.empty_kinds} if view.empty_kinds else {}),
    }


def unpaired_items(items: Iterable[Mapping[str, Any]], store: BriefStore, *,
                   evidence_prompt_sha256: str,
                   claim_prompt_sha256: str) -> list[str]:
    """Item ids missing at least one brief, so a run can refuse before it calls.

    Missing means never written (no record in the store). A brief stored empty (a reply the
    model refused on every re-ask) is not missing: the judge is shown it as an absent block.
    Counting it as missing stopped a whole run over one refused note."""
    missing: list[str] = []
    for item in items:
        view = brief_view(item, store,
                          evidence_prompt_sha256=evidence_prompt_sha256,
                          claim_prompt_sha256=claim_prompt_sha256)
        if view.n_stored < 2:
            missing.append(str(item["item_id"]))
    return missing


def _main(argv: list[str] | None = None) -> int:
    import argparse

    from src.artifacts import configure_console

    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", action="store_true",
                        help="print both brief prompts and their hashes")
    parser.add_argument("--store", type=Path, default=None,
                        help="summarise a brief store: counts and char lengths only")
    parser.add_argument("--check-seed", type=Path, default=None, metavar="SEED_STORE",
                        help="may SEED_STORE seed a briefs run? Every brief in it must have been written by "
                             "--model at --evidence-sub / --claim-sub with today's generation prompts; exit 1 "
                             "otherwise (stop and ask: a store is never seeded in part)")
    parser.add_argument("--model", default=None, help="with --check-seed: the run's writer model key")
    parser.add_argument("--evidence-sub", default=None, help="with --check-seed: the evidence briefs' effort")
    parser.add_argument("--claim-sub", default=None, help="with --check-seed: the claim notes' effort")
    args = parser.parse_args(argv)

    if args.check_seed:
        if not (args.model and args.evidence_sub and args.claim_sub):
            parser.error("--check-seed needs --model, --evidence-sub and --claim-sub")
        if not args.check_seed.is_file():
            print(f"⛔ the seed store {args.check_seed} does not exist")
            return 1
        seed = BriefStore(args.check_seed).load()
        prompts = {kind: load_brief_prompts(kind).prompt_sha256 for kind in BRIEF_KINDS}
        problems = seed_mismatches(seed, model_key=args.model, prompt_by_kind=prompts,
                                   sub_by_kind={EVIDENCE_KIND: args.evidence_sub, CLAIM_KIND: args.claim_sub})
        print(f"seed store {args.check_seed}: {len(seed)} distinct brief(s) {seed.counts_by_kind()}")
        if problems:
            for problem in problems:
                print(f"⛔ {problem}")
            print("⛔ this store's briefs do not all match the run's writer, efforts and prompts: it seeds nothing. "
                  "Stop and ask before using it.")
            return 1
        writers = seed_writers(seed, BRIEF_KINDS)
        # the same model through another route passes, and is said, never hidden
        other_route = any(key != args.model for key in writers)
        who = (f"the same model as {args.model}, through another route (allowed)" if other_route
               else args.model)
        print(f"every brief matches: written by {who}, evidence at {args.evidence_sub}, claim notes at "
              f"{args.claim_sub}, prompts evidence {prompts[EVIDENCE_KIND][:12]} / claim {prompts[CLAIM_KIND][:12]}")
        if other_route:
            print(f"⚠️ writers: {describe_writers(writers, args.model)}")
        return 0
    if args.prompts or not args.store:
        for kind in BRIEF_KINDS:
            prompts = load_brief_prompts(kind)
            print(f"=== {kind} brief — prompt_sha256 {prompts.prompt_sha256} ===")
            print(prompts.system)
            print("--- user template ---")
            print(prompts.user_template)
    if args.store:
        store = BriefStore(args.store).load()
        print(f"{args.store}: {len(store)} distinct brief(s) "
              f"{store.counts_by_kind()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
