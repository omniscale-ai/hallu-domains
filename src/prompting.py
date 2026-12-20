"""Prompt assembly and hashing.

Named ``prompting`` rather than ``prompts`` so it cannot shadow the ``src/prompts/``
directory the text files live in.

Prompts live in ``src/prompts/*.txt`` as files, never as string literals, because the
run manifest records ``prompt_sha256`` and the prompt therefore has to be a hashable
artifact. Editing a prompt changes the hash, which changes the cache key, which
invalidates every cached response for that condition — intended behaviour, not an
accident to route around.

Two rules from the protocol are enforced here rather than left to the caller:

* when ``query`` is ``None`` — every ClimateCheck item — the QUERY block is **omitted
  entirely** rather than emitted empty;
* the Condition A system message is byte-for-byte what the protocol specifies. Three of its
  clauses are load-bearing, so :func:`assert_prompt_pinned`
  exists to pin the hash once a run has started.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Final, Mapping

__all__ = [
    "CLAIM_FORMATS",
    "LENIENT_CONDITION",
    "LENIENT_LIST_CONDITION",
    "PROMPT_DIR",
    "REFCHECKER_CONDITION",
    "RefCheckerPromptSet",
    "PromptError",
    "PromptSet",
    "assert_prompt_pinned",
    "available_conditions",
    "build_user_message",
    "load_prompt_set",
    "load_refchecker_prompts",
]

PROMPT_DIR: Final[Path] = Path(__file__).parent / "prompts"

#: Condition A's task with a lenient system prompt about `not_mentioned`, run
#: beside condition A, never instead of it. Same three verdicts, same forced tool, same
#: user turn; only the system
#: prompt differs. Defined here rather than in a module of its own because nothing else
#: about it differs: it has no tool, no sidecar and no extra blocks.
LENIENT_CONDITION: Final[str] = "AL"

#: The third raw-detector prompt (A, then AL, then this): AL's text with its
#: guidance list turned into an explicit "Do not use the verdict not_mentioned for:" list
#: and four items added, plus one consistency fix ("A clearly different value"). Derived
#: from AL's file by exactly those declared edits, re-checked by
#: `tests/test_condition_lenient.py`, so everything else is AL word for word.
LENIENT_LIST_CONDITION: Final[str] = "AN"

#: Conditions with a fully specified prompt. Condition B's wording is
#: described but not given verbatim in the protocol, and TRIVIA+ moved to the sentence
#: unit that B's response-level framing predates — so authoring it is a spec
#: decision needing sign-off, and it is deliberately not shipped here.
_CONDITIONS: Final[dict[str, tuple[str, str]]] = {
    "A": ("condition_a_system.txt", "condition_a_user.txt"),
    # Condition A's system prompt byte-for-byte plus an appended audit-record block, so
    # the three load-bearing clauses survive intact and a difference between A and AR can
    # never be attributed to having reworded the task.
    #
    # The user template is deliberately the same file, not a copy. The user turn is
    # then identical by construction and the QUERY-omission rule is exercised
    # unchanged; a duplicated file could drift silently. `prompt_sha256` covers both
    # files, so AR still hashes differently — the system half is what differs.
    "AR": ("condition_ar_system.txt", "condition_a_user.txt"),
    # The second-pass critic over an `AR` run's verdicts. Condition A's system prompt
    # byte-for-byte plus an appended SECOND PASS block, for the same reason AR appends:
    # the critic must mark against the *same* three verdict definitions the first pass
    # answered on, or it would be applying a different rubric.
    #
    # Unlike AR, this one needs its own user template — it has two blocks A's does not
    # have (the prior verdict and the audit record). It is A's file plus those two blocks
    # appended, generated mechanically rather than typed, so SOURCE
    # / QUERY / CANDIDATE render byte-identically to what the first pass was shown.
    "AC": ("condition_ac_system.txt", "condition_ac_user.txt"),
    # Condition A's system prompt byte-for-byte plus an appended BRIEFINGS block, and
    # A's user template plus two appended brief blocks — for the same reason AR and AC
    # append: the detector must judge against the *same* three verdict definitions, or a
    # difference between A and BR could be attributed to having reworded the task.
    #
    # Its own user template, like AC's and unlike AR's: it has two blocks A's does not
    # have. Generated mechanically — never typed — so
    # SOURCE / QUERY / CANDIDATE render byte-identically to what condition A is shown,
    # and both files can be re-derived line-for-line so "these edits and nothing else"
    # is a checked property rather than a claim.
    "BR": ("condition_br_system.txt", "condition_br_user.txt"),
    # Condition A's task with a fourth verdict, `unsure`. This deliberately
    # suspends the protocol's "There is no fourth option and no 'unsure'" for one
    # condition — see src/unsure.py. Nothing about `gold_3class` changes, here or anywhere.
    #
    # The user template is deliberately the same file as A's, not a copy — exactly as
    # AR's is, and for the same reason. The user turn is then identical by construction,
    # the QUERY-omission rule is exercised unchanged, and a duplicated file could
    # drift silently. `prompt_sha256` covers both files, so UN still hashes differently;
    # the system half is the whole of the difference.
    "UN": ("condition_un_system.txt", "condition_a_user.txt"),
    # A lenient rewrite of condition A's system prompt: the detector judges the
    # statement's central claim, and framing, emphasis and naturally following
    # conclusions are not grounds for not_mentioned. An addition, not a replacement:
    # condition A's files are untouched and its `prompt_sha256` is pinned by test.
    #
    # The user template is A's file, not a copy, exactly as AR and UN share it: the
    # user turn is identical by construction, so the system prompt is the whole of the
    # difference. `prompt_sha256` covers both files, so AL still hashes differently and
    # its cache keys can never collide with condition A's.
    LENIENT_CONDITION: ("condition_al_system.txt", "condition_a_user.txt"),
    # AL plus an explicit "Do not use the verdict not_mentioned for:" list (four
    # items added). Same shared user template, so again the system prompt is the whole
    # of the difference; A's and AL's files are untouched.
    LENIENT_LIST_CONDITION: ("condition_an_system.txt", "condition_a_user.txt"),
    # Condition AR on the lenient + list prompt: AN's system prompt plus AR's audit-record block,
    # five declared edits making that block judge the central claim (src.rationale.RATIONALE_LENIENT_CONDITION).
    # A's user template, shared like AR's; AR's files are untouched.
    "ARN": ("condition_arn_system.txt", "condition_a_user.txt"),
    # The critic (AC) and the briefed judge (BR) on the lenient + list prompt: AN's system prompt in place
    # of condition A's, each construction's own block kept (the critic's with one declared edit). Each shares its
    # original's user template file, so the user turn is identical by construction; AC's and BR's files are untouched.
    "ACN": ("condition_acn_system.txt", "condition_ac_user.txt"),
    "BRN": ("condition_brn_system.txt", "condition_br_user.txt"),
}

#: Placeholders a condition's user template must carry **beyond** ``{evidence}`` and
#: ``{candidate}``, which every template has. Consulted with ``.get(condition, ())``, so
#: for A, AR and every future condition that adds no block the loop body never runs and
#: :func:`load_prompt_set` behaves exactly as it did.
#:
#: It exists because a missing placeholder here is otherwise a `KeyError` raised by
#: ``str.format`` on item 1 of a run, after the manifest is on disk — the class of
#: failure this repo keeps moving to startup.
_EXTRA_PLACEHOLDERS: Final[dict[str, tuple[str, ...]]] = {
    "AC": ("{prior_verdict}", "{audit_record}"),
    "BR": ("{source_brief}", "{claim_note}"),
    "ACN": ("{prior_verdict}", "{audit_record}"),      # AC's user template
    "BRN": ("{source_brief}", "{claim_note}"),         # BR's user template
}

_QUERY_BLOCK_PREFIX: Final[str] = "QUERY:"

#: Blocks that are dropped entirely when their value is empty, rather than
#: emitted with a heading and nothing under it. Exactly the QUERY rule, applied to
#: a second pair of optional blocks — a brief can be missing, and an empty ``EVIDENCE
#: BRIEF:`` heading asks the model to account for something that is not there.
#:
#: Consulted with ``.get(condition, ())``, so for A, AR, AC and RC the loop body never
#: runs and :func:`build_user_message` returns byte-for-byte what it always did — the
#: same discipline `_EXTRA_PLACEHOLDERS` uses, and pinned by
#: ``test_the_omit_blocks_parameter_changes_nothing_when_empty``.
_OMITTABLE_BLOCKS: Final[dict[str, tuple[str, ...]]] = {
    "BR": ("SOURCE_BRIEF:", "CLAIM_NOTE:"),
    # BRN too, or an empty brief (a claim note the writer refused) would be sent as an empty heading
    "BRN": ("SOURCE_BRIEF:", "CLAIM_NOTE:"),
}

_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"\{(\w+)\}")


class PromptError(RuntimeError):
    """A prompt file is missing, malformed, or has drifted from the protocol."""


class PromptSet:
    """One condition's system and user templates, with their hashes."""

    def __init__(self, condition: str, system: str, user_template: str) -> None:
        self.condition = condition
        self.system = system
        self.user_template = user_template

    @property
    def system_sha256(self) -> str:
        return hashlib.sha256(self.system.encode("utf-8")).hexdigest()

    @property
    def user_template_sha256(self) -> str:
        return hashlib.sha256(self.user_template.encode("utf-8")).hexdigest()

    @property
    def prompt_sha256(self) -> str:
        """The single hash recorded in the run manifest and mixed into the cache key.

        Covers both files, so editing either one invalidates the cache.
        """
        joined = f"{self.system}\x00{self.user_template}".encode("utf-8")
        return hashlib.sha256(joined).hexdigest()

    def render(
        self, *, evidence: str, candidate: str, query: str | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> list[dict[str, str]]:
        """Build the OpenAI-compatible ``messages`` array for one item.

        ``extra`` defaults to ``None`` and every call site without extra blocks omits it,
        so conditions A, AR and RC render byte-for-byte what they always did — pinned by
        ``test_the_extra_parameter_changes_nothing_when_omitted``.
        """
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": build_user_message(
                self.user_template, evidence=evidence, candidate=candidate, query=query,
                extra=extra,
                # `()` for every condition but BR, so the argument reaching
                # `build_user_message` is the same one it has always received.
                omit_blocks=_OMITTABLE_BLOCKS.get(self.condition, ()),
            )},
        ]

    def __repr__(self) -> str:
        return (f"PromptSet(condition={self.condition!r}, "
                f"prompt_sha256={self.prompt_sha256[:12]}...)")


def build_user_message(
    template: str, *, evidence: str, candidate: str, query: str | None = None,
    extra: Mapping[str, str] | None = None,
    omit_blocks: tuple[str, ...] = (),
) -> str:
    """Fill the user template, dropping the QUERY block when there is no query.

    The protocol's rule: "When ``query`` is null (all ClimateCheck items), omit the QUERY
    block entirely rather than emitting an empty one."

    The template is treated as blank-line-separated blocks, so removing one leaves the
    surrounding spacing and the trailing newline exactly as they were.

    ``extra`` carries values for placeholders a condition adds beyond the standard three —
    condition AC's prior verdict and audit record. It is ``None`` for every caller
    without extra blocks, and when it is ``None`` the two ``format`` calls below receive
    exactly the arguments they always received, so A / AR / RC render byte-for-byte as
    before. Substitution is one pass over the *template*, never over the values, so a
    SOURCE containing ``{candidate}`` cannot be substituted into.

    An ``extra`` key that collides with ``evidence``, ``candidate`` or ``query`` is
    refused rather than allowed to win: silently overriding the SOURCE with a value from
    a different run is the kind of substitution nothing downstream would ever reveal.
    """
    if evidence is None or candidate is None:
        raise PromptError(
            "evidence and candidate are required; hydrate the item first "
            "(src/hydrate.py) — committed item files carry no source text"
        )

    values = {"evidence": evidence, "candidate": candidate}
    if extra:
        collisions = sorted(set(extra) & {"evidence", "candidate", "query"})
        if collisions:
            raise PromptError(
                f"extra prompt value(s) {collisions} would override the prompt's own blocks; "
                f"refusing to render an item whose SOURCE, CANDIDATE or QUERY came from "
                f"somewhere other than the item itself"
            )
        values.update(extra)

    # Drop an optional block whose value is empty, header and all — the QUERY
    # rule, applied to blocks a later condition added. `omit_blocks` is `()` for every
    # condition without optional blocks, so this whole step is skipped and the two `format`
    # calls below receive exactly the template they always received.
    if omit_blocks:
        template = _drop_empty_blocks(template, omit_blocks, values)

    if query is not None and query.strip():
        return template.format(query=query, **values)

    blocks = template.split("\n\n")
    kept = [b for b in blocks if not b.lstrip().startswith(_QUERY_BLOCK_PREFIX)]
    if len(kept) == len(blocks):
        raise PromptError(
            f"no {_QUERY_BLOCK_PREFIX!r} block found in the user template; refusing to "
            f"render a ClimateCheck item against a template that may emit an empty QUERY"
        )
    stripped = "\n\n".join(kept)
    if "{query}" in stripped:
        raise PromptError("failed to strip the QUERY block from the user template")
    return stripped.format(**values)


def _drop_empty_blocks(
    template: str, omit_blocks: tuple[str, ...], values: Mapping[str, str],
) -> str:
    """Remove each named block whose single placeholder has an empty value.

    The generalisation of the QUERY rule, and deliberately the *narrowest*
    one that does the job: a block is dropped only when its header is on the caller's
    explicit list AND the value filling it is empty. It cannot remove a block nobody
    named, and it cannot remove one whose value is present.

    A listed block that is not in the template, or that carries no placeholder, is a
    :class:`PromptError` rather than a silent no-op — the failure this repo keeps moving
    to load time is exactly this one: a template and a condition that disagree about
    which blocks exist, discovered on item 1 with the manifest already written.
    """
    blocks = template.split("\n\n")
    kept: list[str] = []
    seen: set[str] = set()
    for block in blocks:
        header = next((h for h in omit_blocks if block.lstrip().startswith(h)), None)
        if header is None:
            kept.append(block)
            continue
        seen.add(header)
        names = _PLACEHOLDER_RE.findall(block)
        if len(names) != 1:
            raise PromptError(
                f"the {header!r} block must carry exactly one placeholder to be "
                f"omittable, found {names}. Refusing to guess which value decides "
                f"whether the block is empty."
            )
        if str(values.get(names[0], "")).strip():
            kept.append(block)
    unknown = sorted(set(omit_blocks) - seen)
    if unknown:
        raise PromptError(
            f"omittable block(s) {unknown} are not in the user template. The condition "
            f"and its template disagree about which blocks exist; rendering would "
            f"succeed and quietly emit something else."
        )
    out = "\n\n".join(kept)
    # The trailing newline is restored when the last block is the one dropped. Without
    # this, an item with neither brief rendered `...CANDIDATE:\nCAND` where condition A
    # renders `...CANDIDATE:\nCAND\n` — a one-byte difference, which is exactly the size
    # of difference that makes two prompts look identical and hash differently. The
    # QUERY rule never needed it because QUERY is never the last block.
    if template.endswith("\n") and out and not out.endswith("\n"):
        out += "\n"
    return out


def load_prompt_set(condition: str, *, prompt_dir: Path = PROMPT_DIR) -> PromptSet:
    """Load one condition's prompt files."""
    if condition not in _CONDITIONS:
        raise PromptError(
            f"no prompt files for condition {condition!r}. Available: "
            f"{sorted(_CONDITIONS)}. Condition B's wording is described but not given "
            f"verbatim in the specification — authoring it is a spec decision needing sign-off."
        )
    system_name, user_name = _CONDITIONS[condition]
    system_path, user_path = prompt_dir / system_name, prompt_dir / user_name
    for path in (system_path, user_path):
        if not path.exists():
            raise PromptError(f"prompt file missing: {path}")

    system = system_path.read_text(encoding="utf-8")
    user_template = user_path.read_text(encoding="utf-8")
    if not system.strip():
        raise PromptError(f"{system_path} is empty")
    for field in ("{evidence}", "{candidate}"):
        if field not in user_template:
            raise PromptError(f"{user_path} is missing the {field} placeholder")
    # Empty for A, AR and RC, so this loop does nothing for every condition without
    # extra blocks. It exists so a condition that adds blocks fails at load time rather
    # than as a `KeyError` from `str.format` on item 1, after the manifest is written.
    for field in _EXTRA_PLACEHOLDERS.get(condition, ()):
        if field not in user_template:
            raise PromptError(
                f"{user_path} is missing the {field} placeholder, which condition "
                f"{condition} supplies a value for. Rendering would fail on the first "
                f"item, after the run manifest is already on disk."
            )
    return PromptSet(condition, system, user_template)


def available_conditions() -> list[str]:
    return sorted(_CONDITIONS)


# ---------------------------------------------------------------------------------
# RefChecker (condition `RC`)
# ---------------------------------------------------------------------------------

#: Condition `RC` is **not** a wording variant of the same task, which is why it is not
#: "C". Conditions A and B ask one model for one verdict in different words; RefChecker
#: decomposes the candidate into facts, checks each one, and aggregates. Different
#: procedure, different condition name, and it never enters ``_CONDITIONS`` because a
#: :class:`PromptSet` is a system+user pair and this is four files over two stages.
REFCHECKER_CONDITION: Final[str] = "RC"

_REFCHECKER_FILES: Final[dict[str, tuple[str, str, str, str | None]]] = {
    # claim_format: (extract base, extract _Q, check base, check _Q or None)
    "triplet": ("refchecker_extract_triplet.txt", "refchecker_extract_triplet_q.txt",
                "refchecker_check_triplet.txt", "refchecker_check_triplet_q.txt"),
    # Sub-sentence has no base extractor and no _Q checker upstream: extraction
    # raises NotImplementedError without a question (`llm_extractor.py:59-62`) and the
    # checker prepends the question to the reference instead of switching template
    # (`llm_checker.py:193-194`). Both are reproduced rather than papered over, and the
    # format is refused on ClimateCheck at construction — see src/refchecker.py.
    "subsentence": ("", "refchecker_extract_subsentence_q.txt",
                    "refchecker_check_subsentence.txt", None),
}

#: Not upstream's — see :class:`RefCheckerPromptSet`. Upstream's only batched prompt
#: hard-codes a `### Question:` block, which ClimateCheck cannot fill. Triplet only:
#: batching a sub-sentence claim is refused for an unrelated reason (it would be indexed
#: by character), so no batched sub-sentence prompt is needed or wanted.
_JOINT_CHECK_FILE: Final[str] = "refchecker_check_triplet_joint.txt"

#: The claim-context variant of the check stage, and the four files here are
#: **ours**, exactly as `_JOINT_CHECK_FILE` is.
#:
#: **They rename the thing being checked, and that is the point.**
#: Upstream calls the triplet "the claim". That works while the triplet is the only claim
#: in the prompt and breaks the moment the real claim joins it — the model is then asked
#: to check a "claim" against a "claim". So in these four files the **fact triplet** is
#: what gets checked and the **claim** is the candidate text supplied as context, in
#: every sentence and in both block headers. The vendored six and our batched prompt
#: keep upstream's vocabulary untouched.
#:
#: Everything the rename does not touch is byte-identical to the parent, and the whole
#: derivation is re-run line-for-line by ``tests/test_refchecker_context.py``, so "these
#: edits and nothing else" is a checked property rather than a claim.
#:
#: **Triplet only, and it is the same reason batching is.** A sub-sentence claim is
#: already a sentence lifted out of the candidate, so its "context" is largely itself, and
#: upstream ships no sub-sentence `_Q` checker to build a matched pair from — it prepends
#: the question to the reference instead (`llm_checker.py:193-194`). Refused at
#: construction in :class:`~src.refchecker.RefCheckerConfig` rather than approximated.
#:
#: (sequential base, sequential _Q, joint base, joint _Q)
_CONTEXT_CHECK_FILES: Final[tuple[str, str, str, str]] = (
    "refchecker_check_triplet_context.txt",
    "refchecker_check_triplet_context_q.txt",
    "refchecker_check_triplet_joint_context.txt",
    "refchecker_check_triplet_joint_context_q.txt",
)

#: The claim-fix batched checker with two reading aids beside the document: the
#: evidence brief (condition BR's) and the summary graph. Ours, like the four claim-context
#: files, and derived mechanically from the two batched context files above by three declared edits
#: (``src/refchecker_aids.py``, re-derived byte for byte by ``tests/test_refchecker_aids.py``).
#: Joint only: the aids variant is refused without ``--joint --claim-context``.
#:
#: (joint base, joint _Q)
AIDS_CHECK_FILES: Final[tuple[str, str]] = (
    "refchecker_check_triplet_joint_context_aids.txt",
    "refchecker_check_triplet_joint_context_aids_q.txt",
)

CLAIM_FORMATS: Final[tuple[str, ...]] = tuple(_REFCHECKER_FILES)


class RefCheckerPromptSet:
    """RefChecker's vendored prompts for one claim format, with per-stage hashes.

    **Hashes are per stage, not per run.** ``client.call`` is given
    :attr:`extract_sha256` on an extraction call and :attr:`check_sha256` on a check
    call, so editing the extraction prompt invalidates cached *extractions* and leaves
    cached *checks* addressable. The manifest records :attr:`prompt_sha256`, the
    composite over every file in the format, so the run is still described by one value.
    Each stage hash joins its variants with ``\\x00``, exactly as
    :attr:`PromptSet.prompt_sha256` joins system and user.
    """

    def __init__(self, claim_format: str, prompt_dir: Path = PROMPT_DIR) -> None:
        if claim_format not in _REFCHECKER_FILES:
            raise PromptError(
                f"unknown claim_format {claim_format!r}; expected one of "
                f"{sorted(_REFCHECKER_FILES)}"
            )
        self.claim_format = claim_format
        extract_base, extract_q, check_base, check_q = _REFCHECKER_FILES[claim_format]

        def _read(name: str) -> str:
            path = prompt_dir / name
            if not path.exists():
                raise PromptError(
                    f"vendored RefChecker prompt missing: {path}. Provenance and the "
                    f"expected sha256 of every file are in "
                    f"{prompt_dir / 'REFCHECKER_NOTICE.md'}."
                )
            return path.read_text(encoding="utf-8")

        self.extract_base = _read(extract_base) if extract_base else ""
        self.extract_q = _read(extract_q)
        self.check_base = _read(check_base)
        self.check_q = _read(check_q) if check_q else ""
        # The first prompt in this directory that is not upstream's. Upstream ships a
        # single batched prompt, `JOINT_CHECKING_PROMPT_Q`,
        # whose `### Question:` block is hard-coded — so batching could not run on
        # ClimateCheck, where every item's query is None. This is that prompt with the
        # authors' own question-removing edit (read off their
        # LLM_CHECKING_PROMPT_Q -> LLM_CHECKING_PROMPT pair) applied to it, and nothing
        # else changed. Used for both benchmarks so neither sees a question at check time.
        self.check_joint = (_read(_JOINT_CHECK_FILE)
                            if claim_format == "triplet" else "")
        # Loaded eagerly like every other variant, so a missing file fails at
        # construction — before the manifest is written — rather than on item 1.
        if claim_format == "triplet":
            (self.check_context_base, self.check_context_q,
             self.check_joint_context, self.check_joint_context_q) = (
                _read(name) for name in _CONTEXT_CHECK_FILES)
            # Eager for the same reason: a missing file fails at construction.
            # Loading them moves no existing hash — each stage hash joins only its own
            # files, and none of the composites below them names these two.
            self.check_joint_context_aids, self.check_joint_context_aids_q = (
                _read(name) for name in AIDS_CHECK_FILES)
        else:
            self.check_context_base = self.check_context_q = ""
            self.check_joint_context = self.check_joint_context_q = ""
            self.check_joint_context_aids = self.check_joint_context_aids_q = ""

    @staticmethod
    def _joined(*parts: str) -> str:
        return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()

    @property
    def extract_sha256(self) -> str:
        return self._joined(self.extract_base, self.extract_q)

    @property
    def check_sha256(self) -> str:
        return self._joined(self.check_base, self.check_q)

    @property
    def check_joint_sha256(self) -> str:
        """Its own hash, deliberately not folded into :attr:`check_sha256`.

        Adding the joint file to the sequential stage hash would move every one of the
        sequential arm's cached check keys — 97 of them from the first smoke run — for a
        prompt those calls never sent. A joint run addresses its checks by this hash and
        by the ``@joint`` cache suffix, so the two arms cannot collide or orphan.
        """
        return self._joined(self.check_joint)

    @property
    def check_context_sha256(self) -> str:
        """The claim-context variant's sequential stage hash. Its own value, like :attr:`check_joint_sha256`.

        Folding the context files into :attr:`check_sha256` would move every cached
        sequential check key — 97 of them from the first smoke run — for prompts those
        calls never sent. A context run addresses its checks by this hash **and** by the
        ``-context`` cache suffix, so the two arms can neither collide nor orphan.
        """
        return self._joined(self.check_context_base, self.check_context_q)

    @property
    def check_joint_context_sha256(self) -> str:
        """The claim-context variant's batched stage hash — the one the 600-item comparison sends.

        Separate from :attr:`check_joint_sha256` for the same reason, and it is what
        makes the paired comparison honest: the existing joint runs' 1,227 cached check
        responses stay addressable under their own hash and are never re-served here.
        """
        return self._joined(self.check_joint_context, self.check_joint_context_q)

    @property
    def check_joint_context_aids_sha256(self) -> str:
        """The reading-aids variant's batched stage hash — its own value, like every variant before it.

        The aids run's check calls address by this hash **and** by the ``-aids`` cache
        suffix **and** by the ``#aids:`` fingerprint, so they can neither serve nor
        orphan the claim-fix run's cached checks.
        """
        return self._joined(self.check_joint_context_aids,
                            self.check_joint_context_aids_q)

    @property
    def prompt_sha256(self) -> str:
        """The composite recorded in the manifest — every file this format sends."""
        return self._joined(self.extract_base, self.extract_q,
                            self.check_base, self.check_q)

    @property
    def prompt_sha256_joint(self) -> str:
        """The manifest composite for a joint run: extraction plus the batched checker."""
        return self._joined(self.extract_base, self.extract_q, self.check_joint)

    @property
    def prompt_sha256_context(self) -> str:
        """The claim-context manifest composite: extraction plus the sequential context checkers."""
        return self._joined(self.extract_base, self.extract_q,
                            self.check_context_base, self.check_context_q)

    @property
    def prompt_sha256_joint_context(self) -> str:
        """The claim-context manifest composite: extraction plus the batched context checkers.

        ``prompt_sha256`` has to describe what was actually **sent**, which is why this
        exists rather than the joint composite being reused — the manifest of a context
        run must not be mistakable for the manifest of the run it is compared against.
        """
        return self._joined(self.extract_base, self.extract_q,
                            self.check_joint_context, self.check_joint_context_q)

    @property
    def prompt_sha256_joint_context_aids(self) -> str:
        """The reading-aids manifest composite: extraction plus the batched aids checkers."""
        return self._joined(self.extract_base, self.extract_q,
                            self.check_joint_context_aids,
                            self.check_joint_context_aids_q)

    # -- rendering ----------------------------------------------------------------
    def render_extract(self, *, candidate: str, query: str | None) -> list[dict[str, str]]:
        """The extraction turn. Their prompts are single user turns and stay that way.

        No detector system message is prepended: that would be our prompt *plus* theirs,
        which is neither, and `prompt_sha256` would stop describing what was sent.
        """
        if query is not None and query.strip():
            text = self.extract_q.format(q=query, a=candidate) \
                if self.claim_format == "triplet" \
                else self.extract_q.format(q=query, r=candidate)
        else:
            if not self.extract_base:
                raise PromptError(
                    f"claim_format={self.claim_format!r} has no question-free extraction "
                    f"prompt — upstream raises NotImplementedError there "
                    f"(llm_extractor.py:59-62). This item carries no query, so the "
                    f"format cannot run on it; it should have been refused at "
                    f"construction."
                )
            text = self.extract_base.format(input_text=candidate)
        return [{"role": "user", "content": text}]

    def render_check(
        self, *, evidence: str, claim: str, query: str | None
    ) -> list[dict[str, str]]:
        """One check turn for one claim.

        Reproduces upstream's own branching (`llm_checker.py:180-198`): the triplet
        templates switch on whether a question exists, while the sub-sentence template
        has no ``_Q`` variant and instead gets the question **prepended to the
        reference**.
        """
        has_query = query is not None and query.strip()
        if self.claim_format == "subsentence":
            reference = f"{query} {evidence}" if has_query else evidence
            text = self.check_base.format(reference=reference, claim=claim)
        elif has_query:
            text = self.check_q.format(question=query, reference=evidence, claim=claim)
        else:
            text = self.check_base.format(reference=evidence, claim=claim)
        return [{"role": "user", "content": text}]

    def render_check_joint(
        self, *, evidence: str, claims: list[str]
    ) -> list[dict[str, str]]:
        """One batched check turn for several claims.

        **No ``query`` parameter, and that is the point.** The batched prompt is
        question-free for **both** benchmarks, so neither sees a question at check time —
        the reason the prompt had to be written at all.

        Upstream's batched template uses ``[BRACKET]`` placeholders where its single-claim
        templates use ``{brace}`` ones, so this substitutes rather than formats. That
        inconsistency is upstream's and is preserved rather than tidied: the file is
        byte-identical to theirs apart from the two question edits.
        """
        if not self.check_joint:
            raise PromptError(
                f"no batched checking prompt exists for claim_format="
                f"{self.claim_format!r}; batching is triplet-only."
            )
        # One claim per line, matching the label-per-line answer the prompt asks for.
        text = (self.check_joint
                .replace("[REFERENCE]", evidence)
                .replace("[CLAIMS]", "\n".join(claims)))
        return [{"role": "user", "content": text}]


    # -- the claim-context variant ------------------------------------------------
    def _require_context(self) -> None:
        if not self.check_context_base:
            raise PromptError(
                f"no claim-context checking prompt exists for claim_format="
                f"{self.claim_format!r}; the context variant is triplet-only. A "
                f"sub-sentence claim is already a sentence of the candidate, and "
                f"upstream ships no sub-sentence _Q checker to build a matched pair "
                f"from — it prepends the question to the reference instead."
            )

    def render_check_context(
        self, *, evidence: str, triplet: str, claim: str, query: str | None
    ) -> list[dict[str, str]]:
        """One sequential check turn, with the claim the triplet came from attached.

        **The vocabulary is deliberately not upstream's.**
        Upstream calls the triplet "the claim", which stops working the moment the real
        claim is in the prompt too — the model is then told to check a "claim" against a
        "claim". Here:

        * ``triplet`` is the ``("subject", "predicate", "object")`` fact **being checked**;
        * ``claim`` is the item's whole ``candidate`` — the text the triplet was
          extracted from — supplied as context and **never** itself the thing judged.

        The prompt says both in as many words, because judging the whole claim once per
        triplet would silently change the unit being checked.

        The ``_Q`` branch is upstream's own rule, unchanged: a question exists → the
        question-bearing variant. Sequential checking already sent the question on
        TRIVIA+ before this variant existed, so here the claim block is the only
        difference from today's arm.
        """
        self._require_context()
        if claim is None:
            raise PromptError(
                "the claim is required under the claim-fix variant (--claim-context); hydrate the item first "
                "(src/hydrate.py) — committed item files carry no source text"
            )
        if query is not None and query.strip():
            text = self.check_context_q.format(
                question=query, reference=evidence, triplet=triplet, claim=claim)
        else:
            text = self.check_context_base.format(
                reference=evidence, triplet=triplet, claim=claim)
        return [{"role": "user", "content": text}]

    def render_check_joint_context(
        self, *, evidence: str, triplets: list[str], claim: str, query: str | None
    ) -> list[dict[str, str]]:
        """One batched check turn with the claim, and — on TRIVIA+ — the question.

        Same vocabulary as :meth:`render_check_context`: ``triplets`` are checked,
        ``claim`` is the single candidate they were all extracted from.

        **This is where the claim-context variant differs from the plain batched checker
        on two axes at once, for TRIVIA+ only.** The plain batched checker is question-free
        on both benchmarks by design; here TRIVIA+ gets its question back and ClimateCheck
        cannot get one (``query`` is ``None`` on every row), so ClimateCheck's check prompt
        differs from the plain one by the claim block alone. Any table must say so rather
        than describing one change for both halves.

        **One claim block serves the whole batch**, because every triplet in a batch
        comes from one item and therefore from one candidate.

        Substitution is a **single pass**, unlike :meth:`render_check_joint`'s chained
        ``str.replace``: with four placeholders and one of them carrying a TRIVIA+
        article, chaining would let source text that happened to contain ``[CLAIM]`` or
        ``[FACT_TRIPLETS]`` be substituted into. Vanishingly unlikely, free to prevent.
        Keys are matched longest-first so no placeholder can shadow a longer one.
        """
        self._require_context()
        if not self.check_joint_context:
            raise PromptError(
                f"no batched claim-context prompt exists for claim_format="
                f"{self.claim_format!r}; batching is triplet-only."
            )
        has_query = query is not None and query.strip()
        template = self.check_joint_context_q if has_query else self.check_joint_context
        values = {
            "[REFERENCE]": evidence,
            "[CLAIM]": claim,
            "[FACT_TRIPLETS]": "\n".join(triplets),
        }
        if has_query:
            values["[QUESTION]"] = query
        pattern = re.compile(
            "|".join(re.escape(k) for k in sorted(values, key=len, reverse=True)))
        text = pattern.sub(lambda match: values[match.group(0)], template)
        return [{"role": "user", "content": text}]

    # -- the reading-aids variant -------------------------------------------------
    #: The omittable block, exactly as ``src/refchecker_aids.py``'s edit 2 inserts it.
    _AIDS_BRIEF_BLOCK: Final[str] = "### Reference brief:\n[REFERENCE_BRIEF]\n\n"

    def render_check_joint_context_aids(
        self, *, evidence: str, triplets: list[str], claim: str, query: str | None,
        reference_brief: str | None, summary_graph: str,
    ) -> list[dict[str, str]]:
        """:meth:`render_check_joint_context`, plus the two reading aids.

        * ``reference_brief`` ``None`` (or blank) drops the brief block, header and all —
          condition BR's rendering of a ``NO SCAFFOLDING NEEDED`` opt-out, and BR's own
          emptiness test (``value.strip()``). Any other value is shown verbatim, including
          the not-available line.
        * ``summary_graph`` is never dropped: it is the rendered graph or the
          not-available line, and a blank value is refused rather than shown empty.

        Same single-pass substitution as the claim-fix renderer, so a document, brief or
        graph that happens to contain a placeholder is never substituted into.
        """
        self._require_context()
        if not self.check_joint_context_aids:
            raise PromptError(
                f"no reading-aids checking prompt exists for claim_format="
                f"{self.claim_format!r}; the variant is triplet-only and batched-only.")
        if summary_graph is None or not str(summary_graph).strip():
            raise PromptError(
                "the summary-graph block is never omitted: pass the rendered graph or the "
                "not-available line (src/refchecker_aids.py)")
        has_query = query is not None and query.strip()
        template = (self.check_joint_context_aids_q if has_query
                    else self.check_joint_context_aids)
        show_brief = reference_brief is not None and str(reference_brief).strip()
        if not show_brief:
            if template.count(self._AIDS_BRIEF_BLOCK) != 1:
                raise PromptError("the reference-brief block is not in the aids template "
                                  "exactly once; refusing to guess what to drop")
            template = template.replace(self._AIDS_BRIEF_BLOCK, "")
        values = {
            "[REFERENCE]": evidence,
            "[CLAIM]": claim,
            "[FACT_TRIPLETS]": "\n".join(triplets),
            "[SUMMARY_GRAPH]": summary_graph,
        }
        if show_brief:
            values["[REFERENCE_BRIEF]"] = reference_brief
        if has_query:
            values["[QUESTION]"] = query
        pattern = re.compile(
            "|".join(re.escape(k) for k in sorted(values, key=len, reverse=True)))
        text = pattern.sub(lambda match: values[match.group(0)], template)
        return [{"role": "user", "content": text}]


def load_refchecker_prompts(
    claim_format: str = "triplet", *, prompt_dir: Path = PROMPT_DIR
) -> RefCheckerPromptSet:
    """Load the vendored RefChecker prompts for one claim format."""
    return RefCheckerPromptSet(claim_format, prompt_dir)


def assert_prompt_pinned(prompt_set: PromptSet, expected_sha256: str | None) -> None:
    """Fail loudly if a prompt changed since ``expected_sha256`` was recorded.

    Three clauses are load-bearing: the "SOURCE alone / do not use what you
    personally know" instruction that matches ClimateCheck's annotation semantics, the
    "generic or common-sense additions" instruction that matches TRIVIA+'s
    ``Supplementary`` class, and the deliberate tension between them measured in T5.
    """
    if expected_sha256 and prompt_set.prompt_sha256 != expected_sha256:
        raise PromptError(
            f"condition {prompt_set.condition} prompt changed: manifest records "
            f"{expected_sha256}, files hash to {prompt_set.prompt_sha256}. Every cached "
            f"response for this condition is now invalid. If the edit is intended, log "
            f"it and re-run — do not proceed on a mixed cache."
        )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--condition", default="A", choices=available_conditions())
    parser.add_argument("--demo", action="store_true",
                        help="render an example with and without a QUERY")
    args = parser.parse_args(argv)

    prompt_set = load_prompt_set(args.condition)
    print(f"condition           : {prompt_set.condition}")
    print(f"system_sha256       : {prompt_set.system_sha256}")
    print(f"user_template_sha256: {prompt_set.user_template_sha256}")
    print(f"prompt_sha256       : {prompt_set.prompt_sha256}   <- manifest + cache key")
    print(f"system chars        : {len(prompt_set.system)}")

    if args.demo:
        for title, query in (
            ("WITH a query (TRIVIA+ shape)", "Who discovered penicillin?"),
            ("WITHOUT a query (ClimateCheck shape — QUERY block omitted entirely)", None),
        ):
            print("\n" + "=" * 70)
            print(title)
            print("=" * 70)
            print(repr(prompt_set.render(
                evidence="<source document text>",
                query=query,
                candidate="Alexander Fleming discovered penicillin in 1928.",
            )[1]["content"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
