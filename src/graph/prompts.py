"""Condition ``GR``'s two prompt sets: the extractor's, and the judge's.

Two classes, because the two calls have almost nothing in common:

:class:`GraphExtractPromptSet`
    Shown **the document alone**. Substitution is ``str.replace`` on ``{{DOCUMENT}}``,
    never ``str.format`` — the frozen prompt embeds the graph template, which is a JSON
    block full of ``{`` and ``}``, and ``format`` would raise on the first one.

:class:`GraphJudgePromptSet`
    Shown the **graph instead of the document**, plus the QUERY and the CANDIDATE.

**The extractor's blindness is enforced here, not promised in prose.** It is the
property the whole condition rests on: an extractor that had seen the claim could encode
the verdict in the graph, and any accuracy gain would then measure the extractor rather
than the representation. Three independent mechanisms, each sufficient alone, and the
same three :mod:`src.briefs` uses:

1. **The input type.** :class:`DocumentInput` has three fields and none of them is the
   candidate, the query or the verdict. :meth:`GraphExtractPromptSet.render` accepts
   *only* that type, so an item's other text is not merely unused — it is unreachable
   from the call path.
2. **The template.** ``graph_extract_user.txt`` is refused at load unless the complete
   set of ``{{...}}`` slots in it is exactly ``{{DOCUMENT}}``. That is a whitelist, not a
   blocklist: a slot nobody thought to forbid fails just as loudly as one that was.
   ``{candidate}``-style tokens are refused too, in both files.
3. **The rendered request.** ``tests/graph/test_extractor_blindness.py`` renders the
   extraction messages for two items differing only in the withheld fields and asserts
   they are byte-identical, and separately asserts a sentinel present only in a withheld
   field never appears in the request.

**The judge template is refused if it carries ``{evidence}``** — the mirror-image
assertion, and the thing that makes "the graph replaces the document" a checked property
rather than a claim. This is also why :class:`GraphJudgePromptSet` is its own class
rather than a :class:`src.prompting.PromptSet`: that class *asserts* ``{evidence}`` is
present, which is exactly what a graph judge template must not have, and reusing it would
have meant relaxing an assertion to accommodate a new path. :class:`src.briefs.
BriefPromptSet` exists for the same reason and made the same call.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping

__all__ = [
    "DOCUMENT_SLOT",
    "DocumentInput",
    "GraphExtractPromptSet",
    "GraphDocJudgePromptSet",
    "GraphJudgePromptSet",
    "GraphPromptError",
    "document_input",
    "load_graph_extract_prompts",
    "load_graph_extract_slim_prompts",
    "load_graph_doc_judge_prompts",
    "load_graph_full_doc_judge_prompts",
    "load_graph_slim_judge_prompts",
    "load_graph_judge_prompts",
]

PROMPT_DIR: Final[Path] = Path(__file__).parent.parent / "prompts"

EXTRACT_SYSTEM_FILE: Final[str] = "graph_extract_system.txt"
EXTRACT_USER_FILE: Final[str] = "graph_extract_user.txt"

#: The slim extraction prompt. Derived from the full one (same wording for
#: every kept field, sections for dropped fields removed), so a full-vs-slim
#: comparison measures the schema rather than two authors' prose. The full files
#: are untouched and both arms stay runnable.
SLIM_EXTRACT_SYSTEM_FILE: Final[str] = "graph_extract_slim_system.txt"
SLIM_EXTRACT_USER_FILE: Final[str] = "graph_extract_slim_user.txt"
JUDGE_SYSTEM_FILE: Final[str] = "condition_gr_system.txt"
JUDGE_USER_FILE: Final[str] = "condition_gr_user.txt"

#: Condition ``GD``'s pair. Its own files, so its ``prompt_sha256`` differs from
#: ``GR``'s and neither arm can be served the other's cached verdicts.
DOC_JUDGE_SYSTEM_FILE: Final[str] = "condition_gd_system.txt"
DOC_JUDGE_USER_FILE: Final[str] = "condition_gd_user.txt"

#: Condition ``GS``'s pair. Its own files for the same reason ``GD``'s are
#: its own: a distinct ``prompt_sha256`` is one of the three things keeping the arms'
#: cached verdicts apart.
SLIM_JUDGE_SYSTEM_FILE: Final[str] = "condition_gs_system.txt"
SLIM_JUDGE_USER_FILE: Final[str] = "condition_gs_user.txt"

#: Condition ``GF``'s pair. Its own files, so its ``prompt_sha256`` differs
#: from ``GD``'s and ``GS``'s and none of the three can be served another's verdicts.
FULL_DOC_JUDGE_SYSTEM_FILE: Final[str] = "condition_gf_system.txt"
FULL_DOC_JUDGE_USER_FILE: Final[str] = "condition_gf_user.txt"

#: The one runtime slot in the extraction prompt, in the design doc's own notation. Filled by
#: ``str.replace``: the prompt embeds the graph template, whose JSON braces would make
#: ``str.format`` raise.
DOCUMENT_SLOT: Final[str] = "{{DOCUMENT}}"

#: Every ``{{...}}`` slot the extraction template is allowed to carry — a whitelist, so a
#: slot nobody thought to forbid fails exactly as loudly as one that was forbidden.
_ALLOWED_EXTRACT_SLOTS: Final[frozenset[str]] = frozenset({DOCUMENT_SLOT})

_DOUBLE_SLOT_RE: Final[re.Pattern[str]] = re.compile(r"\{\{[A-Za-z0-9_]+\}\}")

#: ``str.format``-style tokens that must appear in neither extraction file. They cannot
#: be *filled* here (nothing calls ``format`` on this template), so their presence means
#: someone believed they would be — which is a prompt that thinks it can see the claim.
_FORBIDDEN_EXTRACT_TOKENS: Final[tuple[str, ...]] = (
    "{candidate}", "{query}", "{claim}", "{verdict}", "{gold", "{evidence}",
)

_QUERY_BLOCK_PREFIX: Final[str] = "QUERY:"


class GraphPromptError(RuntimeError):
    """A graph prompt file is missing, malformed, or reaches for text it may not see."""


# ---------------------------------------------------------------------------------
# 1. the input projection — mechanism one of three
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class DocumentInput:
    """Everything the graph extractor is allowed to see. Nothing else exists.

    Three fields, and neither the candidate, the query nor any verdict is one of them.
    ``item_id`` and ``benchmark`` are labels, never text: they are carried for logging
    and for the store's bookkeeping and neither reaches the prompt, because
    :meth:`GraphExtractPromptSet.render` uses ``document`` alone.

    ``benchmark`` is recorded but never rendered, deliberately: a prompt that branches
    on the corpus bakes a domain difference into the instrument that measures domain
    differences, and this prompt says "document" and never "abstract" or "paper" for
    exactly that reason.
    """

    item_id: str
    benchmark: str
    document: str


def document_input(item: Mapping[str, Any]) -> DocumentInput:
    """Project a hydrated item down to the extractor's whole world."""
    document = item.get("evidence")
    if not isinstance(document, str) or not document.strip():
        raise GraphPromptError(
            f"{item.get('item_id')!r}: no evidence text. Hydrate the item first "
            f"(src/hydrate.py) — committed item files carry no source text."
        )
    return DocumentInput(item_id=str(item["item_id"]),
                         benchmark=str(item["benchmark"]), document=document)


# ---------------------------------------------------------------------------------
# 2. the prompts — mechanism two of three
# ---------------------------------------------------------------------------------

class _BaseGraphPromptSet:
    """Shared hashing, so both sets' ``prompt_sha256`` means the same thing."""

    def __init__(self, system: str, user_template: str) -> None:
        self.system = system
        self.user_template = user_template

    @property
    def prompt_sha256(self) -> str:
        """Covers both files, joined with ``\\x00`` exactly as
        :attr:`src.prompting.PromptSet.prompt_sha256` joins system and user — so editing
        either file invalidates this set's cached calls, and the hash is comparable in
        meaning with every other prompt hash in the project.
        """
        joined = f"{self.system}\x00{self.user_template}".encode("utf-8")
        return hashlib.sha256(joined).hexdigest()

    def __repr__(self) -> str:
        return (f"{type(self).__name__}("
                f"prompt_sha256={self.prompt_sha256[:12]}...)")


class GraphExtractPromptSet(_BaseGraphPromptSet):
    """The extraction call's prompts. Renders a :class:`DocumentInput` and nothing else."""

    def render(self, source: DocumentInput) -> list[dict[str, str]]:
        """Build the ``messages`` array for one extraction call.

        **Dispatches on the input type, not on a string.** Handing this anything but a
        :class:`DocumentInput` is a :class:`GraphPromptError`, and the type it accepts has
        no field for the claim, the question or the verdict.
        """
        if not isinstance(source, DocumentInput):
            raise GraphPromptError(
                f"the graph extractor renders a DocumentInput, got "
                f"{type(source).__name__}. The type is the blindness guarantee."
            )
        user = self.user_template.replace(DOCUMENT_SLOT, source.document)
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": user}]


class GraphJudgePromptSet(_BaseGraphPromptSet):
    """Condition ``GR``'s judgement prompts: the graph stands in for the document."""

    def render(self, *, graph: str, candidate: str,
               query: str | None = None) -> list[dict[str, str]]:
        """Build the ``messages`` array for one judgement call.

        **There is no ``evidence`` parameter, and that is the point.** The graph
        replaces the document; a signature that could still accept the source text would
        make "instead of" a convention rather than a property.

        The judgement prompt's QUERY rule is applied unchanged — a ``None`` query drops the
        whole block rather than emitting an empty one. Same block-splitting mechanism as
        :func:`src.prompting.build_user_message` and
        :func:`src.briefs._fill_claim_template`, so the surrounding spacing and the
        trailing newline survive.

        Substitution is one pass over the template. A graph is JSON and is dense with
        ``{`` and ``}``; because ``str.format`` never re-scans the values it substitutes,
        those braces are inert. A second pass would try to read them as fields.
        """
        template = self.user_template
        if query is not None and query.strip():
            user = template.format(graph=graph, candidate=candidate, query=query)
        else:
            blocks = template.split("\n\n")
            kept = [b for b in blocks
                    if not b.lstrip().startswith(_QUERY_BLOCK_PREFIX)]
            if len(kept) == len(blocks):
                raise GraphPromptError(
                    f"no {_QUERY_BLOCK_PREFIX!r} block found in {JUDGE_USER_FILE}; "
                    f"refusing to render a ClimateCheck item against a template that "
                    f"may emit an empty QUERY"
                )
            stripped = "\n\n".join(kept)
            if "{query}" in stripped:
                raise GraphPromptError(
                    "failed to strip the QUERY block from the graph judge template")
            user = stripped.format(graph=graph, candidate=candidate)
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": user}]


class GraphDocJudgePromptSet(_BaseGraphPromptSet):
    """Condition ``GD``'s judgement prompts: the graph beside the document.

    **The mirror image of :class:`GraphJudgePromptSet`, and deliberately a separate
    class rather than a flag on it.** That class's whole point is that its ``render``
    signature has no ``evidence`` parameter, so "the graph replaces the document" is a
    property of the code and not a convention. Adding an optional ``evidence`` argument to
    it would delete that property for both arms at once, to save one small class. This is
    the same call :class:`GraphJudgePromptSet` itself made against
    :class:`src.prompting.PromptSet`, and :class:`src.briefs.BriefPromptSet` before it.
    """

    def render(self, *, graph: str, evidence: str, candidate: str,
               query: str | None = None) -> list[dict[str, str]]:
        """Build the ``messages`` array for one judgement call.

        The judgement prompt's QUERY rule is applied unchanged — a ``None`` query drops the
        whole block rather than emitting an empty one — by the same block-splitting mechanism
        :class:`GraphJudgePromptSet` uses, so the surrounding spacing survives.

        One ``format`` pass, for :class:`GraphJudgePromptSet`'s reason: a graph is
        brace-dense JSON, and ``str.format`` never re-scans what it substitutes.
        """
        template = self.user_template
        if query is not None and query.strip():
            user = template.format(graph=graph, evidence=evidence,
                                   candidate=candidate, query=query)
        else:
            blocks = template.split("\n\n")
            kept = [b for b in blocks
                    if not b.lstrip().startswith(_QUERY_BLOCK_PREFIX)]
            if len(kept) == len(blocks):
                raise GraphPromptError(
                    f"no {_QUERY_BLOCK_PREFIX!r} block found in {DOC_JUDGE_USER_FILE}; "
                    f"refusing to render a ClimateCheck item against a template that "
                    f"may emit an empty QUERY"
                )
            stripped = "\n\n".join(kept)
            if "{query}" in stripped:
                raise GraphPromptError(
                    "failed to strip the QUERY block from the GD judge template")
            user = stripped.format(graph=graph, evidence=evidence, candidate=candidate)
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": user}]


# ---------------------------------------------------------------------------------
# loading, with the blindness rules enforced at load
# ---------------------------------------------------------------------------------

def _read_pair(system_name: str, user_name: str,
               prompt_dir: Path) -> tuple[str, str]:
    system_path, user_path = prompt_dir / system_name, prompt_dir / user_name
    for path in (system_path, user_path):
        if not path.exists():
            raise GraphPromptError(f"graph prompt file missing: {path}")
    system = system_path.read_text(encoding="utf-8")
    user_template = user_path.read_text(encoding="utf-8")
    if not system.strip():
        raise GraphPromptError(f"{system_path} is empty")
    if not user_template.strip():
        raise GraphPromptError(f"{user_path} is empty")
    return system, user_template


def _load_extract_pair(system_name: str, user_name: str,
                       prompt_dir: Path) -> GraphExtractPromptSet:
    """Load the extraction prompts, enforcing the blindness rule on the template.

    Mechanism two of three. A template that reached for the claim, the question or a
    verdict would produce graphs that had seen them, and nothing downstream would ever
    reveal it — the accuracy gain would look like structure and would be leakage. So it
    fails here, at load, before a single call.
    """
    system, user_template = _read_pair(system_name, user_name, prompt_dir)

    slots = set(_DOUBLE_SLOT_RE.findall(user_template)) | \
        set(_DOUBLE_SLOT_RE.findall(system))
    if slots != _ALLOWED_EXTRACT_SLOTS:
        extra = sorted(slots - _ALLOWED_EXTRACT_SLOTS)
        missing = sorted(_ALLOWED_EXTRACT_SLOTS - slots)
        raise GraphPromptError(
            f"the graph extraction prompt's slots are {sorted(slots)}; expected exactly "
            f"{sorted(_ALLOWED_EXTRACT_SLOTS)}."
            + (f" Unexpected: {extra}. The extractor is shown the DOCUMENT ALONE — never "
               f"the claim, the question or a verdict — and this is a whitelist "
               f"so a slot nobody thought to forbid fails just as loudly." if extra else "")
            + (f" Missing: {missing}; the document would never be substituted in."
               if missing else "")
        )
    for token in _FORBIDDEN_EXTRACT_TOKENS:
        for name, text in ((user_name, user_template),
                           (system_name, system)):
            if token in text:
                raise GraphPromptError(
                    f"{prompt_dir / name} contains {token!r}. Nothing calls `format` on "
                    f"this template, so the token could never be filled — its presence "
                    f"means the prompt was written as though the extractor could see "
                    f"that text. The extractor sees the DOCUMENT ALONE."
                )
    return GraphExtractPromptSet(system, user_template)


def load_graph_extract_prompts(
        *, prompt_dir: Path = PROMPT_DIR) -> GraphExtractPromptSet:
    """The full extraction prompts. Unchanged by the slim variant."""
    return _load_extract_pair(EXTRACT_SYSTEM_FILE, EXTRACT_USER_FILE, prompt_dir)


def load_graph_extract_slim_prompts(
        *, prompt_dir: Path = PROMPT_DIR) -> GraphExtractPromptSet:
    """The slim extraction prompts.

    Goes through the same loader, so the ``{{DOCUMENT}}`` whitelist and the
    forbidden-token scan apply identically. The extractor's blindness is a property of the
    condition, not of one prompt file, and a second loader would be a second place for it
    to be got wrong.
    """
    return _load_extract_pair(SLIM_EXTRACT_SYSTEM_FILE, SLIM_EXTRACT_USER_FILE, prompt_dir)


def load_graph_judge_prompts(*, prompt_dir: Path = PROMPT_DIR) -> GraphJudgePromptSet:
    """Load condition ``GR``'s judgement prompts.

    Refuses a template carrying ``{evidence}``. The graph replaces the document; a
    template that could still render the source would make that a convention instead of
    a property, and the arm would silently be "graph beside the document" — a different
    experiment with the same name.
    """
    system, user_template = _read_pair(JUDGE_SYSTEM_FILE, JUDGE_USER_FILE, prompt_dir)
    if "{evidence}" in user_template:
        raise GraphPromptError(
            f"{prompt_dir / JUDGE_USER_FILE} contains {{evidence}}. Condition GR shows "
            f"the judge the GRAPH INSTEAD OF the source document; a template that "
            f"can still render the source is a different arm under the same name."
        )
    for field in ("{graph}", "{candidate}", "{query}"):
        if field not in user_template:
            raise GraphPromptError(
                f"{prompt_dir / JUDGE_USER_FILE} is missing the {field} placeholder. "
                f"Rendering would fail on the first item, after the run manifest is "
                f"already on disk."
            )
    return GraphJudgePromptSet(system, user_template)


def _load_doc_judge_pair(system_file: str, user_file: str, condition: str,
                         prompt_dir: Path) -> GraphDocJudgePromptSet:
    """Load a judge template pair that shows the graph and the document.

    **Requires ``{evidence}``, where :func:`load_graph_judge_prompts` refuses it.**
    The two assertions are opposites on purpose and both are load-time: ``GR`` is
    defined by the judge not seeing the document, and ``GD``/``GS`` by it seeing the
    document, so a template that lost its ``{evidence}`` block would silently turn
    its arm into ``GR`` under a different name.
    """
    system, user_template = _read_pair(system_file, user_file, prompt_dir)
    for field in ("{graph}", "{evidence}", "{candidate}", "{query}"):
        if field not in user_template:
            raise GraphPromptError(
                f"{prompt_dir / user_file} is missing the {field} placeholder. "
                + (f"Condition {condition} shows the judge the GRAPH ALONGSIDE the "
                   f"source document; without it this arm is condition GR under "
                   f"another name."
                   if field == "{evidence}" else
                   "Rendering would fail on the first item, after the run manifest "
                   "is already on disk.")
            )
    return GraphDocJudgePromptSet(system, user_template)


def load_graph_slim_judge_prompts(
        *, prompt_dir: Path = PROMPT_DIR) -> GraphDocJudgePromptSet:
    """Load condition ``GS``'s judgement prompts."""
    return _load_doc_judge_pair(SLIM_JUDGE_SYSTEM_FILE, SLIM_JUDGE_USER_FILE,
                                "GS", prompt_dir)


def load_graph_full_doc_judge_prompts(
        *, prompt_dir: Path = PROMPT_DIR) -> GraphDocJudgePromptSet:
    """Load condition ``GF``'s judgement prompts — full graph and document."""
    return _load_doc_judge_pair(FULL_DOC_JUDGE_SYSTEM_FILE,
                                FULL_DOC_JUDGE_USER_FILE, "GF", prompt_dir)


def load_graph_doc_judge_prompts(
        *, prompt_dir: Path = PROMPT_DIR) -> GraphDocJudgePromptSet:
    """Load condition ``GD``'s judgement prompts.

    **Requires ``{evidence}``, where :func:`load_graph_judge_prompts` refuses it.** The
    two assertions are opposites on purpose and both are load-time: ``GR`` is defined by
    the judge not seeing the document and ``GD`` by it seeing the document, so a template
    that lost its ``{evidence}`` block here would silently turn this arm into ``GR`` under
    a different name — the same experiment twice, reported as two.
    """
    system, user_template = _read_pair(DOC_JUDGE_SYSTEM_FILE, DOC_JUDGE_USER_FILE,
                                       prompt_dir)
    for field in ("{graph}", "{evidence}", "{candidate}", "{query}"):
        if field not in user_template:
            raise GraphPromptError(
                f"{prompt_dir / DOC_JUDGE_USER_FILE} is missing the {field} placeholder. "
                + ("Condition GD shows the judge the GRAPH ALONGSIDE the source document"
                   "; without it this arm is condition GR under another name."
                   if field == "{evidence}" else
                   "Rendering would fail on the first item, after the run manifest is "
                   "already on disk.")
            )
    return GraphDocJudgePromptSet(system, user_template)
