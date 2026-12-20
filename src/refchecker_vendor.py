"""Vendored surface of RefChecker (amazon-science), read from the shipped 0.2.17 wheel.

    RefChecker — https://github.com/amazon-science/RefChecker
    Copyright Amazon.com, Inc. or its affiliates. Licensed under the Apache License,
    Version 2.0. Full text: http://www.apache.org/licenses/LICENSE-2.0
    Published as "Knowledge-Centric Hallucination Detection", EMNLP 2024, pp. 6953-6975.

Read from ``refchecker-0.2.17-py3-none-any.whl`` (PyPI, released 2025-05-16) on
2026-08-13 — **not** from the main branch, which has drifted from the released wheel.

**We vendor rather than depend, and that is not a preference.** ``refchecker``
requires ``anthropic >=0.29,<0.30``; this project's ``.venv`` holds ``anthropic``
0.121.0, which :mod:`src.client_anthropic` needs. pip keeps one version per package, so
installing refchecker would silently downgrade it and break that route. Verified in a
throwaway venv: ``pip install --dry-run --only-binary=:all: refchecker`` on Python 3.14
resolves ``anthropic-0.29.2``.

Only the triplet route's parsing and aggregation live here. Their label parser is
deliberately **not** vendored — our forced tool call supplies the verdict, so both of
RefChecker's silent-``Neutral`` coercion paths (``llm_checker.py:144-150`` and
``:219-230``) are unreachable rather than corrected. Their prompts are vendored as
**files** under ``src/prompts/refchecker_*.txt``, byte-verbatim, so they enter
``prompt_sha256``; attribution lives in ``src/prompts/REFCHECKER_NOTICE.md`` and never
inside the prompt bytes, which are sent to the model as-is.

**Departures from the shipped source, all deliberate:**

1. ``eval()`` → :func:`ast.literal_eval`. ``extractor_base.py:150`` evaluates a regex
   match taken straight from model output, which is arbitrary code execution from
   generated text. ``literal_eval`` accepts exactly the tuple-of-strings literals the
   patterns match and rejects everything else, falling through to the same string-split
   fallback the original uses. Behaviour is identical on every well-formed input.
2. Claims are returned as plain ``tuple[str, str, str]`` rather than ``RCClaim``.
   ``refchecker/base.py`` imports spaCy at module scope for ``RCText``; the triplet route
   never sentencizes, so vendoring the dataclass would drag in a dependency for nothing.
3. Aggregators take a flat sequence of labels. The nested ``[claim][reference_segment]``
   shape cannot arise here: one item carries one reference and
   ``max_reference_segment_length`` is 0, so segmentation never fires. The original's
   one-element unwrap is kept anyway, so a nested input behaves as it does upstream.
"""

from __future__ import annotations

import ast
import re
from typing import Final, Sequence

__all__ = [
    "ABSTAIN",
    "LABEL_CONTRADICTION",
    "LABEL_ENTAILMENT",
    "LABEL_NEUTRAL",
    "LABELS",
    "VERDICT_OF_LABEL",
    "major_agg",
    "parse_claim_triplets",
    "soft_agg",
    "strict_agg",
]

#: ``checker_base.py:37-40``. These are the strings the vendored checking prompts name,
#: and — by design — the enum of the check call's forced tool, so the prompt and
#: the output constraint agree instead of instructing two different vocabularies.
LABEL_ENTAILMENT: Final[str] = "Entailment"
LABEL_NEUTRAL: Final[str] = "Neutral"
LABEL_CONTRADICTION: Final[str] = "Contradiction"
LABELS: Final[tuple[str, ...]] = (LABEL_ENTAILMENT, LABEL_NEUTRAL, LABEL_CONTRADICTION)

#: A fourth outcome with no home in our three classes (``aggregator.py:36``). It is
#: **never** ``not_mentioned`` — the same corruption path that is closed for truncation, in
#: exactly the class pilot gate 4 is investigating. See :mod:`src.parse` for the two
#: failure kinds it maps to.
ABSTAIN: Final[str] = "Abstain"

#: The label normalisation, 1:1 and total. ``Neutral`` is defined in RefChecker's own
#: checking prompt as *"DOES NOT contain information to verify the claim"*, which is our
#: ``not_mentioned`` semantics rather than a coincidence of naming.
VERDICT_OF_LABEL: Final[dict[str, str]] = {
    LABEL_ENTAILMENT: "supported",
    LABEL_CONTRADICTION: "contradicted",
    LABEL_NEUTRAL: "not_mentioned",
}

#: ``extractor_base.py:120-129``, verbatim. Eight patterns rather than one, because the
#: model's quoting style is not fixed: every combination of single and double quotes over
#: the three slots is tried, and all matches are pooled before deduplication.
_TRIPLET_PATTERNS: Final[tuple[str, ...]] = (
    r'\(".*", ".*", ".*"\)',
    r'\(".*", ".*", \'.*\'\)',
    r'\(".*", \'.*\', ".*"\)',
    r'\(\'.*\', ".*", ".*"\)',
    r'\(".*", \'.*\', \'.*\'\)',
    r'\(\'.*\', ".*", \'.*\'\)',
    r'\(\'.*\', \'.*\', ".*"\)',
    r'\(\'.*\', \'.*\', \'.*\'\)',
)

#: ``extractor_base.py:139``. The prompt states the output format as
#: ``("subject", "predicate", "object")``, and models echo it back; upstream drops that
#: exact tuple so a format echo is never scored as a fact.
_TEMPLATE_ECHO: Final[tuple[str, str, str]] = ("subject", "predicate", "object")

_TRIPLE_LENGTH: Final[int] = 3


def _parse_triplets(pattern: str, text: str) -> list[tuple[str, str, str]]:
    """Port of ``extractor_base._parse_triplets`` (``:145-164``), ``eval`` removed.

    The three filters are upstream's and are kept exactly: wrong arity, any non-string
    element, and any empty string all drop the match silently.
    """
    triplets: list[tuple[str, str, str]] = []
    for match in re.findall(pattern, text):
        parts: Sequence[object]
        try:
            parsed = ast.literal_eval(match)
            parts = parsed if isinstance(parsed, (tuple, list)) else [parsed]
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            # Upstream's bare-except fallback: treat the match as a comma-separated
            # string and strip the wrapping parentheses.
            split = match.split(", ")
            if split and split[0].startswith("("):
                split[0] = split[0][1:]
            if split and split[-1].endswith(")"):
                split[-1] = split[-1][:-1]
            parts = split
        if len(parts) != _TRIPLE_LENGTH:
            continue
        if any(not isinstance(element, str) for element in parts):
            continue
        if any(len(element) == 0 for element in parts):  # type: ignore[arg-type]
            continue
        triplets.append(tuple(parts))  # type: ignore[arg-type]
    return triplets


def parse_claim_triplets(text: str) -> list[tuple[str, str, str]]:
    """Port of ``extractor_base._parse_claim_triplets`` (``:118-143``).

    Pools matches from all eight quoting patterns, then deduplicates **preserving first
    occurrence** and drops the format echo. Returns ``[]`` when nothing parses.

    **An empty list is not an abstention.** Upstream cannot tell the two apart — both
    reach ``strict_agg`` as ``[]`` and come back ``"Abstain"`` — and on the *triplet*
    route the distinction matters more, not less: neither triplet-extraction prompt ever
    offers the model the word ``Abstain`` (only the sub-sentence prompts do), so an empty
    result here means the parse found nothing, not that the text carried no claim. The
    caller must record those as two different failure kinds.
    """
    pooled: list[tuple[str, str, str]] = []
    for pattern in _TRIPLET_PATTERNS:
        pooled += _parse_triplets(pattern, text)

    deduplicated: list[tuple[str, str, str]] = []
    for triplet in pooled:
        if triplet not in deduplicated and triplet != _TEMPLATE_ECHO:
            deduplicated.append(triplet)
    return deduplicated


def strip_extraction_preamble(text: str) -> str:
    """Port of ``parse_claims``'s prefix handling as the triplet route calls it.

    ``llm_extractor.py:162`` invokes ``self.parse_claims(res, '###')``, and
    ``extractor_base.py:82-87`` then strips everything up to and **including** the first
    ``###`` in the *model's own* response — the guard means a response with no ``###`` is
    left alone.

    Faithful, and mildly hazardous: a model that opens with a heading of its own
    discards whatever preceded it. Kept because it is upstream's behaviour and because
    our prompt ends with ``### KG:``, which models routinely echo.
    """
    stripped = text.strip()
    if "###" in stripped:
        return stripped[stripped.index("###") + len("###"):]
    return stripped


def says_abstain(text: str) -> bool:
    """Whether an extraction response is a literal ``Abstain``.

    **On the triplet route this should never be true**, and that is the point of
    checking rather than assuming: neither triplet-extraction prompt contains the word
    ``Abstain`` — only the sub-sentence/claim prompts offer it — so a model producing it
    here invented it. Matched as a standalone token so a triplet whose object happens to
    contain the word does not trip it.
    """
    return re.search(r"\bAbstain\b", text, re.IGNORECASE) is not None


def _unwrap(results: Sequence[object]) -> list[object]:
    """Upstream's one-element unwrap, shared by all three aggregators.

    ``aggregator.py:38-41`` etc.: a ``[[label], [label]]`` shape — one reference segment
    per claim — is flattened before aggregating. Cannot arise on our route (one reference,
    no segmentation), kept so a nested input behaves as it does upstream.
    """
    materialised = list(results)
    if materialised and all(
        isinstance(r, (list, tuple)) and len(r) == 1 for r in materialised
    ):
        return [r[0] for r in materialised]  # type: ignore[index]
    return materialised


def strict_agg(results: Sequence[object]) -> str:
    """Port of ``aggregator.py:33-49``. Zero tolerance for anything but entailment.

    Any ``Contradiction`` wins outright; otherwise any ``Neutral`` wins; only an
    all-``Entailment`` list returns ``Entailment``. An empty list is ``Abstain``.

    **This rule makes ``supported`` harder to reach as the triplet count rises**, with
    the detector behaving identically. At a 0.9 per-triplet entailment rate an item with
    three triplets is ``supported`` 73% of the time and one with five 59%, and everything
    that falls out lands in ``not_mentioned`` — the very class pilot gate 4 found this
    detector over-calling (1.79x on ClimateCheck at n=600). That is why :func:`major_agg`
    is computed alongside it on the same per-triplet labels: it separates "the detector
    abstained" from "our roll-up rule abstained". Registered as a prediction before the
    run, rather than explained afterwards.
    """
    if not results:
        return ABSTAIN
    unwrapped = _unwrap(results)
    verdict = LABEL_ENTAILMENT
    for result in unwrapped:
        if result == LABEL_CONTRADICTION:
            return LABEL_CONTRADICTION
        if result == LABEL_NEUTRAL:
            verdict = LABEL_NEUTRAL
    return verdict


def soft_agg(results: Sequence[object]) -> dict[str, float]:
    """Port of ``aggregator.py:4-30``. The share of triplets in each class.

    **Returns a distribution, not a label**, so it cannot go into a confusion matrix
    or a balanced-accuracy cell without a threshold. Reported as a descriptive statistic
    for the error taxonomy; :func:`strict_agg` carries the headline and
    :func:`major_agg` is the sensitivity check.
    """
    empty = {LABEL_ENTAILMENT: 0.0, LABEL_NEUTRAL: 0.0,
             LABEL_CONTRADICTION: 0.0, ABSTAIN: 0.0}
    if not results:
        return {**empty, ABSTAIN: 1.0}
    unwrapped = _unwrap(results)
    tally = dict(empty)
    for result in unwrapped:
        if result not in tally:
            raise ValueError(
                f"soft_agg received {result!r}, which is not one of {sorted(tally)}. "
                f"A label outside RefChecker's three is a parse failure and must never "
                f"reach aggregation — it would silently become an abstention."
            )
        tally[str(result)] += 1.0
    return {key: value / len(unwrapped) for key, value in tally.items()}


def major_agg(results: Sequence[object]) -> str:
    """Port of ``aggregator.py:52-63``. Plurality vote over the triplet labels.

    Ties go to the label seen first, which is ``Counter.most_common``'s insertion-order
    behaviour and is what upstream relies on. Unlike :func:`strict_agg` this has no
    built-in drift toward ``Neutral`` as the triplet count grows, which is exactly why
    both are reported.
    """
    if not results:
        return ABSTAIN
    unwrapped = _unwrap(results)
    counts: dict[str, int] = {}
    for result in unwrapped:
        counts[str(result)] = counts.get(str(result), 0) + 1
    return max(counts, key=lambda label: counts[label])
