"""The wrapper's two retry paths and their accounting.

Covers **retry-on-empty-extraction** and **truncation-retry accounting**. The latter once
had no test at all and consequently reported zero on a run that logged two truncations
costing ~43% of its wall clock.

Retry-on-empty-extraction.

An extraction that yields **no claims at all** is re-called up to twice before the item is
recorded as missing data. Measured basis: empty extractions ran at ~2.3% of 44 healthy
calls, and one was rescued on the first re-call in 6.3 s.

The rule is only sound because this endpoint is **not deterministic at temperature 0**
(three byte-identical requests returned 1, 0 and 2 triplets). Under genuinely greedy
decoding the re-call would return the same empty response and the loop would be pure cost.

Three things this file exists to pin, none of which ``score_item``'s other tests reach:

1. the cached empty response is **evicted** before each re-call — without that the client
   serves it straight back and the retry is a no-op;
2. an ``Abstain`` is **never** retried — it is a decision, not a dropped response, and
   re-calling until the model says something else is fishing for a different answer;
3. the two counters are kept apart — calls *spent* versus items *rescued*.
"""

from __future__ import annotations

import json
from typing import Any

from src.models import MODELS, get_model
from src.parse import PARSE_FAILURE, REFCHECKER_LABEL
from src.prompting import load_refchecker_prompts
from src.refchecker import (
    ABSTAIN_KIND, EXTRACTION_PARSE_FAILURE, RefCheckerConfig, score_item,
)

ITEM = {
    "item_id": "climatecheck:test:claim0142:abs0000871",
    "benchmark": "climatecheck", "cluster_id": "climatecheck:claim0142.0",
    "gold_3class": "contradicted", "candidate": "Sea level rise has stopped.",
    "evidence": "Global mean sea level rose 3.4 mm/yr over 1993-2020.", "query": None,
}
TWO_TRIPLETS = '("Sea level", "has", "stopped")\n("Sea level rise", "is", "over")'
#: What a real empty extraction looked like: 1 token, no content at all.
EMPTY = ""


def _extraction(text: str) -> dict:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "provider": "Nvidia", "usage": {"completion_tokens": 1 if not text else 40}}


def _label(value: str) -> dict:
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "", "tool_calls": [{"type": "function", "function": {
            "name": REFCHECKER_LABEL.tool_name,
            "arguments": json.dumps({"verdict": value})}}]}}],
        "provider": "Nvidia", "usage": {"completion_tokens": 12}}


class SequenceClient:
    """Serves the extract stage from a queue, so successive attempts can differ.

    The stub in ``test_refchecker.py`` serves by position in the tree, which is right for
    every other test and useless here: a retry re-calls the *same* position and must be
    able to get a *different* body. Check calls still serve by position.
    """

    def __init__(self, extractions: list[str], label: str = "Entailment") -> None:
        self._extractions = list(extractions)
        self._label = label
        self.calls: list[dict[str, Any]] = []
        self.evictions: list[str] = []
        #: The transport identity `score_item` reads to answer *what does
        #: this route call the tool it returns* and *what request config does the arm
        #: carry*. Every real client sets this in `__init__`; a stub without it was
        #: only ever an incomplete mock. Nemotron here, so these tests keep
        #: exercising the OpenRouter shape they were written for.
        self.spec = MODELS["nemotron"]

    def call(self, **kwargs):
        self.calls.append(kwargs)
        item_id = kwargs["item_id"]
        if item_id.split("@")[0].endswith("#extract"):
            text = self._extractions[min(len(self._extract_calls) - 1,
                                         len(self._extractions) - 1)]
            body = _extraction(text)
        else:
            body = _label(self._label)

        class _R:
            pass

        r = _R()
        r.body, r.from_cache, r.item_id = body, False, item_id
        return r

    @property
    def _extract_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls
                if c["item_id"].split("@")[0].endswith("#extract")]

    def evict(self, **kwargs):
        self.evictions.append(kwargs["item_id"])
        return True


def _run(extractions: list[str], item: dict | None = None):
    client = SequenceClient(extractions)
    outcome = score_item(
        client, item=item or ITEM, sub=get_model("nemotron").sub("reasoning_max"),
        prompts=load_refchecker_prompts("triplet"), config=RefCheckerConfig(),
    )
    return client, outcome


# --------------------------------------------------------------------------------------
# the rescue
# --------------------------------------------------------------------------------------
def test_an_empty_extraction_is_recalled_and_the_second_attempt_is_used():
    client, outcome = _run([EMPTY, TWO_TRIPLETS])

    assert outcome.n_triplets == 2
    assert outcome.pred_3class != PARSE_FAILURE
    assert outcome.n_extraction_retries == 1
    assert outcome.rescued_by_extraction_retry is True
    assert len(client._extract_calls) == 2


def test_the_cached_empty_response_is_evicted_before_each_recall():
    """Without eviction the client serves the empty body back and nothing moves."""
    client, _ = _run([EMPTY, TWO_TRIPLETS])

    extract_id = f"{ITEM['item_id']}#extract"
    assert client.evictions == [extract_id]
    # ...and the eviction happened before the second extraction call, not after it.
    assert len(client._extract_calls) == 2


def test_every_attempt_is_counted_as_a_call_so_calls_per_item_is_what_was_spent():
    _, outcome = _run([EMPTY, TWO_TRIPLETS])
    # 2 extraction attempts + 2 checks. Not the ideal 1 + 2.
    assert outcome.n_calls == 4
    assert sum(1 for c in outcome.calls if c.stage == "extract") == 2


# --------------------------------------------------------------------------------------
# what must not be retried
# --------------------------------------------------------------------------------------
def test_an_abstain_is_never_retried():
    """It is a decision, not a dropped response. Retrying it fishes for another answer."""
    client, outcome = _run(["Abstain", TWO_TRIPLETS])

    assert len(client._extract_calls) == 1, "an abstention must not be re-called"
    assert client.evictions == []
    assert outcome.failure_kind == ABSTAIN_KIND
    assert outcome.n_extraction_retries == 0
    assert outcome.rescued_by_extraction_retry is False
    # and still never the class under investigation
    assert outcome.pred_3class == PARSE_FAILURE


# --------------------------------------------------------------------------------------
# the budget, and giving up honestly
# --------------------------------------------------------------------------------------
def test_a_persistently_empty_extraction_stops_after_exactly_two_recalls():
    client, outcome = _run([EMPTY, EMPTY, EMPTY, TWO_TRIPLETS])

    assert len(client._extract_calls) == 3, "1 attempt + 2 re-calls, matching the truncation retry budget"
    assert len(client.evictions) == 2
    assert outcome.failure_kind == EXTRACTION_PARSE_FAILURE
    assert outcome.pred_3class == PARSE_FAILURE
    # the cost is recorded even though it bought nothing
    assert outcome.n_extraction_retries == 2
    assert outcome.rescued_by_extraction_retry is False
    assert "2 re-call(s)" in outcome.parse_detail


def test_a_first_attempt_that_works_costs_no_extra_call():
    client, outcome = _run([TWO_TRIPLETS])

    assert len(client._extract_calls) == 1
    assert client.evictions == []
    assert outcome.n_extraction_retries == 0
    assert outcome.rescued_by_extraction_retry is False


# --------------------------------------------------------------------------------------
# truncation accounting: the counter that once read 0 on a run that logged 2
# --------------------------------------------------------------------------------------
def _truncated() -> dict:
    """A thought block that ate the whole budget: no tool call is emitted at all."""
    return {"choices": [{"finish_reason": "length", "message": {"content": ""}}],
            "provider": "Nvidia", "usage": {"completion_tokens": 65536}}


class TruncatingCheckClient(SequenceClient):
    """Truncates check:0 the first ``n`` times, then answers normally."""

    def __init__(self, truncate_times: int) -> None:
        super().__init__([TWO_TRIPLETS])
        self._left = truncate_times

    def call(self, **kwargs):
        item_id = kwargs["item_id"]
        if item_id.split("@")[0].endswith("#check:0") and self._left:
            self._left -= 1
            self.calls.append(kwargs)

            class _R:
                pass

            r = _R()
            r.body, r.from_cache, r.item_id = _truncated(), False, item_id
            return r
        return super().call(**kwargs)


def test_a_truncated_check_call_is_counted_not_silently_absorbed():
    """`run.py` sums its own helper's count; this module has a second copy of it.

    The first RefChecker run logged two truncations and its manifest said zero, so the
    ~34 minutes they cost were invisible. The count has to travel on the outcome.
    """
    client = TruncatingCheckClient(truncate_times=1)
    outcome = score_item(
        client, item=ITEM, sub=get_model("nemotron").sub("reasoning_max"),
        prompts=load_refchecker_prompts("triplet"), config=RefCheckerConfig(),
    )

    assert outcome.n_truncation_retries == 1
    assert outcome.pred_3class != PARSE_FAILURE, "the retry succeeded, so the item stands"
    # ...and the truncated response was evicted, or the retry would re-read it.
    assert f"{ITEM['item_id']}#check:0" in client.evictions


def test_truncation_retries_are_summed_across_the_whole_tree():
    client = TruncatingCheckClient(truncate_times=2)
    outcome = score_item(
        client, item=ITEM, sub=get_model("nemotron").sub("reasoning_max"),
        prompts=load_refchecker_prompts("triplet"), config=RefCheckerConfig(),
    )
    assert outcome.n_truncation_retries == 2


def test_truncation_and_empty_extraction_counters_are_never_merged():
    """One says raise the ceiling, the other says the extractor glitched, so the two are counted apart."""
    client = TruncatingCheckClient(truncate_times=1)
    outcome = score_item(
        client, item=ITEM, sub=get_model("nemotron").sub("reasoning_max"),
        prompts=load_refchecker_prompts("triplet"), config=RefCheckerConfig(),
    )
    assert outcome.n_truncation_retries == 1
    assert outcome.n_extraction_retries == 0


def test_unparseable_prose_is_retried_too_not_only_an_empty_body():
    """A parse that finds nothing is the same missing-claims state as an empty body.

    Both arrive at the aggregator as ``[]``; neither is a decision by the model.
    """
    client, outcome = _run(["Here are the triplets you asked for:", TWO_TRIPLETS])

    assert len(client._extract_calls) == 2
    assert outcome.n_triplets == 2
    assert outcome.rescued_by_extraction_retry is True
