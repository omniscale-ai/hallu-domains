"""Conditions ``AL`` and ``AN`` — condition A's task with lenient system prompts.

AL runs raw Sonnet 5.5 with a prompt that is far more lenient about `not_mentioned`, as an
extension that does not replace the normal prompt used before; AN is a third raw prompt: AL
with an explicit "Do not use the verdict not_mentioned for:" list. So the pins come in two halves: each new condition is exactly the
approved text, and condition A is byte-for-byte what every earlier raw run was asked.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
from pathlib import Path

import pytest

from src.prompting import (
    LENIENT_CONDITION, LENIENT_LIST_CONDITION, PROMPT_DIR, _CONDITIONS,
    available_conditions, load_prompt_set,
)

#: Condition A's `prompt_sha256`, pinned literally here too: the lenient prompt is the
#: one most likely to be "tidied" into A's file, and that would re-address every
#: condition-A verdict in the cache and change what every raw baseline means.
CONDITION_A_PROMPT_SHA: str = (
    "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee")

#: The approved lenient system prompt.
LENIENT_SYSTEM_SHA: str = (
    "c619974d2a6f3c1985df2bb8d62cb3594f4305e7220e28ffdc977096f9be4f17")
#: ...and the condition's `prompt_sha256` (system + A's user template), which is what the
#: manifest records and the cache key mixes in.
LENIENT_PROMPT_SHA: str = (
    "c0754da684d50925bb07a7e3aa12367c7b384aeadf9e9a70a86a0fcd78fb25b4")


class TestThePrompt:

    def test_the_code_is_AL(self) -> None:
        assert LENIENT_CONDITION == "AL"

    def test_condition_A_is_untouched(self) -> None:
        assert load_prompt_set("A").prompt_sha256 == CONDITION_A_PROMPT_SHA
        assert _CONDITIONS["A"] == ("condition_a_system.txt", "condition_a_user.txt")

    def test_the_system_prompt_is_the_approved_text(self) -> None:
        prompt_set = load_prompt_set(LENIENT_CONDITION)
        assert prompt_set.system_sha256 == LENIENT_SYSTEM_SHA
        assert prompt_set.prompt_sha256 == LENIENT_PROMPT_SHA
        raw = (PROMPT_DIR / "condition_al_system.txt").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == LENIENT_SYSTEM_SHA
        assert b"\r\n" not in raw, "LF line endings, like every other prompt file"

    def test_the_user_template_is_A_s_file_not_a_copy(self) -> None:
        assert _CONDITIONS[LENIENT_CONDITION][1] == _CONDITIONS["A"][1]
        assert (load_prompt_set(LENIENT_CONDITION).user_template
                == load_prompt_set("A").user_template)

    def test_it_hashes_differently_from_A(self) -> None:
        assert LENIENT_PROMPT_SHA != CONDITION_A_PROMPT_SHA

    @pytest.mark.parametrize("query", [None, "What did the study find?"])
    def test_the_user_turn_is_byte_identical_to_A(self, query: str | None) -> None:
        """The system prompt is the whole of the difference, with and without a QUERY."""
        kwargs = dict(evidence="Some abstract text.", candidate="A claim.", query=query)
        a = load_prompt_set("A").render(**kwargs)
        lenient = load_prompt_set(LENIENT_CONDITION).render(**kwargs)
        assert a[1] == lenient[1]
        assert a[0]["role"] == lenient[0]["role"] == "system"
        assert a[0]["content"] != lenient[0]["content"]

    def test_it_keeps_the_three_verdicts_and_offers_no_fourth(self) -> None:
        system = load_prompt_set(LENIENT_CONDITION).system
        for verdict in ("supported", "contradicted", "not_mentioned"):
            assert f"  {verdict}" in system
        assert '"Unsure" is not available' in system

    def test_it_reserves_not_mentioned_for_no_evidence_either_way(self) -> None:
        """The two sentences that make it lenient, so an edit that drops them fails."""
        system = load_prompt_set(LENIENT_CONDITION).system
        assert "central claim" in system
        assert "Choose not_mentioned only when the SOURCE gives no evidence either way." \
            in system


class TestRegistration:

    def test_it_is_a_prompting_condition(self) -> None:
        assert LENIENT_CONDITION in available_conditions()
        assert load_prompt_set(LENIENT_CONDITION).condition == LENIENT_CONDITION

    def test_a_manifest_for_this_condition_passes_its_own_gate(self) -> None:
        from src.manifest import _VALID_CONDITIONS, RunManifest

        assert LENIENT_CONDITION in _VALID_CONDITIONS
        manifest = RunManifest(
            run_id=f"20261005T000000Z_cond{LENIENT_CONDITION}_effort_high",
            started_utc="", prompt_condition=LENIENT_CONDITION,
            sub_condition="effort_high",
            items_path="items/items_mirror_pilot_scientific.jsonl",
            prompt_sha256=LENIENT_PROMPT_SHA, items_sha256="y" * 64,
        )
        manifest.assert_ready_to_run()

    def test_it_files_beside_condition_A_with_its_own_slug(self) -> None:
        from src.paths import (
            DETECTOR_BY_CONDITION, auto_tables_name, condition_of, detector_folder,
        )

        run_id = f"20261005T000000Z_cond{LENIENT_CONDITION}_effort_high"
        assert condition_of(run_id) == LENIENT_CONDITION
        assert DETECTOR_BY_CONDITION[LENIENT_CONDITION] == "raw_llm"
        assert detector_folder(run_id) == "raw_llm"
        assert auto_tables_name("effort_high", "claude-sonnet-5-5-cc",
                                prompt_condition=LENIENT_CONDITION) == (
            "tables_lenient_effort_high_claude_sonnet_5_5_cc")
        # condition A still adds nothing to the generated name
        assert auto_tables_name("effort_high", "claude-sonnet-5-5-cc") == (
            "tables_effort_high_claude_sonnet_5_5_cc")

    def test_the_runner_accepts_it_as_a_condition(self) -> None:
        from src import run as run_mod

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
            run_mod._main(["--help"])
        assert f"'{LENIENT_CONDITION}' is 'A' with a LENIENT system prompt" in (
            " ".join(buffer.getvalue().split()))


class TestCacheSeparation:

    def test_its_cache_keys_never_collide_with_condition_A(self) -> None:
        """Different `prompt_condition` and different `prompt_sha256`: either alone
        separates the keys, so a lenient run can never be served a condition-A answer."""
        from src.client import OpenRouterClient

        client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
        common = dict(item_id="i1", sub_condition="effort_high")
        a = client.cache_key(prompt_condition="A", prompt_sha256=CONDITION_A_PROMPT_SHA,
                             **common)
        lenient = client.cache_key(prompt_condition=LENIENT_CONDITION,
                                   prompt_sha256=LENIENT_PROMPT_SHA, **common)
        assert lenient != a
        assert client.cache_key(prompt_condition=LENIENT_CONDITION,
                                prompt_sha256=CONDITION_A_PROMPT_SHA, **common) != a
        assert client.cache_key(prompt_condition="A", prompt_sha256=LENIENT_PROMPT_SHA,
                                **common) != a


# =====================================================================================
# The third raw prompt: AN — AL plus an explicit "do not use not_mentioned" list
# =====================================================================================

#: The approved third prompt (its framing line later rewritten, and the "whose point is it" rule
#: added after that) and its condition hash. Before the framing rewrite: system 48c5e66fb6ea…, condition
#: c43131bff0d2…, the prompt of AN's earliest runs; between the two: 54ed1fa80a14… /
#: b893a5dae8b0… (never run).
LENIENT_LIST_SYSTEM_SHA: str = (
    "cb63f17d956821d21f3fbc0e1291e364b19e6da956eafdaa0e7cbd4e6d39d46d")
LENIENT_LIST_PROMPT_SHA: str = (
    "b3e89c963db3482ff1abca226050c2868c356ab0f9ba4d93335503578c14a468")

#: The only edits that turn AL's system prompt into AN's. "Everything else is word for
#: word the same" is checked by re-deriving AN from AL with exactly these, so any further,
#: undeclared change fails here rather than going unnoticed.
AN_FROM_AL_EDITS: tuple[tuple[str, str], ...] = (
    # general framing stays excused, "according to ..." goes, and a
    # speaker the candidate names must be the one the source gives the claim to.
    ('      * framing such as "new research shows", "scientists say" or\n'
     '        "according to ..."; judge the claim being reported;\n',
     '      * general framing such as "new research shows" or "scientists say";\n'
     '        judge the claim being reported. A speaker the CANDIDATE names (a\n'
     '        particular person or organisation) is part of the claim: the SOURCE\n'
     '        must give the claim to that speaker, and if it gives the claim to\n'
     '        someone else, answer contradicted;\n'),
    ("  - Judge the central claim, not every word. None of these is a reason for\n"
     "    not_mentioned on its own:\n",
     "  - Judge the central claim, not every word. Do not use the verdict\n"
     "    not_mentioned for:\n"),
    ("      * incidental details that do not change the point.\n",
     "      * incidental details that do not change the point;\n"
     "      * a claim that is somewhat broader or stronger than what the SOURCE\n"
     "        reports, when the SOURCE clearly points the same way;\n"
     "      * a figure that differs from the SOURCE's only by rounding or a small\n"
     "        margin;\n"
     "      * a point the SOURCE makes as background, in its introduction or as an\n"
     "        assumption, rather than as its own result;\n"
     "      * a link between two things that the SOURCE clearly connects, even if\n"
     "        it does not spell the link out in the CANDIDATE's words.\n"),
    ("    that fact. A different value is contradicted; a fact the SOURCE never\n"
     "    gives is not_mentioned.\n",
     "    that fact. A clearly different value is contradicted; a fact the SOURCE\n"
     "    never gives is not_mentioned.\n"),
    # whose point the candidate is about — a statement about someone's view is backed up by the
    # source reporting that view; someone's view stated as an established finding is not what the source says.
    ("    never gives is not_mentioned.\n"
     "  - If the SOURCE supports one part of the central claim and contradicts\n",
     "    never gives is not_mentioned.\n"
     "  - Match the CANDIDATE to whose point it is. A CANDIDATE about what a person\n"
     "    or group expects, believes or says is supported when the SOURCE reports\n"
     "    them expecting, believing or saying it, even though that is their view\n"
     "    and not the SOURCE's own finding. A CANDIDATE that states as an\n"
     "    established finding what the SOURCE only reports as other people's view\n"
     "    or expectation does not say what the SOURCE says; prior work the SOURCE\n"
     "    cites as background still counts, as above.\n"
     "  - If the SOURCE supports one part of the central claim and contradicts\n"),
)


class TestTheThirdPrompt:

    def test_the_code_is_AN(self) -> None:
        assert LENIENT_LIST_CONDITION == "AN"
        assert LENIENT_LIST_CONDITION not in ("A", LENIENT_CONDITION)

    def test_it_is_AL_plus_exactly_the_declared_edits(self) -> None:
        text = load_prompt_set(LENIENT_CONDITION).system
        for old, new in AN_FROM_AL_EDITS:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        assert text == load_prompt_set(LENIENT_LIST_CONDITION).system

    def test_the_system_prompt_is_the_approved_text(self) -> None:
        prompt_set = load_prompt_set(LENIENT_LIST_CONDITION)
        assert prompt_set.system_sha256 == LENIENT_LIST_SYSTEM_SHA
        assert prompt_set.prompt_sha256 == LENIENT_LIST_PROMPT_SHA
        raw = (PROMPT_DIR / "condition_an_system.txt").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == LENIENT_LIST_SYSTEM_SHA
        assert b"\r\n" not in raw

    def test_A_and_AL_are_untouched(self) -> None:
        assert load_prompt_set("A").prompt_sha256 == CONDITION_A_PROMPT_SHA
        assert load_prompt_set(LENIENT_CONDITION).prompt_sha256 == LENIENT_PROMPT_SHA

    def test_the_user_template_is_A_s_file(self) -> None:
        assert _CONDITIONS[LENIENT_LIST_CONDITION][1] == _CONDITIONS["A"][1]
        kwargs = dict(evidence="Some abstract text.", candidate="A claim.",
                      query="What did the study find?")
        assert (load_prompt_set(LENIENT_LIST_CONDITION).render(**kwargs)[1]
                == load_prompt_set("A").render(**kwargs)[1])

    def test_it_says_do_not_use_not_mentioned_and_keeps_three_verdicts(self) -> None:
        system = load_prompt_set(LENIENT_LIST_CONDITION).system
        assert "Do not use the verdict\n    not_mentioned for:" in system
        assert system.count("\n      * ") == 8
        assert '"Unsure" is not available' in system

    def test_registration(self) -> None:
        from src.manifest import _VALID_CONDITIONS
        from src.paths import DETECTOR_BY_CONDITION, auto_tables_name, detector_folder

        assert LENIENT_LIST_CONDITION in available_conditions()
        assert LENIENT_LIST_CONDITION in _VALID_CONDITIONS
        assert DETECTOR_BY_CONDITION[LENIENT_LIST_CONDITION] == "raw_llm"
        assert detector_folder("20261005T000000Z_condAN_effort_high") == "raw_llm"
        assert auto_tables_name("effort_high", "claude-sonnet-5-5-cc",
                                prompt_condition=LENIENT_LIST_CONDITION) == (
            "tables_lenient2_effort_high_claude_sonnet_5_5_cc")

    def test_the_runner_accepts_it(self) -> None:
        from src import run as run_mod

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
            run_mod._main(["--help"])
        assert f"'{LENIENT_LIST_CONDITION}' is '{LENIENT_CONDITION}' with an explicit" in (
            " ".join(buffer.getvalue().split()))

    def test_its_cache_keys_never_collide_with_A_or_AL(self) -> None:
        from src.client import OpenRouterClient

        client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
        common = dict(item_id="i1", sub_condition="effort_high")
        keys = {
            client.cache_key(prompt_condition="A", prompt_sha256=CONDITION_A_PROMPT_SHA,
                             **common),
            client.cache_key(prompt_condition=LENIENT_CONDITION,
                             prompt_sha256=LENIENT_PROMPT_SHA, **common),
            client.cache_key(prompt_condition=LENIENT_LIST_CONDITION,
                             prompt_sha256=LENIENT_LIST_PROMPT_SHA, **common),
        }
        assert len(keys) == 3
