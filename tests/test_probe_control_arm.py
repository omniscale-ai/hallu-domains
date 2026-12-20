"""The thinking probe's tools-off control arm, and the forced-tool conclusion it makes possible.

**No network calls.** Pure arm-resolution and conclusion logic over synthetic results.

The probe used to force the tool call on every arm. That held constant the variable which
actually decided the outcome — on Gemma, forcing drops reasoning tokens 238 → 0 — so the
probe varied the thinking knob six ways and reported a confident *"this endpoint does not
serve thinking"* about a model that thinks perfectly well without a forced tool.

The regression these tests exist to prevent is **silent omission**: a future model where
nobody remembers to add a control, and the probe quietly returns the same false null.
"""

from __future__ import annotations

import pytest

from src.models import MODELS, SubCondition, ThinkingControl
from src.probe_thinking import (
    CONTROL_SUFFIX,
    DEFAULT_ARMS,
    ArmResult,
    ProbeReport,
    _conclude,
    _resolve_arms,
)


def _arm(
    name: str, *, reasoning_tokens: list[int], n_succeeded: int = 2,
) -> dict:
    r = ArmResult(arm=name, control="x", request="x")
    r.n_attempted = 2
    r.n_succeeded = n_succeeded
    r.reasoning_tokens = list(reasoning_tokens)
    return r.summary()


def _report(arms: list[dict]) -> ProbeReport:
    rep = ProbeReport(
        model_key="k", model_id="m", provider_tag="p", quantization="unknown",
        started_utc="2026-08-06T00:00:00+00:00", n_items=2, item_ids=["a", "b"],
        prompt_sha256="h",
    )
    rep.arms = arms
    return rep


# =====================================================================================
# the control arm is derived, not remembered
# =====================================================================================
class TestControlArmIsAutomatic:
    def test_it_is_added_without_anyone_asking(self) -> None:
        """Derived, because the failure mode is omission on the *next* model."""
        names = [n for n, _ in _resolve_arms(MODELS["gemma-free"], DEFAULT_ARMS)]
        assert any(n.endswith(CONTROL_SUFFIX) for n in names)

    def test_it_runs_first(self) -> None:
        """Later arms must be read against a measured answer, not an assumption."""
        names = [n for n, _ in _resolve_arms(MODELS["gemma-free"], DEFAULT_ARMS)]
        assert names[0].endswith(CONTROL_SUFFIX)

    def test_it_sends_no_tool_but_is_otherwise_identical(self) -> None:
        """Only one variable may differ, or the comparison proves nothing."""
        resolved = dict(_resolve_arms(MODELS["gemma-free"], DEFAULT_ARMS))
        control = resolved["thinking_on__no_tools"]
        source = MODELS["gemma-free"].sub("thinking_on")
        assert control.send_tools is False
        assert source.send_tools is True
        for attr in ("reasoning", "max_tokens", "control", "system_prefix",
                     "thinking_enabled", "extra_body"):
            assert getattr(control, attr) == getattr(source, attr), attr

    def test_no_control_when_nothing_asks_for_thinking(self) -> None:
        """An all-thinking-off probe cannot make the forced-tool mistake."""
        names = [n for n, _ in _resolve_arms(MODELS["nemotron"], ("direct",))]
        assert names == ["direct"]

    def test_it_works_on_a_model_with_no_probe_arms_defined(self) -> None:
        """Nemotron has no `probe_*` arms; the control must still appear."""
        names = [n for n, _ in _resolve_arms(
            MODELS["nemotron"], ("direct", "reasoning_high"))]
        assert names[0] == "reasoning_high__no_tools"

    def test_a_tools_off_arm_can_never_parse_prose_into_a_label(self) -> None:
        """No tool means prose only, and a thinking model's prose is a trace."""
        control = MODELS["gemma-free"].sub("thinking_on").without_tools()
        assert control.allow_content_regex is False
        with pytest.raises(ValueError, match="allow_content_regex"):
            SubCondition(name="bad", control=ThinkingControl.REASONING_EFFORT,
                         thinking_enabled=False, reasoning=None, max_tokens=64,
                         send_tools=False, allow_content_regex=True)


# =====================================================================================
# the conclusion the control makes possible
# =====================================================================================
class TestConclusionDistinguishesD28FromNoThinking:
    def test_the_exact_gemma_case_is_no_longer_reported_as_no_thinking(self) -> None:
        """Replay of the measured Gemma case: control 238 tokens, every forced arm 0.

        The old logic saw only the zeros and concluded the endpoint could not think.
        """
        text = _conclude(_report([
            _arm("thinking_on__no_tools", reasoning_tokens=[238, 238]),
            _arm("probe_default", reasoning_tokens=[0, 0]),
            _arm("thinking_on", reasoning_tokens=[0, 0]),
            _arm("probe_effort_high", reasoning_tokens=[0, 0]),
        ]))
        assert "TOOL SUPPRESSION DETECTED" in text
        assert "DOES serve thinking" in text
        # The precise sentence the old probe emitted, and the one that would have been
        # copied into the methods section as fact.
        assert "does not serve thinking" not in text
        # And it must say what to do next, not merely that something is wrong.
        assert 'tool_choice: "auto"' in text

    def test_a_genuine_absence_of_thinking_is_still_reported_as_such(self) -> None:
        """The control must not turn every null into a forced-tool alarm."""
        text = _conclude(_report([
            _arm("thinking_on__no_tools", reasoning_tokens=[0, 0]),
            _arm("probe_default", reasoning_tokens=[0, 0]),
            _arm("thinking_on", reasoning_tokens=[0, 0]),
        ]))
        assert "TOOL SUPPRESSION DETECTED" not in text
        assert "not an artefact of forcing the tool" in text

    def test_an_unmeasured_control_downgrades_the_conclusion(self) -> None:
        """A congested endpoint must not be able to launder a null into a fact."""
        text = _conclude(_report([
            _arm("thinking_on__no_tools", reasoning_tokens=[], n_succeeded=0),
            _arm("thinking_on", reasoning_tokens=[0, 0]),
        ]))
        assert "CONTROL NOT MEASURED" in text
        assert "UNANSWERED" in text
        assert "provisional" in text

    def test_a_working_tooled_arm_still_wins_and_is_recommended(self) -> None:
        """When forcing does not suppress thinking, nothing changes about the advice."""
        text = _conclude(_report([
            _arm("reasoning_high__no_tools", reasoning_tokens=[600, 600]),
            _arm("reasoning_high", reasoning_tokens=[591, 588]),
        ]))
        assert "TOOL SUPPRESSION DETECTED" not in text
        assert "USE: reasoning_high" in text

    def test_the_control_is_never_itself_recommended_as_the_arm_to_use(self) -> None:
        """It yields no verdict, so recommending it would be nonsense."""
        text = _conclude(_report([
            _arm("thinking_on__no_tools", reasoning_tokens=[238, 238]),
            _arm("thinking_on", reasoning_tokens=[0, 0]),
        ]))
        assert f"USE: thinking_on{CONTROL_SUFFIX}" not in text
