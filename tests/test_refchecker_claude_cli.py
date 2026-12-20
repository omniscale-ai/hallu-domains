"""The RefChecker wrapper on the Claude Code CLI subscription route.

The wrapper had first run only on OpenRouter (``--model nemotron``). Six defects stopped
it working through :mod:`src.client_claude_cli`, and **four of them produced a plausible
wrong table with no error anywhere**, which is why every one gets a test here rather
than a comment:

1. ``--json-schema`` was appended unconditionally, so the extraction call — which asks
   for prose (``send_tools=False``) — was schema-constrained to the verdict enum.
   It did not fail: the CLI emits the triplet prose *alongside* the forced verdict, so
   extraction appeared to work while sending a different request from the OpenRouter arm.
2. ``_joint_labels`` read only the OpenRouter body shape, so every batched check came
   back unresolved and every item became a ``SCHEMA_FAILURE``.
3. The sequential check parsed against ``submit_label``, the name we send; the CLI
   renames every ``--json-schema`` tool to ``StructuredOutput``. The same defect had
   been fixed in ``run.py`` and never in :mod:`src.refchecker`.
4. ``score_item`` never passed ``output_config``, so ``--effort`` was omitted from every
   call and three arms named ``effort_high`` / ``effort_xhigh`` / ``effort_max`` would
   have run at one effort level under three names.
5. ``client.evict`` computed a different key from ``client.call`` on this route, so every
   eviction deleted nothing and both retry paths were silent no-ops.
6. The prediction row recorded ``finish_reason: null`` and a hard-coded
   ``thinking_blocks: 0`` — and on this route block presence is the only thinking signal
   there is, because ``reasoning_chars`` is 0 by construction.

No network and no subprocess: the CLI transcripts are fabricated in the shape of real
captures taken against CLI 2.1.195.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.client import VERDICT_TOOL, ClientError, OpenRouterClient
from src.client_claude_cli import (
    STRUCTURED_OUTPUT_TOOL_NAME, ClaudeCLIClient, _CLI_TOOL_MECHANISM,
)
from src.models import MODELS, get_model
from src.parse import REFCHECKER_LABEL, parse_response
from src.prompting import load_refchecker_prompts
from src.refchecker import (
    JOINT_LABEL_TOOL_NAME, LABEL_TOOL, RefCheckerConfig, _joint_labels, _label_schema,
    joint_label_tool, score_item,
)
from src.refchecker_vendor import LABELS

TRIPLET_PROSE = (
    '("Perseverance", "launched by", "NASA")\n'
    '("Perseverance", "landed in", "Jezero Crater")\n'
)

_ITEM = {
    "item_id": "climatecheck:test:claim0001:abs0000001",
    "benchmark": "climatecheck",
    "candidate": "A claim about something.",
    "evidence": "Some abstract text.",
    "query": None,
}


def _cli_spec():
    return get_model("claude-sonnet-5-cc")


def _cli_client(tmp_path: Path, **kw: Any) -> ClaudeCLIClient:
    # No pacing: the CLI is faked, and the 1 s default interval was a real sleep
    # between the calls of every multi-call item — ~1 s per test for nothing.
    kw.setdefault("min_interval_s", 0.0)
    return ClaudeCLIClient(cache_dir=tmp_path / "cache", spec=_cli_spec(), **kw)


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch):
    monkeypatch.setattr(
        "src.client_claude_cli.shutil.which", lambda name: rf"C:\fake\{name}.EXE"
    )


class _Done:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def _cli_stdout(*, blocks: list[dict[str, Any]], structured: Any = None,
                stop_reason: str = "tool_use") -> str:
    lines = [json.dumps({"type": "assistant", "message": {"content": blocks}})]
    result: dict[str, Any] = {
        "type": "result", "subtype": "success", "is_error": False,
        "stop_reason": stop_reason, "uuid": "u", "session_id": "s",
        "usage": {"input_tokens": 2, "output_tokens": 40},
        "modelUsage": {"claude-sonnet-5": {
            "inputTokens": 2, "outputTokens": 40,
            "cacheReadInputTokens": 0, "cacheCreationInputTokens": 900}},
    }
    if structured is not None:
        result["structured_output"] = structured
    lines.append(json.dumps(result))
    return "\n".join(lines) + "\n"


def _text_only(text: str) -> str:
    """What an un-schema'd call returns: one ``text`` block, ``end_turn``, no tool.

    Measured live — this is the shape the extraction stage needs, and the shape
    the unconditional ``--json-schema`` flag prevented us from ever asking for.
    """
    return _cli_stdout(
        blocks=[{"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": text}],
        stop_reason="end_turn",
    )


def _tool_block(payload: dict[str, Any]) -> str:
    """A schema-constrained answer, delivered under the CLI's own tool name."""
    return _cli_stdout(
        blocks=[{"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "tool_use", "id": "t1",
                 "name": STRUCTURED_OUTPUT_TOOL_NAME, "input": payload}],
        structured=payload,
    )


@pytest.fixture
def fake_run(monkeypatch):
    """Serve one canned transcript per call, in order, capturing every argv."""
    calls: list[dict[str, Any]] = []

    def _make(transcripts: list[str]):
        queue = list(transcripts)

        def _run(argv, **kwargs):
            calls.append({"argv": argv, **kwargs})
            return _Done(queue.pop(0) if queue else transcripts[-1])

        monkeypatch.setattr(subprocess, "run", _run)
        return calls

    return _make


def _json_schema_of(argv: list[str]) -> dict[str, Any] | None:
    """The ``--json-schema`` payload in an argv, or ``None`` when the flag is absent."""
    if "--json-schema" not in argv:
        return None
    return json.loads(argv[argv.index("--json-schema") + 1])


def _score(client, sub_name: str = "effort_high", **config_kw):
    return score_item(
        client, item=dict(_ITEM), sub=_cli_spec().sub(sub_name),
        prompts=load_refchecker_prompts("triplet"),
        config=RefCheckerConfig(joint=True, joint_check_num=5, **config_kw),
    )


# =====================================================================================
class TestDefect1SchemaFlagIsConditional:
    """``--json-schema`` must survive on every existing path and vanish only for prose."""

    def test_the_direct_detector_argv_still_carries_the_verdict_schema(
        self, tmp_path, fake_run
    ) -> None:
        calls = fake_run([_tool_block({"verdict": "supported"})])
        _cli_client(tmp_path).call(
            item_id="i1",
            messages=[{"role": "system", "content": "S"},
                      {"role": "user", "content": "U"}],
            prompt_condition="A", sub_condition="effort_high", prompt_sha256="p",
            output_config={"effort": "high"},
        )
        assert _json_schema_of(calls[0]["argv"]) == VERDICT_TOOL["function"]["parameters"]

    def test_send_tools_false_omits_the_flag_entirely(self, tmp_path, fake_run) -> None:
        """The whole point: an extraction call must be able to return prose."""
        calls = fake_run([_text_only(TRIPLET_PROSE)])
        _cli_client(tmp_path).call(
            item_id="i1#extract", messages=[{"role": "user", "content": "U"}],
            prompt_condition="RC", sub_condition="effort_high", prompt_sha256="p",
            send_tools=False, output_config={"effort": "high"},
        )
        assert "--json-schema" not in calls[0]["argv"]

    def test_a_custom_tool_still_gets_a_schema_when_send_tools_is_true(
        self, tmp_path, fake_run
    ) -> None:
        """Not gated on ``tool is None`` — that would un-schema condition A."""
        calls = fake_run([_tool_block({"verdict": "Entailment"})])
        _cli_client(tmp_path).call(
            item_id="i1#check:0", messages=[{"role": "user", "content": "U"}],
            prompt_condition="RC", sub_condition="effort_high", prompt_sha256="p",
            tool=LABEL_TOOL, output_config={"effort": "high"},
        )
        assert _json_schema_of(calls[0]["argv"]) == LABEL_TOOL["function"]["parameters"]

    def test_build_argv_still_appends_exactly_one_schema_for_a_real_one(
        self, tmp_path
    ) -> None:
        argv = _cli_client(tmp_path).build_argv(
            system_text="S", effort="high",
            schema=VERDICT_TOOL["function"]["parameters"],
        )
        assert argv.count("--json-schema") == 1
        assert argv[-2] == "--json-schema"

    def test_the_extraction_stage_asks_for_prose_and_the_check_stage_does_not(
        self, tmp_path, fake_run
    ) -> None:
        """End to end through ``score_item``: one prose call, then schema'd checks."""
        calls = fake_run([
            _text_only(TRIPLET_PROSE),
            _tool_block({"labels": ["Entailment", "Neutral"]}),
        ])
        _score(_cli_client(tmp_path))
        assert "--json-schema" not in calls[0]["argv"], "extraction was schema-constrained"
        assert "--json-schema" in calls[1]["argv"], "the check call lost its schema"


# =====================================================================================
class TestDefect2JointLabelsReadBothShapes:
    @staticmethod
    def _anthropic(labels: list[str], *, name: str = JOINT_LABEL_TOOL_NAME) -> dict:
        return {"type": "message", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "thinking", "thinking": ""},
                            {"type": "tool_use", "id": "t", "name": name,
                             "input": {"labels": labels}}]}

    @staticmethod
    def _openrouter(labels: list[str]) -> dict:
        return {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": "", "tool_calls": [{"type": "function", "function": {
                "name": JOINT_LABEL_TOOL_NAME,
                "arguments": json.dumps({"labels": labels})}}]}}]}

    def test_an_anthropic_shaped_batch_resolves(self) -> None:
        """The exact body the CLI returned in a live capture, which used to give ``None``."""
        labels = ["Entailment", "Entailment", "Contradiction", "Entailment", "Neutral"]
        assert _joint_labels(self._anthropic(labels), 5) == labels

    def test_the_openrouter_shape_still_resolves(self) -> None:
        labels = ["Entailment"] * 5
        assert _joint_labels(self._openrouter(labels), 5) == labels

    @pytest.mark.parametrize("n_labels,n_claims", [(3, 5), (7, 5)])
    def test_a_length_mismatch_fails_the_whole_batch_on_both_shapes(
        self, n_labels: int, n_claims: int
    ) -> None:
        """Never padded with Neutral — that manufactures ``not_mentioned``."""
        labels = ["Entailment"] * n_labels
        assert _joint_labels(self._anthropic(labels), n_claims) is None
        assert _joint_labels(self._openrouter(labels), n_claims) is None

    def test_an_out_of_enum_label_fails_the_batch(self) -> None:
        assert _joint_labels(self._anthropic(["Entailment", "Maybe"]), 2) is None

    def test_a_missing_tool_block_is_unresolved_not_empty(self) -> None:
        assert _joint_labels({"type": "message", "content": []}, 3) is None

    def test_a_block_under_another_name_is_ignored(self) -> None:
        """Stricter than the code it replaced: the old version read ``tool_calls[0]``
        whatever it was named, so a harness emitting some other tool first would have had
        its arguments read as labels."""
        assert _joint_labels(self._anthropic(["Entailment"] * 5,
                                             name="SomethingElse"), 5) is None

    def test_the_cli_tool_name_resolves_a_cli_body(self) -> None:
        body = self._anthropic(["Neutral"], name=STRUCTURED_OUTPUT_TOOL_NAME)
        assert _joint_labels(body, 1,
                             tool_name=STRUCTURED_OUTPUT_TOOL_NAME) == ["Neutral"]


# =====================================================================================
class TestDefect3TheCheckSchemaUsesTheRoutesToolName:
    def test_an_http_route_gets_the_shared_singleton_by_identity(self) -> None:
        assert _label_schema(MODELS["nemotron"]) is REFCHECKER_LABEL

    def test_the_cli_route_matches_the_name_the_cli_returns(self) -> None:
        assert _label_schema(
            MODELS["claude-sonnet-5-cc"]).tool_name == STRUCTURED_OUTPUT_TOOL_NAME

    def test_the_label_ENUM_is_identical_on_both_routes(self) -> None:
        """Only the name is route-dependent. The label space is a spec-level thing."""
        assert tuple(_label_schema(MODELS["nemotron"]).values) == tuple(LABELS)
        assert tuple(
            _label_schema(MODELS["claude-sonnet-5-cc"]).values) == tuple(LABELS)

    def test_a_cli_check_body_fails_under_the_old_schema_and_parses_under_the_new(
        self,
    ) -> None:
        body = {"type": "message", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "t",
                             "name": STRUCTURED_OUTPUT_TOOL_NAME,
                             "input": {"verdict": "Contradiction"}}]}
        stale = parse_response(body, allow_content_regex=False, schema=REFCHECKER_LABEL)
        assert not stale.ok and "submit_label" in stale.detail
        fresh = parse_response(body, allow_content_regex=False,
                               schema=_label_schema(MODELS["claude-sonnet-5-cc"]))
        assert fresh.ok and fresh.verdict == "Contradiction"


# =====================================================================================
class TestDefect4TheArmsEffortActuallyTravels:
    @pytest.mark.parametrize("arm,expected",
                             [("effort_high", "high"), ("effort_xhigh", "xhigh"),
                              ("effort_max", "max")])
    def test_every_call_in_the_tree_carries_the_arms_effort(
        self, tmp_path, fake_run, arm: str, expected: str
    ) -> None:
        """Three arms silently running at one effort is the failure this prevents."""
        calls = fake_run([
            _text_only(TRIPLET_PROSE),
            _tool_block({"labels": ["Entailment", "Neutral"]}),
        ])
        _score(_cli_client(tmp_path), sub_name=arm)
        assert calls, "no CLI call was made"
        for call in calls:
            argv = call["argv"]
            assert "--effort" in argv, argv
            assert argv[argv.index("--effort") + 1] == expected

    def test_an_openrouter_arm_sends_no_route_kwargs(self) -> None:
        """The historical call sites must stay byte-identical."""
        assert MODELS["nemotron"].sub("reasoning_max").call_kwargs() == {}

    def test_the_helper_run_py_used_now_delegates_to_the_sub_condition(self) -> None:
        from src.run import _call_kwargs_for
        for spec in MODELS.values():
            for sub in spec.sub_conditions.values():
                assert _call_kwargs_for(sub) == sub.call_kwargs()


# =====================================================================================
class TestDefect5EvictAddressesWhatCallWrote:
    _COMMON = dict(item_id="x#check:0", prompt_condition="RC",
                   sub_condition="effort_high", prompt_sha256="p", system_prefix="")

    @staticmethod
    def _tool(name: str):
        return {"none": None, "label": LABEL_TOOL, "joint": joint_label_tool(5)}[name]

    @pytest.mark.parametrize("tool_name", ["none", "label", "joint"])
    def test_the_cli_route_evicts_the_key_it_wrote(self, tmp_path, tool_name) -> None:
        tool = self._tool(tool_name)
        client = _cli_client(tmp_path)
        key = client.cache_key(**self._COMMON, send_tools=True,
                               **client._tool_key_parts(tool, "forced"))
        path = client._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        assert client.evict(**self._COMMON, tool_choice="forced", tool=tool) is True
        assert not path.exists()

    @pytest.mark.parametrize("tool_name", ["none", "label", "joint"])
    def test_the_openrouter_key_is_byte_identical_to_the_historical_one(
        self, tmp_path, tool_name
    ) -> None:
        tool = self._tool(tool_name)
        client = OpenRouterClient(cache_dir=tmp_path / "cache", api_key="k",
                                  spec=MODELS["nemotron"])
        historical = client.cache_key(
            **self._COMMON, send_tools=True, tool_choice="forced",
            tool_name=(VERDICT_TOOL if tool is None else tool)["function"]["name"],
        )
        via_accessor = client.cache_key(**self._COMMON, send_tools=True,
                                        **client._tool_key_parts(tool, "forced"))
        assert via_accessor == historical

    def test_the_cli_route_uses_its_own_mechanism_not_forced(self, tmp_path) -> None:
        parts = _cli_client(tmp_path)._tool_key_parts(None, "forced")
        assert parts["tool_choice"] == _CLI_TOOL_MECHANISM

    def test_the_schema_shape_is_in_the_cli_key_but_not_the_openrouter_one(
        self, tmp_path
    ) -> None:
        """The shape stays out of the OpenRouter key, permanently and on purpose.

        Putting it in re-addresses ~2,000 committed RefChecker check responses plus
        condition ``AR``'s, orphaning them and re-spending days of quota.

        A reshaped schema is still caught on that route — not here but at read time, in
        ``OpenRouterClient._tool_schema_differs``, which compares the persisted
        fingerprint and re-calls on a mismatch. So this assertion does not record
        a known hole; it pins the mechanism that makes the fix free."""
        cli = _cli_client(tmp_path)._tool_key_parts(LABEL_TOOL, "forced")
        assert cli["tool_schema_sha"]
        openrouter = OpenRouterClient(
            cache_dir=tmp_path / "c", api_key="k", spec=MODELS["nemotron"],
        )._tool_key_parts(LABEL_TOOL, "forced")
        assert "tool_schema_sha" not in openrouter

    def test_a_bare_non_default_tool_name_is_refused_rather_than_deleting_nothing(
        self, tmp_path
    ) -> None:
        """A name cannot determine a schema's shape, and the shape is in the key."""
        with pytest.raises(ClientError, match="does not determine a shape"):
            _cli_client(tmp_path).evict(**self._COMMON, tool_name="submit_label")

    def test_the_default_tool_name_still_works_without_a_tool_object(
        self, tmp_path
    ) -> None:
        assert _cli_client(tmp_path).evict(**self._COMMON) is False


# =====================================================================================
class TestDefect6ThePredictionRowRecordsTheRouteHonestly:
    def test_finish_reason_and_thinking_blocks_come_off_an_anthropic_body(
        self, tmp_path, fake_run
    ) -> None:
        fake_run([
            _text_only(TRIPLET_PROSE),
            _tool_block({"labels": ["Entailment", "Neutral"]}),
        ])
        outcome = _score(_cli_client(tmp_path))
        # `finish_reason` used to be None on every CLI row; thinking_blocks was never set.
        assert [c.finish_reason for c in outcome.calls] == ["end_turn", "tool_use"]
        assert sum(c.thinking_blocks for c in outcome.calls) == 2

    def test_the_row_sums_thinking_blocks_instead_of_hard_coding_zero(self) -> None:
        from src.refchecker import CallRecord, ItemOutcome
        from src.run import _refchecker_record

        def _c(blocks: int) -> CallRecord:
            return CallRecord(stage="check", index=0, from_cache=False,
                              finish_reason="tool_use", provider="Anthropic",
                              truncated=False, prompt_tokens=1, completion_tokens=1,
                              reasoning_tokens=None, thinking_blocks=blocks)

        row = _refchecker_record(
            {"item_id": "i", "benchmark": "climatecheck", "cluster_id": "c",
             "gold_3class": "supported"},
            ItemOutcome("i", "supported", "tool_call", calls=[_c(1), _c(2)]),
            "RC", "effort_high", "claude-sonnet-5-cc",
        )
        assert row["thinking_blocks"] == 3


# =====================================================================================
class TestTheWholeTreeResolvesOnThisRoute:
    def test_a_clean_item_produces_a_verdict_rather_than_a_parse_failure(
        self, tmp_path, fake_run
    ) -> None:
        """Before the fix this item was a ``SCHEMA_FAILURE``, on a route that answered it."""
        fake_run([
            _text_only(TRIPLET_PROSE),
            _tool_block({"labels": ["Entailment", "Neutral"]}),
        ])
        outcome = _score(_cli_client(tmp_path))
        assert outcome.ok, outcome.parse_detail
        assert outcome.n_triplets == 2
        assert outcome.n_triplets_failed == 0
        # strict_agg: one Neutral anywhere decides the item (RefChecker's rule, not ours).
        assert outcome.pred_3class == "not_mentioned"
        assert outcome.pred_major is not None

    def test_a_contradiction_still_wins_outright(self, tmp_path, fake_run) -> None:
        fake_run([
            _text_only(TRIPLET_PROSE),
            _tool_block({"labels": ["Entailment", "Contradiction"]}),
        ])
        assert _score(_cli_client(tmp_path)).pred_3class == "contradicted"

    def test_an_unresolved_batch_is_missing_data_never_not_mentioned(
        self, tmp_path, fake_run
    ) -> None:
        """No failure path may manufacture ``not_mentioned``."""
        fake_run([
            _text_only(TRIPLET_PROSE),
            _tool_block({"labels": ["Entailment"]}),      # 1 label for 2 claims
        ])
        outcome = _score(_cli_client(tmp_path))
        assert not outcome.ok
        assert outcome.pred_3class != "not_mentioned"
        assert outcome.n_triplets_failed == 2

    def test_an_extraction_that_yields_nothing_is_its_own_kind(
        self, tmp_path, fake_run
    ) -> None:
        from src.refchecker import EXTRACTION_PARSE_FAILURE
        fake_run([_text_only("no triplets here at all")])
        outcome = _score(_cli_client(tmp_path))
        assert outcome.failure_kind == EXTRACTION_PARSE_FAILURE
        assert outcome.pred_3class != "not_mentioned"


# =====================================================================================
class TestTheWrapperStaysModelAgnostic:
    def test_refchecker_names_no_transport_and_no_model_in_its_CODE(self) -> None:
        """The fix belongs in the client and on the spec, never in a branch here.

        Comments and docstrings may discuss the CLI at length — that is the record of
        why the code looks as it does. **Executable lines may not**, because the moment
        one does, ``--model`` stops being the whole selection mechanism and the wrapper
        starts having per-model behaviour that no table would disclose.

        Uses ``ast`` rather than line-scanning: a hand-rolled stripper gets triple-quoted
        strings wrong, and a test that mis-reports what it checked is worse than none.
        """
        import ast

        tree = ast.parse(Path("src/refchecker.py").read_text(encoding="utf-8"))
        # Drop every docstring, so only real statements and expressions remain.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)) and ast.get_docstring(node):
                node.body = node.body[1:]
        code = ast.unparse(tree)
        for forbidden in ("claude_cli", "claude-sonnet", "StructuredOutput",
                          "provider_api", "anthropic"):
            assert forbidden not in code, f"{forbidden!r} leaked into refchecker.py code"

    def test_the_transport_question_is_asked_of_the_SPEC_not_answered_here(self) -> None:
        """The two route-dependent facts both come from ``ModelSpec``/``SubCondition``."""
        import inspect
        source = inspect.getsource(score_item)
        assert "client.spec.response_tool_name" in source or "_label_schema(client.spec)" in source
        assert "sub.call_kwargs()" in source
