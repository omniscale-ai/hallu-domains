"""The model registry, the thinking controls, and the truncation-vs-label separation.

**No network calls.** Everything here is either pure registry logic or a monkeypatched
``requests.post``.

Two properties are load-bearing and get the most coverage:

1. **Adding Gemma must not disturb Nemotron.** The completed arms hold ~1,200 cached
   responses and several committed tables. If a cache key moved, all of it silently
   becomes unreachable and days of quota are needed to regenerate answers we already
   have. ``TestNemotronUnchanged`` pins the registry entry and the key formula.
2. **Truncation must never become a label.** A thinking model emits its thought block
   before the tool call and both share one ``max_tokens`` budget, so an overrun returns
   no tool call at all. Mapping that to ``not_mentioned`` would corrupt exactly the
   class this study measures, with no error and no failing test.
   ``TestTruncationIsNeverALabel`` is that failing test.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src import client as client_mod
from src.client import ClientError, DailyQuotaExhausted, OpenRouterClient
from src.models import (
    MODELS,
    SubCondition,
    ThinkingControl,
    UnsupportedParameterError,
    assert_params_supported,
    available_models,
    get_model,
)
from src.parse import (
    REFCHECKER_LABEL, SCHEMA_FAILURE, TRUNCATED, parse_response, was_truncated,
)

def _tool_name_of(entry: dict[str, Any]) -> str:
    """The tool a cached entry was written with, reconstructed when it cannot say.

    Entries carry `tool_name` since it was added to the persisted record. The ones that
    do not are from the first RefChecker run, written while `tool_name` was already in
    the *key* but not yet in the *entry*. `submit_label` has exactly one caller
    — a RefChecker check call — so those are identifiable, and the set is closed.
    """
    if "tool_name" in entry:
        return entry["tool_name"] or client_mod._DEFAULT_TOOL_NAME
    is_rc_check = (entry.get("prompt_condition") == "RC"
                   and "#check:" in entry.get("item_id", ""))
    return REFCHECKER_LABEL.tool_name if is_rc_check else client_mod._DEFAULT_TOOL_NAME


MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
CALL_KWARGS: dict[str, Any] = {
    "item_id": "climatecheck:test:claim0001:abs0000001",
    "messages": MESSAGES,
    "prompt_condition": "A",
    "sub_condition": "direct",
    "prompt_sha256": "deadbeef" * 8,
}


def _response(
    *, tool_verdict: str | None = None, content: str = "", finish_reason: str = "stop",
    reasoning: str = "",
) -> dict[str, Any]:
    message: dict[str, Any] = {"content": content}
    if reasoning:
        message["reasoning"] = reasoning
    if tool_verdict is not None:
        message["tool_calls"] = [{
            "type": "function",
            "function": {
                "name": "submit_verdict",
                "arguments": json.dumps({"verdict": tool_verdict}),
            },
        }]
    return {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "provider": "Google AI Studio",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class FakeResponse:
    def __init__(self, status: int, payload: Any = None, text: str = "") -> None:
        self.status_code = status
        self._payload = payload if payload is not None else _response(tool_verdict="supported")
        self.text = text or "fake body"

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        return self._payload


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: None)


def _patch_post(monkeypatch, responses: list[FakeResponse]) -> list[dict[str, Any]]:
    import requests

    seen: list[dict[str, Any]] = []
    queue = list(responses)

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002, ANN001
        seen.append({"url": url, "headers": headers, "body": json})
        return queue.pop(0) if queue else FakeResponse(200)

    monkeypatch.setattr(requests, "post", fake_post)
    return seen


# =====================================================================================
# 1. the registry does not disturb what already ran
# =====================================================================================
def _client_class_for(entry: dict) -> type:
    """Which transport wrote this cache entry — asked for its key-composition rules.

    Needed because a persisted component is no longer the same thing as a key
    component: both routes now record ``tool_schema_sha`` and only the Claude Code CLI
    route hashes it. Resolved from ``provider_requested``, which is what actually keeps
    the two routes' keys apart (the key hashes model + provider, and the tags differ),
    and derived from the registry rather than typed as a literal so a retagged route
    cannot leave this silently matching nothing.
    """
    from src.client_claude_cli import ClaudeCLIClient

    cli_tag = MODELS["claude-sonnet-5-cc"].provider_tag
    return ClaudeCLIClient if entry.get("provider_requested") == cli_tag         else OpenRouterClient


class TestNemotronUnchanged:
    """~1,200 cached responses and every committed table depend on these values."""

    def test_model_id_and_provider_are_the_historical_constants(self) -> None:
        spec = get_model("nemotron")
        assert spec.model_id == "nvidia/nemotron-3-ultra-550b-a55b:free"
        assert spec.provider_tag == "nvidia"

    def test_bare_client_still_means_nemotron(self, tmp_path) -> None:
        """`OpenRouterClient()` with no arguments must not have changed meaning."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        assert cli.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
        assert cli.provider == "nvidia"

    @pytest.mark.parametrize("name,reasoning,max_tokens", [
        ("direct", {"enabled": False}, 512),
        ("low_effort", {"effort": "low"}, 1024),
        ("reasoning_high", {"effort": "high"}, 16384),
        ("reasoning_max", {"effort": "max", "exclude": False}, 65536),
    ])
    def test_every_completed_arm_is_byte_identical(self, name, reasoning, max_tokens) -> None:
        sub = get_model("nemotron").sub(name)
        assert sub.reasoning == reasoning
        assert sub.max_tokens == max_tokens

    def test_legacy_flat_view_still_exists(self) -> None:
        """Anything still reading `run.SUB_CONDITIONS` must see the old shape."""
        from src.run import SUB_CONDITIONS

        assert SUB_CONDITIONS["direct"] == {
            "reasoning": {"enabled": False}, "max_tokens": 512
        }
        assert set(SUB_CONDITIONS) == {
            "direct", "low_effort", "reasoning_high", "reasoning_max", "thinking_high"
        }

    def test_thinking_high_differs_from_reasoning_max_only_in_the_effort_word(self) -> None:
        """`max` is remapped to `high` on Ultra, so the new arm names `high` and
        keeps everything else `reasoning_max` sends."""
        spec = get_model("nemotron")
        new, old = spec.sub("thinking_high"), spec.sub("reasoning_max")
        assert new.reasoning == {"effort": "high", "exclude": False}
        assert new.max_tokens == old.max_tokens == 65536
        assert new.thinking_enabled and new.control == old.control
        assert {k: v for k, v in new.reasoning.items() if k != "effort"} == {
            k: v for k, v in old.reasoning.items() if k != "effort"
        }

    def test_thinking_high_has_its_own_cache_key(self, tmp_path) -> None:
        """`sub_condition` is in the cache key, so no `reasoning_max` answer can be served."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        base = dict(item_id="i", prompt_condition="A", prompt_sha256="h")
        assert cli.cache_key(sub_condition="thinking_high", **base) != cli.cache_key(
            sub_condition="reasoning_max", **base
        )

    def test_cache_key_formula_is_unchanged_without_a_prefix(self, tmp_path) -> None:
        """The six key components, hashed exactly as before `system_prefix` existed.

        Appending an empty prefix unconditionally would add a trailing NUL and move
        every key — orphaning the whole cache in a way no test would otherwise catch.
        """
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        expected = hashlib.sha256("\x00".join([
            cli.model, cli.provider, "A", "direct",
            CALL_KWARGS["item_id"], CALL_KWARGS["prompt_sha256"],
        ]).encode("utf-8")).hexdigest()
        assert cli.cache_key(
            item_id=CALL_KWARGS["item_id"], prompt_condition="A",
            sub_condition="direct", prompt_sha256=CALL_KWARGS["prompt_sha256"],
        ) == expected

    def test_empty_prefix_is_identical_to_no_prefix(self, tmp_path) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        base = dict(item_id="i", prompt_condition="A", sub_condition="direct",
                    prompt_sha256="h")
        assert cli.cache_key(**base) == cli.cache_key(**base, system_prefix="")

    @pytest.mark.skipif(not Path("cache").is_dir(), reason="no local cache")
    def test_real_cached_responses_are_still_addressable(self) -> None:
        """The strongest form of the guarantee: recompute keys off the live cache.

        Each entry is checked against a client built for *its own* model. The earlier
        version built one Nemotron client and applied it to everything, which was only
        correct while the cache held a single model — it started failing the moment the
        first Gemma probe wrote four entries. Keying on the entry's own
        `model` is both the fix and a stronger claim: every response in the cache is
        addressable by the client that would look it up, whichever model wrote it.
        """
        clients: dict[tuple, OpenRouterClient] = {}
        checked: Counter[str] = Counter()
        for path in list(Path("cache").rglob("*.json"))[:400]:
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not all(k in entry for k in
                       ("item_id", "prompt_condition", "sub_condition",
                        "prompt_sha256", "cache_key", "model")):
                continue
            model = entry["model"]
            # The claim being tested is *"every cached response is addressable by a
            # client configured the way it was when the response was written"* — not
            # "…by whatever the registry says today". The two differ because the key
            # carries `temperature`/`top_p` when non-default, so a response written
            # greedily is deliberately not addressable by a sampled client. That is the
            # protection working, and asserting otherwise would demand the exact bug the
            # key change exists to prevent. So reconstruct the decoding from the entry,
            # falling back to greedy decoding for entries written before it was recorded.
            # The fallback is the greedy default (0.0 / 1.0), **not** today's spec
            # value. Every entry lacking these fields was written before decoding became
            # per-model, and at that point every model decoded greedily. Falling back to
            # the spec would claim Super's 21 pre-change responses were sampled, which is
            # false — they were greedy, which is precisely why they are now parked.
            # `model_id` alone does not identify a spec since the subscription route
            # exists: `claude-sonnet-5` and `claude-sonnet-5-cc` deliberately
            # share a model_id — same model, two transports. They are told apart by
            # `provider_requested`, which is also what keeps their cache keys distinct
            # (the key hashes model + provider, and the provider tags differ), so the
            # two routes can never serve each other's responses. Match on both.
            provider_requested = entry.get("provider_requested")
            temperature = entry.get("temperature", 0.0)
            top_p = entry.get("top_p", 1.0)
            # `(model_id, provider_tag)` does not identify a spec either.
            # `nemotron` and `nemotron-sampled` share both — same endpoint, same provider,
            # deliberately — and differ only in decoding. A lookup on those two alone
            # returned whichever came first in registry order, so a greedy `nemotron` entry
            # could resolve to the sampled spec (or vice versa), and `replace()` then
            # tripped `ModelSpec.__post_init__`'s greedy-decoding guard with
            # "temperature=1.0, top_p=0.95 is not greedy, and sampling_by_design is not
            # set" — an exception, not an assertion, so it aborted the whole test on 31
            # of the 400 sampled entries before any key was compared.
            #
            # Matching on the entry's own decoding is not a loosening: decoding is in
            # the key when non-default, so a spec whose decoding disagrees with the entry
            # is by construction the wrong client for that entry.
            def _matches(s: Any) -> bool:
                return (s.model_id == model
                        and s.provider_tag == provider_requested
                        and (s.temperature or 0.0) == (temperature or 0.0)
                        and (s.top_p if s.top_p is not None else 1.0)
                        == (top_p if top_p is not None else 1.0))

            spec = (
                next((s for s in MODELS.values() if _matches(s)), None)
                or next((s for s in MODELS.values()
                         if s.model_id == model
                         and s.provider_tag == provider_requested), None)
                or next((s for s in MODELS.values() if s.model_id == model), None)
            )
            cache_id = (model, provider_requested, temperature, top_p)
            if cache_id not in clients:
                if spec is not None:
                    # `cache_key` is defined once on the base class and inherited
                    # unchanged by both subclasses, so key derivation is exercised
                    # through the base client whichever transport wrote the entry.
                    # `provider_api` is neutralised only to get past __init__'s route
                    # guard — it is not an input to the key, whereas model, provider,
                    # temperature and top_p (carried over intact) all are.
                    spec = replace(
                        spec, temperature=temperature, top_p=top_p,
                        # `answer_channel` is not a key input either, and a
                        # structured-output entry may only carry it on the Anthropic route.
                        provider_api="openrouter", answer_channel="forced_tool",
                    )
                clients[cache_id] = OpenRouterClient(
                    cache_dir="cache", api_key="k", model=model,
                    provider=provider_requested, spec=spec,
                )
            assert clients[cache_id].cache_key(
                item_id=entry["item_id"],
                prompt_condition=entry["prompt_condition"],
                sub_condition=entry["sub_condition"],
                prompt_sha256=entry["prompt_sha256"],
                system_prefix=entry.get("system_prefix") or "",
                # Absent on older entries; `forced` is that default.
                tool_choice=entry.get("tool_choice") or "forced",
                # Absent likewise; the tools-off control arm is the only writer that sets it.
                send_tools=entry.get("send_tools", True),
                # `tool_name` was in the key for one afternoon before it was
                # persisted — so the first RefChecker run's check entries cannot state
                # their own tool. They are the only entries in that state: `submit_label`
                # is sent by exactly one caller, a RefChecker check call, which is
                # `prompt_condition == "RC"` with a `#check:` stage in its item id. Every
                # other entry ever written used the default. Entries written after the
                # fix carry the field and take the first branch, so this fallback covers
                # a closed set that cannot grow.
                tool_name=_tool_name_of(entry),
                # The shape, not only the name: `tool_schema_sha` is in the key on the
                # Claude Code CLI route. Without passing it, this test mismatched all
                # 68 condition-AR/AC entries in the sampled window (33 AR + 35 AC).
                #
                # A permanently-red test is a disabled smoke alarm: while it stood,
                # a genuine cache-addressability regression would have been
                # indistinguishable from the known failure.
                #
                # **Recording the fingerprint and hashing it are different
                # questions, and reading the field unconditionally breaks this test.**
                # Both routes persist `tool_schema_sha` — the OpenRouter one
                # so a reshaped schema fails the read-time check in
                # `_tool_schema_differs` — but only the Claude Code CLI route hashes it.
                # Feeding an OpenRouter entry's fingerprint back into `cache_key` appends
                # a component the writer never appended, so the recomputed key misses and
                # this test goes red the moment the next Nemotron custom-tool call is
                # cached. `KEYS_ON_TOOL_SCHEMA` is the transport's own answer, pinned
                # against `_tool_key_parts` so the two cannot drift.
                #
                # Absent on older entries; `""` is that default and
                # appends nothing, exactly as `cache_key` treats it.
                tool_schema_sha=(
                    (entry.get("tool_schema_sha") or "")
                    if _client_class_for(entry).KEYS_ON_TOOL_SCHEMA else ""
                ),
            ) == entry["cache_key"] == path.stem
            checked[model] += 1
        # The Nemotron arm is the one whose 1,239-response cache must not be orphaned.
        nemotron = MODELS["nemotron"].model_id
        if checked:
            assert checked[nemotron] > 0, (
                f"no Nemotron entries checked; saw {dict(checked)}"
            )

    def test_an_openrouter_entrys_fingerprint_must_not_be_fed_back_into_the_key(
        self, tmp_path, monkeypatch
    ) -> None:
        """The tool-schema trap, pinned independently of what the live cache happens to hold.

        The sweep above reads the first 400 entries in ``rglob`` order, and today none of
        them is an OpenRouter custom-tool entry that records its fingerprint — so the branch that
        keeps it green is not otherwise exercised, and a naive "just read the field"
        would sit latent until the next Nemotron RefChecker or ``AR`` call cached one.
        This writes exactly that entry and asserts **both** directions: the route-aware
        rule reproduces the key, and the naive rule does **not**.

        The second assertion is the one that earns its keep. Without it this test
        would still pass if `KEYS_ON_TOOL_SCHEMA` were quietly wrong for both routes.
        """
        import requests

        from src.client import OpenRouterClient as ORC
        from src.client import tool_schema_sha

        tool = {"type": "function", "function": {"name": "submit_label", "parameters":
                {"type": "object", "properties": {"label": {"type": "string"}},
                 "required": ["label"], "additionalProperties": False}}}

        class _Resp:
            status_code, ok, text = 200, True, "x"

            def json(self):
                return {"id": "r", "provider": "Nvidia", "choices": [
                    {"finish_reason": "tool_calls", "message": {"tool_calls": [
                        {"function": {"name": "submit_label",
                                      "arguments": '{"label": "Entailment"}'}}]}}]}

        monkeypatch.setattr(requests, "post",
                            lambda *a, **k: _Resp())  # noqa: ARG005
        client = ORC(cache_dir=tmp_path / "cache", api_key="k", min_interval_s=0.0,
                     spec=MODELS["nemotron"])
        result = client.call(
            item_id="i#check:0", messages=[{"role": "system", "content": "s"},
                                           {"role": "user", "content": "u"}],
            prompt_condition="RC", sub_condition="reasoning_max",
            prompt_sha256="ab" * 32, tool=tool)
        entry = json.loads((tmp_path / "cache" / result.cache_key[:2]
                            / f"{result.cache_key}.json").read_text(encoding="utf-8"))
        assert entry["tool_schema_sha"] == tool_schema_sha(tool), "not recorded"

        shared = dict(item_id=entry["item_id"],
                      prompt_condition=entry["prompt_condition"],
                      sub_condition=entry["sub_condition"],
                      prompt_sha256=entry["prompt_sha256"],
                      system_prefix=entry.get("system_prefix") or "",
                      tool_choice=entry.get("tool_choice") or "forced",
                      send_tools=entry.get("send_tools", True),
                      tool_name=entry["tool_name"])
        assert _client_class_for(entry) is ORC
        # the rule the sweep uses
        assert client.cache_key(**shared, tool_schema_sha="") == entry["cache_key"]
        # the naive rule (always read the field) — this is the regression
        assert client.cache_key(
            **shared, tool_schema_sha=entry["tool_schema_sha"]) != entry["cache_key"]


# =====================================================================================
# 2. registry integrity
# =====================================================================================
class TestRegistryIntegrity:
    def test_both_models_are_registered(self) -> None:
        assert "nemotron" in available_models()
        assert {"gemma-free", "gemma-coreweave"} <= set(available_models())

    def test_nemotron_super_is_registered_without_taking_the_default(self) -> None:
        """`nemotron` must keep meaning Ultra — every documented command relies on it."""
        from src.run import DEFAULT_MODEL

        assert "nemotron-super" in available_models()
        assert DEFAULT_MODEL == "nemotron"
        assert get_model("nemotron").model_id.startswith("nvidia/nemotron-3-ultra")

    @pytest.mark.parametrize("key", sorted(MODELS))
    def test_no_arm_exceeds_its_endpoint_ceiling(self, key) -> None:
        """A `max_tokens` above the endpoint's own limit is a hard API rejection."""
        spec = MODELS[key]
        for name, sub in spec.sub_conditions.items():
            assert sub.max_tokens <= spec.max_completion_tokens, (
                f"{key}/{name}: {sub.max_tokens} > {spec.max_completion_tokens}"
            )

    def test_gemma_free_thinking_fits_its_32k_ceiling(self) -> None:
        spec = get_model("gemma-free")
        assert spec.max_completion_tokens == 32_768
        assert spec.sub("thinking_on").max_tokens <= 32_768

    def test_gemma_reportable_arms_do_not_use_an_effort_ladder(self) -> None:
        """Gemma declares no `supported_efforts`; an effort arm would be make-believe.

        The two arms that produce reportable numbers must use the boolean control. The
        `probe_*` arms may use anything — finding out what the endpoint does with an
        undeclared parameter is their entire purpose.
        """
        spec = get_model("gemma-free")
        for name in ("direct", "thinking_on"):
            assert spec.sub(name).control == ThinkingControl.REASONING_ENABLED

    def test_gemma_thinking_arm_is_not_named_as_an_effort_level(self) -> None:
        """The control is boolean, so no table may imply a rung that does not exist."""
        names = set(get_model("gemma-free").sub_conditions)
        assert "thinking_on" in names
        assert not {"reasoning_high", "reasoning_max", "thinking_max"} & names

    def test_default_sub_exists_on_every_model(self) -> None:
        for spec in MODELS.values():
            assert spec.default_sub in spec.sub_conditions

    def test_coreweave_tag_pins_the_quantization(self) -> None:
        """`["CoreWeave"]` alone would not; the run would be comparing quantizations."""
        spec = get_model("gemma-coreweave")
        assert spec.provider_tag == "coreweave/bf16"
        assert spec.quantization == "bf16"


# =====================================================================================
# 2b. Nemotron 3 Super — "maximum thinking" had to be derived, not assumed
# =====================================================================================
class TestNemotronSuperMaximumThinking:
    """This model's ladder is `["medium", "low"]`. `high` and `max` do not exist here.

    Read live from the endpoint. OpenRouter documents `supported_efforts` as *"Filter effort
    selectors to these values, returned in descending effort order"*, so `medium` is the
    **top** rung on this model, not a middle setting — and it matches NVIDIA's own
    two-level interface (`enable_thinking` + `low_effort`).

    The trap these tests exist to close: OpenRouter does **not reject** an undeclared
    effort, it remaps it *"to the nearest supported level"* silently. Ultra's completed
    `reasoning_max` arm is the proof that this fails quietly — `max` against a
    `["high", "medium"]` model returned *fewer* reasoning tokens than `high` (0.81x) and
    nothing anywhere reported a problem.
    """

    SPEC_KEY = "nemotron-super"

    def test_the_declared_ladder_has_no_high_and_no_max(self) -> None:
        meta = get_model(self.SPEC_KEY).reasoning_metadata
        assert '"supported_efforts": ["medium", "low"]' in meta
        assert '"supports_max_tokens": true' in meta

    def test_no_reportable_arm_requests_an_undeclared_effort(self) -> None:
        """The one assertion that would have caught Ultra's `reasoning_max` mistake."""
        declared = {"medium", "low"}
        spec = get_model(self.SPEC_KEY)
        for name, sub in spec.sub_conditions.items():
            if name.startswith("probe_"):
                continue  # probing an undeclared value is a probe's whole job
            effort = (sub.reasoning or {}).get("effort")
            assert effort is None or effort in declared, (
                f"{name} asks for effort={effort!r}, which this model does not declare. "
                f"OpenRouter will remap it silently rather than fail."
            )

    def test_the_maximum_arm_uses_a_budget_not_an_effort_keyword(self) -> None:
        """Why `thinking_budget_max` can be called maximum and `reasoning_max` cannot.

        `supports_max_tokens: true` is declared, so an explicit budget is honoured as
        sent. An effort keyword is the thing that gets remapped behind our backs.
        """
        sub = get_model(self.SPEC_KEY).sub("thinking_budget_max")
        assert "max_tokens" in sub.reasoning
        assert "effort" not in sub.reasoning, (
            "OpenRouter's spec: 'One of the following (not both): effort or max_tokens'"
        )
        assert sub.reasoning["exclude"] is False, "the trace is the point of this arm"
        assert sub.thinking_enabled

    def test_the_maximum_arm_really_is_the_endpoint_maximum(self) -> None:
        """Derived from the endpoint, so a ceiling change is followed, not ignored."""
        spec = get_model(self.SPEC_KEY)
        sub = spec.sub("thinking_budget_max")
        assert sub.max_tokens == spec.max_thinking_budget()
        # No other arm may ask for more.
        assert sub.max_tokens == max(s.max_tokens for s in spec.sub_conditions.values())

    def test_the_scratchpad_leaves_room_for_the_verdict(self) -> None:
        """NVIDIA: `reasoning_budget` 'must be less than max_tokens'.

        They share one budget, scratchpad first. If the scratchpad ate all of it there
        would be no tool call at all — the truncation path, at the worst scale.
        """
        sub = get_model(self.SPEC_KEY).sub("thinking_budget_max")
        residue = sub.max_tokens - sub.reasoning["max_tokens"]
        assert 0 < sub.reasoning["max_tokens"] < sub.max_tokens
        # A verdict has never exceeded 12 tokens over 600 direct calls.
        assert residue >= 12 * 100

    def test_the_top_named_effort_arm_is_named_for_the_level_it_sends(self) -> None:
        """No table may imply a rung this model does not have."""
        names = set(get_model(self.SPEC_KEY).sub_conditions)
        assert "effort_medium" in names
        assert not {"reasoning_high", "reasoning_max"} & names
        assert get_model(self.SPEC_KEY).sub("effort_medium").reasoning["effort"] == "medium"

    def test_direct_explicitly_disables_thinking_because_the_default_is_on(self) -> None:
        """`default_enabled: true`. Omitting the field would make `direct` a CoT arm."""
        sub = get_model(self.SPEC_KEY).sub("direct")
        assert sub.reasoning == {"enabled": False}
        assert sub.thinking_enabled is False
        assert sub.max_tokens == get_model("nemotron").sub("direct").max_tokens, (
            "the two models' non-thinking arms must share a budget to be comparable"
        )

    def test_the_probe_sweep_is_non_empty_and_covers_both_mechanisms(self) -> None:
        arms = get_model(self.SPEC_KEY).arms_for_probe()
        assert "probe_default" in arms, "the baseline must be measured, not assumed"
        assert "probe_reasoning_budget" in arms, (
            "the mechanism the maximum arm is built on has to be verified live"
        )
        assert "probe_effort_undeclared_max" in arms, (
            "whether an undeclared effort is rejected or silently remapped is the open "
            "question this model can settle"
        )

    def test_every_registered_model_has_a_usable_probe_sweep(self) -> None:
        """The omission bug: a hard-coded arm list swept nothing on any other model."""
        for spec in MODELS.values():
            if any(s.thinking_enabled for s in spec.sub_conditions.values()):
                assert spec.arms_for_probe(), f"{spec.key} would probe nothing"


class TestContextWindowGuard:
    """`max_tokens` and the prompt share the context window, and only Super exposes it.

    Ultra pairs a 65,536 output ceiling with a 1,000,000 context — four multiples of
    slack. Super's free endpoint declares `context_length == max_completion_tokens ==
    262,144`, so taking the output ceiling at face value leaves **zero** room for the
    prompt. That passes the `max_completion_tokens` check and is still rejected at call
    time, on the long TRIVIA+ items only.
    """

    def test_no_arm_can_crowd_the_prompt_out_of_the_context_window(self) -> None:
        from src.models import _PROMPT_RESERVE_TOKENS

        for key, spec in MODELS.items():
            for name, sub in spec.sub_conditions.items():
                assert sub.max_tokens + _PROMPT_RESERVE_TOKENS <= spec.context_length, (
                    f"{key}/{name}"
                )

    def test_the_reserve_covers_the_longest_prompt_in_either_benchmark(self) -> None:
        """Against the **measured** worst case, not a char-based estimate.

        `triviaplus:valid:resp2365:sent00` reported `usage.prompt_tokens = 28,628` from
        Super's own tokenizer. Super declares
        `architecture.tokenizer: "Other"`, so the project's char-based figure had never
        been calibrated against it.
        """
        from src.models import LONGEST_MEASURED_PROMPT_TOKENS, _PROMPT_RESERVE_TOKENS

        assert _PROMPT_RESERVE_TOKENS > LONGEST_MEASURED_PROMPT_TOKENS

    def test_the_maximum_arm_fits_the_longest_prompt_in_the_context_window(self) -> None:
        """The end-to-end claim, on the arm with the least margin.

        This is the assertion that would have caught a too-small reserve: it fails on
        the real worst-case item rather than on the abstract reserve figure.
        """
        from src.models import LONGEST_MEASURED_PROMPT_TOKENS

        spec = get_model("nemotron-super")
        sub = spec.sub("thinking_budget_max")
        assert LONGEST_MEASURED_PROMPT_TOKENS + sub.max_tokens <= spec.context_length

    def test_an_arm_that_overruns_the_context_is_refused_at_import_time(self) -> None:
        """Loudly, at construction — not on the 200th item of a run."""
        from src.models import ModelSpec

        with pytest.raises(ValueError, match="share the context window"):
            ModelSpec(
                key="bad", model_id="m", provider_tag="p", provider_display="P",
                quantization="unknown", context_length=8_192,
                max_completion_tokens=8_192,
                supported_parameters=frozenset({"max_tokens"}),
                sub_conditions={"x": SubCondition(
                    name="x", control=ThinkingControl.REASONING_EFFORT,
                    thinking_enabled=True, reasoning={"effort": "low"},
                    max_tokens=8_192,
                )},
                default_sub="x", verified_utc="2026-08-06",
            )

    def test_the_endpoint_ceiling_check_still_fires_independently(self) -> None:
        """Two distinct ceilings; neither substitutes for the other."""
        from src.models import ModelSpec

        with pytest.raises(ValueError, match="endpoint ceiling"):
            ModelSpec(
                key="bad2", model_id="m", provider_tag="p", provider_display="P",
                quantization="unknown", context_length=1_000_000,
                max_completion_tokens=1_024,
                supported_parameters=frozenset({"max_tokens"}),
                sub_conditions={"x": SubCondition(
                    name="x", control=ThinkingControl.REASONING_ENABLED,
                    thinking_enabled=False, reasoning={"enabled": False},
                    max_tokens=4_096,
                )},
                default_sub="x", verified_utc="2026-08-06",
            )


class TestDecodingIsPerModelAndInTheCacheKey:
    """Decoding is set per model, and a non-default decoding is part of the cache key.

    The dangerous half of a decoding change is the cache, not the parameter. `temperature`
    is not one of the six key components, so without it in the key flipping a model to
    1.0 would silently re-serve responses generated by **greedy decoding** — and the
    change would look like it had no effect, which is exactly the conclusion someone
    would draw from it. A stale cached answer served as a fresh one, in the worst
    possible place.
    """

    #: The one entry allowed to sample. It exists to
    #: measure whether NVIDIA's recommended decoding helps on Ultra, against the greedy
    #: `nemotron` entry over the same items and arm.
    #:
    #: This is an allowlist of one, not a relaxed assertion. A second model going
    #: non-greedy still fails this test loudly, and the exempted entry has its exact
    #: values pinned below — a typo'd 0.7 would be a silent third condition, which is
    #: the failure mode this whole test exists to prevent.
    _SAMPLING_BY_DESIGN = {"nemotron-sampled"}

    def test_every_model_decodes_greedily(self) -> None:
        """NVIDIA recommends 1.0/0.95 for Super. It was tried and **rejected on
        evidence**: this endpoint ignores `seed`, and 20% of verdicts flipped
        between two identical calls. Greedy decoding is what keeps the study reproducible
        and the cluster bootstrap valid.

        If this test fails because someone "restored NVIDIA's recommendation", that is
        the bug, not the test — unless the entry is in `_SAMPLING_BY_DESIGN`, which is
        the deliberate experiment and carries its own caveats.

        The Anthropic route is the one place greedy decoding does not exist —
        `claude-sonnet-5` 400s on any non-default temperature/top_p and has no seed —
        so its spec must carry None/None, meaning "send no sampling parameter at all"
        (one call per item, the limitation stated). None is a different state from a non-greedy value:
        a float other than 0.0/1.0 is still sampling-by-choice and still refused.
        """
        for key, spec in MODELS.items():
            # Two routes have no sampling parameters to send: the Anthropic API 400s on
            # any non-default value and has no seed, and the Claude Code CLI
            # exposes no flag for temperature/top_p/top_k/seed at all. Both must
            # carry None/None, meaning "send nothing" — which is a different state from
            # a non-greedy value, and a float other than 0.0/1.0 is still refused below.
            # OpenAI's Responses API is a third — its reasoning models document
            # no sampling parameter and Responses has no seed.
            if spec.provider_api in {"anthropic", "claude_cli", "openai"}:
                assert spec.temperature is None, (
                    f"{key} names a temperature; the {spec.provider_api} route must "
                    f"send no sampling parameters at all"
                )
                assert spec.top_p is None, key
                continue
            if key in self._SAMPLING_BY_DESIGN:
                # Pinned to NVIDIA's published values, read live from OpenRouter's
                # /models `default_parameters`. Not "anything non-zero".
                assert spec.temperature == 1.0, (
                    f"{key} is the sampling experiment and must carry NVIDIA's exact "
                    f"recommended temperature of 1.0, got {spec.temperature}."
                )
                assert spec.top_p == 0.95, (
                    f"{key} must carry NVIDIA's exact recommended top_p of 0.95, "
                    f"got {spec.top_p}."
                )
                continue
            assert spec.temperature == 0.0, f"{key} is sampling; sampled decoding was measured and rejected"
            assert spec.top_p == 1.0, key

    def test_ultra_and_super_share_decoding_so_the_comparison_is_clean(self) -> None:
        """Otherwise a cross-model difference varies decoding as well as model."""
        ultra, super_ = get_model("nemotron"), get_model("nemotron-super")
        assert (ultra.temperature, ultra.top_p) == (super_.temperature, super_.top_p)

    def test_changing_temperature_alone_moves_the_key(self, tmp_path) -> None:
        """The guarantee that makes a decoding experiment auditable: a greedy response can
        never be served to a sampled run, nor the reverse.

        This is what let Super's temperature experiment be run and reverted **without
        corrupting anything**. The 23 responses generated at 1.0 are parked under their
        own keys rather than mixed into the greedy cache, and the 21 greedy ones came
        straight back when the revert landed. Without it, switching temperature would have
        silently re-served responses from the other decoding.
        """
        greedy = get_model("nemotron-super")
        sampled = replace(greedy, temperature=1.0, top_p=0.95,
                          sampling_by_design=True)
        base = dict(item_id="i", prompt_condition="A", sub_condition="effort_medium",
                    prompt_sha256="h")
        a = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", spec=greedy)
        b = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", spec=sampled)
        assert a.cache_key(**base) != b.cache_key(**base)

    def test_greedy_defaults_hash_byte_for_byte_as_before(self, tmp_path) -> None:
        """Ultra's 1,239 cached responses must keep their addresses. Again."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        expected = hashlib.sha256("\x00".join([
            MODELS["nemotron"].model_id, MODELS["nemotron"].provider_tag,
            "A", "direct", "i", "h",
        ]).encode("utf-8")).hexdigest()
        assert cli.cache_key(item_id="i", prompt_condition="A", sub_condition="direct",
                             prompt_sha256="h") == expected

    def test_the_body_carries_the_models_own_decoding(self, tmp_path) -> None:
        """Whatever the registry says must actually reach the wire, per model.

        OpenRouter models only: the Anthropic route sends no sampling parameters at
        all, and `OpenRouterClient` now refuses an Anthropic-route spec outright —
        pinned by `test_openrouter_client_refuses_an_anthropic_route_spec` in
        tests/test_client_anthropic.py, alongside the assertion that the Anthropic
        request kwargs carry no temperature/top_p/top_k/seed key.
        """
        for key in available_models():
            spec = get_model(key)
            if spec.provider_api != "openrouter":
                continue
            cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", spec=spec)
            body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                     reasoning={"enabled": False})
            assert body["temperature"] == spec.temperature, key
            assert body["top_p"] == spec.top_p, key
        # And a non-default spec is carried too, so the mechanism is tested rather than
        # today's values — which is what let the temperature experiment run and be reverted.
        sampled = replace(get_model("nemotron-super"), temperature=1.0, top_p=0.95,
                          sampling_by_design=True)
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", spec=sampled)
        body = cli.build_request(messages=MESSAGES, max_tokens=512, reasoning=None)
        assert (body["temperature"], body["top_p"]) == (1.0, 0.95)

    def test_the_cache_entry_records_the_decoding_that_produced_it(
        self, tmp_path, monkeypatch
    ) -> None:
        """What was sent must be recoverable from the artefact, not inferred from the
        registry — the registry changes, sometimes within a single day."""
        sampled = replace(get_model("nemotron-super"), temperature=1.0, top_p=0.95,
                          sampling_by_design=True)
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=sampled)
        _patch_post(monkeypatch, [FakeResponse(200)])
        result = cli.call(**CALL_KWARGS)
        stored = json.loads(
            (tmp_path / "c" / result.cache_key[:2] / f"{result.cache_key}.json")
            .read_text(encoding="utf-8")
        )
        assert stored["temperature"] == 1.0
        assert stored["top_p"] == 0.95
        assert stored["seed"] == 20260731


class TestPerModelThroughput:
    """The timeout rate belongs to the model: Ultra activates 55B/token, Super 12B."""

    def test_every_entry_is_unset_so_no_derived_timeout_moved(self) -> None:
        """A rate only changes once somebody measures one — and then for one model."""
        for spec in MODELS.values():
            assert spec.tokens_per_s is None, (
                f"{spec.key} declares a rate; it must come from measurement, and "
                f"the measurement must be recorded"
            )

    def test_ultra_timeouts_are_byte_identical_to_the_documented_values(self, tmp_path) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        assert cli.timeout_for(512) == client_mod._MIN_TIMEOUT_S
        assert cli.timeout_for(16384) == pytest.approx(60.0 + 16384 / 12.0)
        assert cli.timeout_for(65536) == pytest.approx(60.0 + 65536 / 12.0)

    def test_a_declared_rate_is_honoured_when_one_exists(self, tmp_path) -> None:
        from dataclasses import replace

        spec = replace(get_model("nemotron-super"), tokens_per_s=48.0)
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", spec=spec)
        assert cli.timeout_for(16384) == pytest.approx(60.0 + 16384 / 48.0)


# =====================================================================================
# 3. parameter gating
# =====================================================================================
class TestParameterGating:
    def test_policy_ban_holds_even_where_the_endpoint_supports_it(self) -> None:
        """CoreWeave serves `structured_outputs` happily. We still refuse to send it.

        Uniformity is the point: if one arm gets schema-constrained output and another
        gets a forced tool call, a difference in parse-failure rate measures the output
        constraint rather than the detector.
        """
        spec = get_model("gemma-coreweave")
        assert "structured_outputs" in spec.supported_parameters
        with pytest.raises(UnsupportedParameterError, match="forced tool call"):
            assert_params_supported(spec, {"model": "m", "structured_outputs": True})

    def test_capability_gap_is_refused_before_the_call(self) -> None:
        spec = get_model("gemma-free")
        assert "top_k" not in spec.supported_parameters
        with pytest.raises(UnsupportedParameterError, match="top_k"):
            assert_params_supported(spec, {"model": "m", "top_k": 64})

    def test_error_names_the_date_the_capability_was_verified(self) -> None:
        """A stale snapshot is a silent failure; the message has to admit its age."""
        spec = get_model("gemma-free")
        with pytest.raises(UnsupportedParameterError) as exc:
            assert_params_supported(spec, {"model": "m", "top_k": 64})
        assert spec.verified_utc in str(exc.value)

    def test_the_normal_body_passes_on_every_model(self) -> None:
        """`assert_params_supported` is OpenRouter governance; the Anthropic route's
        request shape is enforced by `AnthropicClient.build_kwargs` (which cannot emit
        a sampling parameter by construction) and asserted in
        tests/test_client_anthropic.py."""
        for key in available_models():
            spec = MODELS[key]
            if spec.provider_api != "openrouter":
                continue
            cli = OpenRouterClient(cache_dir="cache", api_key="k", spec=spec)
            sub = spec.sub(spec.default_sub)
            body = cli.build_request(
                messages=MESSAGES, max_tokens=sub.max_tokens, reasoning=sub.reasoning,
            )
            assert_params_supported(spec, body)

    def test_response_format_is_never_in_any_body(self) -> None:
        """Both routes: structure comes from the forced tool call on every arm of
        every model (_POLICY_BANNED), so neither request shape may ever carry
        a schema-output field."""
        for key in available_models():
            spec = MODELS[key]
            if spec.provider_api == "claude_cli":
                # This route is the one exception to the docstring above, and it is
                # recorded rather than smoothed over: the Claude Code CLI has no
                # forced tool_choice, so structure comes from `--json-schema` — a
                # schema-output mechanism, which is exactly what the other routes ban.
                # What must hold here instead is that the label space is unchanged: the
                # schema sent is the same object the forced tool carries, so the
                # three-value enum cannot drift on one route.
                from src.client_claude_cli import VERDICT_SCHEMA, ClaudeCLIClient
                from src.client import VERDICT_TOOL

                assert VERDICT_SCHEMA is VERDICT_TOOL["function"]["parameters"]
                assert VERDICT_SCHEMA["properties"]["verdict"]["enum"] == [
                    "supported", "contradicted", "not_mentioned",
                ]
                cli_c = ClaudeCLIClient(cache_dir="cache", spec=spec)
                argv = cli_c.build_argv(
                    system_text="s", effort="high", schema=VERDICT_SCHEMA,
                )
                # The schema rides in --json-schema and nowhere else, and no sampling
                # flag can appear because build_argv has no branch that emits one.
                assert "--json-schema" in argv
                joined = " ".join(argv)
                for banned in ("--temperature", "--top-p", "--top-k", "--seed"):
                    assert banned not in joined, f"{key}: {banned} in argv"
                continue
            if spec.provider_api == "anthropic" and spec.answer_channel == "structured_output":
                # The second recorded exception: Sonnet 5.5 and Opus 5.5 400 on a
                # forced tool_choice, so the forced tool's schema travels as
                # `output_config.format` instead. What must hold: the label space is the
                # verdict tool's own, no tool is sent at all, the effort rides beside the
                # format, and no sampling or legacy schema field appears.
                from src.client import VERDICT_TOOL
                from src.client_anthropic import AnthropicClient

                cli_s = AnthropicClient(cache_dir="cache", spec=spec)
                kwargs = cli_s.build_kwargs(
                    system_text="s", user_messages=[{"role": "user", "content": "u"}],
                    max_tokens=512, thinking={"type": "adaptive"},
                    output_config={"effort": "high"},
                )
                fmt = kwargs["output_config"]["format"]
                assert fmt["type"] == "json_schema", key
                assert fmt["schema"]["properties"]["verdict"]["enum"] == (
                    VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"])
                assert fmt["schema"]["additionalProperties"] is False
                assert kwargs["output_config"]["effort"] == "high"
                assert "tools" not in kwargs and "tool_choice" not in kwargs, key
                for banned in ("response_format", "structured_outputs", "output_format",
                               "temperature", "top_p", "top_k", "fallbacks"):
                    assert banned not in kwargs, f"{key}: {banned}"
                continue
            if spec.provider_api == "openai":
                # The third recorded exception: under OpenAI's forced call
                # GPT-6 Luna skipped reasoning on some calls, so its forced tool's schema travels
                # as `text.format` (strict) instead. What must hold, as on the Anthropic channel:
                # the label space is the verdict tool's own, no tool is sent at all, the effort
                # rides beside the format, and no sampling or legacy schema field appears.
                from src.client import VERDICT_TOOL
                from src.client_openai import OpenAIClient

                assert spec.answer_channel == "structured_output", key
                cli_o = OpenAIClient(cache_dir="cache", spec=spec, api_key="k")
                body = cli_o.build_request(messages=MESSAGES, max_tokens=512,
                                           reasoning={"effort": "high"})
                dumped = json.dumps(body)
                assert "response_format" not in dumped and "structured_outputs" not in dumped
                fmt = body["text"]["format"]
                assert fmt["type"] == "json_schema" and fmt["strict"] is True, key
                assert fmt["schema"]["properties"]["verdict"]["enum"] == (
                    VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"])
                assert fmt["schema"]["additionalProperties"] is False
                assert body["reasoning"] == {"effort": "high"}
                assert "tools" not in body and "tool_choice" not in body, key
                for banned in ("temperature", "top_p", "seed", "messages"):
                    assert banned not in body, f"{key}: {banned}"
                continue
            if spec.provider_api == "anthropic":
                from src.client_anthropic import AnthropicClient

                cli_a = AnthropicClient(cache_dir="cache", spec=spec)
                kwargs = cli_a.build_kwargs(
                    system_text="s", user_messages=[{"role": "user", "content": "u"}],
                    max_tokens=512, thinking={"type": "disabled"}, output_config=None,
                )
                assert "response_format" not in json.dumps(kwargs)
                assert "structured_outputs" not in json.dumps(kwargs)
                assert "output_format" not in json.dumps(kwargs)
                continue
            cli = OpenRouterClient(cache_dir="cache", api_key="k", spec=spec)
            body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                     reasoning={"enabled": False})
            assert "response_format" not in json.dumps(body)
            assert "structured_outputs" not in json.dumps(body)


# =====================================================================================
# 4. thinking controls
# =====================================================================================
class TestThinkingControls:
    def test_reasoning_none_omits_the_field_entirely(self, tmp_path) -> None:
        """The thinking probe's baseline arm asks what the endpoint does when told *nothing*.

        `{"reasoning": null}` would test neither the default nor an explicit setting.
        """
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               spec=get_model("gemma-free"))
        body = cli.build_request(messages=MESSAGES, max_tokens=512, reasoning=None)
        assert "reasoning" not in body

    def test_think_token_is_prepended_to_the_system_message(self, tmp_path, monkeypatch) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, spec=get_model("gemma-free"))
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS, system_prefix="<|think|>\n")
        sent = seen[0]["body"]["messages"]
        assert sent[0]["content"].startswith("<|think|>\n")
        assert sent[0]["content"].endswith("sys")
        assert sent[1]["content"] == "usr", "the user message must be untouched"

    def test_prefixing_does_not_mutate_the_caller_s_messages(self, tmp_path, monkeypatch) -> None:
        """The same message list is reused across items; mutating it compounds."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, spec=get_model("gemma-free"))
        _patch_post(monkeypatch, [FakeResponse(200), FakeResponse(200)])
        cli.call(**CALL_KWARGS, system_prefix="<|think|>\n")
        assert MESSAGES[0]["content"] == "sys"

    def test_system_prefix_busts_the_cache_key(self, tmp_path) -> None:
        """It is the whole difference between a thinking and a non-thinking response."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        base = dict(item_id="i", prompt_condition="A", sub_condition="direct",
                    prompt_sha256="h")
        assert cli.cache_key(**base) != cli.cache_key(**base, system_prefix="<|think|>\n")

    def test_prefix_without_a_system_message_is_an_error(self, tmp_path, monkeypatch) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, spec=get_model("gemma-free"))
        _patch_post(monkeypatch, [FakeResponse(200)])
        with pytest.raises(ClientError, match="no system role"):
            cli.call(**(CALL_KWARGS | {"messages": [{"role": "user", "content": "u"}]}),
                     system_prefix="<|think|>\n")

    def test_chat_template_kwargs_reaches_the_body(self, tmp_path, monkeypatch) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, spec=get_model("gemma-free"))
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS,
                 extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        assert seen[0]["body"]["chat_template_kwargs"] == {"enable_thinking": True}


# =====================================================================================
# 5. truncation is missing data, never a label
# =====================================================================================
class TestTruncationIsNeverALabel:
    """The failure mode the build spec says will corrupt the NEI class."""

    def test_truncated_with_no_tool_call_is_a_parse_failure(self) -> None:
        result = parse_response(_response(finish_reason="length", content=""))
        assert result.is_parse_failure
        assert result.failure_kind == TRUNCATED
        assert result.verdict is None

    @pytest.mark.parametrize("verdict_word", ["supported", "contradicted", "not_mentioned"])
    def test_a_truncated_thought_block_never_becomes_a_verdict(self, verdict_word) -> None:
        """The corruption path this whole mechanism exists to close.

        A thought block cut off mid-deliberation reads like an answer. Reading a verdict
        out of it does not produce a parse failure — it produces a confident wrong
        label, and `not_mentioned` is both the likeliest word to appear in a
        deliberation and the class the study is about.
        """
        body = _response(
            finish_reason="length",
            content=f"Let me think. The abstract seems {verdict_word} because the",
        )
        result = parse_response(body, allow_content_regex=True)
        assert result.verdict is None, "truncated text must never yield a label"
        assert result.failure_kind == TRUNCATED

    def test_truncation_is_checked_before_the_content_regex(self) -> None:
        """Ordering, not just policy — a partial scratchpad lives in `content`."""
        body = _response(finish_reason="length", content="the answer is supported")
        assert parse_response(body, allow_content_regex=True).failure_kind == TRUNCATED

    def test_a_tool_call_that_landed_before_the_cut_still_counts(self) -> None:
        """Truncated *after* a complete tool call is a marginal budget, not lost data."""
        body = _response(tool_verdict="contradicted", finish_reason="length")
        result = parse_response(body)
        assert result.verdict == "contradicted"
        assert result.failure_kind is None
        assert any("marginal" in w for w in result.warnings)

    def test_schema_failure_is_a_different_counter(self) -> None:
        """Opposite fixes: a bigger ceiling versus a different detector."""
        body = _response(content="I decline to answer.", finish_reason="stop")
        result = parse_response(body)
        assert result.failure_kind == SCHEMA_FAILURE
        assert result.failure_kind != TRUNCATED

    def test_was_truncated_recognises_both_spellings(self) -> None:
        assert was_truncated(_response(finish_reason="length"))
        assert was_truncated(_response(finish_reason="max_tokens"))
        assert not was_truncated(_response(finish_reason="tool_calls"))

    def test_empty_response_with_reasoning_is_truncation_not_schema(self) -> None:
        body = _response(finish_reason="stop", content="", reasoning="thinking hard...")
        assert parse_response(body).failure_kind == TRUNCATED


class TestContentRegexOnThinkingArms:
    def test_disabled_fallback_refuses_to_read_content(self) -> None:
        body = _response(content="not_mentioned", finish_reason="stop")
        assert parse_response(body, allow_content_regex=True).verdict == "not_mentioned"
        assert parse_response(body, allow_content_regex=False).verdict is None

    def test_the_refusal_explains_itself(self) -> None:
        body = _response(content="not_mentioned", finish_reason="stop")
        detail = parse_response(body, allow_content_regex=False).detail
        assert "reasoning trace" in detail

    def test_every_thinking_arm_has_the_fallback_off(self) -> None:
        for spec in MODELS.values():
            for name, sub in spec.sub_conditions.items():
                if sub.thinking_enabled:
                    assert not sub.allow_content_regex, f"{spec.key}/{name}"

    def test_non_thinking_arms_keep_the_fallback(self) -> None:
        """The output contract mandates it, and it is cheap insurance where content holds an answer."""
        assert get_model("nemotron").sub("direct").allow_content_regex
        assert get_model("gemma-free").sub("direct").allow_content_regex

    def test_a_tool_call_is_unaffected_by_the_policy(self) -> None:
        body = _response(tool_verdict="supported")
        for allow in (True, False):
            assert parse_response(body, allow_content_regex=allow).verdict == "supported"


# =====================================================================================
# 6. 429 disambiguation — a busy shared pool is not a spent daily quota
# =====================================================================================
class TestUpstreamCongestionVsDailyCap:
    """Observed live with this account's `usage_daily` at 0."""

    CONGESTION = json.dumps({"error": {
        "message": "Provider returned error", "code": 429,
        "metadata": {
            "raw": "google/gemma-4-31b-it:free is temporarily rate-limited upstream. "
                   "Please retry shortly, or add your own key",
            "provider_name": "Google AI Studio",
            "limit_source": "upstream_provider_shared_pool",
        }}})
    ACCOUNT_CAP = json.dumps({"error": {
        "message": "Rate limit exceeded: free-models-per-day", "code": 429}})

    def test_congestion_is_retried_not_treated_as_the_daily_cap(self, tmp_path, monkeypatch, no_sleep) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0)
        seen = _patch_post(monkeypatch, [
            FakeResponse(429, text=self.CONGESTION),
            FakeResponse(429, text=self.CONGESTION),
            FakeResponse(429, text=self.CONGESTION),
            FakeResponse(429, text=self.CONGESTION),
            FakeResponse(200),
        ])
        result = cli.call(**CALL_KWARGS)
        assert len(seen) == 5, "four congestion 429s must not end the run"
        assert result.body["choices"][0]["message"]["tool_calls"]
        assert cli.stats.upstream_429 == 4

    def test_account_level_429s_still_stop_the_run(self, tmp_path, monkeypatch, no_sleep) -> None:
        """The original behaviour must survive — a spent day really should stop."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0)
        _patch_post(monkeypatch, [FakeResponse(429, text=self.ACCOUNT_CAP)
                                  for _ in range(6)])
        with pytest.raises(DailyQuotaExhausted, match="daily cap"):
            cli.call(**CALL_KWARGS)

    def test_congestion_does_not_advance_the_daily_cap_counter(self, tmp_path, monkeypatch, no_sleep) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0)
        _patch_post(monkeypatch, [FakeResponse(429, text=self.CONGESTION),
                                  FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert cli._consecutive_429 == 0

    def test_congestion_waits_a_short_steady_interval_not_a_long_backoff(self) -> None:
        """Measured live: a steady short cadence beats a long backoff.

        An earlier version backed congestion off *harder* than an ordinary error,
        on the reasoning that a pool busy now is still busy a second later. Live data
        says otherwise: a steady 3.5 s cadence won on attempt 9 in 38 s, against an
        exponential 15/30/60/120 s schedule that buys only 5 tries in 225 s. A saturated
        free pool behaves like a fixed-rate lottery, so tickets-per-minute is what matters.
        """
        assert client_mod._CONGESTION_INTERVAL_S <= 10.0
        # Enough patience to clear an ~11%-per-try endpoint with near-certainty.
        assert client_mod._CONGESTION_MAX_ATTEMPTS >= 30

    def test_congestion_does_not_consume_the_general_attempt_budget(
        self, tmp_path, monkeypatch, no_sleep
    ) -> None:
        """The invariant that makes a long congestion wait safe.

        Upstream-pool 429s are free — 68 of them left `usage_daily` at 0 — and say
        nothing about our request. If they spent `max_attempts`, a busy minute would
        exhaust the budget reserved for genuine failures and the call would die with
        real errors still un-retried.
        """
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, max_attempts=5)
        # Far more congestion rejections than the general budget, then a success.
        responses = [FakeResponse(429, text=self.CONGESTION) for _ in range(12)]
        responses.append(FakeResponse(200))
        _patch_post(monkeypatch, responses)
        result = cli.call(**CALL_KWARGS)
        assert result.body is not None
        assert cli.stats.upstream_429 == 12
        # 12 rejections against a 5-attempt budget, and it still got through.
        assert result.attempts <= 5

    def test_congestion_eventually_gives_up_without_claiming_a_spent_quota(
        self, tmp_path, monkeypatch, no_sleep
    ) -> None:
        """Patience is bounded, but the message must not blame our daily cap."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0)
        n = client_mod._CONGESTION_MAX_ATTEMPTS + 2
        _patch_post(monkeypatch, [FakeResponse(429, text=self.CONGESTION)
                                  for _ in range(n)])
        with pytest.raises(ClientError) as excinfo:
            cli.call(**CALL_KWARGS)
        assert not isinstance(excinfo.value, DailyQuotaExhausted)
        assert "NOT our daily quota" in str(excinfo.value)

    @pytest.mark.parametrize("marker", [
        "upstream_provider_shared_pool",
        "is temporarily rate-limited upstream",
        "RATE-LIMITED UPSTREAM",
    ])
    def test_detection_matches_on_body_text(self, marker) -> None:
        """Matched on text because OpenRouter has moved this field before."""
        assert client_mod._is_upstream_congestion(f'{{"x": "{marker}"}}')

    def test_an_ordinary_429_is_not_mistaken_for_congestion(self) -> None:
        assert not client_mod._is_upstream_congestion(self.ACCOUNT_CAP)

    # -- a time limit instead of the 60 attempts (MiMo) ------------------------------------
    def _mimo_client(self, tmp_path, monkeypatch) -> tuple[OpenRouterClient, _FakeClock]:
        clock = _FakeClock()
        monkeypatch.setattr(client_mod, "time", clock)
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=MODELS["mimo-v2-6-pro"])
        return cli, clock

    def test_only_mimo_replaces_the_attempt_cap_with_a_time_limit(self) -> None:
        assert {k for k, s in MODELS.items() if s.congestion_patience_s is not None} \
            == {"mimo-v2-6-pro"}
        assert MODELS["mimo-v2-6-pro"].congestion_patience_s == 600.0

    def test_mimo_waits_past_the_sixtieth_refusal(self, tmp_path, monkeypatch) -> None:
        """100 refusals at ~4-4.5 s each is ~7 min, inside MiMo's 10. The attempt cap
        would have given up at the 60th."""
        cli, _ = self._mimo_client(tmp_path, monkeypatch)
        n = client_mod._CONGESTION_MAX_ATTEMPTS + 40
        seen = _patch_post(monkeypatch, [FakeResponse(429, text=self.CONGESTION)
                                         for _ in range(n)] + [FakeResponse(200)])
        result = cli.call(**CALL_KWARGS)
        assert result.body is not None
        assert len(seen) == n + 1
        assert cli.stats.upstream_429 == n

    def test_mimo_gives_up_after_ten_minutes_without_a_break(
        self, tmp_path, monkeypatch
    ) -> None:
        cli, clock = self._mimo_client(tmp_path, monkeypatch)
        start = clock.now
        seen = _patch_post(monkeypatch, [FakeResponse(429, text=self.CONGESTION)
                                         for _ in range(1000)])
        with pytest.raises(ClientError) as excinfo:
            cli.call(**CALL_KWARGS)
        assert not isinstance(excinfo.value, DailyQuotaExhausted)
        assert "NOT our daily quota" in str(excinfo.value)
        # At the first refusal past 10 minutes (one ~4.5 s wait at most), not the 60th.
        assert 600.0 <= clock.now - start < 605.0
        assert len(seen) > client_mod._CONGESTION_MAX_ATTEMPTS

    def test_another_outcome_restarts_mimos_clock(self, tmp_path, monkeypatch) -> None:
        """Two spells of ~7.5-8 min, split by one 503. Together they pass 10 minutes;
        neither alone does, so the request is still waiting when the answer lands."""
        cli, clock = self._mimo_client(tmp_path, monkeypatch)
        start = clock.now
        spell = [FakeResponse(429, text=self.CONGESTION) for _ in range(110)]
        _patch_post(monkeypatch, spell + [FakeResponse(503, text="busy")] + spell
                    + [FakeResponse(200)])
        result = cli.call(**CALL_KWARGS)
        assert result.body is not None
        assert clock.now - start > 600.0


class _FakeClock:
    """Stands in for client.py's ``time`` module: ``monotonic()`` reads a counter that
    only ``sleep()`` advances, so a 10-minute limit is tested in milliseconds."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


# =====================================================================================
# 7. the run must cost nothing — enforced in code, not by habit
# =====================================================================================
class TestPaidEndpointsAreRefused:
    """Standing rule: the run must be completely free.

    Enforced here rather than left to whoever types the command, because the failure is
    asymmetric: a congested free endpoint fails loudly and costs nothing, while a paid
    endpoint succeeds quietly and costs money. "It just worked" is how the charge
    happens.
    """

    def test_the_paid_endpoint_is_correctly_identified(self) -> None:
        assert get_model("gemma-coreweave").is_paid
        assert not get_model("gemma-coreweave").is_free

    def test_free_is_decided_by_price_not_by_the_name(self) -> None:
        """A `:free` suffix is a naming convention; the price fields are the fact."""
        for key in ("nemotron", "gemma-free"):
            spec = get_model(key)
            assert spec.price_in_per_m == 0.0 and spec.price_out_per_m == 0.0
            assert spec.is_free

    def test_assert_free_refuses_a_billed_endpoint(self) -> None:
        from src.models import PaidEndpointRefused, assert_free

        with pytest.raises(PaidEndpointRefused, match="BILLED endpoint"):
            assert_free(get_model("gemma-coreweave"))

    def test_the_refusal_names_the_free_alternatives(self) -> None:
        from src.models import PaidEndpointRefused, assert_free

        with pytest.raises(PaidEndpointRefused) as exc:
            assert_free(get_model("gemma-coreweave"))
        assert "gemma-free" in str(exc.value)

    def test_explicit_opt_in_is_the_only_way_through(self) -> None:
        from src.models import assert_free

        assert_free(get_model("gemma-coreweave"), allow_paid=True)   # must not raise

    def test_free_models_pass_without_an_opt_in(self) -> None:
        from src.models import assert_free, free_models

        for key in free_models():
            assert_free(get_model(key))
        # Widened once, deliberately, for `claude-sonnet-5-cc`: the Claude Code
        # CLI route reaches Sonnet through a flat-rate subscription, whose marginal price
        # per call is zero, so it is free by the price rule that decides this set.
        # The no-spend invariant is asserted as a property below, not just as a pin.
        # Widened again for `nemotron-sampled`: the same free Ultra endpoint at
        # NVIDIA's recommended decoding. Same model_id, same $0 price fields — it is the
        # decoding that differs, never the cost.
        # Widened a third time for `claude-opus-5-cc`: the same CLI
        # subscription transport as `claude-sonnet-5-cc`, pointed at a different model.
        # Free of spend, not of usage — and Opus burns the rolling window faster than
        # Sonnet (list $5/$25 per MTok vs $2/$10), so this pin widening makes a spent
        # usage window more likely, not less. The no-spend rule is about money and is satisfied.
        # Widened a fourth time for `claude-sonnet-5-5-cc`: the same CLI
        # subscription transport, pointed at Sonnet 5.5. And a fifth for
        # `claude-opus-5-5-cc`: the same transport, pointed at Opus 5.5.
        assert set(free_models()) == {
            "nemotron", "nemotron-sampled", "nemotron-super", "gemma-free",
            "claude-sonnet-5-cc", "claude-opus-5-cc", "claude-sonnet-5-5-cc",
            "claude-opus-5-5-cc",
        }
        for key in free_models():
            spec = get_model(key)
            assert (spec.price_in_per_m, spec.price_out_per_m) == (0.0, 0.0), key

    def test_the_runner_aborts_before_spending_anything(self, tmp_path, monkeypatch) -> None:
        """The guard must fire before the item file is even read."""
        import src.run as run_mod

        def explode(*a, **k):  # noqa: ANN002, ANN003
            raise AssertionError("run must abort before touching items or the API")

        monkeypatch.setattr(run_mod, "read_items", explode)
        code = run_mod.run(
            items_path=tmp_path / "items.jsonl", condition="A",
            sub_condition="thinking_on", limit=None, pilot=False,
            cache_dir=tmp_path / "c", results_dir=tmp_path / "r", daily_budget=None,
            model="gemma-coreweave",
        )
        assert code == 1

    def test_the_runner_proceeds_with_allow_paid(self, tmp_path, monkeypatch, capsys) -> None:
        """The override works — otherwise the guard would be untestable, not safe."""
        import src.run as run_mod

        monkeypatch.setattr(run_mod, "read_items",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached")))
        with pytest.raises(RuntimeError, match="reached"):
            run_mod.run(
                items_path=tmp_path / "items.jsonl", condition="A",
                sub_condition="thinking_on", limit=None, pilot=False,
                cache_dir=tmp_path / "c", results_dir=tmp_path / "r",
                daily_budget=None, model="gemma-coreweave", allow_paid=True,
            )


class TestStatementTimeLimit:
    """On the Claude models and MiMo, a statement whose answer
    runs past 10 minutes is skipped as missing data — never retried, never a label.
    On Nemotron Ultra, 12 minutes, then the statement
    is set aside and asked once more after all the others (tests/test_time_limit_retry.py).
    """

    LIMITED = {"claude-sonnet-5", "claude-sonnet-5-cc", "claude-opus-5-cc",
               "claude-sonnet-5-5-cc", "claude-opus-5-5-cc", "mimo-v2-6-pro",
               # the direct API routes have a limit too (8 minutes, below).
               "claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna"}
    RETRIED = {"nemotron", "nemotron-sampled"}
    DIRECT_API = {"claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna"}

    def test_the_limit_is_on_the_claude_models_mimo_and_nemotron_ultra_only(self) -> None:
        limited = {k for k, s in MODELS.items() if s.item_time_limit_s is not None}
        assert limited == self.LIMITED | self.RETRIED
        assert {MODELS[k].item_time_limit_s for k in self.LIMITED - self.DIRECT_API} == {600.0}
        # 8 minutes on the direct API routes
        assert {MODELS[k].item_time_limit_s for k in self.DIRECT_API} == {480.0}
        assert not any(MODELS[k].retry_time_limited for k in self.LIMITED)
        assert {MODELS[k].item_time_limit_s for k in self.RETRIED} == {720.0}
        assert {k for k, s in MODELS.items() if s.retry_time_limited} == self.RETRIED

    def test_it_caps_the_request_timeout(self, tmp_path) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=MODELS["mimo-v2-6-pro"])
        assert cli.timeout_for(65_536) > 5_000          # unset: the derived ~92 min
        cli.item_time_limit_s = 600.0
        assert cli.timeout_for(65_536) == 600.0
        assert cli.timeout_for(512) == 180.0            # a smaller derived timeout stands

    @staticmethod
    def _always_timing_out(monkeypatch) -> list[float]:
        import requests

        sent: list[float] = []

        def fake_post(url, headers=None, json=None, timeout=None, **kwargs):  # noqa: A002, ANN001
            sent.append(timeout)
            raise requests.Timeout("simulated")

        monkeypatch.setattr(requests, "post", fake_post)
        return sent

    def test_a_timed_out_statement_is_skipped_after_one_attempt(
        self, tmp_path, monkeypatch, no_sleep
    ) -> None:
        from src.client import ItemTimeLimitExceeded

        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=MODELS["mimo-v2-6-pro"])
        cli.item_time_limit_s = 600.0
        sent = self._always_timing_out(monkeypatch)
        with pytest.raises(ItemTimeLimitExceeded, match="skipped"):
            cli.call(**CALL_KWARGS)
        assert len(sent) == 1

    def test_without_a_limit_a_timeout_is_retried_once_as_before(
        self, tmp_path, monkeypatch, no_sleep
    ) -> None:
        from src.client import ItemTimeLimitExceeded

        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0)
        sent = self._always_timing_out(monkeypatch)
        with pytest.raises(ClientError) as excinfo:
            cli.call(**CALL_KWARGS)
        assert not isinstance(excinfo.value, ItemTimeLimitExceeded)
        assert len(sent) == 2

    @staticmethod
    def _streaming(monkeypatch, clock, pieces: list[bytes], seconds_per_piece: float):
        """A real `requests.Response` whose body arrives piece by piece, each piece moving
        the fake clock on — OpenRouter keeping a slow request alive with bytes."""
        import requests

        class _Raw:
            closed = False

            def stream(self, amt=None, decode_content=True):  # noqa: ANN001
                for piece in pieces:
                    clock.sleep(seconds_per_piece)
                    yield piece

            def close(self) -> None:
                _Raw.closed = True

        seen: list[dict[str, Any]] = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):  # noqa: A002, ANN001
            seen.append({"timeout": timeout, "stream": stream})
            response = requests.models.Response()
            response.status_code = 200
            response.encoding = "utf-8"
            response.raw = _Raw()
            return response

        monkeypatch.setattr(requests, "post", fake_post)
        return seen, _Raw

    def test_a_lively_but_endless_answer_is_cut_by_the_wall_clock(
        self, tmp_path, monkeypatch
    ) -> None:
        """The measured gap: keep-alive bytes kept a 600 s *read* timeout from ever
        firing (611 s, then two 24-minute hangs). The clock decides instead."""
        from src.client import ItemTimeLimitExceeded

        clock = _FakeClock()
        monkeypatch.setattr(client_mod, "time", clock)
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=MODELS["mimo-v2-6-pro"])
        cli.item_time_limit_s = 600.0
        seen, raw = self._streaming(monkeypatch, clock, [b" "] * 30, 100.0)   # 50 min of bytes
        start = clock.now
        with pytest.raises(ItemTimeLimitExceeded):
            cli.call(**CALL_KWARGS)
        assert len(seen) == 1 and seen[0]["stream"] is True
        assert 600.0 < clock.now - start <= 700.0        # cut at the first piece past 600 s
        assert raw.closed                                 # the connection is let go

    def test_a_streamed_answer_within_the_limit_parses_as_before(
        self, tmp_path, monkeypatch
    ) -> None:
        clock = _FakeClock()
        monkeypatch.setattr(client_mod, "time", clock)
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=MODELS["mimo-v2-6-pro"])
        cli.item_time_limit_s = 600.0
        body = json.dumps(_response(tool_verdict="contradicted")).encode("utf-8")
        seen, _ = self._streaming(monkeypatch, clock,
                                  [b"\n \n", body[:40], body[40:]], 30.0)
        result = cli.call(**CALL_KWARGS)
        assert seen[0]["stream"] is True
        call = result.body["choices"][0]["message"]["tool_calls"][0]
        assert json.loads(call["function"]["arguments"])["verdict"] == "contradicted"

    def test_generation_clients_carry_no_limit(self, tmp_path) -> None:
        """Only `src.run` sets it. Graph and brief generation build clients through the
        same `_client_for`, and their calls legitimately run past 10 minutes."""
        from src.run import _client_for

        assert _client_for(MODELS["mimo-v2-6-pro"], cache_dir=tmp_path / "c",
                           daily_budget=None).item_time_limit_s is None


def _baseten_nemotron():
    """The summary graph's paid judge, built as src/summary_graph_runners/run_summary_graph_nemotron.py
    builds it: a replace() of the free entry, outside the registry."""
    return replace(get_model("nemotron"), key="nemotron-baseten",
                   model_id="nvidia/nemotron-3-ultra-550b-a55b", provider_tag="baseten/fp4",
                   price_in_per_m=0.60, price_out_per_m=2.40)


class TestNemotronNeverPaid:
    """Nemotron runs only on its free endpoint and never uses a paid API,
    under any circumstances — so, unlike every other paid model, --allow-paid does not
    open the gate, and a request that would reach a paid Nemotron is never sent."""

    def test_allow_paid_does_not_let_a_paid_nemotron_through(self) -> None:
        from src.models import PaidEndpointRefused, assert_free

        with pytest.raises(PaidEndpointRefused, match="PAID Nemotron"):
            assert_free(_baseten_nemotron(), allow_paid=True)

    @pytest.mark.parametrize("change", [
        {"model_id": "nvidia/nemotron-3-ultra-550b-a55b"},     # paid id, prices left at 0
        {"price_in_per_m": 0.1},                               # free id, priced by hand
    ])
    def test_free_needs_both_the_free_id_and_a_zero_price(self, change) -> None:
        from src.models import PaidEndpointRefused, assert_free

        with pytest.raises(PaidEndpointRefused):
            assert_free(replace(get_model("nemotron"), **change), allow_paid=True)

    def test_every_registered_nemotron_is_free_and_passes(self) -> None:
        from src.models import assert_free

        nemotrons = [s for s in MODELS.values() if "nemotron" in s.model_id.lower()]
        assert {s.key for s in nemotrons} == {"nemotron", "nemotron-sampled", "nemotron-super"}
        for spec in nemotrons:
            assert_free(spec)
            assert_free(spec, allow_paid=True)

    def test_other_paid_models_still_pass_with_the_opt_in(self) -> None:
        from src.models import assert_free

        assert_free(get_model("mimo-v2-6-pro"), allow_paid=True)   # must not raise

    def test_the_client_sends_nothing_for_a_paid_nemotron(self, tmp_path, monkeypatch) -> None:
        """The backstop for scripts that build their own spec and never call assert_free."""
        from src.models import PaidEndpointRefused

        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=_baseten_nemotron())
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        with pytest.raises(PaidEndpointRefused):
            cli.call(**CALL_KWARGS)
        assert seen == []

    def test_the_client_refuses_a_paid_model_override(self, tmp_path, monkeypatch) -> None:
        """The free spec with a paid id passed as the legacy `model` override: the check
        reads the id the request names, not the spec's."""
        from src.models import PaidEndpointRefused

        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               model="nvidia/nemotron-3-ultra-550b-a55b")
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        with pytest.raises(PaidEndpointRefused):
            cli.call(**CALL_KWARGS)
        assert seen == []

    def test_the_refusal_is_not_a_client_error(self) -> None:
        """A per-item `except ClientError` (run.py's, and the other drivers') would
        otherwise record it as one failed item and move on to the next."""
        from src.models import PaidEndpointRefused

        assert not issubclass(PaidEndpointRefused, ClientError)

    def test_a_saved_answer_is_still_readable(self, tmp_path, monkeypatch) -> None:
        """Re-reading a cached answer calls nothing, so reports over past runs still work."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                               spec=_baseten_nemotron())
        body = _response(tool_verdict="supported")
        monkeypatch.setattr(cli, "_read_cache", lambda key: {"response": body})
        monkeypatch.setattr(OpenRouterClient, "_decode_params_differ",
                            staticmethod(lambda *a, **k: ""))
        monkeypatch.setattr(OpenRouterClient, "_tool_schema_differs",
                            staticmethod(lambda *a, **k: ""))
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        result = cli.call(**CALL_KWARGS)
        assert result.from_cache and result.body == body
        assert seen == []


# =====================================================================================
# 8. cache eviction, which is what makes a truncation retry real
# =====================================================================================
class TestEviction:
    def test_evict_removes_the_entry_so_the_next_call_refetches(self, tmp_path, monkeypatch) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0)
        seen = _patch_post(monkeypatch, [FakeResponse(200), FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert cli.call(**CALL_KWARGS).from_cache
        assert cli.evict(item_id=CALL_KWARGS["item_id"], prompt_condition="A",
                         sub_condition="direct",
                         prompt_sha256=CALL_KWARGS["prompt_sha256"])
        assert not cli.call(**CALL_KWARGS).from_cache
        assert len(seen) == 2

    def test_evicting_a_missing_entry_is_not_an_error(self, tmp_path) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        assert cli.evict(item_id="nope", prompt_condition="A", sub_condition="direct",
                         prompt_sha256="h") is False


# =====================================================================================
# 8. forcing the tool call switches Gemma's thinking off
# =====================================================================================
class TestForcedToolCallSuppressesThinking:
    """Measured: identical prompt, only `tool_choice` varying.

        no tools 238 reasoning tokens · offered 163 · "required" 0 · forced 0

    Under `forced` a Gemma thinking arm is not merely unmeasured, it is impossible —
    `direct` and `thinking_on` become the same condition under two names. These pin the
    machinery that lets a thinking arm opt out of forcing.
    """

    def test_forced_is_the_default_everywhere(self) -> None:
        """Forced must stay the default; only an arm that opts out gets `auto`."""
        for spec in MODELS.values():
            for name, sub in spec.sub_conditions.items():
                if name == "thinking_auto":
                    continue
                assert sub.tool_choice == "forced", f"{spec.key}:{name}"

    def test_every_nemotron_arm_still_forces(self) -> None:
        """The 600-item direct run and its cache depend on this being untouched."""
        for sub in MODELS["nemotron"].sub_conditions.values():
            assert sub.tool_choice == "forced"

    def test_required_is_rejected_because_it_also_kills_thinking(self) -> None:
        """`required` measured 0 reasoning tokens too — it is not a middle ground."""
        with pytest.raises(ValueError, match="forced.*auto"):
            SubCondition(name="x", control=ThinkingControl.REASONING_EFFORT,
                         thinking_enabled=True, reasoning={"effort": "high"},
                         max_tokens=1024, tool_choice="required")

    def test_body_sends_auto_when_the_arm_asks_for_it(self, tmp_path) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        forced = cli.build_request(messages=[{"role": "user", "content": "x"}],
                                   max_tokens=16, reasoning=None)
        auto = cli.build_request(messages=[{"role": "user", "content": "x"}],
                                 max_tokens=16, reasoning=None, tool_choice="auto")
        assert forced["tool_choice"] == client_mod.TOOL_CHOICE
        assert auto["tool_choice"] == "auto"
        # The tool itself is still offered in both — it is the forcing that differs.
        assert auto["tools"] == forced["tools"]

    def test_tool_choice_is_in_the_cache_key_when_it_differs(self, tmp_path) -> None:
        """`forced` and `auto` are different requests, and on Gemma different conditions.

        Without this, flipping an existing arm to `auto` would re-serve its cached
        forced responses — a stale cached answer, in a place where the stale answer
        carries 0 reasoning tokens and would read as "thinking does nothing".
        """
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        base = dict(item_id="i", prompt_condition="A", sub_condition="thinking_on",
                    prompt_sha256="h")
        assert cli.cache_key(**base) != cli.cache_key(**base, tool_choice="auto")

    def test_the_default_hashes_byte_for_byte_as_before(self, tmp_path) -> None:
        """The same guarantee `system_prefix` carries: 1,239 cached responses survive."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        base = dict(item_id="i", prompt_condition="A", sub_condition="direct",
                    prompt_sha256="h")
        expected = hashlib.sha256("\x00".join([
            MODELS["nemotron"].model_id, MODELS["nemotron"].provider_tag,
            "A", "direct", "i", "h",
        ]).encode("utf-8")).hexdigest()
        assert cli.cache_key(**base) == expected
        assert cli.cache_key(**base, tool_choice="forced") == expected

    def test_the_measurement_arm_exists_and_is_not_reportable_yet(self) -> None:
        """`thinking_auto` is a gate, not a result. It must think and offer the tool."""
        sub = MODELS["gemma-free"].sub_conditions["thinking_auto"]
        assert sub.tool_choice == "auto"
        assert sub.thinking_enabled is True
        # A prose answer must become a parse failure, never a text-parsed label.
        assert sub.allow_content_regex is False


# =====================================================================================
# 9. Xiaomi MiMo-V2.6-Pro — the first paid OpenRouter detector
# =====================================================================================
class TestMimoV26Pro:
    """Thinking is a boolean on this model (OpenRouter, Xiaomi's API docs and the open
    weights' chat template agree), it is billed, and only DeepInfra accepts the
    forced tool call plus a seed."""

    KEY = "mimo-v2-6-pro"

    def test_pinned_to_deepinfra_at_fp8(self) -> None:
        """Xiaomi's own host cannot force the tool by name or take a seed; GMICloud
        offers `auto` only. The tag pins the quantization as well as the host."""
        spec = get_model(self.KEY)
        assert spec.model_id == "xiaomi/mimo-v2.6-pro"
        assert spec.provider_api == "openrouter"
        assert spec.provider_tag == "deepinfra/fp8"
        assert spec.provider_display == "DeepInfra"
        assert spec.quantization == "fp8"
        assert {"seed", "tools", "tool_choice", "reasoning"} <= spec.supported_parameters

    def test_decodes_greedily_despite_xiaomis_recommendation(self) -> None:
        """Xiaomi recommends 1.0 / 0.95 and forces them in thinking mode on its own
        API. This entry is kept greedy; the caveat lives in its notes."""
        spec = get_model(self.KEY)
        assert (spec.temperature, spec.top_p) == (0.0, 1.0)
        assert spec.sampling_by_design is False

    def test_direct_turns_thinking_off_explicitly_at_512(self) -> None:
        """Xiaomi documents thinking ON by default, so omitting the field is not off."""
        sub = get_model(self.KEY).sub("direct")
        assert sub.reasoning == {"enabled": False}
        assert sub.max_tokens == 512
        assert sub.thinking_enabled is False
        assert sub.tool_choice == "forced"

    def test_it_is_paid_and_refused_without_an_opt_in(self) -> None:
        from src.models import PaidEndpointRefused, assert_free, free_models

        spec = get_model(self.KEY)
        assert spec.is_paid
        assert (spec.price_in_per_m, spec.price_out_per_m) == (0.43, 0.87)
        assert self.KEY not in free_models()
        with pytest.raises(PaidEndpointRefused, match="BILLED endpoint"):
            assert_free(spec)
        assert_free(spec, allow_paid=True)   # must not raise

    def test_every_arm_builds_a_body_the_endpoint_accepts(self) -> None:
        """The generic gating test builds only the default arm; the probe sends all."""
        spec = get_model(self.KEY)
        cli = OpenRouterClient(cache_dir="cache", api_key="k", spec=spec)
        for name, sub in spec.sub_conditions.items():
            body = cli.build_request(
                messages=MESSAGES, max_tokens=sub.max_tokens, reasoning=sub.reasoning,
                extra_body=sub.extra_body or None, tool_choice=sub.tool_choice,
            )
            assert_params_supported(spec, body)
            assert body["provider"]["order"] == ["deepinfra/fp8"], name
            assert body["seed"] is not None and body["temperature"] == 0.0, name

    def test_the_probe_starts_from_the_baseline_and_measures_the_off_switch(self) -> None:
        arms = get_model(self.KEY).arms_for_probe()
        assert arms[0] == "probe_default"
        assert "direct" in arms and "probe_enabled" in arms

    def test_the_budget_probe_sits_far_below_its_max_tokens(self) -> None:
        """Pins the request as run. It still could not discriminate: the model reasoned
        ~100 tokens on the probe items, below the 256 budget."""
        from src.models import _MIMO_PROBE_BUDGET_TOKENS

        sub = get_model(self.KEY).sub("probe_reasoning_budget")
        assert sub.reasoning == {"max_tokens": _MIMO_PROBE_BUDGET_TOKENS}
        assert _MIMO_PROBE_BUDGET_TOKENS * 16 <= sub.max_tokens

    def test_no_arm_name_implies_an_effort_level_the_model_lacks(self) -> None:
        """Only the undeclared-effort probe may carry an effort word, and says so."""
        for name in get_model(self.KEY).sub_conditions:
            if name.startswith("probe_effort_"):
                assert name.startswith("probe_effort_undeclared_"), name
                continue
            assert not name.startswith(("effort_", "reasoning_")), name
            assert name not in {"thinking_max", "thinking_budget_max"}, name

    def test_the_reportable_arms_are_exactly_off_and_on(self) -> None:
        """The probe verified the boolean switch and nothing else: an
        undeclared effort did not cut reasoning, and the budget was never reached. So
        the only arms a table may come from use `reasoning.enabled`."""
        spec = get_model(self.KEY)
        reportable = {n for n in spec.sub_conditions if not n.startswith("probe_")}
        assert reportable == {"direct", "thinking_on"}
        for name in reportable:
            sub = spec.sub(name)
            assert sub.control == ThinkingControl.REASONING_ENABLED, name
            assert sub.tool_choice == "forced", name

    def test_thinking_on_is_on_keeps_its_trace_and_has_room(self) -> None:
        """The same ceiling as Nemotron Ultra's `reasoning_max`, so
        the two models' thinking arms run under an identical cap."""
        sub = get_model(self.KEY).sub("thinking_on")
        assert sub.reasoning == {"enabled": True, "exclude": False}
        assert sub.thinking_enabled is True
        assert sub.allow_content_regex is False   # a trace is never a verdict
        assert sub.max_tokens == get_model("nemotron").sub("reasoning_max").max_tokens
        assert sub.max_tokens == 65_536
