"""Condition ``ARN`` — the audit-record arm (AR) on the lenient + list prompt (AN).

* the system prompt is AN's, followed by AR's audit-record block with exactly the five declared edits that make
  the block judge the central claim; nothing else can differ (re-derived from the files);
* AR, AN and A are untouched (their hashes pinned);
* ARN is registered everywhere AR is (prompting, manifest, paths, the runner, the final benchmark's run check
  and its original -> lenient table), and the runner gives it AR's audit-record tool and sidecar: an offline run
  with a stub client proves it end to end, beside a plain AN run that gets neither.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src import run as run_module
from src.artifacts import write_items, write_sha256
from src.client import ClientStats
from src.models import MODELS
from src.prompting import PROMPT_DIR, LENIENT_LIST_CONDITION, _CONDITIONS, available_conditions, load_prompt_set
from src.rationale import (RATIONALE_CONDITION, RATIONALE_CONDITIONS, RATIONALE_LENIENT_CONDITION,
                           RATIONALES_PREFIX, rationale_tool_for)

#: The approved derivation's file and condition hashes (rebuilt on AN's newer guidance rule).
ARN_SYSTEM_SHA: str = "58af6b1b563073b5c5fd0328947a5776ff3beb51a64c93ee475e0c3479217595"
ARN_PROMPT_SHA: str = "94d9bef68a090e8937d9a80fc0a9a059bb6fb47922409e0b4472f4356f53d360"
#: The prompts it is built from, which must not move: A, AN and AR.
UNCHANGED: dict[str, str] = {
    "A": "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee",
    "AN": "b3e89c963db3482ff1abca226050c2868c356ab0f9ba4d93335503578c14a468",
    "AR": "4136a18ada0d0a43d84cf6888d2b1834df7c0bc26412d2eb61aa18e48da72c6f",
}

#: The only edits to AR's audit-record block. Each replaces a sentence that restated the original prompt's
#: strict reading (every detail must be found) with the lenient + list prompt's (judge the central claim).
ARN_AUDIT_EDITS: tuple[tuple[str, str], ...] = (
    ("                          Break compound statements apart. Include every figure, entity,\n"
     "                          mechanism, outcome, relationship and qualifier the CANDIDATE\n"
     "                          commits to, because those are what the verdict turns on.\n",
     "                          Break compound statements apart. Put the central claim first:\n"
     "                          the main point a reader would take from the CANDIDATE, which\n"
     "                          is what the verdict turns on.\n"),
    ("                          whenever your verdict is not_mentioned, and whenever any part\n"
     "                          of the CANDIDATE went unsupported. Name the specific things\n"
     "                          searched for - the figure, the entity, the mechanism, the\n"
     "                          relationship - and say where in the SOURCE you would have\n",
     "                          whenever your verdict is not_mentioned, and whenever part of\n"
     "                          the central claim went unsupported. Name the specific things\n"
     "                          searched for - the central claim, or the figure, name, date or\n"
     "                          outcome it turns on - and say where in the SOURCE you would have\n"),
    ("                          For supported: every entry of candidate_claims must be\n"
     "                          accounted for - say so for each.\n",
     "                          For supported: say how the SOURCE backs up the central claim,\n"
     "                          and for each other entry of candidate_claims whether it is\n"
     "                          backed up too or is a detail that does not change the point.\n"),
    ("                          For contradicted: name the specific incompatibility, the\n"
     "                          CANDIDATE wording against the SOURCE wording.\n",
     "                          For contradicted: name what in the SOURCE goes against the\n"
     "                          central claim, the CANDIDATE wording against the SOURCE wording.\n"),
    ("                          For not_mentioned: say which entries of candidate_claims went\n"
     "                          unfound, and connect them to searched_for.\n",
     "                          For not_mentioned: say why the SOURCE gives no evidence either\n"
     "                          way on the central claim, and connect it to searched_for.\n"),
)


# ── the prompt ────────────────────────────────────────────────────────────────────────

def test_the_code_is_ARN_and_a_rationale_condition() -> None:
    assert RATIONALE_LENIENT_CONDITION == "ARN" and RATIONALE_CONDITION == "AR"
    assert RATIONALE_CONDITIONS == {"AR", "ARN"}


def test_it_is_AN_plus_ARs_audit_block_with_exactly_the_declared_edits() -> None:
    a, an, ar = (load_prompt_set(c).system for c in ("A", LENIENT_LIST_CONDITION, RATIONALE_CONDITION))
    assert ar.startswith(a)                 # AR = the original prompt + an appended audit-record block
    audit = ar[len(a):]
    for old, new in ARN_AUDIT_EDITS:
        assert audit.count(old) == 1, old
        audit = audit.replace(old, new)
    assert load_prompt_set(RATIONALE_LENIENT_CONDITION).system == an + audit


def test_the_system_prompt_is_the_approved_text_and_its_sources_are_untouched() -> None:
    raw = (PROMPT_DIR / "condition_arn_system.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ARN_SYSTEM_SHA and b"\r\n" not in raw
    assert load_prompt_set("ARN").prompt_sha256 == ARN_PROMPT_SHA
    for condition, sha in UNCHANGED.items():
        assert load_prompt_set(condition).prompt_sha256 == sha, condition


def test_no_strict_sentence_survives_and_the_central_claim_is_judged() -> None:
    system = load_prompt_set("ARN").system
    for strict in ("You are a strict verification assistant", "every specific thing the CANDIDATE asserts",
                   "Include every figure, entity", "whenever any part\n", "every entry of candidate_claims must be",
                   "name the specific incompatibility", "say which entries of candidate_claims went"):
        assert strict not in system, strict
    assert system.count("central claim") >= 10
    assert "Do not use the verdict\n    not_mentioned for:" in system and "AUDIT RECORD" in system
    assert '"Unsure" is not available' in system


def test_the_user_template_is_As_file() -> None:
    assert _CONDITIONS["ARN"][1] == _CONDITIONS["A"][1] == _CONDITIONS["AR"][1]
    kwargs = dict(evidence="Some abstract text.", candidate="A claim.", query="What did the study find?")
    assert load_prompt_set("ARN").render(**kwargs)[1] == load_prompt_set("A").render(**kwargs)[1]


# ── registration ──────────────────────────────────────────────────────────────────────

def test_it_is_registered_everywhere_AR_is() -> None:
    from src import final_benchmark as FB
    from src.manifest import _VALID_CONDITIONS
    from src.paths import DETECTOR_BY_CONDITION, auto_tables_name, detector_folder

    assert "ARN" in available_conditions() and "ARN" in _VALID_CONDITIONS
    assert DETECTOR_BY_CONDITION["ARN"] == DETECTOR_BY_CONDITION["AR"] == "llm_with_rationale"
    assert detector_folder("20261013T000000Z_condARN_effort_xhigh") == "llm_with_rationale"
    assert auto_tables_name("effort_xhigh", "claude-sonnet-5-5-cc", prompt_condition="ARN") == (
        "tables_rationale_lenient2_effort_xhigh_claude_sonnet_5_5_cc")
    assert "ARN" in FB.ONE_CALL_CONDITIONS and FB.LENIENT_OF["AR"] == "ARN"


def test_its_cache_keys_never_collide_with_AR() -> None:
    from src.client import OpenRouterClient

    client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
    common = dict(item_id="i1", sub_condition="effort_xhigh")
    assert (client.cache_key(prompt_condition="AR", prompt_sha256=UNCHANGED["AR"], **common)
            != client.cache_key(prompt_condition="ARN", prompt_sha256=ARN_PROMPT_SHA, **common))


# ── end to end: the runner gives ARN the audit-record tool and sidecar ─────────────────

def _item(n: int) -> dict[str, Any]:
    gold = ("supported", "contradicted", "not_mentioned")[n % 3]
    return {"item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}", "benchmark": "climatecheck",
            "domain": "scientific", "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{n:04d}.0",
            "evidence": None, "query": None, "candidate": None, "gold_3class": gold,
            "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "test", "strata": {},
            "evidence_chars": 50, "candidate_chars": 27, "sample_weight": 1.0}


class _Stub:
    """Answers with whatever tool it was sent: the audit-record tool gets a full audit record."""

    def __init__(self, seen: list[Any]) -> None:
        self.seen, self.stats, self.spec, self.min_interval_s = seen, ClientStats(), MODELS["nemotron"], 0.0

    def call(self, **kwargs):
        tool = kwargs.get("tool")
        self.seen.append(tool)
        name = tool["function"]["name"] if tool else "submit_verdict"
        args: dict[str, Any] = {"verdict": "supported"}
        if tool:
            args.update(evidence_spans=["Global mean sea level rose."], candidate_claims=["Sea level rose."],
                        inference=["The source states it."], searched_for="", why_this_verdict="Stated.",
                        closest_other_verdict="not_mentioned", why_not_that_verdict="It is stated.",
                        confidence="high")
        self.stats.calls += 1
        self.stats.providers.add("Nvidia")

        class _R:
            pass

        result = _R()
        result.body = {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": "", "reasoning": "r", "tool_calls": [{"type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}}]}}], "provider": "Nvidia",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                      "completion_tokens_details": {"reasoning_tokens": 40}}}
        result.from_cache, result.item_id = False, kwargs["item_id"]
        return result

    def evict(self, **kwargs):
        return False

    def assert_provider_constant(self):
        return None


@pytest.mark.parametrize("condition, audit", [("ARN", True), ("AN", False)])
def test_an_ARN_run_sends_the_audit_tool_and_writes_the_sidecar(tmp_path, monkeypatch, condition, audit) -> None:
    items_path = tmp_path / "items_test.jsonl"
    write_items(items_path, [_item(n) for n in range(1, 4)])
    write_sha256(items_path)
    monkeypatch.setattr(run_module, "check_quota", lambda **_: type(
        "Q", (), {"is_free_tier": False, "daily_request_limit": 1000})())
    monkeypatch.setattr(run_module, "hydrate", lambda items: [
        {**i, "evidence": f"Global mean sea level rose. ({i['item_id'][-7:]})", "candidate": "Sea level rose."}
        for i in items])
    from src import manifest as manifest_module
    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(manifest_module.RunManifest, "write",
                        lambda self, manifest_dir=tmp_path / "manifest", **kw: original_write(self, manifest_dir, **kw))
    seen: list[Any] = []
    monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: _Stub(seen))
    rc = run_module.run(items_path=items_path, condition=condition, sub_condition="reasoning_max", limit=None,
                        pilot=False, cache_dir=tmp_path / "cache", results_dir=tmp_path / "out", daily_budget=950,
                        skip_quota_check=True, workers=1)
    assert rc == 0
    expected_tool = rationale_tool_for(MODELS["nemotron"]) if audit else None
    assert seen and all(t == expected_tool for t in seen)
    [pred_file] = (tmp_path / "out" / "predictions").glob("predictions_*.jsonl")
    assert f"_cond{condition}_" in pred_file.name
    rows = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["pred_3class"] for r in rows] == ["supported"] * 3
    assert all(r["prompt_condition"] == condition for r in rows)
    assert bool(list(tmp_path.rglob(f"{RATIONALES_PREFIX}*.jsonl"))) is audit
