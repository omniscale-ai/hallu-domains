"""Conditions ``ACN`` and ``BRN`` — the critic (AC) and the briefs judge (BR) on the lenient + list prompt (AN) —
and the lenient default on the final benchmark.

* ACN's system prompt is AN's, followed by AC's second-pass block with exactly one declared edit; BRN's is AN's
  with BR's receive list in place of A's, followed by BR's briefs block unchanged (both re-derived from the files);
* A, AN, AR, ARN, AC and BR are untouched (their hashes pinned: the runs already made used them);
* both are registered everywhere AC / BR are, and the runner gives ACN the critic tool over an ARN first pass and
  BRN the briefs, end to end with a stub client; a critic whose first pass ran the other prompt is refused;
* on the final benchmark and its pilot an original condition is refused unless --original-prompt asks for it, and
  the command line defaults to AN there. The RefChecker wrapper (RC) keeps RefChecker's prompts and is never
  switched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src import final_benchmark as FB
from src import run as run_module
from src.artifacts import write_items, write_sha256
from src.briefs import (BRIEF_CONDITION, BRIEF_CONDITIONS, BRIEF_LENIENT_CONDITION, CLAIM_KIND, EVIDENCE_KIND,
                        BriefRecord, BriefStore, claim_input, evidence_input, load_brief_prompts, store_key)
from src.client import ClientStats
from src.critic import (CRITIC_CONDITION, CRITIC_CONDITIONS, CRITIC_LENIENT_CONDITION, CRITIC_RESULT_KEY,
                        CRITIC_TOOL, CRITIC_TOOL_NAME, FIRST_PASS_CONDITION_OF)
from src.models import MODELS
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_BIGPILOT_ITEMS, FINAL_PILOT_ITEMS
from src.prompting import PROMPT_DIR, _CONDITIONS, available_conditions, load_prompt_set
from src.rationale import RATIONALES_PREFIX

#: The approved derivations' file and condition hashes (rebuilt on AN's newer guidance rule).
ACN_SYSTEM_SHA: str = "99c0ae46a3b853eef68748f47f300721bbd23dcab5f63c22a9799cfbd5d57cfa"
ACN_PROMPT_SHA: str = "bda899bf9487e15cfc8c7ff67f839c7b65f2ba8df3451866f6a1bf525bf536bc"
BRN_SYSTEM_SHA: str = "0632a74e633ded3bcb64fe98d0357ec829b0460351cc44b3c440c8e207bf0e69"
BRN_PROMPT_SHA: str = "43185ec7ed88eb53aa8b7b9b4b37da4187c06cd67cc6fa7d33430b027dd5e362"
#: The prompts they are built from or sit beside, which must not move: every run already made used these.
UNCHANGED: dict[str, str] = {
    "A": "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee",
    "AN": "b3e89c963db3482ff1abca226050c2868c356ab0f9ba4d93335503578c14a468",
    "AR": "4136a18ada0d0a43d84cf6888d2b1834df7c0bc26412d2eb61aa18e48da72c6f",
    "ARN": "94d9bef68a090e8937d9a80fc0a9a059bb6fb47922409e0b4472f4356f53d360",
    "AC": "ea6085aace1be2f8232fa5703757eae1a26af40ed05dd4a1e9fa3af9f1870c44",
    "BR": "b32abfdabd977f62f2e5447a8459a36e623c56bc0d3d6fb74f9a30e5187bfc3f",
}

#: The only edit to AC's second-pass block: the bullet that restated the original prompt's strict reading (every
#: assertion accounted for) becomes the lenient + list prompt's (the central claim judged).
ACN_EDIT: tuple[str, str] = (
    "  - Check that every assertion the CANDIDATE makes was accounted for. A first pass that\n"
    "    judged only part of the CANDIDATE may have reached the right verdict for that part\n"
    "    and the wrong one for the whole.\n",
    "  - Check that the first pass judged the CANDIDATE's central claim. A first pass that\n"
    "    judged an incidental detail instead may have reached the right verdict for that\n"
    "    detail and the wrong one for the statement.\n",
)


def _receive_list(system: str) -> str:
    start = system.index("You will receive:\n")
    return system[start:system.index("\n\n", start) + 1]


# ── the prompts ───────────────────────────────────────────────────────────────────────

def test_the_codes_and_the_first_pass_each_critic_reviews() -> None:
    assert (CRITIC_CONDITION, CRITIC_LENIENT_CONDITION) == ("AC", "ACN")
    assert (BRIEF_CONDITION, BRIEF_LENIENT_CONDITION) == ("BR", "BRN")
    assert CRITIC_CONDITIONS == {"AC", "ACN"} and BRIEF_CONDITIONS == {"BR", "BRN"}
    assert FIRST_PASS_CONDITION_OF == {"AC": "AR", "ACN": "ARN"}


def test_acn_is_AN_plus_ACs_second_pass_block_with_one_declared_edit() -> None:
    a, an, ac = (load_prompt_set(c).system for c in ("A", "AN", "AC"))
    assert ac.startswith(a)                  # AC = the original prompt + an appended second-pass block
    block = ac[len(a):]
    assert block.count(ACN_EDIT[0]) == 1
    assert load_prompt_set("ACN").system == an + block.replace(*ACN_EDIT)


def test_brn_is_AN_with_BRs_receive_list_and_BRs_briefs_block_unchanged() -> None:
    a, an, br = (load_prompt_set(c).system for c in ("A", "AN", "BR"))
    a_list, br_list = _receive_list(a), _receive_list(br)
    assert "SOURCE_BRIEF" in br_list and "CLAIM_NOTE" in br_list and an.count(a_list) == 1
    base = a.replace(a_list, br_list)        # BR = A with its receive list + an appended briefs block
    assert br.startswith(base)
    tail = br[len(base):]
    assert tail.startswith("\nUsing SOURCE_BRIEF and CLAIM_NOTE:\n")
    assert load_prompt_set("BRN").system == an.replace(a_list, br_list) + tail


def test_the_files_are_the_approved_text_and_their_sources_are_untouched() -> None:
    for name, sha in (("condition_acn_system.txt", ACN_SYSTEM_SHA), ("condition_brn_system.txt", BRN_SYSTEM_SHA)):
        raw = (PROMPT_DIR / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha and b"\r\n" not in raw, name
    assert load_prompt_set("ACN").prompt_sha256 == ACN_PROMPT_SHA
    assert load_prompt_set("BRN").prompt_sha256 == BRN_PROMPT_SHA
    for condition, sha in UNCHANGED.items():
        assert load_prompt_set(condition).prompt_sha256 == sha, condition


def test_no_strict_sentence_survives() -> None:
    for condition in ("ACN", "BRN"):
        system = load_prompt_set(condition).system
        for strict in ("You are a strict verification assistant", "every specific thing the CANDIDATE asserts",
                       "Reserve not_mentioned for specific", "every assertion the CANDIDATE makes"):
            assert strict not in system, (condition, strict)
        assert "Do not use the verdict\n    not_mentioned for:" in system and "central claim" in system
        assert '"Unsure" is not available' in system
    assert "SECOND PASS" in load_prompt_set("ACN").system
    assert "Using SOURCE_BRIEF and CLAIM_NOTE:" in load_prompt_set("BRN").system


def test_the_user_templates_and_omittable_blocks_are_the_originals() -> None:
    assert _CONDITIONS["ACN"][1] == _CONDITIONS["AC"][1] and _CONDITIONS["BRN"][1] == _CONDITIONS["BR"][1]
    kwargs = dict(evidence="Some abstract text.", candidate="A claim.", query="What did the study find?")
    for lenient, original, extra in (("ACN", "AC", dict(prior_verdict="supported", audit_record="R")),
                                     ("BRN", "BR", dict(source_brief="", claim_note="N"))):
        assert (load_prompt_set(lenient).render(**kwargs, extra=extra)[1]
                == load_prompt_set(original).render(**kwargs, extra=extra)[1]), lenient
    # an empty brief is left out of BRN's user turn exactly as it is out of BR's
    user = load_prompt_set("BRN").render(**kwargs, extra=dict(source_brief="", claim_note="N"))[1]["content"]
    assert "SOURCE_BRIEF:" not in user and "CLAIM_NOTE:" in user


# ── registration ──────────────────────────────────────────────────────────────────────

def test_they_are_registered_everywhere_AC_and_BR_are() -> None:
    from src.manifest import _VALID_CONDITIONS
    from src.paths import DETECTOR_BY_CONDITION, auto_tables_name, detector_folder

    for lenient, original, folder, slug in (("ACN", "AC", "llm_with_critic", "critic_lenient2"),
                                            ("BRN", "BR", "llm_with_briefs", "briefs_lenient2")):
        assert lenient in available_conditions() and lenient in _VALID_CONDITIONS
        assert DETECTOR_BY_CONDITION[lenient] == DETECTOR_BY_CONDITION[original] == folder
        assert detector_folder(f"20261013T000000Z_cond{lenient}_effort_xhigh") == folder
        assert auto_tables_name("effort_xhigh", "claude-sonnet-5-5-cc", prompt_condition=lenient) == (
            f"tables_{slug}_effort_xhigh_claude_sonnet_5_5_cc")
        assert FB.LENIENT_OF[original] == lenient
    assert "ACN" in FB.ONE_CALL_CONDITIONS
    assert "BRN" not in FB.ONE_CALL_CONDITIONS and "BR" not in FB.ONE_CALL_CONDITIONS   # as BR


def test_their_cache_keys_never_collide_with_the_originals() -> None:
    from src.client import OpenRouterClient

    client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
    common = dict(item_id="i1", sub_condition="effort_xhigh")
    assert (client.cache_key(prompt_condition="AC", prompt_sha256=UNCHANGED["AC"], **common)
            != client.cache_key(prompt_condition="ACN", prompt_sha256=ACN_PROMPT_SHA, **common))
    assert (client.cache_key(prompt_condition="BR", prompt_sha256=UNCHANGED["BR"], **common)
            != client.cache_key(prompt_condition="BRN", prompt_sha256=BRN_PROMPT_SHA, **common))


# ── the final benchmark: the lenient prompt by default, the original only when asked for ──────────────

def _run_args(items_path: Path, **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = dict(items_path=items_path, condition=FB.PLAIN_CONDITION, sub_condition="effort_high",
                                limit=None, pilot=False, cache_dir=Path("caches/cache_never_used_by_a_test"),
                                results_dir=Path("results"), daily_budget=None, skip_quota_check=True,
                                model="claude-sonnet-5-5-cc")
    args.update(kw)
    return args


def test_an_original_prompt_is_refused_on_the_final_benchmark_and_its_pilot_before_anything_else(capsys) -> None:
    assert FB.LENIENT_OF == {"A": "AN", "AR": "ARN", "AC": "ACN", "BR": "BRN"}
    for path in (FINAL_BENCHMARK_ITEMS["scientific"], FINAL_PILOT_ITEMS["general"]):
        for original, lenient in FB.LENIENT_OF.items():
            # refused before the briefs, the critic's first pass or the cache are even looked at
            assert run_module.run(**_run_args(path, condition=original)) == 1
            out = capsys.readouterr().out
            assert "is an ORIGINAL prompt" in out and f"use --condition {lenient}" in out, (path, original)
    # --original-prompt lets an original through: the next check (the shared cache) stops this one, no call made
    # (shown on the big pilot)
    assert run_module.run(**_run_args(FINAL_BIGPILOT_ITEMS["general"], condition="A", original_prompt=True,
                                      cache_dir=Path("cache"))) == 1
    assert "SHARED" in capsys.readouterr().out
    # ... and is refused beside a condition that has no original to override
    for condition, why in (("AN", "it IS a lenient + list prompt"), ("RC", "not one of them"),
                           ("UN", "not one of them")):
        assert run_module.run(**_run_args(FINAL_BENCHMARK_ITEMS["general"], condition=condition,
                                          original_prompt=True)) == 1
        assert why in capsys.readouterr().out, condition


def test_the_refusal_is_only_for_the_final_benchmark_and_never_for_the_wrapper() -> None:
    for original in FB.LENIENT_OF:
        assert FB.original_prompt_refusal(original, FINAL_BENCHMARK_ITEMS["general"])
        assert FB.original_prompt_refusal(original, FINAL_PILOT_ITEMS["scientific"])
        for elsewhere in ("items/items_mirror_pilot_general.jsonl", "items/items_pilot.jsonl",
                          "items/items_bandmatched_four_threeclass_general.jsonl"):
            assert FB.original_prompt_refusal(original, elsewhere) is None, (original, elsewhere)
    for condition in ("AN", "ARN", "ACN", "BRN", "RC", "UN", "AL"):
        assert FB.original_prompt_refusal(condition, FINAL_BENCHMARK_ITEMS["general"]) is None, condition


@pytest.mark.parametrize("argv, condition, original", [
    (["--items", "items/items_bandmatched_four_general.jsonl"], "AN", False),
    (["--items", "items/items_final_pilot_scientific.jsonl"], "AN", False),
    (["--items", "items/items_bandmatched_four_general.jsonl", "--original-prompt"], "A", True),
    (["--items", "items/items_bandmatched_four_general.jsonl", "--detector", "refchecker"], "RC", False),
    (["--items", "items/items_mirror_pilot_general.jsonl"], "A", False),
    (["--items", "items/items_pilot.jsonl"], "A", False),
    (["--items", "items/items_bandmatched_four_general.jsonl", "--condition", "ACN"], "ACN", False),
])
def test_the_command_line_default_is_the_lenient_prompt_on_the_final_benchmark(monkeypatch, argv, condition,
                                                                               original) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(run_module, "run", lambda **kw: seen.update(kw) or 0)
    assert run_module._main([*argv, "--model", "claude-sonnet-5-5-cc", "--sub", "effort_high"]) == 0
    assert (seen["condition"], seen["original_prompt"]) == (condition, original)


# ── end to end: ACN reviews an ARN first pass with the critic tool; BRN judges with the briefs ─────────────

def _item(n: int) -> dict[str, Any]:
    gold = ("supported", "contradicted", "not_mentioned")[n % 3]
    return {"item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}", "benchmark": "climatecheck",
            "domain": "scientific", "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{n:04d}.0",
            "evidence": None, "query": None, "candidate": None, "gold_3class": gold,
            "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "test", "strata": {},
            "evidence_chars": 50, "candidate_chars": 27, "sample_weight": 1.0}


def _hydrated(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**i, "evidence": f"Global mean sea level rose. ({i['item_id'][-7:]})", "candidate": "Sea level rose."}
            for i in items]


class _Stub:
    """Answers with whatever tool it was sent: the audit-record tool gets a full record, the critic tool a
    decision inside its one wrapper property, the plain tool (or none) a verdict."""

    def __init__(self, seen: list[Any]) -> None:
        self.seen, self.stats, self.spec, self.min_interval_s = seen, ClientStats(), MODELS["nemotron"], 0.0

    def call(self, **kwargs):
        tool = kwargs.get("tool")
        self.seen.append((tool, kwargs.get("prompt_condition"), kwargs.get("item_id")))
        name = tool["function"]["name"] if tool else "submit_verdict"
        args: dict[str, Any] = {"verdict": "supported"}
        if name == CRITIC_TOOL_NAME:
            args = {CRITIC_RESULT_KEY: {"prior_verdict_correct": True, "verdict": "supported"}}
        elif tool:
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


@pytest.fixture()
def offline(tmp_path, monkeypatch):
    """An item file of three statements, a stubbed client, and every output under tmp_path."""
    items_path = tmp_path / "items_test.jsonl"
    write_items(items_path, [_item(n) for n in range(1, 4)])
    write_sha256(items_path)
    monkeypatch.setattr(run_module, "check_quota", lambda **_: type(
        "Q", (), {"is_free_tier": False, "daily_request_limit": 1000})())
    monkeypatch.setattr(run_module, "hydrate", _hydrated)
    from src import manifest as manifest_module
    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(manifest_module.RunManifest, "write",
                        lambda self, manifest_dir=tmp_path / "manifest", **kw: original_write(self, manifest_dir, **kw))
    seen: list[Any] = []
    monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: _Stub(seen))

    def go(condition: str, **kw: Any) -> tuple[int, Path | None]:
        out = tmp_path / f"out_{condition}"
        rc = run_module.run(items_path=items_path, condition=condition, sub_condition="reasoning_max", limit=None,
                            pilot=False, cache_dir=tmp_path / f"cache_{condition}", results_dir=out,
                            daily_budget=950, skip_quota_check=True, workers=1, **kw)
        found = list((out / "predictions").glob("predictions_*.jsonl")) if (out / "predictions").is_dir() else []
        return rc, (found[0] if found else None)

    return go, seen, tmp_path


def _sidecar_of(tmp_path: Path, predictions: Path) -> Path:
    run_id = predictions.name[len("predictions_"):-len(".jsonl")]
    [found] = list(tmp_path.rglob(f"{RATIONALES_PREFIX}{run_id}.jsonl"))
    return found


def test_an_ACN_run_reviews_an_ARN_first_pass_with_the_critic_tool(offline) -> None:
    go, seen, tmp_path = offline
    rc, arn = go("ARN")
    assert rc == 0 and arn is not None
    seen.clear()
    rc, acn = go("ACN", item_ids_from=arn, first_pass_rationales=_sidecar_of(tmp_path, arn))
    assert rc == 0 and acn is not None and "_condACN_" in acn.name
    assert seen and all(tool == CRITIC_TOOL and condition == "ACN" for tool, condition, _ in seen)
    assert all("#ac:" in item_id for _, _, item_id in seen)        # the first pass joins the cache key
    rows = [json.loads(line) for line in acn.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["prompt_condition"] for r in rows] == ["ACN"] * 3
    assert all(r.get("critic_prior_verdict") == "supported" for r in rows)


@pytest.mark.parametrize("critic, first_pass", [("ACN", "AR"), ("AC", "ARN")])
def test_a_critic_over_a_first_pass_on_the_other_prompt_is_refused(offline, capsys, critic, first_pass) -> None:
    go, seen, tmp_path = offline
    rc, first = go(first_pass)
    assert rc == 0 and first is not None
    seen.clear()
    capsys.readouterr()
    rc, _ = go(critic, item_ids_from=first, first_pass_rationales=_sidecar_of(tmp_path, first))
    assert rc == 1 and not seen                                       # refused before any call
    out = capsys.readouterr().out
    assert f"reviews a condition {FIRST_PASS_CONDITION_OF[critic]} first pass" in out


def test_AC_over_an_AR_first_pass_still_runs(offline) -> None:
    go, seen, tmp_path = offline
    rc, ar = go("AR")
    assert rc == 0 and ar is not None
    rc, ac = go("AC", item_ids_from=ar, first_pass_rationales=_sidecar_of(tmp_path, ar))
    assert rc == 0 and ac is not None and "_condAC_" in ac.name


def test_a_BRN_run_judges_with_the_briefs_on_the_verdict_tool(offline) -> None:
    go, seen, tmp_path = offline
    store = BriefStore(tmp_path / "briefs_test.jsonl").load()
    prompts = {k: load_brief_prompts(k) for k in (EVIDENCE_KIND, CLAIM_KIND)}
    from src.artifacts import read_items
    for item in _hydrated(read_items(tmp_path / "items_test.jsonl")):
        for kind, source in ((EVIDENCE_KIND, evidence_input(item)), (CLAIM_KIND, claim_input(item))):
            store.append(BriefRecord(kind=kind, source_sha256=store_key(source),
                                     prompt_sha256=prompts[kind].prompt_sha256, brief=f"{kind} note",
                                     source_chars=10, benchmark="climatecheck", model_key="m",
                                     sub_condition="s", run_id="r", example_item_id=item["item_id"]))
    rc, brn = go("BRN", briefs=tmp_path / "briefs_test.jsonl")
    assert rc == 0 and brn is not None and "_condBRN_" in brn.name
    assert seen and all(tool is None and condition == "BRN" for tool, condition, _ in seen)
    assert all("#br:" in item_id for _, _, item_id in seen)        # the briefs join the cache key
    rows = [json.loads(line) for line in brn.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["prompt_condition"] for r in rows] == ["BRN"] * 3
