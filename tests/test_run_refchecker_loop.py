"""End-to-end wiring of ``src.run.run`` under ``--detector refchecker``.

``tests/test_refchecker.py`` covers ``score_item`` thoroughly, but the loop *around* it is
where a whole run is lost: the prediction row's shape, the two gitignored sidecars, the
manifest counters, and the rule that an interrupted item is abandoned **un-written**.
None of that is exercised by testing the scorer.

No network and no dataset: the transport is stubbed at ``run._client_for`` — the same seam
the real dispatch uses — and hydration is stubbed to attach text without touching
HuggingFace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src import run as run_module
from src.artifacts import write_items, write_sha256
from src.parse import PARSE_FAILURE, REFCHECKER_LABEL
from src.models import MODELS
from src.refchecker import ABSTAIN_KIND, EXTRACTION_PARSE_FAILURE

TWO_TRIPLETS = '("Sea level", "has", "stopped")\n("Sea level rise", "is", "over")'


def _item(n: int, gold: str = "contradicted") -> dict[str, Any]:
    return {
        "item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}",
        "benchmark": "climatecheck", "domain": "scientific",
        "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{n:04d}.0",
        "evidence": None, "query": None, "candidate": None,
        "gold_3class": gold, "gold_binary": 1 if gold != "supported" else 0,
        "gold_label_source": "test", "strata": {}, "evidence_chars": 50,
        "candidate_chars": 27, "sample_weight": 1.0,
    }


def _extraction(text: str) -> dict:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "provider": "Nvidia", "usage": {"completion_tokens": 40, "prompt_tokens": 100,
                                            "reasoning_tokens": 30}}


def _label(value: str) -> dict:
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "", "reasoning": "brief deliberation",
        "tool_calls": [{"type": "function", "function": {
            "name": REFCHECKER_LABEL.tool_name,
            "arguments": json.dumps({"verdict": value})}}]}}],
        "provider": "Nvidia", "usage": {"completion_tokens": 12, "prompt_tokens": 200,
                                        "reasoning_tokens": 8}}


class _Stats:
    def __init__(self) -> None:
        self.calls = self.cached = self.retries = self.timeouts = 0
        self.providers: set[str] = set()


class LoopStubClient:
    """Serves by stage. Optionally dies part-way to exercise the resume contract."""

    def __init__(self, extraction_text: str, labels: list[str],
                 *, die_on_call: int | None = None) -> None:
        self._extraction_text = extraction_text
        self._labels = labels
        self._die_on_call = die_on_call
        self.stats = _Stats()
        self.seen: list[str] = []
        #: Full kwargs, so a test can inspect the rendered messages and not just the id.
        self.seen_kwargs: list[dict] = []
        #: The transport identity `score_item` reads to answer *what does
        #: this route call the tool it returns* and *what request config does the arm
        #: carry*. Every real client sets this in `__init__`; a stub without it was
        #: only ever an incomplete mock. Nemotron here, so these tests keep
        #: exercising the OpenRouter shape they were written for.
        self.spec = MODELS["nemotron"]

    def call(self, **kwargs):
        self.seen.append(kwargs["item_id"])
        self.seen_kwargs.append(kwargs)
        if self._die_on_call is not None and len(self.seen) >= self._die_on_call:
            raise run_module.DailyQuotaExhausted("simulated: today's budget is spent")
        self.stats.calls += 1
        self.stats.providers.add("Nvidia")
        item_id = kwargs["item_id"]
        if item_id.endswith("#extract"):
            body = _extraction(self._extraction_text)
        else:
            # Split the cache suffix off first (`@joint`, `@context`,
            # `@joint-context`). Without this the stub raises ValueError on
            # any non-default arm and the failure looks like a production bug.
            index = int(item_id.split("#check:")[1].split("@")[0])
            body = _label(self._labels[index % len(self._labels)])

        class _R:
            pass

        result = _R()
        result.body, result.from_cache, result.item_id = body, False, item_id
        return result

    def evict(self, **kwargs):
        return False

    def assert_provider_constant(self):
        return None


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An item file with its hash sidecar, plus stubbed quota and hydration."""
    items_path = tmp_path / "items_test.jsonl"
    write_items(items_path, [_item(1), _item(2)])
    write_sha256(items_path)

    monkeypatch.setattr(run_module, "check_quota", lambda **_: type(
        "Q", (), {"is_free_tier": False, "daily_request_limit": 1000})())
    monkeypatch.setattr(run_module, "hydrate", lambda items: [
        {**i, "evidence": "Global mean sea level rose 3.4 mm/yr.",
         "candidate": "Sea level rise has stopped."} for i in items
    ])
    return items_path, tmp_path


def _invoke(workspace, client, monkeypatch, **kwargs) -> int:
    items_path, tmp_path = workspace
    monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: client)
    # Note: `run()` calls `manifest.write()` with no argument, and the default
    # `manifest_dir=MANIFEST_DIR` was bound when the method was defined — so patching the
    # module constant does not redirect it, and a test that patches only the constant writes
    # real files into the repo's committed `manifest/`. Patch the method itself.
    from src import manifest as manifest_module

    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(
        manifest_module.RunManifest, "write",
        lambda self, manifest_dir=tmp_path / "manifest", **kw: original_write(
            self, manifest_dir, **kw),
    )
    return run_module.run(
        items_path=items_path, condition="RC", sub_condition="reasoning_max",
        limit=None, pilot=False, cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results", daily_budget=950, skip_quota_check=True,
        detector="refchecker", claim_format="triplet", joint=False, **kwargs,
    )


def _predictions(tmp_path: Path) -> list[dict]:
    files = list((tmp_path / "results" / "predictions").glob("predictions_*.jsonl"))
    assert len(files) == 1, f"expected one predictions file, got {files}"
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()]


# --------------------------------------------------------------------------------------
def test_a_clean_wrapper_run_writes_one_row_per_item(workspace, monkeypatch):
    _, tmp_path = workspace
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Contradiction"])
    assert _invoke(workspace, client, monkeypatch) == 0

    rows = _predictions(tmp_path)
    assert len(rows) == 2                       # one row per item, not per call
    assert len(client.seen) == 6                # 2 items x (1 extract + 2 checks)
    for row in rows:
        assert row["pred_3class"] == "contradicted"   # strict_agg: Contradiction wins
        assert row["n_calls"] == 3 and row["n_triplets"] == 2
        assert row["prompt_condition"] == "RC"
        # counts only: no triplet text (source-derived) may reach a committed file
        assert "triplets" not in row and "claims" not in row
        assert row["triplet_label_counts"] == {"Entailment": 1, "Contradiction": 1}


def test_triplet_text_goes_to_a_gitignored_sidecar_and_never_to_predictions(
    workspace, monkeypatch
):
    _, tmp_path = workspace
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Entailment"])
    _invoke(workspace, client, monkeypatch)

    claims = list((tmp_path / "results" / "reasoning").glob("claims_*.jsonl"))
    assert len(claims) == 1
    assert claims[0].name.startswith("claims_")          # the gitignored prefix
    records = [json.loads(l) for l in claims[0].read_text(encoding="utf-8").splitlines()]
    assert records[0]["triplets"] == [["Sea level", "has", "stopped"],
                                      ["Sea level rise", "is", "over"]]
    # ...and none of that text appears in the committed predictions file.
    raw = (tmp_path / "results" / "predictions").glob("predictions_*.jsonl")
    assert "Sea level" not in next(raw).read_text(encoding="utf-8")


def test_every_chain_in_the_tree_is_written_with_its_stage(workspace, monkeypatch):
    """~3 chains per item are indistinguishable without `stage`."""
    _, tmp_path = workspace
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Entailment"])
    _invoke(workspace, client, monkeypatch)

    traces = list((tmp_path / "results" / "reasoning").glob("reasoning_*.jsonl"))
    assert len(traces) == 1
    records = [json.loads(l) for l in traces[0].read_text(encoding="utf-8").splitlines()]
    assert {r["stage"] for r in records} == {"check"}     # only checks carry reasoning here
    assert {r["triplet_index"] for r in records} == {0, 1}


def test_the_manifest_counts_calls_per_item_and_the_two_failure_kinds(
    workspace, monkeypatch
):
    _, tmp_path = workspace
    client = LoopStubClient("no triplet syntax at all", [])
    _invoke(workspace, client, monkeypatch)

    written = list((tmp_path / "manifest").glob("*.json"))
    m = json.loads(written[0].read_text(encoding="utf-8"))
    assert m["detector"] == "refchecker" and m["claim_format"] == "triplet"
    assert m["n_extraction_parse_failures"] == 2
    assert m["n_abstain"] == 0                  # never merged into the above
    # 3.0, not 1.0: an extraction yielding no claims is re-called twice before the item
    # is recorded as missing data. `calls_per_item` reports what the run spent, so the
    # retries are visible in it rather than hidden behind the ideal `1 + n_claims`.
    assert m["calls_per_item"] == 3.0
    assert m["n_empty_extraction_retries"] == 4          # 2 items x 2 re-calls
    assert m["n_rescued_by_extraction_retry"] == 0       # the stub never yields claims


def test_an_abstaining_extractor_is_counted_separately_from_a_failed_parse(
    workspace, monkeypatch
):
    _, tmp_path = workspace
    client = LoopStubClient("Abstain", [])
    _invoke(workspace, client, monkeypatch)

    m = json.loads(next((tmp_path / "manifest").glob("*.json")).read_text(encoding="utf-8"))
    assert m["n_abstain"] == 2
    assert m["n_extraction_parse_failures"] == 0
    rows = _predictions(tmp_path)
    assert all(r["failure_kind"] == ABSTAIN_KIND for r in rows)
    # the whole point: never the class under investigation
    assert all(r["pred_3class"] == PARSE_FAILURE for r in rows)
    assert not any(r["pred_3class"] == "not_mentioned" for r in rows)


# --------------------------------------------------------------------------------------
# an item interrupted mid-tree is abandoned un-written
# --------------------------------------------------------------------------------------
def test_an_item_interrupted_mid_tree_is_never_half_recorded(workspace, monkeypatch):
    """Die on item 2's first check call: item 1 is complete, item 2 must not appear.

    If a partial row were written, resuming would either duplicate it or leave a
    permanently wrong verdict built from a fraction of the item's claims.
    """
    _, tmp_path = workspace
    # 3 calls finish item 1; call 5 is item 2's first check — mid-tree.
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Entailment"], die_on_call=5)
    assert _invoke(workspace, client, monkeypatch) == 1      # resumable, not a crash

    rows = _predictions(tmp_path)
    assert len(rows) == 1
    assert rows[0]["item_id"].endswith("claim0001:abs0000001")
    assert rows[0]["n_triplets"] == 2                        # and it is complete


# ======================================================================================
# the claim-context variant, through the whole loop
# ======================================================================================
def _manifest(tmp_path: Path) -> dict:
    files = list((tmp_path / "manifest").glob("*.json"))
    assert len(files) == 1, f"expected one manifest, got {files}"
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_the_manifest_records_the_claim_context_setting(workspace, monkeypatch):
    """`prompt_sha256` must describe what was sent, so a context run's manifest can
    never be mistaken for the manifest of the run it is compared against."""
    from src.prompting import load_refchecker_prompts

    _, tmp_path = workspace
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Entailment"])
    assert _invoke(workspace, client, monkeypatch, claim_context=True) == 0

    record = _manifest(tmp_path)
    prompts = load_refchecker_prompts("triplet")
    assert record["claim_context"] is True
    assert record["prompt_sha256"] == prompts.prompt_sha256_context
    assert record["prompt_sha256"] != prompts.prompt_sha256


def test_a_run_without_the_flag_records_it_as_off_and_keeps_its_composite(
        workspace, monkeypatch):
    """Every existing command must still describe itself exactly as it did."""
    from src.prompting import load_refchecker_prompts

    _, tmp_path = workspace
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Entailment"])
    assert _invoke(workspace, client, monkeypatch) == 0

    record = _manifest(tmp_path)
    assert record["claim_context"] is False
    assert record["prompt_sha256"] == load_refchecker_prompts("triplet").prompt_sha256


def test_the_context_run_sends_the_claim_on_the_check_calls_only(workspace, monkeypatch):
    """The candidate reaches every check call as the claim; extraction is untouched."""
    _, tmp_path = workspace
    client = LoopStubClient(TWO_TRIPLETS, ["Entailment", "Entailment"])
    assert _invoke(workspace, client, monkeypatch, claim_context=True) == 0

    checks = [call for call in client.seen_kwargs if "#check" in call["item_id"]]
    extracts = [call for call in client.seen_kwargs if "#extract" in call["item_id"]]
    assert checks and extracts
    for call in checks:
        text = call["messages"][0]["content"]
        # the claim-context vocabulary: the claim is the context, the fact triplet is judged.
        assert "### Claim:" in text and "### Fact triplet" in text
        assert "Sea level rise has stopped." in text     # the item's whole candidate
        assert call["item_id"].endswith("@context")
    for call in extracts:
        assert "### Claim:" not in call["messages"][0]["content"]
        assert "context" not in call["item_id"]
