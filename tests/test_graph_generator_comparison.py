"""The generator bake-off comparison: what it refuses, and what it reads.

Two traps this module exists to close, both of which produced a plausible wrong table
with no error before they were caught:

1. **Generator attribution.** A generation manifest's ``graphs.generators_after`` reports
   what the store holds after the run, not what the run produced. On a shared store the
   newest run claimed every generator already in it, and the 4-minute ``effort_high`` run
   took credit for the 20.6-minute ``effort_xhigh`` graph. The module now keys on the
   run's own ``model_key`` / ``sub_condition``.
2. **Judge-prompt mixing.** The judge wording was revised mid-probe, which moved
   ``prompt_sha256`` and left eight verdicts on disk under the old hash. A matrix that
   blended runs from both wordings would attribute a prompt difference to the generator.

No network, no API call, no real store: everything here is built in ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis import graph_generator_comparison as mod


def _manifest(run_id: str, *, model_key: str, arm: str, role: str,
              judge_prompt: str = "judge-A", gen_model: str | None = None,
              gen_arm: str | None = None, started: str = "2026-09-08T00:00:00+00:00",
              finished: str = "2026-09-08T00:04:00+00:00") -> dict:
    graphs: dict = {"role": role, "generators_after": {}}
    if role == "scored":
        graphs["graph_model_key"] = gen_model
        graphs["graph_sub_condition"] = gen_arm
    return {"run_id": run_id, "model": "m", "model_key": model_key,
            "sub_condition": arm, "prompt_sha256": judge_prompt,
            "started_utc": started, "finished_utc": finished, "graphs": graphs,
            "cli_usage": {"fresh": {"side_model_tokens": 0}}}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch) -> Path:
    (tmp_path / "manifest").mkdir()
    (tmp_path / "results" / "predictions").mkdir(parents=True)
    monkeypatch.setattr(mod, "MANIFEST_DIR", tmp_path / "manifest")
    monkeypatch.setattr(mod, "PREDICTIONS_DIR", tmp_path / "results" / "predictions")
    return tmp_path


def _write_run(repo: Path, run_id: str, manifest: dict, rows: list[dict]) -> Path:
    (repo / "manifest" / f"{run_id}.json").write_text(json.dumps(manifest),
                                                      encoding="utf-8")
    path = repo / "results" / "predictions" / f"predictions_{run_id}.jsonl"
    path.write_text(chr(10).join(json.dumps(r) for r in rows) + chr(10),
                    encoding="utf-8")
    return path


class TestGeneratorAttribution:

    def test_a_generation_run_is_keyed_on_its_OWN_model_and_arm(self, repo) -> None:
        """Not on ``generators_after``, which lists every generator in the store."""
        m = _manifest("r1_condGR_effort_high", model_key="claude-sonnet-5-cc",
                      arm="effort_high", role="generation")
        m["graphs"]["generators_after"] = {"claude-sonnet-5-cc/effort_high": 1,
                                           "claude-sonnet-5-cc/effort_xhigh": 1}
        _write_run(repo, "r1_condGR_effort_high", m, [])
        runs = mod.generation_runs()
        assert set(runs) == {("claude-sonnet-5-cc", "effort_high")}
        assert ("claude-sonnet-5-cc", "effort_xhigh") not in runs

    def test_a_scored_run_is_never_mistaken_for_a_generation_run(self, repo) -> None:
        m = _manifest("r2_condGR_effort_high", model_key="claude-sonnet-5-cc",
                      arm="effort_high", role="scored",
                      gen_model="claude-opus-5-cc", gen_arm="effort_high")
        _write_run(repo, "r2_condGR_effort_high", m, [])
        assert mod.generation_runs() == {}

    def test_the_newest_generation_run_wins_for_one_generator(self, repo) -> None:
        old = _manifest("r3_condGR_effort_high", model_key="k", arm="a",
                        role="generation", started="2026-09-01T00:00:00+00:00",
                        finished="2026-09-01T00:10:00+00:00")
        new = _manifest("r4_condGR_effort_high", model_key="k", arm="a",
                        role="generation", started="2026-09-08T00:00:00+00:00",
                        finished="2026-09-08T00:02:00+00:00")
        _write_run(repo, "r3_condGR_effort_high", old, [])
        _write_run(repo, "r4_condGR_effort_high", new, [])
        assert mod.generation_runs()[("k", "a")]["run_id"] == "r4_condGR_effort_high"
        assert mod.elapsed_seconds(mod.generation_runs()[("k", "a")]) == 120.0


class TestVerdictCells:

    ROW = {"item_id": "cc:1", "gold_3class": "supported",
           "pred_3class": "not_mentioned", "parse_status": "tool_call",
           "graph_fingerprint": "abc", "graph_chars": 100}

    def test_the_generator_is_read_off_the_manifest_never_the_run_arm(self, repo) -> None:
        """The judge's arm and the generator's can differ."""
        m = _manifest("r5_condGR_effort_high", model_key="claude-sonnet-5-cc",
                      arm="effort_high", role="scored",
                      gen_model="claude-opus-5-cc", gen_arm="effort_xhigh")
        p = _write_run(repo, "r5_condGR_effort_high", m, [self.ROW])
        cells = mod.verdict_cells([p])
        assert cells[0]["generator"] == "claude-opus-5-cc/effort_xhigh"
        assert cells[0]["judge_arm"] == "effort_high"
        assert cells[0]["correct"] is False
        assert cells[0]["judge_prompt_sha256"] == "judge-A"

    def test_a_pre_D70_manifest_without_the_generator_is_refused(self, repo) -> None:
        m = _manifest("r6_condGR_effort_high", model_key="k", arm="effort_high",
                      role="scored")
        del m["graphs"]["graph_model_key"], m["graphs"]["graph_sub_condition"]
        p = _write_run(repo, "r6_condGR_effort_high", m, [self.ROW])
        with pytest.raises(SystemExit, match="predates the manifests that record the graph generator"):
            mod.verdict_cells([p])

    def test_runs_under_DIFFERENT_judge_prompts_are_refused(self, repo) -> None:
        """A rewording of the judge prompt moved the judge hash; old and new verdicts must
        never share a matrix."""
        a = _manifest("r7_condGR_effort_high", model_key="k", arm="effort_high",
                      role="scored", gen_model="g", gen_arm="x", judge_prompt="judge-A")
        b = _manifest("r8_condGR_effort_high", model_key="k", arm="effort_high",
                      role="scored", gen_model="g", gen_arm="y", judge_prompt="judge-B")
        pa = _write_run(repo, "r7_condGR_effort_high", a, [self.ROW])
        pb = _write_run(repo, "r8_condGR_effort_high", b, [self.ROW])
        with pytest.raises(SystemExit, match="DIFFERENT judge prompts"):
            mod.verdict_cells([pa, pb])
        # Each alone is fine.
        assert len(mod.verdict_cells([pa])) == 1
        assert len(mod.verdict_cells([pb])) == 1

    def test_a_missing_manifest_is_refused_not_guessed(self, repo) -> None:
        p = repo / "results" / "predictions" / "predictions_r9_condGR_effort_high.jsonl"
        p.write_text(json.dumps(self.ROW) + chr(10), encoding="utf-8")
        with pytest.raises(SystemExit, match="cannot be guessed"):
            mod.verdict_cells([p])


class TestTheRender:

    def test_it_never_emits_an_interval_or_a_test_statistic(self) -> None:
        """A number with an interval around it reads as a result; this is a probe."""
        profile = {"n_graphs": 1, "n_concepts": 1, "n_links": 1, "links_per_concept": 1.0,
                   "n_components": 1, "graph_chars": 10, "source_chars": 5,
                   "graph_over_source": 2.0, "n_errors": 0, "n_warnings": 0,
                   "checks": {}, "polarity": {}, "basis": {}, "definition_source": {},
                   "negated_links": 0, "negated_share": 0.0, "inferred_share": 0.0,
                   "prompt_tokens": 1, "completion_tokens": 1, "graph_tokens_approx": 1,
                   "yield_share_approx": 1.0}
        import re

        text = mod.render({"g/a": profile}, [])
        # The shape of a result, not the words: the caveat itself says "No bootstrap,
        # interval or significance test", so a word ban would trip on the disclaimer.
        assert not re.search(r"\[\s*[−+-]?\d+\.\d+\s*,\s*[−+-]?\d+\.\d+\s*\]", text), \
            "an interval was rendered"
        assert not re.search(r"\bp\s*=\s*\d", text), "a p-value was rendered"
        assert "No bootstrap, interval or significance test" in text
        assert "0/N on this set BY CONSTRUCTION" in text
        assert "No GR predictions were supplied" in text
