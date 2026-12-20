"""Condition ``GR`` in the runner: what it refuses, and what it leaves alone.

Two groups:

1. **Refusals.** A graph arm scored on a half-graphed item set is not a graph arm — the
   graph replaces the source document, so an item with no graph has no evidence at all.
   Every refusal fires before the manifest and before any call, so an incomplete store
   costs nothing and leaves no artifact behind.
2. **Inertness.** Every existing condition, item file, path and cache key means exactly
   what it meant before this arm existed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import run as run_mod
from src.graph.prompts import document_input
from src.graph.schema import GRAPH_CONDITION, graph_schema_sha
from src.graph.store import GraphRecord, GraphStore, source_sha256
from src.paths import DETECTOR_BY_CONDITION, detector_folder, tables_dir_for

from tests.graph.conftest import item

MODEL = "claude-sonnet-5-cc"
ARM = "effort_high"


def _store_with(tmp_path: Path, rows: list[dict], graph: dict, *,
                model_key: str = MODEL, sub_condition: str = ARM) -> Path:
    from src.graph.prompts import load_graph_extract_prompts

    path = tmp_path / "graphs_t.jsonl"
    store = GraphStore(path).load()
    prompt_sha = load_graph_extract_prompts().prompt_sha256
    for row in rows:
        source = document_input(row)
        store.append(GraphRecord(
            source_sha256=source_sha256(source), prompt_sha256=prompt_sha,
            model_key=model_key, sub_condition=sub_condition,
            tool_schema_sha=graph_schema_sha(), graph=graph,
            source_chars=len(source.document), benchmark=source.benchmark,
            run_id="20260907T000000Z_condGR_effort_high",
            example_item_id=source.item_id))
    return path


class TestTheRefusalsThatFireBeforeAnythingIsRead:
    """These land before the item file is even opened, so they need no fixtures."""

    def test_gr_without_a_store_is_refused_and_prints_the_generate_command(
            self, capsys, tmp_path: Path) -> None:
        code = run_mod.run(
            items_path=tmp_path / "nonexistent.jsonl", condition=GRAPH_CONDITION,
            sub_condition=ARM, limit=None, pilot=False, cache_dir=tmp_path,
            results_dir=tmp_path, daily_budget=None, model=MODEL,
            skip_quota_check=True, graphs=None)
        out = capsys.readouterr().out
        assert code == 1
        assert "INSTEAD OF the document itself" in out
        assert "python -m src.generate_graphs" in out

    def test_gr_under_a_wrapper_is_refused(self, capsys, tmp_path: Path) -> None:
        """Two guards cover this and the RefChecker one fires first — it rejects any
        condition but ``RC`` under the wrapper, before GR's own guard is reached. GR's
        guard is the belt-and-braces one for a programmatic caller, and it is exercised
        below by holding the condition at GR while the wrapper is configured. Either
        way the combination never runs."""
        code = run_mod.run(
            items_path=tmp_path / "nonexistent.jsonl", condition=GRAPH_CONDITION,
            sub_condition=ARM, limit=None, pilot=False, cache_dir=tmp_path,
            results_dir=tmp_path, daily_budget=None, model=MODEL,
            skip_quota_check=True, detector="refchecker",
            graphs=tmp_path / "graphs_t.jsonl")
        out = capsys.readouterr().out
        assert code == 1
        assert "--detector refchecker runs prompt condition" in out

    def test_gr_guards_against_a_non_direct_detector_in_its_own_right(
            self, capsys, tmp_path: Path) -> None:
        """The GR-specific guard, reached when the detector is neither `direct` nor the
        wrapper the earlier gate knows about."""
        code = run_mod.run(
            items_path=tmp_path / "nonexistent.jsonl", condition=GRAPH_CONDITION,
            sub_condition=ARM, limit=None, pilot=False, cache_dir=tmp_path,
            results_dir=tmp_path, daily_budget=None, model=MODEL,
            skip_quota_check=True, detector="some_future_wrapper",
            graphs=tmp_path / "graphs_t.jsonl")
        out = capsys.readouterr().out
        assert code == 1
        assert "has no meaning under" in out

    def test_a_store_on_the_wrong_condition_is_refused(self, capsys,
                                                       tmp_path: Path) -> None:
        """Stricter than `--briefs`, deliberately: a run that names a store, never
        opens it and judges the raw document would look like a graph arm."""
        code = run_mod.run(
            items_path=tmp_path / "nonexistent.jsonl", condition="A",
            sub_condition=ARM, limit=None, pilot=False, cache_dir=tmp_path,
            results_dir=tmp_path, daily_budget=None, model=MODEL,
            skip_quota_check=True, graphs=tmp_path / "graphs_t.jsonl")
        out = capsys.readouterr().out
        assert code == 1
        assert "--graphs was given with --condition A" in out

    def test_a_misnamed_store_is_refused(self, capsys, tmp_path: Path) -> None:
        """The ``graphs_`` prefix is what .gitignore matches."""
        bad = tmp_path / "my_store.jsonl"
        bad.write_text("", encoding="utf-8")
        code = run_mod.run(
            items_path=tmp_path / "nonexistent.jsonl", condition=GRAPH_CONDITION,
            sub_condition=ARM, limit=None, pilot=False, cache_dir=tmp_path,
            results_dir=tmp_path, daily_budget=None, model=MODEL,
            skip_quota_check=True, graphs=bad)
        out = capsys.readouterr().out
        assert code == 1
        assert "gitignore" in out


class TestTheCoverageRefusal:
    """Fires after hydration (the store is addressed by source text) but still before
    the manifest and before the first call."""

    @pytest.fixture
    def rows(self) -> list[dict]:
        return [item("cc:1", evidence="DOC ONE"), item("cc:2", evidence="DOC TWO")]

    @pytest.fixture(autouse=True)
    def _no_datasets(self, monkeypatch, rows) -> None:
        monkeypatch.setattr(run_mod, "read_items", lambda path: rows)
        monkeypatch.setattr(run_mod, "hydrate", lambda items: list(items))

    @staticmethod
    def _items_file(tmp_path: Path, rows: list[dict]) -> Path:
        """A real item file and its sha256 sidecar, so the run passes gate 1 honestly."""
        from src.artifacts import sha256_file, sidecar_path

        path = tmp_path / "items.jsonl"
        lines = [json.dumps(r, sort_keys=True) for r in rows]
        newline = chr(10)
        path.write_text(newline.join(lines) + (newline if lines else ""),
                        encoding="utf-8")
        sidecar_path(path).write_text(
            sha256_file(path) + "  " + path.name + newline, encoding="utf-8")
        return path

    def _run(self, tmp_path: Path, graphs: Path, rows: list[dict] | None = None) -> int:
        items_path = (self._items_file(tmp_path, rows) if rows is not None
                      else tmp_path / "items.jsonl")
        return run_mod.run(
            items_path=items_path, condition=GRAPH_CONDITION,
            sub_condition=ARM, limit=None, pilot=False, cache_dir=tmp_path,
            results_dir=tmp_path, daily_budget=None, model=MODEL,
            skip_quota_check=True, graphs=graphs)

    def test_a_partly_graphed_item_set_is_refused(self, capsys, tmp_path: Path, rows,
                                                   tiny_graph) -> None:
        path = _store_with(tmp_path, rows[:1], tiny_graph)
        code = self._run(tmp_path, path)
        out = capsys.readouterr().out
        assert code == 1
        assert "1 of 2 item(s) have no graph" in out
        assert "not a graph arm" in out
        assert "'cc:2'" in out

    def test_an_empty_store_is_refused(self, capsys, tmp_path: Path,
                                       tiny_graph) -> None:
        path = _store_with(tmp_path, [], tiny_graph)
        code = self._run(tmp_path, path)
        assert code == 1
        assert "2 of 2 item(s) have no graph" in capsys.readouterr().out

    @pytest.mark.parametrize("field,value", [("model_key", "claude-opus-5-cc"),
                                             ("sub_condition", "effort_max")])
    def test_a_store_from_a_DIFFERENT_GENERATOR_reads_as_missing(
            self, capsys, tmp_path: Path, rows, tiny_graph, field, value) -> None:
        """A store from another generator is refused rather than silently served, and the
        message says which generator this run wants and which the store holds."""
        path = _store_with(tmp_path, rows, tiny_graph, **{field: value})
        code = self._run(tmp_path, path)
        out = capsys.readouterr().out
        assert code == 1
        assert "2 of 2 item(s) have no graph" in out
        assert "keyed on the GENERATOR too" in out
        assert value in out

    def test_no_manifest_is_written_when_it_refuses(self, tmp_path: Path, rows,
                                                    tiny_graph, monkeypatch) -> None:
        written: list[Path] = []
        monkeypatch.setattr(run_mod.RunManifest, "write",
                            lambda self, *a, **k: written.append(self.run_id))
        self._run(tmp_path, _store_with(tmp_path, rows[:1], tiny_graph))
        assert written == []

    def test_a_fully_graphed_set_gets_past_the_coverage_gate(
            self, capsys, tmp_path: Path, rows, tiny_graph, monkeypatch) -> None:
        """Stops at the manifest, which is as far as this test may go without calling."""
        class _Stop(RuntimeError):
            pass

        seen: dict = {}

        def _capture(self, *a, **k):
            seen["manifest"] = self
            raise _Stop()

        monkeypatch.setattr(run_mod.RunManifest, "write", _capture)
        with pytest.raises(_Stop):
            self._run(tmp_path, _store_with(tmp_path, rows, tiny_graph), rows=rows)
        out = capsys.readouterr().out
        assert "all 2 item(s) covered" in out
        assert "GRAPH INSTEAD OF the SOURCE" in out
        # The manifest records both hashes, and they are different files with
        # different jobs: `prompt_sha256` is the judge's (and is what the cache key
        # carries), `graphs.graph_prompt_sha256` is the extractor's (and is what the
        # store is addressed by). Conflating them addresses the store with a hash it was
        # never written under.
        from src.graph.prompts import load_graph_extract_prompts, load_graph_judge_prompts

        manifest = seen["manifest"]
        assert manifest.prompt_condition == GRAPH_CONDITION
        assert manifest.prompt_sha256 == load_graph_judge_prompts().prompt_sha256
        assert manifest.graphs["graph_prompt_sha256"] ==             load_graph_extract_prompts().prompt_sha256
        assert manifest.graphs["graph_prompt_sha256"] != manifest.prompt_sha256
        assert manifest.graphs["tool_schema_sha"] == graph_schema_sha()
        assert manifest.graphs["n_items_graphed"] == 2
        manifest.assert_ready_to_run()          # GR is a valid condition on a manifest


class TestInertness:
    """Nothing that existed before this arm may behave differently."""

    def test_every_pre_existing_condition_still_maps_to_its_own_folder(self) -> None:
        assert DETECTOR_BY_CONDITION["A"] == "raw_llm"
        assert DETECTOR_BY_CONDITION["RC"] == "llm_with_wrapper"
        assert DETECTOR_BY_CONDITION["AR"] == "llm_with_rationale"
        assert DETECTOR_BY_CONDITION["AC"] == "llm_with_critic"
        assert DETECTOR_BY_CONDITION["BR"] == "llm_with_briefs"
        assert DETECTOR_BY_CONDITION["GR"] == "llm_with_graph"

    def test_the_gr_folder_is_derived_from_the_run_id(self) -> None:
        assert detector_folder("20260907T101112Z_condGR_effort_high") == \
            "llm_with_graph"
        assert tables_dir_for("20260907T101112Z_condGR_effort_high", 600,
                              "tables_graph_effort_high_sonnet5") == Path(
            "results/full_og_pilot_runs/llm_with_graph/tables_graph_effort_high_sonnet5")

    def test_gr_is_not_a_prompting_condition_and_a_never_gains_a_placeholder(self) -> None:
        """``load_prompt_set`` asserts ``{evidence}`` is present, which a graph judge
        template must not have. Rather than relax that assertion, GR carries its own
        prompt set — so ``src/prompting.py`` is untouched."""
        from src.prompting import PromptError, available_conditions, load_prompt_set

        assert GRAPH_CONDITION not in available_conditions()
        with pytest.raises(PromptError):
            load_prompt_set(GRAPH_CONDITION)
        for condition in available_conditions():
            assert "{evidence}" in load_prompt_set(condition).user_template

    def test_the_manifest_field_defaults_to_none(self) -> None:
        from src.manifest import RunManifest

        manifest = RunManifest(
            run_id="20260907T000000Z_condA_direct", started_utc="",
            prompt_condition="A", sub_condition="direct", items_path="x",
            items_sha256="", prompt_sha256="", max_tokens=512, model="m",
            provider="p", quantization="q")
        assert manifest.graphs is None
        assert json.loads(json.dumps(manifest.to_dict()))["graphs"] is None

    def test_the_graph_store_prefix_is_gitignored(self) -> None:
        """A graph is source-derived text; a graph over a TRIVIA+ article is a
        derivative of a CC BY-NC-ND work exactly as a reasoning chain is."""
        repo = Path(__file__).resolve().parents[2]
        ignore = (repo / ".gitignore").read_text(encoding="utf-8")
        assert "**/graphs_*.jsonl" in ignore
        # ...and the committable generation report is deliberately not matched
        assert "graph_generation_" not in ignore.replace(
            "# graph_generation_*.json beside it is deliberately NOT matched:", "")

    def test_the_run_flag_exists_and_defaults_to_none(self) -> None:
        import argparse
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
            run_mod._main(["--help"])
        help_text = buffer.getvalue()
        assert "--graphs" in help_text
        assert "GR" in help_text
