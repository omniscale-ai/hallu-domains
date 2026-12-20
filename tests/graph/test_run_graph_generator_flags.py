"""The graph generator is named separately from the judge (``--graphs-model/--sub``).

**The defect this closes.** ``src/run.py`` built the graph store's address out of the
run's ``--model`` and ``--sub``, but the store is keyed on the arm the graph was
generated at. So generating at ``effort_xhigh`` and judging at ``effort_high``
asked the store for ``effort_high`` graphs, found none, and aborted with *"N of N item(s)
have no graph"* — loud, but blaming the store for what was a missing degree of freedom.
That made the natural experiment — one set of graphs, judged at two efforts — impossible
without generating the graphs twice, which would defeat the point of holding them fixed.

**The earlier behaviour is the default and is pinned here too.** Both flags default to
``None`` meaning "the judge's own", so
``test_run_condition_gr.py::...::test_a_store_from_a_DIFFERENT_GENERATOR_reads_as_missing``
still holds: a store whose generator was not named still reads as missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import run as run_mod
from src.graph.prompts import document_input
from src.graph.schema import GRAPH_CONDITION, graph_schema_sha
from src.graph.store import GraphRecord, GraphStore, source_sha256

from tests.graph.conftest import item

JUDGE_MODEL = "claude-sonnet-5-cc"
JUDGE_ARM = "effort_high"
GEN_ARM = "effort_xhigh"
OTHER_MODEL = "claude-opus-5-cc"


def _store_with(tmp_path: Path, rows: list[dict], graph: dict, *,
                model_key: str, sub_condition: str) -> Path:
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
            run_id="20260907T000000Z_condGR_effort_xhigh",
            example_item_id=source.item_id))
    return path


def _items_file(tmp_path: Path, rows: list[dict]) -> Path:
    from src.artifacts import sha256_file, sidecar_path

    path = tmp_path / "items.jsonl"
    newline = chr(10)
    path.write_text(newline.join(json.dumps(r, sort_keys=True) for r in rows) + newline,
                    encoding="utf-8")
    sidecar_path(path).write_text(sha256_file(path) + "  " + path.name + newline,
                                  encoding="utf-8")
    return path


class _Stop(RuntimeError):
    """Raised instead of writing the manifest — as far as a test may go without calling."""


def _raise_stop(self, *a, **k):
    raise _Stop()


@pytest.fixture
def rows() -> list[dict]:
    return [item("cc:1", evidence="DOC ONE"), item("cc:2", evidence="DOC TWO")]


@pytest.fixture(autouse=True)
def _no_datasets(monkeypatch, rows) -> None:
    monkeypatch.setattr(run_mod, "read_items", lambda path: rows)
    monkeypatch.setattr(run_mod, "hydrate", lambda items: list(items))


def _run(tmp_path: Path, graphs: Path | None, *, rows: list[dict] | None = None,
         **kwargs) -> int:
    items_path = (_items_file(tmp_path, rows) if rows is not None
                  else tmp_path / "items.jsonl")
    return run_mod.run(
        items_path=items_path, condition=kwargs.pop("condition", GRAPH_CONDITION),
        sub_condition=kwargs.pop("sub_condition", JUDGE_ARM), limit=None, pilot=False,
        cache_dir=tmp_path, results_dir=tmp_path, daily_budget=None,
        model=kwargs.pop("model", JUDGE_MODEL), skip_quota_check=True, graphs=graphs,
        **kwargs)


class TestTheDefectItself:
    """Generate at one arm, judge at another, which the run's own ``--model``/``--sub`` cannot express."""

    def test_graphs_generated_at_another_arm_are_found_when_the_arm_is_named(
            self, capsys, tmp_path: Path, rows, tiny_graph, monkeypatch) -> None:
        store = _store_with(tmp_path, rows, tiny_graph,
                            model_key=JUDGE_MODEL, sub_condition=GEN_ARM)
        monkeypatch.setattr(run_mod.RunManifest, "write", _raise_stop)
        with pytest.raises(_Stop):
            _run(tmp_path, store, rows=rows, graphs_sub=GEN_ARM)
        out = capsys.readouterr().out
        assert "all 2 item(s) covered" in out
        assert "generator " + JUDGE_MODEL + "/" + GEN_ARM in out
        # The judge is not the generator, and the summary says so rather than letting
        # the arm printed above be read as this run's.
        assert "NOT this run's judge" in out

    def test_without_the_flag_the_SAME_store_still_reads_as_missing(
            self, capsys, tmp_path: Path, rows, tiny_graph) -> None:
        """Without the flags, the default is the judge's own arm, as before."""
        store = _store_with(tmp_path, rows, tiny_graph,
                            model_key=JUDGE_MODEL, sub_condition=GEN_ARM)
        code = _run(tmp_path, store, rows=rows)
        out = capsys.readouterr().out
        assert code == 1
        assert "2 of 2 item(s) have no graph" in out
        assert "keyed on the GENERATOR too" in out

    def test_a_generator_MODEL_can_be_named_too(
            self, capsys, tmp_path: Path, rows, tiny_graph, monkeypatch) -> None:
        store = _store_with(tmp_path, rows, tiny_graph,
                            model_key=OTHER_MODEL, sub_condition=GEN_ARM)
        monkeypatch.setattr(run_mod.RunManifest, "write", _raise_stop)
        with pytest.raises(_Stop):
            _run(tmp_path, store, rows=rows, graphs_model=OTHER_MODEL,
                 graphs_sub=GEN_ARM)
        assert "generator " + OTHER_MODEL + "/" + GEN_ARM in capsys.readouterr().out


class TestWhatTheManifestRecords:
    """The generator is recorded explicitly, because it can differ from the
    run's own model and arm — a manifest carrying only the judge's would misattribute
    every graph the run was scored against."""

    def _manifest(self, tmp_path: Path, rows, tiny_graph, monkeypatch, **kwargs):
        seen: dict = {}

        def _capture(self, *a, **k):
            seen["m"] = self
            raise _Stop()

        monkeypatch.setattr(run_mod.RunManifest, "write", _capture)
        store = _store_with(tmp_path, rows, tiny_graph,
                            model_key=kwargs.pop("gen_model", JUDGE_MODEL),
                            sub_condition=kwargs.pop("gen_arm", JUDGE_ARM))
        with pytest.raises(_Stop):
            _run(tmp_path, store, rows=rows, **kwargs)
        return seen["m"]

    def test_it_names_the_generator_and_flags_that_it_is_not_the_judge(
            self, tmp_path: Path, rows, tiny_graph, monkeypatch) -> None:
        m = self._manifest(tmp_path, rows, tiny_graph, monkeypatch,
                           gen_arm=GEN_ARM, graphs_sub=GEN_ARM)
        assert m.graphs["graph_model_key"] == JUDGE_MODEL
        assert m.graphs["graph_sub_condition"] == GEN_ARM
        assert m.graphs["generator_is_the_judge"] is False
        assert m.sub_condition == JUDGE_ARM        # the judge's arm is untouched
        m.assert_ready_to_run()

    def test_the_flag_free_case_records_the_judges_own_and_says_they_match(
            self, tmp_path: Path, rows, tiny_graph, monkeypatch) -> None:
        m = self._manifest(tmp_path, rows, tiny_graph, monkeypatch)
        assert m.graphs["graph_model_key"] == JUDGE_MODEL
        assert m.graphs["graph_sub_condition"] == JUDGE_ARM
        assert m.graphs["generator_is_the_judge"] is True


class TestTheRefusals:

    def test_naming_a_generator_without_a_store_is_refused(
            self, capsys, tmp_path: Path) -> None:
        """Always a mistake, and a silent one: the flags would be accepted and
        nothing would ever be addressed with them."""
        code = _run(tmp_path, None, graphs_sub=GEN_ARM)
        out = capsys.readouterr().out
        assert code == 1
        assert "meaningless without --graphs" in out

    @pytest.mark.parametrize("kwargs,fragment", [
        ({"graphs_model": "no-such-model"}, "unknown model"),
        ({"graphs_sub": "no-such-arm"}, "no-such-arm"),
    ])
    def test_an_unresolvable_generator_is_refused_against_the_REGISTRY(
            self, capsys, tmp_path: Path, rows, tiny_graph, kwargs, fragment) -> None:
        """Validated up front, not left to fail later as 'every item has no graph' —
        which is loud but blames the store for a bad command line."""
        store = _store_with(tmp_path, rows, tiny_graph,
                            model_key=JUDGE_MODEL, sub_condition=GEN_ARM)
        code = _run(tmp_path, store, rows=rows, **kwargs)
        out = capsys.readouterr().out
        assert code == 1
        assert "does not resolve" in out
        assert fragment in out


class TestInertness:
    """Nothing that existed before these flags changed."""

    def test_the_flags_default_to_none_on_the_signature(self) -> None:
        import inspect

        params = inspect.signature(run_mod.run).parameters
        assert params["graphs_model"].default is None
        assert params["graphs_sub"].default is None

    def test_the_store_key_itself_is_untouched(self, tmp_path: Path, rows,
                                               tiny_graph) -> None:
        """The flags change which address a run asks for, never how one is computed."""
        from src.graph.store import store_key

        source = document_input(rows[0])
        assert store_key(source, prompt_sha256="p", model_key="m", sub_condition="s",
                         tool_schema_sha="t") == (source_sha256(source), "p", "m", "s",
                                                  "t")
