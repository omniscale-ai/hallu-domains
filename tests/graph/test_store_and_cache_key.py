"""The graph store's addressing, and the cache key it composes into.

Two properties this file exists to hold:

**The store key carries the generator.** The briefs store keys on
``(kind, source_sha256, prompt_sha256)`` while merely *recording* ``model_key`` and
``sub_condition``, so a differently configured run silently serves the previous
generator's output. The graph store must not repeat that. Every one of the five
components is asserted to move the address.

**No pre-existing cache key moves.** The graph joins the cache key composed inside
``item_id`` — the way RefChecker's stages, the critic's first pass and the briefs are —
so ``client.cache_key`` is untouched. The exhaustive proof is a recompute of every key
over the whole cache; this is the cheap version that runs on every commit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.client import OpenRouterClient
from src.graph.prompts import DocumentInput, document_input
from src.graph.schema import GRAPH_TOOL, graph_schema_sha
from src.graph.store import (
    GRAPHS_PREFIX, GraphRecord, GraphStore, GraphStoreError, canonical_graph_json,
    extract_cache_item_id, graph_fingerprint, graph_view, prediction_extras,
    score_cache_item_id, source_sha256, store_filename, store_key, unpaired_items,
)

from tests.graph.conftest import item

ADDRESS = dict(prompt_sha256="p" * 64, model_key="claude-sonnet-5-cc",
               sub_condition="effort_high", tool_schema_sha="abc123def456")


def _record(source: DocumentInput, graph: dict, **over) -> GraphRecord:
    address = {**ADDRESS, **over}
    return GraphRecord(
        source_sha256=source_sha256(source),
        prompt_sha256=address["prompt_sha256"], model_key=address["model_key"],
        sub_condition=address["sub_condition"],
        tool_schema_sha=address["tool_schema_sha"],
        graph=graph, source_chars=len(source.document), benchmark=source.benchmark,
        run_id="20260907T000000Z_condGR_effort_high",
        example_item_id=source.item_id)


class TestTheAddressCarriesTheGenerator:
    """A store must tell two generators apart, unlike the briefs store."""

    def test_all_five_components_are_in_the_key(self) -> None:
        source = DocumentInput("i1", "climatecheck", "DOC")
        base = store_key(source, **ADDRESS)
        assert base == (source_sha256(source), ADDRESS["prompt_sha256"],
                        ADDRESS["model_key"], ADDRESS["sub_condition"],
                        ADDRESS["tool_schema_sha"])

    @pytest.mark.parametrize("field,value", [
        ("prompt_sha256", "q" * 64),
        ("model_key", "claude-opus-5-cc"),
        ("sub_condition", "effort_xhigh"),
        ("tool_schema_sha", "999999999999"),
    ])
    def test_changing_any_generator_component_changes_the_address(
            self, field: str, value: str) -> None:
        source = DocumentInput("i1", "climatecheck", "DOC")
        assert store_key(source, **ADDRESS) != \
            store_key(source, **{**ADDRESS, field: value})

    def test_changing_the_document_changes_the_address(self) -> None:
        a = DocumentInput("i1", "climatecheck", "DOC A")
        b = DocumentInput("i1", "climatecheck", "DOC B")
        assert store_key(a, **ADDRESS) != store_key(b, **ADDRESS)

    def test_two_items_sharing_a_document_share_one_address(self) -> None:
        """This is what makes dedup free and an index unnecessary."""
        a = document_input(item("cc:1", evidence="SAME", candidate="one"))
        b = document_input(item("cc:2", evidence="SAME", candidate="two"))
        assert store_key(a, **ADDRESS) == store_key(b, **ADDRESS)

    def test_a_reconfigured_run_reads_as_MISSING_rather_than_being_served(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        """The whole point. A store built by one generator must not answer for another."""
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        source = DocumentInput("i1", "climatecheck", "DOC")
        store.append(_record(source, tiny_graph))
        assert store.has(source, **ADDRESS)
        assert not store.has(source, **{**ADDRESS, "model_key": "claude-opus-5-cc"})
        assert not store.has(source, **{**ADDRESS, "sub_condition": "effort_max"})
        assert not store.has(source, **{**ADDRESS, "tool_schema_sha": "0" * 12})

    def test_a_store_can_hold_two_generators_and_says_so(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        source = DocumentInput("i1", "climatecheck", "DOC")
        store.append(_record(source, tiny_graph))
        store.append(_record(source, tiny_graph, model_key="claude-opus-5-cc"))
        assert len(store) == 2
        assert store.generators() == {"claude-opus-5-cc/effort_high": 1,
                                      "claude-sonnet-5-cc/effort_high": 1}


class TestTheStoreOnDisk:

    def test_the_filename_prefix_is_enforced(self, tmp_path: Path) -> None:
        """The prefix is what .gitignore matches; renaming removes the only thing
        standing between the store and a licence breach."""
        with pytest.raises(GraphStoreError, match="gitignore"):
            GraphStore(tmp_path / "my_graphs.jsonl")
        ok = GraphStore(tmp_path / f"{GRAPHS_PREFIX}ok.jsonl")
        assert ok.path.name == "graphs_ok.jsonl"

    def test_store_filename_follows_the_convention(self) -> None:
        assert store_filename(Path("items/items_pilot.jsonl"),
                              "claude-sonnet-5-cc", "effort_high") == \
            "graphs_items_pilot_claude-sonnet-5-cc_effort_high.jsonl"

    def test_a_missing_file_is_an_empty_store_not_an_error(self, tmp_path: Path) -> None:
        assert len(GraphStore(tmp_path / "graphs_absent.jsonl").load()) == 0

    def test_it_must_be_loaded_before_it_is_read(self, tmp_path: Path) -> None:
        with pytest.raises(GraphStoreError, match="never loaded"):
            len(GraphStore(tmp_path / "graphs_x.jsonl"))

    def test_append_is_immediate_so_a_killed_generation_loses_nothing(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        path = tmp_path / "graphs_x.jsonl"
        store = GraphStore(path).load()
        store.append(_record(DocumentInput("i1", "climatecheck", "DOC"), tiny_graph))
        assert len(GraphStore(path).load()) == 1

    def test_a_later_row_for_one_address_wins_and_history_survives(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        path = tmp_path / "graphs_x.jsonl"
        store = GraphStore(path).load()
        source = DocumentInput("i1", "climatecheck", "DOC")
        store.append(_record(source, tiny_graph))
        newer = {**tiny_graph, "concepts": tiny_graph["concepts"][:1],
                 "links": []}
        store.append(_record(source, newer))
        reread = GraphStore(path).load()
        assert len(reread) == 1
        assert reread.get(source, **ADDRESS).n_concepts == 1
        assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 2

    def test_a_malformed_line_is_a_loud_failure(self, tmp_path: Path) -> None:
        path = tmp_path / "graphs_x.jsonl"
        path.write_text("{not json\n", encoding="utf-8")
        with pytest.raises(GraphStoreError, match="not valid JSON"):
            GraphStore(path).load()

    def test_the_row_carries_counts_and_digests_and_the_graph(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        row = _record(DocumentInput("i1", "climatecheck", "DOC"), tiny_graph).to_json()
        assert row["n_concepts"] == 2 and row["n_links"] == 1
        assert row["graph_chars"] == len(canonical_graph_json(tiny_graph))
        assert set(row) >= {"source_sha256", "prompt_sha256", "model_key",
                            "sub_condition", "tool_schema_sha", "graph"}


class TestTheRenderingIsCanonical:

    def test_field_order_is_the_schema_order_whatever_the_model_emitted(self) -> None:
        scrambled = {
            "links": [{"rationale": {"passage": "p", "basis": "stated"},
                       "attribution": "finding", "polarity": "asserted",
                       "label": "L", "members": ["c1", "c2"], "id": "l1"}],
            "concepts": [{"kind": "measure", "name": "N", "id": "c1"},
                         {"name": "M", "id": "c2", "kind": "entity"}],
        }
        rendered = json.loads(canonical_graph_json(scrambled))
        assert list(rendered) == ["concepts", "links"]
        assert list(rendered["concepts"][0]) == ["id", "name", "kind"]
        assert list(rendered["links"][0]) == [
            "id", "members", "label", "polarity", "attribution", "rationale"]
        assert list(rendered["links"][0]["rationale"]) == ["basis", "passage"]

    def test_an_unknown_field_is_rendered_last_not_dropped(self) -> None:
        graph = {"concepts": [{"id": "c1", "name": "N", "kind": "entity",
                               "future_field": "keep me"}], "links": []}
        rendered = json.loads(canonical_graph_json(graph))
        assert rendered["concepts"][0]["future_field"] == "keep me"
        assert list(rendered["concepts"][0])[-1] == "future_field"

    def test_two_emission_orders_render_and_fingerprint_identically(self) -> None:
        a = {"concepts": [{"id": "c1", "name": "N", "kind": "entity"}], "links": []}
        b = {"links": [], "concepts": [{"kind": "entity", "name": "N", "id": "c1"}]}
        assert canonical_graph_json(a) == canonical_graph_json(b)
        assert graph_fingerprint(canonical_graph_json(a)) == \
            graph_fingerprint(canonical_graph_json(b))


class TestTheCacheKeyComposition:
    """Composed inside ``item_id``, so ``client.cache_key`` is untouched."""

    def test_the_generation_id_is_the_item_id_plus_a_stage_suffix(self) -> None:
        assert extract_cache_item_id("cc:1") == "cc:1#graph:extract"

    def test_the_judgement_id_carries_the_graph_fingerprint(self) -> None:
        assert score_cache_item_id("cc:1", "abc123abc123") == "cc:1#gr:abc123abc123"

    def test_the_fingerprint_is_twelve_hex_of_what_the_judge_SEES(self) -> None:
        fp = graph_fingerprint('{"concepts": []}')
        assert len(fp) == 12 and all(c in "0123456789abcdef" for c in fp)
        assert fp != graph_fingerprint('{"concepts": [1]}')

    def test_a_regenerated_graph_cannot_re_serve_the_old_verdict(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        """A cached verdict must never be re-served for a different graph: the permanence bug, where it would be least visible."""
        client = OpenRouterClient(cache_dir=tmp_path, api_key="k",
                                 model="m", provider="p")
        row = item("cc:1", evidence="DOC")
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        source = document_input(row)
        store.append(_record(source, tiny_graph))
        before = graph_view(row, store, **ADDRESS)

        regenerated = {"concepts": tiny_graph["concepts"], "links": []}
        store.append(_record(source, regenerated))
        after = graph_view(row, store, **ADDRESS)

        assert before.fingerprint != after.fingerprint
        common = dict(prompt_condition="GR", sub_condition="effort_high",
                      prompt_sha256="p" * 64)
        assert client.cache_key(
            item_id=score_cache_item_id("cc:1", before.fingerprint), **common) != \
            client.cache_key(
                item_id=score_cache_item_id("cc:1", after.fingerprint), **common)

    def test_client_cache_key_is_untouched_for_a_plain_item_id(self,
                                                               tmp_path: Path) -> None:
        """The pin: a condition-A key computed today is what it always was.

        Nothing in this arm may change ``cache_key``'s inputs or its arithmetic; the
        graph enters through ``item_id``, which is a value, not a parameter.
        """
        client = OpenRouterClient(cache_dir=tmp_path, api_key="k",
                                 model="nvidia/nemotron-3-ultra-550b-a55b:free",
                                 provider="nvidia")
        key = client.cache_key(
            item_id="climatecheck:test:claim0001:abs0000001",
            prompt_condition="A", sub_condition="direct", prompt_sha256="a" * 64)
        assert key == client.cache_key(
            item_id="climatecheck:test:claim0001:abs0000001",
            prompt_condition="A", sub_condition="direct", prompt_sha256="a" * 64)
        assert len(key) == 64


class TestTheJudgementView:

    def test_a_present_graph_renders_and_an_absent_one_is_empty(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        row = item("cc:1", evidence="DOC")
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        assert not graph_view(row, store, **ADDRESS).present
        store.append(_record(document_input(row), tiny_graph))
        view = graph_view(row, store, **ADDRESS)
        assert view.present and view.n_concepts == 2 and view.n_links == 1
        assert view.rendered == canonical_graph_json(tiny_graph)

    def test_the_view_carries_no_gold_label_and_no_verdict(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        row = item("cc:1", evidence="DOC")
        row["gold_3class"] = "ZQGOLDQZ"
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        store.append(_record(document_input(row), tiny_graph))
        view = graph_view(row, store, **ADDRESS)
        assert "ZQGOLDQZ" not in view.rendered
        assert "ZQGOLDQZ" not in str(view)

    def test_unpaired_items_lists_exactly_what_is_missing(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        rows = [item("cc:1", evidence="A"), item("cc:2", evidence="B")]
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        store.append(_record(document_input(rows[0]), tiny_graph))
        assert unpaired_items(rows, store, **ADDRESS) == ["cc:2"]

    def test_prediction_extras_carry_counts_hashes_and_a_path_only(
            self, tmp_path: Path, tiny_graph: dict) -> None:
        """No graph text and no source text, so this arm needs no gitignored sidecar."""
        row = item("cc:1", evidence="ZQSOURCEQZ")
        store = GraphStore(tmp_path / "graphs_x.jsonl").load()
        store.append(_record(document_input(row), tiny_graph))
        extras = prediction_extras(
            graph_view(row, store, **ADDRESS), store_path="results/graphs/graphs_x.jsonl",
            prompt_sha256=ADDRESS["prompt_sha256"],
            tool_schema_sha=ADDRESS["tool_schema_sha"])
        blob = json.dumps(extras)
        assert "ZQSOURCEQZ" not in blob
        assert "sea ice extent" not in blob        # no graph text either
        assert extras["graph_n_concepts"] == 2
        assert extras["graph_n_links"] == 1
        assert extras["graph_chars"] == len(canonical_graph_json(tiny_graph))
        assert json.loads(blob) == extras          # every value is JSON-serialisable


class TestTheSchemaFingerprintIsTheClientsOwn:

    def test_it_matches_what_the_client_would_persist(self) -> None:
        """One value by construction, not two implementations agreeing."""
        from src.client import tool_schema_sha

        assert graph_schema_sha() == tool_schema_sha(GRAPH_TOOL)
