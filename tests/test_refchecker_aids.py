"""The reading-aids check variant.

The claim-fix wrapper with one change: every batched check call also
carries the item's evidence brief and summary graph beside the document.
The run exists to be compared row for row with the claim-fix run, so most tests here
guard that comparison rather than the feature:

1. **Nothing that exists today may move** — every existing stage hash, cache suffix
   and request is pinned, and the option is off by default.
2. **Extraction must be re-served from cache**, so both runs check the identical
   triplets (this endpoint is not deterministic at temperature 0).
3. **Both renderings are borrowed**: the brief through condition BR's own
   ``brief_blocks``, the graph byte-identical to what the SGD judge was shown.
4. **The stores are only read.** Nothing is generated; a missing aid is shown as
   ``(not available)``.

No benchmark source text appears in this file. Every string is invented.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.briefs import (
    CLAIM_KIND, EVIDENCE_KIND, NO_SCAFFOLDING, BriefRecord, BriefStore, store_key,
    evidence_input, claim_input, load_brief_prompts,
)
from src.manifest import RunManifest
from src.models import MODELS, get_model
from src.prompting import (
    AIDS_CHECK_FILES, PROMPT_DIR, PromptError, load_refchecker_prompts,
)
from src.refchecker import (
    JOINT_LABEL_TOOL_NAME, RefCheckerConfig, RefCheckerConfigError, joint_label_tool,
    score_item,
)
from src.refchecker_aids import (
    AIDS_CACHE_TAG, NOT_AVAILABLE, OMITTED, PRESENT, UNAVAILABLE, ReadingAids,
    ReadingAidsError, SummaryGraphStore, derive_aids_prompt, derived_prompts,
    graph_fingerprint, reading_aids_for, render_summary_graph,
)

REPO = Path(__file__).resolve().parent.parent
REAL_BRIEFS = REPO / "results/briefs/briefs_pilot600_opusxhigh_sonnethigh.jsonl"
REAL_GRAPHS = REPO / "results/graphs/graphs_summarypilot600_v2final_sonnet5_effort_medium.jsonl"
COMMITTED_GRAPH_RECORD = REPO / "results/summary_graph/summarygraph_v2_pilot600.jsonl"
BASELINE_MANIFEST = REPO / "manifest/20260827T002918Z_condRC_effort_high.json"

CLAIM = "Invented candidate text. It says one thing, and then it says another."
EVIDENCE = "Invented reference passage that mentions neither of those things."
QUERY = "Who invented the invented thing?"
BRIEF_TEXT = "Glossary:\n- **thing** — an invented object [BG]"
GRAPH = {"summaries": [{"id": "S1", "gist": "gist é", "text": "a text"},
                       {"id": "S2", "gist": "other", "text": "b text"}],
         "links": [{"id": "L1", "members": ["S1", "S2"], "label": "S1 causes S2",
                    "polarity": "negated", "attribution": "finding",
                    "rationale": {"basis": "inferred"}}]}

CC_ITEM: dict[str, Any] = {
    "item_id": "climatecheck:test:claim0142:abs0000871", "benchmark": "climatecheck",
    "cluster_id": "climatecheck:claim0142.0", "gold_3class": "contradicted",
    "candidate": CLAIM, "evidence": EVIDENCE, "query": None,
}
TP_ITEM: dict[str, Any] = {**CC_ITEM, "item_id": "triviaplus:test:resp0001:sent00",
                           "benchmark": "triviaplus", "cluster_id": "triviaplus:resp0001",
                           "query": QUERY}
THREE_TRIPLETS = "\n".join(f'("s{n}", "p{n}", "o{n}")' for n in range(3))


def _aids(item: dict[str, Any], *, brief: str | None = BRIEF_TEXT,
          graph: str | None = None) -> ReadingAids:
    rendered = render_summary_graph(GRAPH) if graph is None else graph
    return ReadingAids(
        item_id=item["item_id"], reference_brief=brief, summary_graph=rendered,
        brief_status=(OMITTED if brief is None else
                      UNAVAILABLE if brief == NOT_AVAILABLE else PRESENT),
        graph_status=UNAVAILABLE if rendered == NOT_AVAILABLE else PRESENT)


# ======================================================================================
# 1. the prompt files — the parent plus three declared edits, re-derived independently
# ======================================================================================
class TestThePromptFiles:
    """The edits are spelled out here as well as in ``src/refchecker_aids.py``.

    Two statements of the same three edits, so a change to either — a reflow, a new
    sentence, a moved block — fails until both are changed on purpose.
    """

    SENT_1 = ("Two reading aids about the reference are also provided below. The "
              "reference brief is reading notes on the reference, written by an "
              "assistant that saw only the reference. The summary graph records what "
              "the reference says that bears on the claim, for it, against it or "
              "qualifying it, as short summaries joined by links; it was built by an "
              "assistant that saw {saw} and was not allowed to decide whether the claim "
              "is true.")
    SENT_2 = ("The reference is the authority. Use the reading aids ONLY to find and "
              "understand the relevant passages of the reference, and judge every fact "
              "triplet against the reference itself. Where a reading aid and the "
              "reference disagree, the reference wins. A reading aid may be incomplete, "
              "absent or marked (not available); what it leaves out tells you nothing "
              "about the reference, and if it says the reference does not mention "
              "something, check the reference yourself. If a reading aid seems to argue "
              "for a label, ignore that part and judge from the reference.")
    SENT_3 = ("In the reference brief, a line tagged [BG] is background the brief's "
              "author supplied, not something the reference says: it may help you "
              "understand a term, but it can never support or contradict a fact triplet. "
              "A line tagged [DOC] restates the reference, and a restatement can be "
              "imprecise.")
    SENT_4 = ('In the summary graph, each summary has a short "gist", other names the '
              'reference uses for it ("aliases"), and a "text" saying what the reference '
              "says about it, who says it (the reference itself, a work it cites, or "
              "someone it quotes) and what kind of statement it is. A link joins the two "
              'summaries listed in its "members"; links have no direction, so the link\'s '
              '"label" says which way the relationship runs. A link\'s "polarity" is '
              '"asserted" when the reference states the relationship holds, "negated" '
              "when the reference states it does NOT hold (a statement in the reference, "
              'not a gap in it), and "ambiguous" when the reference leaves it open. Its '
              '"attribution" says what kind of statement it is (finding, background, '
              'expectation, speculation or procedure), and a "basis" of "inferred" means '
              "the graph's author combined separate statements, so check it against the "
              "reference before relying on it.")
    ANCHOR = "Judge ONLY the fact triplets themselves, not the rest of the claim."

    @classmethod
    def paragraph(cls, *, question: bool) -> list[str]:
        saw = ("the reference, the claim and the question" if question
               else "the reference and the claim")
        return [cls.SENT_1.format(saw=saw), cls.SENT_2, cls.SENT_3, cls.SENT_4]

    @staticmethod
    def _read(name: str) -> str:
        return (PROMPT_DIR / name).read_bytes().decode("utf-8")

    def _derive(self, parent: str, *, question: bool) -> str:
        lines = self._read(parent).split("\n")
        # edit 1 — four lines after the claim-context sentence
        i = [n for n, line in enumerate(lines) if line.endswith(self.ANCHOR)]
        assert len(i) == 1, "the anchor sentence moved; the pin is stale"
        lines[i[0] + 1:i[0] + 1] = self.paragraph(question=question)
        # edit 2 — the brief block before the reference
        r = lines.index("### Reference:")
        lines[r:r] = ["### Reference brief:", "[REFERENCE_BRIEF]", ""]
        # edit 3 — the graph block before the claim
        c = lines.index("### Claim:")
        lines[c:c] = ["### Summary graph:", "[SUMMARY_GRAPH]", ""]
        return "\n".join(lines)

    def test_the_question_free_file_is_its_parent_plus_three_edits(self):
        assert self._read(AIDS_CHECK_FILES[0]) == self._derive(
            "refchecker_check_triplet_joint_context.txt", question=False)

    def test_the_question_file_is_its_parent_plus_three_edits(self):
        assert self._read(AIDS_CHECK_FILES[1]) == self._derive(
            "refchecker_check_triplet_joint_context_q.txt", question=True)

    def test_the_module_derivation_is_what_is_on_disk(self):
        """`python -m src.refchecker_aids --write-prompts` wrote exactly these."""
        for name, text in derived_prompts().items():
            assert self._read(name) == text, name

    def test_each_anchor_must_occur_exactly_once(self):
        with pytest.raises(ReadingAidsError, match="occurs 0 time"):
            derive_aids_prompt("no anchors here\n", question=False)

    @pytest.mark.parametrize("name", AIDS_CHECK_FILES)
    def test_ascii_and_lf_only(self, name):
        raw = (PROMPT_DIR / name).read_bytes()
        assert raw.isascii() and b"\r" not in raw

    @pytest.mark.parametrize("name, has_question", [
        (AIDS_CHECK_FILES[0], False), (AIDS_CHECK_FILES[1], True)])
    def test_the_question_is_named_exactly_where_one_exists(self, name, has_question):
        """The claim-context rule: a question-free file must not point at an absent block."""
        text = self._read(name)
        assert ("### Question:" in text) is has_question
        if not has_question:
            assert "question" not in text.lower()

    @pytest.mark.parametrize("name", AIDS_CHECK_FILES)
    def test_the_answer_contract_is_the_parents(self, name):
        """Label vocabulary and output format are untouched: the tail from the fact
        triplets block onward is byte-identical to the parent's."""
        parent = name.replace("_aids", "")
        tail = self._read(parent)[self._read(parent).index("### Fact triplets:"):]
        assert self._read(name).endswith(tail)


# ======================================================================================
# 2. nothing that exists today may move
# ======================================================================================
class TestInertByDefault:

    def test_existing_stage_hashes_are_unchanged(self):
        p = load_refchecker_prompts("triplet")
        assert p.extract_sha256 == (
            "3a35434f1e484b61861e1f8be65d6a091f441d8c24708cbb0006c4a1c8e85ed5")
        assert p.check_sha256 == (
            "78af0a46aac55abb3dbb2ca3fcc6b3ba848bc0942b4d103297a7502d23b395dd")
        assert p.check_joint_sha256 == (
            "2264e4096491aeb718c8df88c3eff193ce1ea1dcf6f8d6330f44db5c177a7586")
        assert p.check_joint_context_sha256 == (
            "3b188e229279e6da46dec498cd7f235ed9ed65f318d3e43d8fc7c67d9383cb86")
        assert p.prompt_sha256_joint_context == (
            "bcb32eeb8a39603fff0ce57001f771ff8454dd726bd8e92d19920f8463c8fb20")

    @pytest.mark.skipif(not BASELINE_MANIFEST.exists(), reason="baseline manifest absent")
    def test_the_claim_fix_baseline_manifest_still_describes_todays_prompts(self):
        recorded = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
        assert recorded["prompt_sha256"] == (
            load_refchecker_prompts("triplet").prompt_sha256_joint_context)

    def test_the_new_hashes_differ_from_every_existing_one(self):
        p = load_refchecker_prompts("triplet")
        existing = {p.extract_sha256, p.check_sha256, p.check_joint_sha256,
                    p.check_context_sha256, p.check_joint_context_sha256,
                    p.prompt_sha256, p.prompt_sha256_joint, p.prompt_sha256_context,
                    p.prompt_sha256_joint_context}
        assert p.check_joint_context_aids_sha256 not in existing
        assert p.prompt_sha256_joint_context_aids not in existing

    def test_the_option_is_off_by_default_everywhere(self):
        import inspect

        from src import run as run_mod
        assert RefCheckerConfig().reading_aids is False
        params = inspect.signature(run_mod.run).parameters
        assert params["check_aids"].default is False
        assert params["summary_graphs"].default is None
        assert RunManifest.__dataclass_fields__["check_aids"].default is None

    @pytest.mark.parametrize("joint, context, suffix", [
        (False, False, ""), (True, False, "@joint"), (False, True, "@context"),
        (True, True, "@joint-context")])
    def test_existing_suffixes_are_unchanged(self, joint, context, suffix):
        assert RefCheckerConfig(joint=joint, claim_context=context).cache_suffix() == suffix

    def test_the_claim_fix_arm_sends_exactly_what_it_sent(self):
        """Without the option: no `#aids:`, the claim-fix stage hash, the claim-fix
        prompt — the requests the committed baseline made."""
        prompts = load_refchecker_prompts("triplet")
        client = _score(CC_ITEM, aids=None)
        for call in client.checks():
            assert AIDS_CACHE_TAG not in call["item_id"]
            assert call["item_id"].endswith("@joint-context")
            assert call["prompt_sha256"] == prompts.check_joint_context_sha256
            assert call["messages"] == prompts.render_check_joint_context(
                evidence=EVIDENCE, triplets=THREE_TRIPLETS.split("\n"), claim=CLAIM,
                query=None)


# ======================================================================================
# 3. extraction is untouched — the same triplets get checked
# ======================================================================================
class TestExtractionIsUntouched:

    def test_the_extraction_suffix_ignores_the_option(self):
        on = RefCheckerConfig(joint=True, claim_context=True, reading_aids=True)
        assert on.extract_cache_suffix() == ""
        assert on.extract_cache_suffix() == RefCheckerConfig(
            joint=True, claim_context=True).extract_cache_suffix()

    @pytest.mark.parametrize("item", [CC_ITEM, TP_ITEM])
    def test_the_extraction_call_is_byte_identical_to_the_claim_fix_arm(self, item):
        before = _score(item, aids=None).extracts()[0]
        after = _score(item, aids=_aids(item)).extracts()[0]
        assert before["item_id"] == after["item_id"] == f"{item['item_id']}#extract"
        assert before["prompt_sha256"] == after["prompt_sha256"]
        assert before["messages"] == after["messages"]

    # a cache folder alone is not enough: other tests create cache/claude_cli_cwd in it
    @pytest.mark.skipif(not any((REPO / "cache").glob("??/*.json")), reason="no local cache")
    def test_every_pilot_extraction_the_baseline_made_is_a_cache_hit(self, monkeypatch,
                                                                     tmp_path):
        """The comparison's premise, against the real cache: all 600 extraction keys
        the aids run will ask for already exist, so none is re-extracted. (The one the
        baseline could not parse is re-called by the empty-extraction retry — that is the
        existing retry rule, reported by the run, not a new extraction path.)"""
        from src.client_claude_cli import ClaudeCLIClient
        monkeypatch.setattr("src.client_claude_cli.shutil.which",
                            lambda name: rf"C:\fake\{name}.EXE")
        spec, sub = get_model("claude-sonnet-5-cc"), get_model(
            "claude-sonnet-5-cc").sub("effort_high")
        client = ClaudeCLIClient(cache_dir=REPO / "cache", spec=spec, min_interval_s=0.0)
        prompts = load_refchecker_prompts("triplet")
        config = RefCheckerConfig(joint=True, claim_context=True, reading_aids=True)
        ids = [json.loads(line)["item_id"] for line in
               (REPO / "items/items_pilot.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
        missing = []
        for item_id in ids:
            key = client.cache_key(
                item_id=f"{item_id}#extract{config.extract_cache_suffix()}",
                prompt_condition="RC", sub_condition=sub.name,
                prompt_sha256=prompts.extract_sha256, system_prefix=sub.system_prefix,
                **client._tool_key_parts(None, sub.tool_choice), send_tools=False)
            if not (REPO / "cache" / key[:2] / f"{key}.json").exists():
                missing.append(item_id)
        assert len(ids) == 600 and missing == []


# ======================================================================================
# 4. rendering
# ======================================================================================
class TestRendering:

    @pytest.fixture
    def prompts(self):
        return load_refchecker_prompts("triplet")

    def _text(self, prompts, *, query=None, brief=BRIEF_TEXT, graph=None,
              evidence=EVIDENCE) -> str:
        return prompts.render_check_joint_context_aids(
            evidence=evidence, triplets=['("a", "b", "c")'], claim=CLAIM, query=query,
            reference_brief=brief,
            summary_graph=render_summary_graph(GRAPH) if graph is None else graph,
        )[0]["content"]

    def test_both_aids_reach_the_prompt_in_order(self, prompts):
        text = self._text(prompts)
        assert BRIEF_TEXT in text and render_summary_graph(GRAPH) in text
        assert (text.index("### Reference brief:") < text.index("### Reference:")
                < text.index("### Summary graph:") < text.index("### Claim:")
                < text.index("### Fact triplets:"))

    def test_an_opted_out_brief_is_rendered_as_BR_renders_it_no_block(self, prompts):
        present, omitted = self._text(prompts), self._text(prompts, brief=None)
        assert "### Reference brief:" not in omitted and "[REFERENCE_BRIEF]" not in omitted
        assert omitted == present.replace(f"### Reference brief:\n{BRIEF_TEXT}\n\n", "")
        # BR's emptiness test is `.strip()`, so whitespace is the same as absent
        assert self._text(prompts, brief="  \n") == omitted

    def test_a_missing_brief_shows_the_not_available_line(self, prompts):
        text = self._text(prompts, brief=NOT_AVAILABLE)
        assert f"### Reference brief:\n{NOT_AVAILABLE}\n\n### Reference:" in text

    def test_a_missing_graph_shows_the_not_available_line(self, prompts):
        text = self._text(prompts, graph=NOT_AVAILABLE)
        assert f"### Summary graph:\n{NOT_AVAILABLE}\n\n### Claim:" in text

    def test_a_blank_graph_is_refused_never_shown_empty(self, prompts):
        with pytest.raises(PromptError, match="never omitted"):
            self._text(prompts, graph="  ")

    @pytest.mark.parametrize("query", [None, QUERY])
    @pytest.mark.parametrize("brief", [BRIEF_TEXT, None, NOT_AVAILABLE])
    def test_no_placeholder_survives(self, prompts, query, brief):
        text = self._text(prompts, query=query, brief=brief)
        for placeholder in ("[REFERENCE]", "[REFERENCE_BRIEF]", "[SUMMARY_GRAPH]",
                            "[CLAIM]", "[FACT_TRIPLETS]", "[QUESTION]"):
            assert placeholder not in text

    def test_climatecheck_gets_no_question_and_triviaplus_does(self, prompts):
        assert "### Question:" not in self._text(prompts)
        assert f"### Question:\n{QUERY}" in self._text(prompts, query=QUERY)

    @pytest.mark.parametrize("query", [None, QUERY])
    @pytest.mark.parametrize("brief", [BRIEF_TEXT, None])
    def test_removing_the_aids_gives_back_the_claim_fix_prompt(self, prompts, query,
                                                             brief):
        """At the rendered level: take the aids paragraph and the two blocks out and
        what is left is byte-for-byte the prompt the claim-fix run sent."""
        text = self._text(prompts, query=query, brief=brief)
        paragraph = "\n".join(TestThePromptFiles.paragraph(question=bool(query))) + "\n"
        stripped = (text.replace(paragraph, "")
                    .replace(f"### Reference brief:\n{BRIEF_TEXT}\n\n", "")
                    .replace(f"### Summary graph:\n{render_summary_graph(GRAPH)}\n\n", ""))
        assert stripped == prompts.render_check_joint_context(
            evidence=EVIDENCE, triplets=['("a", "b", "c")'], claim=CLAIM,
            query=query)[0]["content"]

    def test_text_containing_a_placeholder_is_never_substituted_into(self, prompts):
        text = self._text(prompts, evidence="says [CLAIM] and [SUMMARY_GRAPH]",
                          brief="brief says [REFERENCE]")
        assert text.count(CLAIM) == 1
        assert "says [CLAIM] and [SUMMARY_GRAPH]" in text
        assert "brief says [REFERENCE]" in text

    def test_the_variant_is_refused_for_subsentence(self):
        with pytest.raises(PromptError):
            load_refchecker_prompts("subsentence").render_check_joint_context_aids(
                evidence=EVIDENCE, triplets=["x"], claim=CLAIM, query=None,
                reference_brief=None, summary_graph="g")


# ======================================================================================
# 5. the graph renderer is the SGD judge's, byte for byte
# ======================================================================================
class TestTheGraphRenderer:

    def test_it_is_the_sgd_expression(self):
        assert render_summary_graph(GRAPH) == json.dumps(GRAPH, indent=2,
                                                         ensure_ascii=False)
        assert "é" in render_summary_graph(GRAPH)          # not \u-escaped

    @pytest.mark.parametrize("script", ["src/summary_graph_runners/run_summary_graph_50.py",
                                        "src/summary_graph_runners/probe_summary_graph_v2.py"])
    def test_the_original_call_sites_still_render_this_way(self, script):
        """The source the port was taken from."""
        path = REPO / script
        if not path.exists():
            pytest.skip(f"{script} is gitignored and absent")
        source = path.read_text(encoding="utf-8")
        assert "gjson = json.dumps(graph, indent=2, ensure_ascii=False)" in source
        assert "kw = dict(graph=gjson, candidate=it[\"candidate\"]" in source

    @pytest.mark.skipif(not (REAL_GRAPHS.exists() and COMMITTED_GRAPH_RECORD.exists()),
                        reason="the summary-graph store is gitignored and absent")
    def test_every_stored_graph_renders_to_the_digest_sgd_was_shown(self):
        """The byte-identity pin on real data. `graph_fp` was taken over the exact text
        the SGD judge received; the committed record carries the same digest."""
        store = SummaryGraphStore(REAL_GRAPHS).load()      # re-checks graph_fp per row
        committed = {}
        for line in COMMITTED_GRAPH_RECORD.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                committed[row["item_id"]] = (row.get("graph") or {}).get("fingerprint")
        present = [i for i in committed if store.status(i) == PRESENT]
        assert len(store) == 600 and len(present) == 599
        for item_id in present:
            assert graph_fingerprint(store.rendered(item_id)) == committed[item_id]
        assert store.status("triviaplus:train:resp0760:sent00") == "failed"
        assert store.generators() == {
            "v2final/effort_medium/claude-sonnet-5-cc/d556bd8bf703": 599}


# ======================================================================================
# 6. the stores — read only, and a missing aid is shown, never generated
# ======================================================================================
def _graph_row(item_id: str, graph: dict | None = None, **extra) -> dict[str, Any]:
    graph = GRAPH if graph is None else graph
    return {"item_id": item_id, "graph": graph,
            "graph_fp": graph_fingerprint(render_summary_graph(graph)),
            "version": "v2final", "sub": "effort_medium", "model": "claude-sonnet-5-cc",
            "extract_prompt_sha": "d556bd8bf703aaaa", **extra}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def _brief_store(tmp_path: Path, rows: list[BriefRecord]) -> BriefStore:
    path = _write_jsonl(tmp_path / "briefs_test.jsonl", [r.to_json() for r in rows])
    return BriefStore(path).load()


def _brief(item: dict[str, Any], text: str, *, kind: str = EVIDENCE_KIND) -> BriefRecord:
    source = evidence_input(item) if kind == EVIDENCE_KIND else claim_input(item)
    return BriefRecord(kind=kind, source_sha256=store_key(source),
                       prompt_sha256=load_brief_prompts(kind).prompt_sha256, brief=text,
                       source_chars=10, benchmark=item["benchmark"],
                       model_key="claude-opus-5-cc", sub_condition="effort_xhigh",
                       run_id="r", example_item_id=item["item_id"])


class TestTheStores:

    EV_SHA = load_brief_prompts(EVIDENCE_KIND).prompt_sha256

    def _resolve(self, tmp_path, item, briefs, graph_rows) -> ReadingAids:
        graphs = SummaryGraphStore(
            _write_jsonl(tmp_path / "graphs_test.jsonl", graph_rows)).load()
        return reading_aids_for(item, brief_store=_brief_store(tmp_path, briefs),
                                evidence_prompt_sha256=self.EV_SHA, graph_store=graphs)

    def test_both_present(self, tmp_path):
        aids = self._resolve(tmp_path, CC_ITEM, [_brief(CC_ITEM, BRIEF_TEXT)],
                             [_graph_row(CC_ITEM["item_id"])])
        assert (aids.brief_status, aids.graph_status) == (PRESENT, PRESENT)
        assert aids.reference_brief == BRIEF_TEXT
        assert aids.summary_graph == render_summary_graph(GRAPH)
        assert aids.brief_generator == "claude-opus-5-cc/effort_xhigh"

    def test_the_rule_9_opt_out_is_omitted(self, tmp_path):
        aids = self._resolve(tmp_path, CC_ITEM, [_brief(CC_ITEM, NO_SCAFFOLDING)],
                             [_graph_row(CC_ITEM["item_id"])])
        assert aids.brief_status == OMITTED and aids.reference_brief is None

    def test_no_brief_row_is_not_available(self, tmp_path):
        aids = self._resolve(tmp_path, CC_ITEM, [], [_graph_row(CC_ITEM["item_id"])])
        assert aids.brief_status == UNAVAILABLE
        assert aids.reference_brief == NOT_AVAILABLE

    def test_a_failed_or_missing_graph_is_not_available(self, tmp_path):
        failed = self._resolve(tmp_path, CC_ITEM, [_brief(CC_ITEM, BRIEF_TEXT)],
                               [{"item_id": CC_ITEM["item_id"], "failed": "no graph"}])
        missing = self._resolve(tmp_path, CC_ITEM, [_brief(CC_ITEM, BRIEF_TEXT)],
                                [_graph_row(TP_ITEM["item_id"])])
        for aids in (failed, missing):
            assert aids.graph_status == UNAVAILABLE
            assert aids.summary_graph == NOT_AVAILABLE

    def test_the_claim_note_is_never_used(self, tmp_path):
        aids = self._resolve(tmp_path, CC_ITEM,
                             [_brief(CC_ITEM, "SENTINEL-CLAIM-NOTE", kind=CLAIM_KIND)],
                             [_graph_row(CC_ITEM["item_id"])])
        assert aids.brief_status == UNAVAILABLE
        assert "SENTINEL" not in json.dumps(aids.__dict__)

    def test_loading_never_writes_either_store(self, tmp_path):
        graphs = _write_jsonl(tmp_path / "graphs_test.jsonl",
                              [_graph_row(CC_ITEM["item_id"])])
        briefs = _write_jsonl(tmp_path / "briefs_test.jsonl",
                              [_brief(CC_ITEM, BRIEF_TEXT).to_json()])
        before = (graphs.read_bytes(), briefs.read_bytes())
        reading_aids_for(CC_ITEM, brief_store=BriefStore(briefs).load(),
                         evidence_prompt_sha256=self.EV_SHA,
                         graph_store=SummaryGraphStore(graphs).load())
        assert (graphs.read_bytes(), briefs.read_bytes()) == before
        assert not any(hasattr(SummaryGraphStore, name)
                       for name in ("append", "write", "save", "add"))

    def test_a_drifted_rendering_is_refused_at_load(self, tmp_path):
        row = _graph_row(CC_ITEM["item_id"])
        row["graph_fp"] = "000000000000"
        with pytest.raises(ReadingAidsError, match="no longer reproduces"):
            SummaryGraphStore(_write_jsonl(tmp_path / "graphs_x.jsonl", [row])).load()

    def test_a_duplicated_item_is_refused(self, tmp_path):
        rows = [_graph_row(CC_ITEM["item_id"])] * 2
        with pytest.raises(ReadingAidsError, match="appears twice"):
            SummaryGraphStore(_write_jsonl(tmp_path / "graphs_x.jsonl", rows)).load()

    def test_the_gitignored_prefix_is_required(self, tmp_path):
        with pytest.raises(ReadingAidsError, match="graphs_"):
            SummaryGraphStore(tmp_path / "summary.jsonl")

    def test_a_missing_store_is_refused_never_created(self, tmp_path):
        with pytest.raises(ReadingAidsError, match="never generates"):
            SummaryGraphStore(tmp_path / "graphs_absent.jsonl").load()
        assert not (tmp_path / "graphs_absent.jsonl").exists()


# ======================================================================================
# 7. the fingerprint and the committed row
# ======================================================================================
class TestFingerprint:

    def test_omitted_and_not_available_differ(self):
        assert _aids(CC_ITEM, brief=None).fingerprint != _aids(
            CC_ITEM, brief=NOT_AVAILABLE).fingerprint

    def test_it_moves_with_either_aid_and_only_with_them(self):
        base = _aids(CC_ITEM)
        assert base.fingerprint == _aids(CC_ITEM).fingerprint
        assert base.fingerprint != _aids(CC_ITEM, brief=BRIEF_TEXT + "!").fingerprint
        assert base.fingerprint != _aids(CC_ITEM, graph="{}").fingerprint
        assert re.fullmatch(r"[0-9a-f]{12}", base.fingerprint)

    def test_the_row_extras_carry_no_text(self):
        extras = _aids(CC_ITEM).row_extras()
        assert set(extras) == {"aids_fingerprint", "aids_reference_brief",
                               "aids_summary_graph", "aids_reference_brief_chars",
                               "aids_summary_graph_chars"}
        blob = json.dumps(extras)
        assert BRIEF_TEXT not in blob and "gist" not in blob


# ======================================================================================
# 8. score_item — the check calls
# ======================================================================================
class _Stub:
    """Serves an extraction then batched check bodies (OpenRouter shape)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.spec = MODELS["nemotron"]

    def call(self, **kwargs):
        self.calls.append(kwargs)
        if "#extract" in kwargs["item_id"]:
            body = {"choices": [{"finish_reason": "stop",
                                 "message": {"content": THREE_TRIPLETS}}],
                    "provider": "Nvidia", "usage": {"completion_tokens": 40}}
        else:
            body = {"choices": [{"finish_reason": "tool_calls", "message": {
                "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": JOINT_LABEL_TOOL_NAME,
                    "arguments": json.dumps({"labels": ["Entailment"] * 3})}}]}}],
                "provider": "Nvidia", "usage": {"completion_tokens": 12}}

        class _Result:
            pass

        result = _Result()
        result.body, result.from_cache, result.item_id = body, False, kwargs["item_id"]
        return result

    def evict(self, **kwargs):
        return True

    def checks(self):
        return [c for c in self.calls if "#check" in c["item_id"]]

    def extracts(self):
        return [c for c in self.calls if "#extract" in c["item_id"]]


def _score(item: dict[str, Any], *, aids: ReadingAids | None) -> _Stub:
    client = _Stub()
    score_item(client, item=item, sub=get_model("nemotron").sub("reasoning_max"),
               prompts=load_refchecker_prompts("triplet"),
               config=RefCheckerConfig(joint=True, claim_context=True,
                                       reading_aids=aids is not None),
               aids=aids)
    return client


class TestScoreItem:

    def test_check_calls_carry_the_suffix_the_fingerprint_and_the_new_hash(self):
        aids = _aids(CC_ITEM)
        prompts = load_refchecker_prompts("triplet")
        checks = _score(CC_ITEM, aids=aids).checks()
        assert checks
        for call in checks:
            assert call["item_id"] == (f"{CC_ITEM['item_id']}#check:joint:0"
                                       f"@joint-context-aids#aids:{aids.fingerprint}")
            assert call["prompt_sha256"] == prompts.check_joint_context_aids_sha256
            content = call["messages"][0]["content"]
            assert BRIEF_TEXT in content and render_summary_graph(GRAPH) in content
            assert call["tool"] == joint_label_tool(3)            # tool unchanged

    def test_an_opted_out_brief_sends_no_brief_block(self):
        content = _score(CC_ITEM, aids=_aids(CC_ITEM, brief=None)).checks()[0][
            "messages"][0]["content"]
        assert "### Reference brief:" not in content

    def test_the_scored_unit_and_the_aggregation_do_not_move(self):
        client = _Stub()
        outcome = score_item(
            client, item=CC_ITEM, sub=get_model("nemotron").sub("reasoning_max"),
            prompts=load_refchecker_prompts("triplet"),
            config=RefCheckerConfig(joint=True, claim_context=True, reading_aids=True),
            aids=_aids(CC_ITEM))
        assert outcome.item_id == CC_ITEM["item_id"]
        assert outcome.pred_3class == "supported" and outcome.n_triplets == 3

    def test_an_aids_config_without_aids_is_refused(self):
        with pytest.raises(RefCheckerConfigError, match="were not supplied"):
            score_item(_Stub(), item=CC_ITEM,
                       sub=get_model("nemotron").sub("reasoning_max"),
                       prompts=load_refchecker_prompts("triplet"),
                       config=RefCheckerConfig(joint=True, claim_context=True,
                                               reading_aids=True))

    def test_aids_without_the_option_are_refused(self):
        with pytest.raises(RefCheckerConfigError, match="were supplied"):
            score_item(_Stub(), item=CC_ITEM,
                       sub=get_model("nemotron").sub("reasoning_max"),
                       prompts=load_refchecker_prompts("triplet"),
                       config=RefCheckerConfig(joint=True, claim_context=True),
                       aids=_aids(CC_ITEM))

    def test_another_items_aids_are_refused(self):
        with pytest.raises(RefCheckerConfigError, match="handed"):
            _score(CC_ITEM, aids=_aids(TP_ITEM))


# ======================================================================================
# 9. refusals — config and command line, before anything is read or called
# ======================================================================================
class TestRefusals:

    @pytest.mark.parametrize("joint, context", [(False, True), (True, False),
                                                (False, False)])
    def test_the_config_needs_joint_and_claim_context(self, joint, context):
        with pytest.raises(RefCheckerConfigError, match="requires --joint and"):
            RefCheckerConfig(joint=joint, claim_context=context, reading_aids=True)

    def test_the_suffix_composes_after_context(self):
        assert RefCheckerConfig(joint=True, claim_context=True,
                                reading_aids=True).cache_suffix() == "@joint-context-aids"

    BASE = ["--model", "claude-sonnet-5-cc", "--sub", "effort_high",
            "--items", "items/items_pilot.jsonl", "--pilot"]
    RC = ["--detector", "refchecker", "--claim-format", "triplet", "--joint",
          "--claim-context"]

    @pytest.mark.parametrize("extra, message", [
        (["--check-aids", "--briefs", "b", "--summary-graphs", "g"],
         "has no meaning under --detector 'direct'"),
        (RC + ["--check-aids", "--summary-graphs", "graphs_g.jsonl"],
         "missing --briefs"),
        (RC + ["--check-aids", "--briefs", "briefs_b.jsonl"],
         "missing --summary-graphs"),
        (RC + ["--check-aids"], "missing --briefs and --summary-graphs"),
        (["--detector", "refchecker", "--joint", "--check-aids", "--briefs", "b",
          "--summary-graphs", "g"], "requires --joint and --claim-context"),
        (RC + ["--summary-graphs", "graphs_g.jsonl"],
         "--summary-graphs is read only under --check-aids"),
        (RC + ["--briefs", "briefs_b.jsonl"],
         "--briefs was given with --detector refchecker but without --check-aids"),
    ])
    def test_run_aborts_before_reading_anything(self, capsys, monkeypatch, extra, message):
        from src import run as run_mod
        # the original pilot is refused as an older pilot unless named: named here, so the reading aids' own refusals are reached
        monkeypatch.setenv("ALLOW_PILOTS", "og")
        code = run_mod._main(self.BASE + extra)
        out = capsys.readouterr().out
        assert code == 1 and "ABORT" in out and message in out
        assert "hydrated" not in out and "items to run" not in out

    def test_the_help_names_the_option(self):
        from src import run as run_mod
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
            run_mod._main(["--help"])
        assert "--check-aids" in buffer.getvalue()
        assert "--summary-graphs" in buffer.getvalue()


# ======================================================================================
# 10. the CLI route — the long prompt goes on stdin, never on the command line
# ======================================================================================
def test_an_aids_check_prompt_never_reaches_the_command_line(monkeypatch):
    """WinError 206: Windows caps a command line at 32,767 characters. RefChecker's check
    turn has no system message, so `--system-prompt` is empty and the whole prompt —
    document, brief and graph — travels on stdin. Only the small label schema is argv."""
    from src.client_claude_cli import ClaudeCLIClient
    monkeypatch.setattr("src.client_claude_cli.shutil.which",
                        lambda name: rf"C:\fake\{name}.EXE")
    client = ClaudeCLIClient(cache_dir=Path("unused-cache"),
                             spec=get_model("claude-sonnet-5-cc"), min_interval_s=0.0)
    huge = "W" * 200_000
    messages = load_refchecker_prompts("triplet").render_check_joint_context_aids(
        evidence=huge, triplets=['("a", "b", "c")'] * 5, claim=CLAIM, query=QUERY,
        reference_brief=huge, summary_graph=huge)
    system_text, user_text = client._split_messages(messages, "")
    assert system_text == "" and huge in user_text
    argv = client.build_argv(system_text=system_text, effort="high",
                             schema=joint_label_tool(5)["function"]["parameters"])
    assert sum(len(a) + 1 for a in argv) < 2_000
    assert not any("W" * 100 in a for a in argv)


# ======================================================================================
# 11. against the real stores and items (dataset-backed)
# ======================================================================================
@pytest.mark.dataset
@pytest.mark.skipif(not (REAL_BRIEFS.exists() and REAL_GRAPHS.exists()),
                    reason="the gitignored stores are absent")
def test_the_real_stores_cover_the_pilot_as_condition_BR_saw_it():
    """Every pilot item resolves; each present brief is the one BR's committed row
    recorded (same evidence digest and length); no brief is missing; one graph is."""
    from src.hydrate import hydrate
    items = [json.loads(line) for line in
             (REPO / "items/items_pilot.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    br_rows = {}
    br_path = REPO / "results/predictions/predictions_20260901T181849Z_condBR_effort_high.jsonl"
    for line in br_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            br_rows[row["item_id"]] = row
    ev_sha = load_brief_prompts(EVIDENCE_KIND).prompt_sha256
    briefs, graphs = BriefStore(REAL_BRIEFS).load(), SummaryGraphStore(REAL_GRAPHS).load()
    statuses: dict[tuple[str, str], int] = {}
    for item in hydrate(items):
        aids = reading_aids_for(item, brief_store=briefs, evidence_prompt_sha256=ev_sha,
                                graph_store=graphs)
        br = br_rows[item["item_id"]]
        assert br["briefs_evidence_prompt_sha256"] == ev_sha
        assert br["briefs_evidence_sha256"] == store_key(evidence_input(item))
        if aids.brief_status == PRESENT:
            assert len(aids.reference_brief) == br["briefs_evidence_chars"]
        assert aids.brief_generator == "claude-opus-5-cc/effort_xhigh"
        key = (aids.brief_status, aids.graph_status)
        statuses[key] = statuses.get(key, 0) + 1
    assert sum(n for (b, _), n in statuses.items() if b == UNAVAILABLE) == 0
    assert sum(n for (_, g), n in statuses.items() if g == UNAVAILABLE) == 1
