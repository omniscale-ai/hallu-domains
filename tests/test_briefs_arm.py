"""Condition BR — the briefed arm.

Three groups, and the first is the one the whole design rests on:

1. **Mutual blindness.** The evidence generator cannot see the candidate and the claim
   generator cannot see the evidence. Proved three ways — the input types, the templates,
   and byte-identity of the rendered request across items differing only in the withheld
   field — because a promise in a docstring is not a guarantee.
2. **Inertness.** Every existing condition, every existing item file and every existing
   cache key means exactly what it meant before this arm existed.
3. **Plumbing.** The store, the dedup, the fingerprint and the block omission.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import pytest

from src.briefs import (
    BRIEF_CONDITION, BRIEF_KINDS, BRIEFS_PREFIX, BriefError, BriefRecord, BriefStore,
    BriefView, CLAIM_KIND, ClaimInput, EVIDENCE_KIND, EvidenceInput, brief_blocks,
    brief_fingerprint, brief_view, cache_item_id, claim_input, evidence_input,
    load_brief_prompts, score_cache_item_id, store_filename, store_key, unpaired_items,
)
from src.client import OpenRouterClient
from src.prompting import PromptError, available_conditions, build_user_message, \
    load_prompt_set
from src.paths import DETECTOR_BY_CONDITION, detector_folder

REPO = Path(__file__).resolve().parents[1]

#: Sentinels that cannot occur in ordinary text, so a substring check is decisive.
EV_SENTINEL = "ZQEVIDENCEONLYQZ"
CL_SENTINEL = "ZQCANDIDATEONLYQZ"
QU_SENTINEL = "ZQQUESTIONONLYQZ"


def _item(item_id: str = "climatecheck:test:claim0001:abs0000001", *,
          evidence: str = "some source text", candidate: str = "some claim",
          query: str | None = None, benchmark: str = "climatecheck") -> dict:
    return {
        "item_id": item_id, "benchmark": benchmark, "evidence": evidence,
        "candidate": candidate, "query": query, "cluster_id": "c", "strata": {},
        "gold_3class": "supported",
    }


# =================================================================================
# 1. Mutual blindness — the property the arm exists to have
# =================================================================================

class TestTheTwoGeneratorsCannotSeeEachOther:
    """If any of these fails, the arm measures the summariser, not the framing."""

    def test_the_evidence_input_has_no_field_for_the_candidate_or_the_query(self) -> None:
        """Mechanism one: the type. Not "unused" — absent."""
        assert {f.name for f in fields(EvidenceInput)} == {
            "item_id", "benchmark", "evidence"}

    def test_the_claim_input_has_no_field_for_the_evidence(self) -> None:
        assert {f.name for f in fields(ClaimInput)} == {
            "item_id", "benchmark", "candidate", "query"}

    def test_the_projections_drop_the_other_sides_text(self) -> None:
        item = _item(evidence=EV_SENTINEL, candidate=CL_SENTINEL, query=QU_SENTINEL)
        ev, cl = evidence_input(item), claim_input(item)
        assert EV_SENTINEL in ev.evidence
        assert CL_SENTINEL not in repr(ev) and QU_SENTINEL not in repr(ev)
        assert CL_SENTINEL in cl.candidate and QU_SENTINEL in (cl.query or "")
        assert EV_SENTINEL not in repr(cl)

    def test_the_evidence_prompt_is_byte_identical_across_different_candidates(
            self) -> None:
        """Mechanism three, and the strongest form: the request cannot differ."""
        prompts = load_brief_prompts(EVIDENCE_KIND)
        a = prompts.render(evidence_input(_item(evidence="E", candidate="one",
                                                query="q1")))
        b = prompts.render(evidence_input(_item(evidence="E", candidate="a completely "
                                                "different claim", query="q2")))
        assert a == b

    def test_the_claim_prompt_is_byte_identical_across_different_evidence(self) -> None:
        prompts = load_brief_prompts(CLAIM_KIND)
        a = prompts.render(claim_input(_item(evidence="E", candidate="C", query="Q")))
        b = prompts.render(claim_input(
            _item(evidence="a completely different source", candidate="C", query="Q")))
        assert a == b

    def test_no_sentinel_from_the_other_side_appears_in_either_rendered_request(
            self) -> None:
        item = _item(evidence=EV_SENTINEL, candidate=CL_SENTINEL, query=QU_SENTINEL,
                     benchmark="triviaplus")
        ev_msgs = load_brief_prompts(EVIDENCE_KIND).render(evidence_input(item))
        cl_msgs = load_brief_prompts(CLAIM_KIND).render(claim_input(item))
        ev_text = json.dumps(ev_msgs)
        cl_text = json.dumps(cl_msgs)
        assert EV_SENTINEL in ev_text
        assert CL_SENTINEL not in ev_text, "the candidate reached the evidence brief"
        assert QU_SENTINEL not in ev_text, "the query reached the evidence brief"
        assert CL_SENTINEL in cl_text and QU_SENTINEL in cl_text
        assert EV_SENTINEL not in cl_text, "the evidence reached the claim brief"

    def test_a_renderer_refuses_the_other_kinds_input(self) -> None:
        item = _item()
        with pytest.raises(BriefError, match="EvidenceInput"):
            load_brief_prompts(EVIDENCE_KIND).render(claim_input(item))
        with pytest.raises(BriefError, match="ClaimInput"):
            load_brief_prompts(CLAIM_KIND).render(evidence_input(item))

    def test_a_template_reaching_for_the_other_sides_text_is_refused_at_load(
            self, tmp_path: Path) -> None:
        """Mechanism two: a prompt edit cannot open the channel either."""
        for name in ("brief_evidence_system.txt", "brief_evidence_user.txt",
                     "brief_claim_system.txt", "brief_claim_user.txt"):
            (tmp_path / name).write_text(
                (REPO / "src" / "prompts" / name).read_text(encoding="utf-8"),
                encoding="utf-8")
        (tmp_path / "brief_evidence_user.txt").write_text(
            "SOURCE:\n{evidence}\n\nCANDIDATE:\n{candidate}\n", encoding="utf-8")
        with pytest.raises(BriefError, match="MUTUALLY BLIND"):
            load_brief_prompts(EVIDENCE_KIND, prompt_dir=tmp_path)

    def test_the_shipped_templates_satisfy_the_rule(self) -> None:
        """The two sides are not symmetric, and the asymmetry is the design.

        The evidence pass is refused the claim and the question — its own prompt says
        *"You will never see the claim, question, or answer"*. The claim pass is refused
        only the evidence: it is given the question, because a TRIVIA+ candidate is one
        sentence lifted from a longer response and a bare figure cannot be read without
        it. A question asserts nothing, so it cannot carry a verdict.
        """
        ev = load_brief_prompts(EVIDENCE_KIND)
        cl = load_brief_prompts(CLAIM_KIND)
        assert "{candidate}" not in ev.user_template and "{query}" not in ev.user_template
        assert "{evidence}" not in cl.user_template
        assert "{query}" in cl.user_template
        assert "{candidate}" not in ev.system and "{evidence}" not in cl.system

    def test_the_claim_note_still_cannot_see_the_evidence_given_a_question(self) -> None:
        """Handing the claim pass the question must not open the document channel."""
        prompts = load_brief_prompts(CLAIM_KIND)
        a = prompts.render(claim_input(_item(evidence=EV_SENTINEL, candidate="C",
                                             query="Q")))
        b = prompts.render(claim_input(_item(evidence="something else entirely",
                                             candidate="C", query="Q")))
        assert a == b
        assert EV_SENTINEL not in json.dumps(a)

    def test_the_question_block_is_omitted_when_there_is_no_question(self) -> None:
        """The QUERY-omission rule, one layer up: ClimateCheck items have no question."""
        prompts = load_brief_prompts(CLAIM_KIND)
        with_q = prompts.render(claim_input(_item(candidate="C", query="Q?")))
        without = prompts.render(claim_input(_item(candidate="C", query=None)))
        assert "<question>" in with_q[1]["content"]
        assert "<question>" not in without[1]["content"]
        assert "{query}" not in without[1]["content"]

    def test_the_brief_view_carries_no_label_and_no_metric(self) -> None:
        """Nothing to project out, because nothing of that kind is ever put in."""
        # the two `*_stored` flags say only whether a brief was found in the
        # store; they never reach the prompt (`brief_blocks` reads the texts alone)
        assert {f.name for f in fields(BriefView)} == {
            "item_id", "evidence_brief", "claim_brief",
            "evidence_sha256", "claim_sha256", "evidence_stored", "claim_stored"}


# =================================================================================
# 2. Inertness — everything that existed keeps meaning what it meant
# =================================================================================

class TestNothingThatExistedMoved:

    @pytest.mark.parametrize("condition,expected", [
        # Literal digests. These are what every committed run's manifest records and
        # what every cached response is addressed by; a change here orphans them.
        ("A", "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee"),
        ("AR", "4136a18ada0d0a43d84cf6888d2b1834df7c0bc26412d2eb61aa18e48da72c6f"),
        ("AC", "ea6085aace1be2f8232fa5703757eae1a26af40ed05dd4a1e9fa3af9f1870c44"),
    ])
    def test_existing_prompt_hashes_are_unchanged(self, condition, expected) -> None:
        assert load_prompt_set(condition).prompt_sha256 == expected

    def test_the_omit_blocks_parameter_changes_nothing_when_empty(self) -> None:
        """The default path is byte-for-byte the one that predates condition BR."""
        template = load_prompt_set("A").user_template
        for query in (None, "Q?"):
            without = build_user_message(template, evidence="E", candidate="C",
                                         query=query)
            with_default = build_user_message(template, evidence="E", candidate="C",
                                              query=query, omit_blocks=())
            assert without == with_default

    @pytest.mark.parametrize("condition", ["A", "AR", "AC"])
    def test_existing_conditions_render_unchanged(self, condition) -> None:
        prompts = load_prompt_set(condition)
        extra = ({"prior_verdict": "supported", "audit_record": "rec"}
                 if condition == "AC" else None)
        for query in (None, "Q?"):
            rendered = prompts.render(evidence="E", candidate="C", query=query,
                                      extra=extra)
            assert "BRIEF" not in rendered[1]["content"]
            assert rendered[1]["content"].startswith("SOURCE:\nE")

    def test_the_cache_key_default_is_unchanged(self, tmp_path: Path) -> None:
        """The cache key for a plain condition-A call, recomputed from first principles."""
        client = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        expected = hashlib.sha256("\x00".join([
            client.model, client.provider, "A", "direct", "i", "h",
        ]).encode("utf-8")).hexdigest()
        assert client.cache_key(item_id="i", prompt_condition="A",
                                sub_condition="direct", prompt_sha256="h") == expected

    @pytest.mark.parametrize("name", [
        "items_pilot.jsonl",
        "items_contamination_cc2025.jsonl",
        "items_contamination_cc2025_draw2.jsonl",
        "items_arm_scientific.jsonl",
        "items_arm_general.jsonl",
    ])
    def test_the_brief_machinery_is_inert_on_every_existing_item_file(
            self, name, tmp_path: Path) -> None:
        """The BR path is reached only by naming the condition and a store.

        Nothing about an item file can turn it on: there is no field in the item schema
        that selects it — unlike the matched-arm guards, which key on `strata.arm`, this one has
        no item-side trigger at all. Asserted here rather than argued.
        """
        path = REPO / "items" / name
        if not path.exists():
            pytest.skip(f"{name} absent")
        rows = [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows
        assert not any("brief" in json.dumps(r).lower() for r in rows), \
            "an item file carries a brief field; the item schema was changed"
        # And an empty store over that file leaves every item unpaired, so a BR run
        # against it would refuse rather than silently score a half-briefed set.
        store = BriefStore(tmp_path / "briefs_empty.jsonl").load()
        hydrated = [dict(r, evidence="E", candidate="C") for r in rows[:5]]
        assert len(unpaired_items(hydrated, store, evidence_prompt_sha256="a",
                                  claim_prompt_sha256="b")) == len(hydrated)

    def test_the_new_condition_did_not_displace_an_existing_one(self) -> None:
        # The set grows whenever a condition is added (UN, AL, AN, ARN, ACN and BRN came after BR).
        # Widening a closed set as conditions are added is the
        # intended maintenance; it is still exact equality, so it still fires on a
        # condition added silently.
        from src.prompting import LENIENT_CONDITION, LENIENT_LIST_CONDITION
        from src.unsure import UNSURE_CONDITION
        assert set(available_conditions()) == {
            "A", "AR", "AC", BRIEF_CONDITION, UNSURE_CONDITION, LENIENT_CONDITION,
            LENIENT_LIST_CONDITION, "ARN", "ACN", "BRN"}
        assert BRIEF_CONDITION == "BR" and BRIEF_CONDITION != "B"
        for condition, folder in (("A", "raw_llm"), ("RC", "llm_with_wrapper"),
                                  ("AR", "llm_with_rationale"),
                                  ("AC", "llm_with_critic")):
            assert DETECTOR_BY_CONDITION[condition] == folder

    def test_the_new_condition_has_its_own_detector_folder(self) -> None:
        assert detector_folder("20260831T000000Z_condBR_effort_high") == \
            "llm_with_briefs"


# =================================================================================
# 3. The prompt — condition BR's own rendering
# =================================================================================

class TestTheJudgementPrompt:

    def test_section_7_1s_load_bearing_clauses_survive_byte_for_byte(self) -> None:
        """The property an A-vs-BR comparison rests on.

        BR is not a prefix of A: the shipped prompt extends the "You will receive" list
        with the two new blocks (re-aligning its columns), and the user template puts
        each note beside the thing it describes rather than appending. What must not move
        is what is load-bearing in condition A's prompt — the three verdict definitions and the whole
        Guidance block — because a difference between A and BR would otherwise be
        attributable to having reworded the task.
        """
        a = load_prompt_set("A").system
        br = load_prompt_set(BRIEF_CONDITION).system
        verdicts = a[a.index("Choose exactly one"):a.index("Guidance:")]
        guidance = a[a.index("Guidance:"):].rstrip("\n")
        assert verdicts in br, "the three verdict definitions were reworded"
        assert guidance in br, "the Guidance block was reworded"
        assert br.startswith(a[:a.index("You will receive")])
        assert load_prompt_set(BRIEF_CONDITION).prompt_sha256 != \
            load_prompt_set("A").prompt_sha256

    def test_the_user_template_puts_each_note_beside_what_it_describes(self) -> None:
        template = load_prompt_set(BRIEF_CONDITION).user_template
        order = [b.split("\n", 1)[0] for b in template.split("\n\n")]
        assert order == ["SOURCE_BRIEF:", "SOURCE:", "QUERY:", "CLAIM_NOTE:",
                         "CANDIDATE:"]

    def test_both_notes_are_rendered_when_present(self) -> None:
        rendered = load_prompt_set(BRIEF_CONDITION).render(
            evidence="E", candidate="C", query="Q",
            extra={"source_brief": "SB", "claim_note": "CN"})[1]["content"]
        assert rendered == ("SOURCE_BRIEF:\nSB\n\nSOURCE:\nE\n\nQUERY:\nQ\n\n"
                            "CLAIM_NOTE:\nCN\n\nCANDIDATE:\nC\n")

    def test_a_missing_note_omits_its_block_rather_than_sending_an_empty_one(
            self) -> None:
        rendered = load_prompt_set(BRIEF_CONDITION).render(
            evidence="E", candidate="C", query=None,
            extra={"source_brief": "SB", "claim_note": ""})[1]["content"]
        assert "CLAIM_NOTE:" not in rendered
        assert "SOURCE_BRIEF:\nSB" in rendered

    def test_with_neither_note_only_section_7_1s_own_blocks_remain(self) -> None:
        """The notes are then the only difference in the user turn."""
        br = load_prompt_set(BRIEF_CONDITION)
        for query in (None, "Q?"):
            rendered = br.render(evidence="E", candidate="C", query=query,
                                 extra={"source_brief": "", "claim_note": ""}
                                 )[1]["content"]
            assert "BRIEF" not in rendered and "NOTE" not in rendered
            blocks = [b.split("\n", 1)[0] for b in rendered.split("\n\n")]
            assert blocks == (["SOURCE:", "CANDIDATE:"] if query is None
                              else ["SOURCE:", "QUERY:", "CANDIDATE:"])

    def test_the_query_block_is_still_omitted_when_there_is_no_query(self) -> None:
        rendered = load_prompt_set(BRIEF_CONDITION).render(
            evidence="E", candidate="C", query=None,
            extra={"source_brief": "SB", "claim_note": "CN"})[1]["content"]
        assert "QUERY:" not in rendered

    def test_an_omittable_block_missing_from_the_template_is_refused(self) -> None:
        with pytest.raises(PromptError, match="not in the user template"):
            build_user_message("SOURCE:\n{evidence}\n\nQUERY:\n{query}\n\n"
                               "CANDIDATE:\n{candidate}\n",
                               evidence="E", candidate="C", query="Q",
                               omit_blocks=("EVIDENCE BRIEF:",))

    def test_a_brief_cannot_override_one_of_section_71s_own_blocks(self) -> None:
        with pytest.raises(PromptError, match="would override"):
            load_prompt_set(BRIEF_CONDITION).render(
                evidence="E", candidate="C", query="Q",
                extra={"evidence": "hijacked", "source_brief": "SB",
                       "claim_note": "CN"})

    def test_the_judge_is_told_the_truth_about_what_each_note_saw(self) -> None:
        """The judge is handed a blindness guarantee; it has to be a true one.

        The claim pass is shown the QUERY, so a prompt still saying
        the note's writer "saw only the CANDIDATE" would be telling the judge something
        false about its own inputs.
        """
        system = load_prompt_set(BRIEF_CONDITION).system
        assert "saw only the CANDIDATE and the QUERY" in system
        assert "never saw the SOURCE" in system


# =================================================================================
# 4. Addressing — the store key, the cache key, the fingerprint
# =================================================================================

class TestAddressing:

    def test_the_store_key_is_a_digest_of_the_text_alone(self) -> None:
        a = evidence_input(_item(item_id="x:1", evidence="same"))
        b = evidence_input(_item(item_id="x:2", evidence="same"))
        assert store_key(a) == store_key(b), "identical texts must share one brief"
        c = evidence_input(_item(evidence="different"))
        assert store_key(a) != store_key(c)

    def test_the_claim_key_separates_one_sentence_asked_two_different_questions(
            self) -> None:
        a = claim_input(_item(candidate="C", query="Q1"))
        b = claim_input(_item(candidate="C", query="Q2"))
        assert store_key(a) != store_key(b)

    def test_the_generation_cache_id_composes_inside_item_id(self) -> None:
        assert cache_item_id("i", EVIDENCE_KIND) == "i#brief:evidence"
        assert cache_item_id("i", CLAIM_KIND) == "i#brief:claim"
        with pytest.raises(BriefError):
            cache_item_id("i", "nonsense")

    def test_the_judgement_cache_id_carries_the_brief_fingerprint(self) -> None:
        one = brief_fingerprint({"evidence_brief": "A", "claim_brief": "B"})
        two = brief_fingerprint({"evidence_brief": "A", "claim_brief": "CHANGED"})
        assert one != two
        assert len(one) == 12
        assert score_cache_item_id("i", one) == f"i#br:{one}"
        assert score_cache_item_id("i", one) != score_cache_item_id("i", two)

    def test_the_fingerprint_is_stable_across_key_order(self) -> None:
        assert brief_fingerprint({"claim_brief": "B", "evidence_brief": "A"}) == \
            brief_fingerprint({"evidence_brief": "A", "claim_brief": "B"})

    def test_the_store_filename_carries_items_model_and_arm(self) -> None:
        name = store_filename(Path("items/items_pilot.jsonl"), "claude-sonnet-5-cc",
                              "effort_high")
        assert name.startswith(BRIEFS_PREFIX) and name.endswith(".jsonl")
        assert "items_pilot" in name and "effort_high" in name


# =================================================================================
# 5. The store
# =================================================================================

class TestTheStore:

    def _record(self, kind=EVIDENCE_KIND, sha="a" * 64, prompt="p", brief="B"):
        return BriefRecord(kind=kind, source_sha256=sha, prompt_sha256=prompt,
                           brief=brief, source_chars=1, benchmark="climatecheck",
                           model_key="m", sub_condition="s", run_id="r",
                           example_item_id="i")

    def test_it_refuses_a_name_without_the_gitignored_prefix(self,
                                                             tmp_path: Path) -> None:
        with pytest.raises(BriefError, match="PREFIX"):
            BriefStore(tmp_path / "my_briefs.jsonl")

    def test_a_missing_file_is_an_empty_store_not_an_error(self,
                                                           tmp_path: Path) -> None:
        assert len(BriefStore(tmp_path / "briefs_x.jsonl").load()) == 0

    def test_round_trip_and_resume(self, tmp_path: Path) -> None:
        path = tmp_path / "briefs_x.jsonl"
        store = BriefStore(path).load()
        store.append(self._record())
        # A separate reader — the resume case — sees it.
        again = BriefStore(path).load()
        assert len(again) == 1
        src = evidence_input(_item(evidence="E"))
        assert again.get(src, EVIDENCE_KIND, "p") is None       # different text
        rec = again._rows[(EVIDENCE_KIND, "a" * 64, "p")]
        assert rec.brief == "B"

    def test_a_prompt_revision_does_not_serve_the_old_brief(self,
                                                            tmp_path: Path) -> None:
        """The address is (kind, text, prompt). Editing a prompt re-calls."""
        path = tmp_path / "briefs_x.jsonl"
        store = BriefStore(path).load()
        src = evidence_input(_item(evidence="E"))
        store.append(BriefRecord(
            kind=EVIDENCE_KIND, source_sha256=store_key(src), prompt_sha256="old",
            brief="B", source_chars=1, benchmark="climatecheck", model_key="m",
            sub_condition="s", run_id="r", example_item_id="i"))
        assert store.has(src, EVIDENCE_KIND, "old")
        assert not store.has(src, EVIDENCE_KIND, "new")

    def test_a_later_row_supersedes_an_earlier_one_at_the_same_address(
            self, tmp_path: Path) -> None:
        path = tmp_path / "briefs_x.jsonl"
        store = BriefStore(path).load()
        store.append(self._record(brief="first"))
        store.append(self._record(brief="second"))
        assert BriefStore(path).load()._rows[
            (EVIDENCE_KIND, "a" * 64, "p")].brief == "second"

    def test_reading_before_loading_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(BriefError, match="never loaded"):
            BriefStore(tmp_path / "briefs_x.jsonl").get(
                evidence_input(_item()), EVIDENCE_KIND, "p")


# =================================================================================
# 6. The view and the prediction row
# =================================================================================

class TestTheJudgementSide:

    def test_a_view_resolves_both_briefs_and_reports_coverage(self,
                                                              tmp_path: Path) -> None:
        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        item = _item(evidence="E", candidate="C")
        for kind, src, text in ((EVIDENCE_KIND, evidence_input(item), "EB"),
                                (CLAIM_KIND, claim_input(item), "CB")):
            store.append(BriefRecord(
                kind=kind, source_sha256=store_key(src), prompt_sha256="p",
                brief=text, source_chars=1, benchmark="climatecheck", model_key="m",
                sub_condition="s", run_id="r", example_item_id="i"))
        view = brief_view(item, store, evidence_prompt_sha256="p",
                          claim_prompt_sha256="p")
        assert view.n_present == 2
        assert brief_blocks(view) == {"source_brief": "EB", "claim_note": "CB"}
        assert unpaired_items([item], store, evidence_prompt_sha256="p",
                              claim_prompt_sha256="p") == []

    def test_a_half_briefed_item_is_reported_unpaired(self, tmp_path: Path) -> None:
        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        item = _item(evidence="E", candidate="C")
        src = evidence_input(item)
        store.append(BriefRecord(
            kind=EVIDENCE_KIND, source_sha256=store_key(src), prompt_sha256="p",
            brief="EB", source_chars=1, benchmark="climatecheck", model_key="m",
            sub_condition="s", run_id="r", example_item_id="i"))
        view = brief_view(item, store, evidence_prompt_sha256="p",
                          claim_prompt_sha256="p")
        assert view.n_present == 1 and view.claim_brief == ""
        assert unpaired_items([item], store, evidence_prompt_sha256="p",
                              claim_prompt_sha256="p") == [item["item_id"]]

    def test_a_brief_stored_empty_is_shown_absent_and_is_not_missing(self,
                                                                     tmp_path: Path) -> None:
        """A claim note the model refused on every re-ask is stored empty (this happened on one
        CovidQA statement). The judge runs without its block; only a brief that was never
        written stops the run."""
        from src.briefs import prediction_extras

        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        item = _item(evidence="E", candidate="C")
        for kind, src, text in ((EVIDENCE_KIND, evidence_input(item), "EB"),
                                (CLAIM_KIND, claim_input(item), "")):
            store.append(BriefRecord(
                kind=kind, source_sha256=store_key(src), prompt_sha256="p",
                brief=text, source_chars=1, benchmark="triviaplus", model_key="m",
                sub_condition="s", run_id="r", example_item_id="i"))
        view = brief_view(item, store, evidence_prompt_sha256="p",
                          claim_prompt_sha256="p")
        assert view.n_present == 1 and view.n_stored == 2
        assert view.empty_kinds == [CLAIM_KIND]
        assert brief_blocks(view) == {"source_brief": "EB", "claim_note": ""}
        assert unpaired_items([item], store, evidence_prompt_sha256="p",
                              claim_prompt_sha256="p") == []
        row = prediction_extras(view, store_path="results/briefs/briefs_x.jsonl",
                                evidence_prompt_sha256="p", claim_prompt_sha256="p")
        assert row["briefs_empty"] == [CLAIM_KIND] and row["briefs_n_present"] == 1

    def test_a_row_with_both_briefs_carries_no_empty_marker(self) -> None:
        from src.briefs import prediction_extras

        view = BriefView(item_id="i", evidence_brief="EB", claim_brief="CB",
                         evidence_sha256="a" * 64, claim_sha256="b" * 64,
                         evidence_stored=True, claim_stored=True)
        row = prediction_extras(view, store_path="results/briefs/briefs_x.jsonl",
                                evidence_prompt_sha256="e", claim_prompt_sha256="c")
        assert "briefs_empty" not in row

    def test_the_prediction_row_carries_no_brief_text(self) -> None:
        """Counts, hashes and a path — so the committed output needs no sidecar."""
        from src.briefs import prediction_extras

        view = BriefView(item_id="i", evidence_brief="EB" * 50, claim_brief="CB" * 50,
                         evidence_sha256="a" * 64, claim_sha256="b" * 64)
        row = prediction_extras(view, store_path="results/briefs/briefs_x.jsonl",
                                evidence_prompt_sha256="e", claim_prompt_sha256="c")
        blob = json.dumps(row)
        assert "EB" * 50 not in blob and "CB" * 50 not in blob
        assert row["briefs_evidence_chars"] == 100
        assert row["briefs_n_present"] == 2


# =================================================================================
# 7. Deduplication — the plan
# =================================================================================

class TestThePlanDeduplicates:

    def test_identical_texts_make_one_call(self, tmp_path: Path) -> None:
        from src.generate_briefs import plan_for

        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        prompts = {k: load_brief_prompts(k) for k in BRIEF_KINDS}
        items = [
            _item("cc:1", evidence="SAME", candidate="claim A"),
            _item("cc:2", evidence="SAME", candidate="claim B"),
            _item("cc:3", evidence="OTHER", candidate="claim A"),
        ]
        plan = plan_for(items, store, prompts)
        by_kind = plan.by_kind()
        assert len(by_kind[EVIDENCE_KIND]) == 2      # SAME, OTHER
        assert len(by_kind[CLAIM_KIND]) == 2         # claim A, claim B
        assert plan.n_calls == 4                     # not 6

    def test_a_brief_already_in_the_store_is_not_re_called(self,
                                                           tmp_path: Path) -> None:
        from src.generate_briefs import plan_for

        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        prompts = {k: load_brief_prompts(k) for k in BRIEF_KINDS}
        item = _item("cc:1", evidence="E", candidate="C")
        src = evidence_input(item)
        store.append(BriefRecord(
            kind=EVIDENCE_KIND, source_sha256=store_key(src),
            prompt_sha256=prompts[EVIDENCE_KIND].prompt_sha256, brief="EB",
            source_chars=1, benchmark="climatecheck", model_key="m",
            sub_condition="s", run_id="r", example_item_id="cc:1"))
        plan = plan_for([item], store, prompts)
        assert plan.already[EVIDENCE_KIND] == 1
        assert plan.n_calls == 1                     # the claim brief only

    def test_a_stored_text_shared_by_several_items_is_not_re_called(
            self, tmp_path: Path) -> None:
        """A stored text's second item must not revive it. If the "covered" marker
        (n_items 0) were incremented back to 1, every resume would plan the text again,
        serve it from the cache and append it to the store once more (a CAP paper shared
        by several answers is such a text)."""
        from src.generate_briefs import plan_for

        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        prompts = {k: load_brief_prompts(k) for k in BRIEF_KINDS}
        items = [_item("cap:1", evidence="PAPER", candidate="answer A"),
                 _item("cap:2", evidence="PAPER", candidate="answer B"),
                 _item("cap:3", evidence="PAPER", candidate="answer C")]
        store.append(BriefRecord(
            kind=EVIDENCE_KIND, source_sha256=store_key(evidence_input(items[0])),
            prompt_sha256=prompts[EVIDENCE_KIND].prompt_sha256, brief="EB",
            source_chars=5, benchmark="cap", model_key="m",
            sub_condition="s", run_id="r", example_item_id="cap:1"))
        plan = plan_for(items, store, prompts)
        assert plan.by_kind()[EVIDENCE_KIND] == []
        assert plan.already[EVIDENCE_KIND] == 1
        assert plan.n_calls == 3                     # the three claim notes only

    def test_the_example_item_id_is_the_lowest_so_a_rebuild_is_stable(
            self, tmp_path: Path) -> None:
        from src.generate_briefs import plan_for

        store = BriefStore(tmp_path / "briefs_x.jsonl").load()
        prompts = {k: load_brief_prompts(k) for k in BRIEF_KINDS}
        items = [_item("cc:9", evidence="SAME"), _item("cc:1", evidence="SAME")]
        unit = next(u for u in plan_for(items, store, prompts).units
                    if u.kind == EVIDENCE_KIND)
        assert unit.example_item_id == "cc:1"


class TestNoScaffoldingNeeded:
    """Both shipped prompts offer this escape, and the claim prompt calls it *"the
    common case"*. It is a decision, not a dropped response."""

    @pytest.mark.parametrize("text", [
        "NO SCAFFOLDING NEEDED", "  NO SCAFFOLDING NEEDED  ",
        "No scaffolding needed.", "NO SCAFFOLDING NEEDED.",
    ])
    def test_it_is_recognised(self, text) -> None:
        from src.briefs import is_no_scaffolding

        assert is_no_scaffolding(text)

    @pytest.mark.parametrize("text", [
        "", "1. Document type and scope\nThis is a research abstract.",
        "No source document was provided.",
    ])
    def test_it_does_not_fire_on_anything_else(self, text) -> None:
        from src.briefs import is_no_scaffolding

        assert not is_no_scaffolding(text)

    def test_it_renders_as_an_ABSENT_block_not_as_the_sentinel(self) -> None:
        """The judge's prompt says both notes "May be absent"; this is what that means.

        Showing the sentinel would spend tokens on a heading under which the note's writer said
        there is nothing worth saying, and would invite the judge to read meaning into
        it — which its own prompt forbids ("Never infer anything from what a note omits").
        """
        from src.briefs import NO_SCAFFOLDING

        view = BriefView(item_id="i", evidence_brief=NO_SCAFFOLDING,
                         claim_brief="a real note", evidence_sha256="a" * 64,
                         claim_sha256="b" * 64)
        blocks = brief_blocks(view)
        assert blocks["source_brief"] == ""
        assert blocks["claim_note"] == "a real note"
        rendered = load_prompt_set(BRIEF_CONDITION).render(
            evidence="E", candidate="C", query=None, extra=blocks)[1]["content"]
        assert "SOURCE_BRIEF:" not in rendered
        assert NO_SCAFFOLDING not in rendered

    def test_it_is_never_retried_as_an_empty_response(self) -> None:
        """It is 21 characters. The empty-response floor would re-roll every one.

        Same rule RefChecker applies to `Abstain`: re-calling until the model says
        something else is fishing for a different answer, not recovering a lost one.
        """
        from src.briefs import NO_SCAFFOLDING, is_no_scaffolding
        from src.generate_briefs import _MIN_BRIEF_CHARS

        assert len(NO_SCAFFOLDING) < _MIN_BRIEF_CHARS
        assert is_no_scaffolding(NO_SCAFFOLDING)


# =================================================================================
# 9. The denial measurement — reported, never acted on
# =================================================================================

class TestTheDenialHeuristic:
    """3 of the first slice's 10 evidence briefs opened by denying they were given
    a source, and the pattern separated perfectly on source length. It is a
    prompt-wording problem and the wording is later work, so this counts and nothing
    else — a retry would be re-rolling for a different answer (RefChecker's `Abstain` rule).
    """

    @pytest.mark.parametrize("opening", [
        "No SOURCE document was provided - only a placeholder prompt template.",
        "It appears no SOURCE document was actually provided in your message",
        "There is no document content above the \"SOURCE:\" heading for me to analyze.",
        "No question was supplied alongside this statement",
    ])
    def test_it_recognises_the_openings_actually_observed(self, opening) -> None:
        from src.generate_briefs import looks_like_a_denial

        assert looks_like_a_denial(opening)

    @pytest.mark.parametrize("opening", [
        "This SOURCE is a brief statistical compilation presenting commuting data.",
        "The statement makes several distinct assertions.",
        "",
        "The source does not elaborate on its methodology.",
    ])
    def test_it_does_not_fire_on_a_real_brief(self, opening) -> None:
        from src.generate_briefs import looks_like_a_denial

        assert not looks_like_a_denial(opening)
