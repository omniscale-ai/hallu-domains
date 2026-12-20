"""The claim-context check variant.

The variant gives every check call the item's whole ``candidate`` — the text its
triplets were extracted from — and, on TRIVIA+, the item's ``query``. It exists to be
compared **row for row** against the committed joint(5) runs, so almost every test here
guards the comparison rather than the feature:

1. **Extraction must be re-served from cache**, so both arms judge the identical
   triplets. This endpoint is not deterministic at temperature 0 — one item gave 5
   triplets sequentially and 4 under joint — so a re-extraction would change
   *what was judged* and the comparison would confound the prompt change with extraction
   noise.
2. **No existing key may move.** The literal stage hashes already pinned elsewhere are
   re-pinned here, and the composed keys of real committed responses are re-derived
   against the live cache when one is present.
3. **The two halves do not change by the same amount.** TRIVIA+ gains the context
   block *and* the question; ClimateCheck (``query`` is ``None`` on every row) gains the
   context block alone.

**No benchmark source text appears in this file.** Every string is invented, which is
what lets it be committed under either licence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.client import OpenRouterClient
from src.models import MODELS, get_model
from src.parse import REFCHECKER_LABEL
from src.prompting import (
    PROMPT_DIR, PromptError, RefCheckerPromptSet, load_refchecker_prompts,
)
from src.refchecker import (
    JOINT_LABEL_TOOL_NAME, RefCheckerConfig, RefCheckerConfigError, score_item,
)

CONTEXT = "Invented candidate text. It says one thing, and then it says another."
EVIDENCE = "Invented reference passage that mentions neither of those things."
QUERY = "Who invented the invented thing?"

CC_ITEM: dict[str, Any] = {
    "item_id": "climatecheck:test:claim0142:abs0000871",
    "benchmark": "climatecheck", "cluster_id": "climatecheck:claim0142.0",
    "gold_3class": "contradicted", "candidate": CONTEXT,
    "evidence": EVIDENCE, "query": None,
}
TP_ITEM: dict[str, Any] = {**CC_ITEM,
                           "item_id": "triviaplus:test:resp0001:sent00",
                           "benchmark": "triviaplus",
                           "cluster_id": "triviaplus:resp0001", "query": QUERY}

THREE_TRIPLETS = "\n".join(f'("s{n}", "p{n}", "o{n}")' for n in range(3))


# ======================================================================================
# 1. the prompt files themselves
# ======================================================================================
class TestThePromptFiles:
    """Each new file is its vendored parent with one stated edit map applied.

    The derivation is **re-run here, line for line**, rather than asserted in prose,
    so "these edits and nothing else" is a checked property. The batched prompt's
    generator lived in a scratch folder and no longer exists; a test cannot go missing the same way.

    **The edit renames the unit being judged.** Upstream calls the
    triplet "the claim", which stops working once the real claim is in the same prompt.
    In these four files the **fact triplet** is checked and the **claim** is the
    candidate supplied as context — and neither word is ever used for the other.
    """

    #: Lines shared by all four files, ``vendored -> ours``.
    SHARED = {
        "If the claim is supported by ANY passage in the reference, answer "
        "'Entailment'. ":
            "If the fact triplet is supported by ANY passage in the reference, answer "
            "'Entailment'. ",
        "If NO passage in the reference entail the claim, and the claim is contradicted "
        "with some passage in the reference, answer 'Contradiction'.":
            "If NO passage in the reference entail the fact triplet, and the fact "
            "triplet is contradicted with some passage in the reference, answer "
            "'Contradiction'.",
        "If NO passage entail or contradict with claim, or DOES NOT contain information "
        "to verify the claim, answer 'Neutral'. ":
            "If NO passage entail or contradict with the fact triplet, or DOES NOT "
            "contain information to verify the fact triplet, answer 'Neutral'. ",
        "Please DO NOT use your own knowledge for the judgement, just compare the "
        "reference and the claim to get the answer.":
            "Please DO NOT use your own knowledge for the judgement, just compare the "
            "reference and the fact triplet (read in the context of the claim) to get "
            "the answer.",
    }
    #: The two opening lines, which differ per parent.
    OPENING = {
        "I have a claim that made by a language model, please help me for checking "
        "whether the claim can be entailed according to the provided reference. ":
            "I have a fact triplet extracted from a claim that made by a language "
            "model, please help me for checking whether the fact triplet can be "
            "entailed according to the provided reference. ",
        "I have a claim that made by a language model to a question, please help me for "
        "checking whether the claim can be entailed according to the provided reference "
        "which is related to the question. ":
            "I have a fact triplet extracted from a claim that made by a language model "
            "to a question, please help me for checking whether the fact triplet can be "
            "entailed according to the provided reference which is related to the "
            "question. ",
        "I have a list of claims that made by a language model, please help me for "
        "checking whether the claims can be entailed according to the provided "
        "reference. ":
            "I have a list of fact triplets extracted from a claim that made by a "
            "language model, please help me for checking whether the fact triplets can "
            "be entailed according to the provided reference. ",
        "The reference is a list of passages, and the claim is represented as a triplet "
        'formatted with ("subject", "predicate", "object").':
            "The reference is a list of passages, and the fact triplet is formatted "
            'with ("subject", "predicate", "object").',
        "The reference is a list of passages, and each of the claims is represented as "
        'a triplet formatted with ("subject", "predicate", "object").':
            "The reference is a list of passages, and each of the fact triplets is "
            'formatted with ("subject", "predicate", "object").',
    }
    #: The ``_Q`` variants name the question as context too — it is
    #: there to interpret the triplet, never to be judged. The question-free files must
    #: not say it: ClimateCheck has no question block, so a prompt referring to one would
    #: point at nothing. Same file-per-variant discipline upstream uses for `_Q`.
    SEQ_SENTENCE = (
        "The fact triplet was extracted from the claim, which is provided below. Use "
        "the claim ONLY to interpret what the fact triplet means, for example to "
        "resolve a pronoun, an abbreviation or an implicit subject inside the triplet. "
        "Judge ONLY the fact triplet itself, not the rest of the claim.")
    SEQ_SENTENCE_Q = SEQ_SENTENCE.replace(
        "Use the claim ONLY", "Use the claim and the question ONLY")
    JOINT_SENTENCE = (
        "The fact triplets were all extracted from the claim, which is provided below. "
        "Use the claim ONLY to interpret what each fact triplet means, for example to "
        "resolve a pronoun, an abbreviation or an implicit subject inside the triplet. "
        "Judge ONLY the fact triplets themselves, not the rest of the claim.")
    JOINT_SENTENCE_Q = JOINT_SENTENCE.replace(
        "Use the claim ONLY", "Use the claim and the question ONLY")
    Q_CLAUSE = [
        ("a list of fact triplets extracted from a claim that made by a language model,",
         "a list of fact triplets extracted from a claim that made by a language model "
         "to a question,"),
        ("according to the provided reference. ",
         "according to the provided reference which is related to the question. "),
    ]

    @staticmethod
    def _lines(name: str) -> list[str]:
        return (PROMPT_DIR / name).read_text(encoding="utf-8").split("\n")

    @classmethod
    def _derive(cls, parent: str, *, sentence: str, header: tuple[str, str],
                placeholder: tuple[str, str], claim_placeholder: str,
                add_question: bool = False) -> list[str]:
        lines = [cls.OPENING.get(line, cls.SHARED.get(line, line))
                 for line in cls._lines(parent)]
        lines = lines[:2] + [sentence] + lines[2:]
        lines[lines.index(header[0])] = header[1]
        lines[lines.index(placeholder[0])] = placeholder[1]
        index = lines.index(header[1])
        lines = lines[:index] + ["### Claim:", claim_placeholder, ""] + lines[index:]
        if add_question:
            for old, new in cls.Q_CLAUSE:
                lines[0] = lines[0].replace(old, new)
            anchor = cls.SHARED["Please DO NOT use your own knowledge for the "
                                "judgement, just compare the reference and the claim to "
                                "get the answer."]
            index = lines.index(anchor)
            lines = (lines[:index + 1] + ["", "### Question:", "[QUESTION]"]
                     + lines[index + 1:])
        return lines

    def test_the_sequential_context_prompt_is_its_parent_plus_the_edit_map(self):
        assert self._lines("refchecker_check_triplet_context.txt") == self._derive(
            "refchecker_check_triplet.txt", sentence=self.SEQ_SENTENCE,
            header=("### Claim:", "### Fact triplet:"),
            placeholder=("{claim}", "{triplet}"), claim_placeholder="{claim}")

    def test_the_sequential_context_q_prompt_is_its_parent_plus_the_edit_map(self):
        assert self._lines("refchecker_check_triplet_context_q.txt") == self._derive(
            "refchecker_check_triplet_q.txt", sentence=self.SEQ_SENTENCE_Q,
            header=("### Claim:", "### Fact triplet:"),
            placeholder=("{claim}", "{triplet}"), claim_placeholder="{claim}")

    def test_the_joint_context_prompt_is_its_parent_plus_the_edit_map(self):
        assert self._lines("refchecker_check_triplet_joint_context.txt") == self._derive(
            "refchecker_check_triplet_joint.txt", sentence=self.JOINT_SENTENCE,
            header=("### Claims:", "### Fact triplets:"),
            placeholder=("[CLAIMS]", "[FACT_TRIPLETS]"), claim_placeholder="[CLAIM]")

    def test_the_joint_context_q_prompt_re_applies_the_authors_own_question_edit(self):
        """Reconstructed, not vendored.

        Upstream's ``JOINT_CHECKING_PROMPT_Q`` was never copied into this repo — only
        the version with the question removed was vendored — so the question wording
        here is that removal run backwards, read off the authors' own
        ``LLM_CHECKING_PROMPT`` -> ``LLM_CHECKING_PROMPT_Q`` pair.
        """
        assert self._lines(
            "refchecker_check_triplet_joint_context_q.txt") == self._derive(
            "refchecker_check_triplet_joint.txt", sentence=self.JOINT_SENTENCE_Q,
            header=("### Claims:", "### Fact triplets:"),
            placeholder=("[CLAIMS]", "[FACT_TRIPLETS]"), claim_placeholder="[CLAIM]",
            add_question=True)

    @pytest.mark.parametrize("name", [
        "refchecker_check_triplet_context.txt",
        "refchecker_check_triplet_context_q.txt",
        "refchecker_check_triplet_joint_context.txt",
        "refchecker_check_triplet_joint_context_q.txt",
    ])
    def test_a_fact_triplet_is_NEVER_called_a_claim(self, name):
        """The reason these four files diverge from upstream.

        Every surviving use of "claim" must refer to the candidate text, so no sentence
        may pair "claim" with the verbs that belong to the thing being judged, and the
        two block headers must be the ones this variant defines.
        """
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        assert "### Claim:" in text
        assert ("### Fact triplet:" in text) or ("### Fact triplets:" in text)
        assert "### Claims:" not in text and "### Context:" not in text
        for banned in ("the claim is supported", "entail the claim", "verify the claim",
                       "the claim can be entailed", "the claims can be entailed",
                       "contradict with claim", "compare the reference and the claim ",
                       "the claim is represented as a triplet",
                       "each of the claims is represented"):
            assert banned not in text, f"{name} still calls the triplet a claim: {banned}"

    @pytest.mark.parametrize("name, has_question", [
        ("refchecker_check_triplet_context.txt", False),
        ("refchecker_check_triplet_context_q.txt", True),
        ("refchecker_check_triplet_joint_context.txt", False),
        ("refchecker_check_triplet_joint_context_q.txt", True),
    ])
    def test_the_question_is_named_as_context_exactly_where_one_exists(
            self, name, has_question):
        """The question interprets the triplet, it is not judged.

        And the question-free files must not mention it. ClimateCheck's ``query`` is
        ``None`` on every row, so there is no ``### Question:`` block there — a sentence
        pointing at one would be an instruction about something absent, the same defect
        the "omit the QUERY block entirely" rule exists to prevent.
        """
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        assert ("Use the claim and the question ONLY" in text) is has_question
        assert ("### Question:" in text) is has_question
        if not has_question:
            assert "question" not in text.lower()

    @pytest.mark.parametrize("name", [
        "refchecker_check_triplet.txt", "refchecker_check_triplet_q.txt",
        "refchecker_check_triplet_joint.txt",
    ])
    def test_the_parents_keep_upstreams_vocabulary_untouched(self, name):
        """The rename belongs to this variant alone. Touching a parent would move the running arm's
        cache keys — 1,227 committed check responses hang off them."""
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        assert "fact triplet" not in text
        assert "### Claim:" in text or "### Claims:" in text

    @pytest.mark.parametrize("name", [
        "refchecker_check_triplet_context.txt",
        "refchecker_check_triplet_context_q.txt",
        "refchecker_check_triplet_joint_context.txt",
        "refchecker_check_triplet_joint_context_q.txt",
    ])
    def test_the_new_files_are_ascii_and_lf_only(self, name):
        """The vendored parents are pure ASCII; ours stay that way so a diff is a diff."""
        raw = (PROMPT_DIR / name).read_bytes()
        assert raw.isascii() and b"\r" not in raw

    def test_every_file_the_notice_pins_still_hashes_to_what_it_records(self):
        """The notice's tables are the licence claim, and there are two of them.

        The **vendored** table (five columns) is the byte-verbatim reproduction claim and
        must still hold all six upstream files. The **ours** table (four columns) holds
        the batched prompt, this variant's four and the reading-aids variant's two, which are derivative works of
        those and make no verbatim claim. Adding files must not have disturbed the first
        table.
        """
        notice = (PROMPT_DIR / "REFCHECKER_NOTICE.md").read_text(encoding="utf-8")
        vendored, ours = 0, 0
        for line in notice.splitlines():
            if not line.startswith("| `refchecker_"):
                continue
            cells = [cell.strip().strip("`") for cell in line.split("|")[1:-1]]
            name, expected = cells[0], cells[-1]
            digest = hashlib.sha256(
                (PROMPT_DIR / name).read_bytes()).hexdigest()[:len(expected)]
            assert digest == expected, f"{name} drifted from the notice"
            if len(cells) == 5:
                vendored += 1
            else:
                ours += 1
        assert vendored == 6, "the notice must still pin all six VENDORED files"
        assert ours == 7, ("the batched prompt, the four claim-context prompts and the two reading-aid "
                           "prompts are ours, not upstream's")


# ======================================================================================
# 2. nothing that exists today may move
# ======================================================================================
class TestTheExistingArmsAreUntouched:

    def test_the_sequential_stage_hash_is_unchanged(self):
        """The literal already pinned by test_refchecker_joint.py — 97 cached calls."""
        assert load_refchecker_prompts("triplet").check_sha256 == (
            "78af0a46aac55abb3dbb2ca3fcc6b3ba848bc0942b4d103297a7502d23b395dd")

    def test_the_joint_stage_hash_is_unchanged(self):
        """1,227 cached check responses across the committed joint(5) runs."""
        assert load_refchecker_prompts("triplet").check_joint_sha256 == (
            "2264e4096491aeb718c8df88c3eff193ce1ea1dcf6f8d6330f44db5c177a7586")

    def test_the_joint_manifest_composite_is_unchanged(self):
        """The value recorded in all four committed condRC joint manifests."""
        assert load_refchecker_prompts("triplet").prompt_sha256_joint == (
            "3d75031fd0f8eb524f1f2459b03cc96220d81fb22229cf0005647daab07d1f0d")

    def test_the_extraction_stage_hash_is_unchanged(self):
        """The load-bearing one: the context arm re-serves these very responses."""
        assert load_refchecker_prompts("triplet").extract_sha256 == (
            "3a35434f1e484b61861e1f8be65d6a091f441d8c24708cbb0006c4a1c8e85ed5")

    def test_the_default_config_is_off_and_suffixes_nothing(self):
        config = RefCheckerConfig()
        assert config.claim_context is False
        assert config.cache_suffix() == "" and config.extract_cache_suffix() == ""

    def test_todays_joint_arm_still_suffixes_exactly_at_joint(self):
        assert RefCheckerConfig(joint=True).cache_suffix() == "@joint"

    def test_the_new_stage_hashes_differ_from_every_existing_one(self):
        prompts = load_refchecker_prompts("triplet")
        existing = {prompts.extract_sha256, prompts.check_sha256,
                    prompts.check_joint_sha256, prompts.prompt_sha256,
                    prompts.prompt_sha256_joint}
        for new in (prompts.check_context_sha256, prompts.check_joint_context_sha256,
                    prompts.prompt_sha256_context, prompts.prompt_sha256_joint_context):
            assert new not in existing


# ======================================================================================
# 3. the cache suffix — check keys only, never extract keys
# ======================================================================================
class TestTheCacheSuffix:

    def test_the_suffix_appears_on_check_keys(self):
        assert RefCheckerConfig(claim_context=True).cache_suffix() == "@context"
        assert RefCheckerConfig(joint=True,
                                claim_context=True).cache_suffix() == "@joint-context"

    def test_the_suffix_NEVER_appears_on_extract_keys(self):
        """The single most load-bearing assertion in this file."""
        for config in (RefCheckerConfig(claim_context=True),
                       RefCheckerConfig(joint=True, claim_context=True)):
            assert config.extract_cache_suffix() == ""
            assert "context" not in config.extract_cache_suffix()

    def test_a_context_run_and_a_today_run_share_one_extraction_key(self):
        """So both arms judge the identical triplets, not two similar sets."""
        today = RefCheckerConfig(joint=True)
        context = RefCheckerConfig(joint=True, claim_context=True)
        assert today.extract_cache_suffix() == context.extract_cache_suffix()

    def test_the_context_suffix_composes_after_the_joint_one(self):
        """``@joint`` -> ``@joint-context``, so every key today's runs wrote keeps its
        address and only the new arm gets a new one."""
        assert RefCheckerConfig(joint=True, claim_context=True).cache_suffix(
        ).startswith(RefCheckerConfig(joint=True).cache_suffix())


# ======================================================================================
# 4. rendering — the context reaches the prompt, the question only where one exists
# ======================================================================================
class TestRendering:
    """``triplet``/``triplets`` is what gets judged; ``claim`` is the context.

    The keyword names are the vocabulary, not decoration — passing the candidate as
    ``claim=`` and the fact as ``triplet=`` is what stops the two being read past each
    other at the call site.
    """

    TRIPLET = '("a", "b", "c")'

    @pytest.fixture
    def prompts(self) -> RefCheckerPromptSet:
        return load_refchecker_prompts("triplet")

    def test_climatecheck_renders_no_question_block(self, prompts):
        text = prompts.render_check_joint_context(
            evidence=EVIDENCE, triplets=[self.TRIPLET], claim=CONTEXT,
            query=None)[0]["content"]
        assert "### Question:" not in text and "[QUESTION]" not in text
        assert CONTEXT in text and EVIDENCE in text

    def test_triviaplus_renders_the_question_block(self, prompts):
        text = prompts.render_check_joint_context(
            evidence=EVIDENCE, triplets=[self.TRIPLET], claim=CONTEXT,
            query=QUERY)[0]["content"]
        assert "### Question:" in text and QUERY in text
        assert CONTEXT in text

    def test_the_sequential_variant_follows_the_same_question_rule(self, prompts):
        without = prompts.render_check_context(
            evidence=EVIDENCE, triplet=self.TRIPLET, claim=CONTEXT,
            query=None)[0]["content"]
        with_query = prompts.render_check_context(
            evidence=EVIDENCE, triplet=self.TRIPLET, claim=CONTEXT,
            query=QUERY)[0]["content"]
        assert "### Question:" not in without and CONTEXT in without
        assert "### Question:" in with_query and QUERY in with_query
        assert CONTEXT in with_query

    def test_no_placeholder_survives_rendering(self, prompts):
        for text in (
            prompts.render_check_joint_context(
                evidence=EVIDENCE, triplets=[self.TRIPLET], claim=CONTEXT,
                query=QUERY)[0]["content"],
            prompts.render_check_context(
                evidence=EVIDENCE, triplet=self.TRIPLET, claim=CONTEXT,
                query=QUERY)[0]["content"],
        ):
            for placeholder in ("[REFERENCE]", "[CLAIM]", "[FACT_TRIPLETS]", "[QUESTION]",
                                "{reference}", "{claim}", "{triplet}", "{question}"):
                assert placeholder not in text

    def test_the_claim_block_sits_between_the_reference_and_the_fact_triplets(
            self, prompts):
        """Adjacency is the point: a TRIVIA+ reference runs to 47,613 characters, so a
        claim block on the far side of it puts the dependency the variant exists to
        restore exactly where models lose things."""
        text = prompts.render_check_joint_context(
            evidence=EVIDENCE, triplets=[self.TRIPLET], claim=CONTEXT,
            query=None)[0]["content"]
        assert (text.index("### Reference:") < text.index("### Claim:")
                < text.index("### Fact triplets:"))

    def test_one_claim_block_serves_a_whole_batch(self, prompts):
        triplets = [f'("s{n}", "p{n}", "o{n}")' for n in range(5)]
        text = prompts.render_check_joint_context(
            evidence=EVIDENCE, triplets=triplets, claim=CONTEXT,
            query=None)[0]["content"]
        assert text.count("### Claim:") == 1
        assert all(triplet in text for triplet in triplets)

    def test_source_text_containing_a_placeholder_is_not_substituted_into(self, prompts):
        """Single-pass substitution: chained ``str.replace`` would let a reference that
        happens to contain ``[CLAIM]`` swallow the claim block."""
        text = prompts.render_check_joint_context(
            evidence="a passage that literally says [CLAIM] and [FACT_TRIPLETS]",
            triplets=[self.TRIPLET], claim=CONTEXT, query=None)[0]["content"]
        assert text.count(CONTEXT) == 1
        assert "literally says [CLAIM] and [FACT_TRIPLETS]" in text

    def test_the_variant_is_refused_for_subsentence_at_the_prompt_layer(self):
        with pytest.raises(PromptError, match="triplet-only"):
            load_refchecker_prompts("subsentence").render_check_context(
                evidence=EVIDENCE, triplet=self.TRIPLET, claim=CONTEXT, query=QUERY)


# ======================================================================================
class _Stub:
    """Serves an extraction then N check bodies, recording every call."""

    def __init__(self, extraction: str, labels: list[str]) -> None:
        self._extraction, self._labels = extraction, labels
        self.calls: list[dict[str, Any]] = []
        #: The transport identity `score_item` reads to answer *what does
        #: this route call the tool it returns* and *what request config does the arm
        #: carry*. Every real client sets this in `__init__`; a stub without it was
        #: only ever an incomplete mock. Nemotron here, so these tests keep
        #: exercising the OpenRouter shape they were written for.
        self.spec = MODELS["nemotron"]

    def call(self, **kwargs):
        self.calls.append(kwargs)
        if "#extract" in kwargs["item_id"]:
            body = {"choices": [{"finish_reason": "stop",
                                 "message": {"content": self._extraction}}],
                    "provider": "Nvidia", "usage": {"completion_tokens": 40}}
        elif "#check:joint:" in kwargs["item_id"]:
            body = {"choices": [{"finish_reason": "tool_calls", "message": {
                "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": JOINT_LABEL_TOOL_NAME,
                    "arguments": json.dumps({"labels": self._labels})}}]}}],
                "provider": "Nvidia", "usage": {"completion_tokens": 12}}
        else:
            body = {"choices": [{"finish_reason": "tool_calls", "message": {
                "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": REFCHECKER_LABEL.tool_name,
                    "arguments": json.dumps({"verdict": self._labels[0]})}}]}}],
                "provider": "Nvidia", "usage": {"completion_tokens": 12}}

        class _Result:
            pass

        result = _Result()
        result.body, result.from_cache = body, False
        result.item_id = kwargs["item_id"]
        return result

    def evict(self, **kwargs):
        return True

    def checks(self) -> list[dict[str, Any]]:
        return [call for call in self.calls if "#check" in call["item_id"]]

    def extracts(self) -> list[dict[str, Any]]:
        return [call for call in self.calls if "#extract" in call["item_id"]]


def _score(item: dict[str, Any], *, joint: bool, claim_context: bool) -> _Stub:
    client = _Stub(THREE_TRIPLETS, ["Entailment"] * 3)
    score_item(client, item=item, sub=get_model("nemotron").sub("reasoning_max"),
               prompts=load_refchecker_prompts("triplet"),
               config=RefCheckerConfig(joint=joint, claim_context=claim_context))
    return client


class TestEndToEnd:

    @pytest.mark.parametrize("joint", [True, False])
    def test_the_full_candidate_reaches_every_check_call(self, joint):
        client = _score(CC_ITEM, joint=joint, claim_context=True)
        assert client.checks()
        for call in client.checks():
            assert CC_ITEM["candidate"] in call["messages"][0]["content"]

    @pytest.mark.parametrize("joint", [True, False])
    def test_todays_arm_still_sends_no_context(self, joint):
        client = _score(CC_ITEM, joint=joint, claim_context=False)
        for call in client.checks():
            assert "### Context:" not in call["messages"][0]["content"]

    def test_the_extraction_call_is_byte_identical_to_todays(self):
        """Same key, same prompt hash, same messages — so it is a cache hit and the
        two arms judge the identical triplets."""
        today = _score(TP_ITEM, joint=True, claim_context=False).extracts()[0]
        context = _score(TP_ITEM, joint=True, claim_context=True).extracts()[0]
        assert today["item_id"] == context["item_id"] == (
            f"{TP_ITEM['item_id']}#extract")
        assert today["prompt_sha256"] == context["prompt_sha256"]
        assert today["messages"] == context["messages"]
        assert "context" not in context["item_id"]

    def test_the_check_calls_carry_the_new_suffix_and_the_new_stage_hash(self):
        prompts = load_refchecker_prompts("triplet")
        for call in _score(CC_ITEM, joint=True, claim_context=True).checks():
            assert call["item_id"].endswith("@joint-context")
            assert call["prompt_sha256"] == prompts.check_joint_context_sha256
            assert call["prompt_sha256"] != prompts.check_joint_sha256

    def test_the_sequential_check_calls_carry_their_own_suffix_and_hash(self):
        prompts = load_refchecker_prompts("triplet")
        for call in _score(CC_ITEM, joint=False, claim_context=True).checks():
            assert call["item_id"].endswith("@context")
            assert call["prompt_sha256"] == prompts.check_context_sha256
            assert call["prompt_sha256"] != prompts.check_sha256

    def test_climatecheck_gains_only_the_context_and_triviaplus_gains_the_question(self):
        """The two halves do not change by the same amount, and a table must say so."""
        cc_call = _score(CC_ITEM, joint=True, claim_context=True).checks()[0]
        tp_call = _score(TP_ITEM, joint=True, claim_context=True).checks()[0]
        assert "### Question:" not in cc_call["messages"][0]["content"]
        assert "### Question:" in tp_call["messages"][0]["content"]
        assert QUERY in tp_call["messages"][0]["content"]

    def test_the_scored_unit_does_not_move(self):
        """One row in, one prediction row out — triplets never become a bootstrap unit."""
        client = _Stub(THREE_TRIPLETS, ["Entailment"] * 3)
        outcome = score_item(
            client, item=CC_ITEM, sub=get_model("nemotron").sub("reasoning_max"),
            prompts=load_refchecker_prompts("triplet"),
            config=RefCheckerConfig(joint=True, claim_context=True))
        assert outcome.item_id == CC_ITEM["item_id"]
        assert outcome.pred_3class == "supported" and outcome.n_triplets == 3


# ======================================================================================
# 6. construction-time refusal
# ======================================================================================
def test_claim_context_is_refused_for_subsentence_at_construction():
    with pytest.raises(RefCheckerConfigError, match="requires --claim-format triplet"):
        RefCheckerConfig(claim_format="subsentence", claim_context=True)


def test_subsentence_without_the_flag_is_still_allowed():
    assert RefCheckerConfig(claim_format="subsentence").claim_context is False


# ======================================================================================
# 7. against the real cache — the comparison's premise, verified rather than argued
# ======================================================================================
# a cache folder alone is not enough: other tests create cache/claude_cli_cwd in it
@pytest.mark.skipif(not any(Path("cache").glob("??/*.json")), reason="no local cache")
class TestAgainstTheRealCache:
    """One item from the committed ClimateCheck joint(5) run
    (``predictions_20260815T001219Z_condRC_reasoning_max.jsonl``, first row).

    An item id is an id, not source text, so this stays committable.
    """

    ITEM_ID = "climatecheck:test:claim0025:abs0072116"

    @staticmethod
    def _client() -> OpenRouterClient:
        spec = get_model("nemotron")
        client = OpenRouterClient.__new__(OpenRouterClient)
        client.model, client.provider, client.spec = (
            spec.model_id, spec.provider_tag, spec)
        return client

    def _key(self, item_id: str, sha: str, **kwargs) -> str:
        return self._client().cache_key(
            item_id=item_id, prompt_condition="RC", sub_condition="reasoning_max",
            prompt_sha256=sha, **kwargs)

    @staticmethod
    def _cached(key: str) -> bool:
        return (Path("cache") / key[:2] / f"{key}.json").exists()

    def test_the_extraction_response_is_still_a_cache_hit(self):
        """This is the whole comparison: the context arm pays for check calls only,
        and inherits the exact claim set the committed run extracted."""
        prompts = load_refchecker_prompts("triplet")
        key = self._key(f"{self.ITEM_ID}#extract", prompts.extract_sha256,
                        send_tools=False)
        assert self._cached(key), (
            "the extraction key MOVED — a context run would re-extract, and this "
            "endpoint's non-determinism would hand it a different set of triplets")

    def test_todays_joint_check_response_is_still_a_cache_hit(self):
        prompts = load_refchecker_prompts("triplet")
        suffix = RefCheckerConfig(joint=True).cache_suffix()
        key = self._key(f"{self.ITEM_ID}#check:joint:0{suffix}",
                        prompts.check_joint_sha256, tool_name=JOINT_LABEL_TOOL_NAME)
        assert self._cached(key), "a committed joint(5) check key moved"

    def test_the_two_arms_check_keys_are_DISTINCT(self):
        """The context arm must never be able to serve the reference arm's answer.

        Asserting that the context key is a cache **miss** is meaningful only while the
        arm is unrun, and goes green for the wrong reason once it has run. What has to
        hold permanently is that the two keys are *different addresses*
        and that whatever sits at each one was generated under that arm's own prompt.
        Otherwise the "comparison" compares a run against itself.
        """
        prompts = load_refchecker_prompts("triplet")
        today = self._key(
            f"{self.ITEM_ID}#check:joint:0{RefCheckerConfig(joint=True).cache_suffix()}",
            prompts.check_joint_sha256, tool_name=JOINT_LABEL_TOOL_NAME)
        context = self._key(
            f"{self.ITEM_ID}#check:joint:0"
            f"{RefCheckerConfig(joint=True, claim_context=True).cache_suffix()}",
            prompts.check_joint_context_sha256, tool_name=JOINT_LABEL_TOOL_NAME)
        assert today != context

        # ...and each stored response must carry its own arm's stage hash.
        for key, expected in ((today, prompts.check_joint_sha256),
                              (context, prompts.check_joint_context_sha256)):
            path = Path("cache") / key[:2] / f"{key}.json"
            if not path.exists():
                continue          # that arm has not been run on this machine
            entry = json.loads(path.read_text(encoding="utf-8"))
            assert entry["prompt_sha256"] == expected
            assert entry["item_id"].startswith(self.ITEM_ID)
