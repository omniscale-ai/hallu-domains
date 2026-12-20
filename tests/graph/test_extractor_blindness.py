"""The extractor sees the document alone. If any of this fails, the arm is invalid.

An extractor that had seen the claim could encode the verdict in the graph, and any
accuracy gain would then measure the extractor rather than the representation. That is
the same failure the briefed arm's mutual blindness exists to prevent, and it is
proved the same three ways here, because a promise in a docstring is not a guarantee:

1. the input type has no field for the withheld text;
2. the template is refused at load if it reaches for any;
3. the rendered request is byte-identical across items differing only in what is withheld.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from src.graph.prompts import (
    DocumentInput, EXTRACT_SYSTEM_FILE, EXTRACT_USER_FILE, GraphExtractPromptSet,
    GraphPromptError, PROMPT_DIR, document_input, load_graph_extract_prompts,
)

from tests.graph.conftest import item

#: Sentinels that cannot occur in ordinary text, so a substring check is decisive.
DOC_SENTINEL = "ZQDOCUMENTONLYQZ"
CAND_SENTINEL = "ZQCANDIDATEONLYQZ"
QUERY_SENTINEL = "ZQQUESTIONONLYQZ"
GOLD_SENTINEL = "ZQGOLDONLYQZ"


class TestMechanismOneTheType:

    def test_document_input_has_exactly_three_fields_and_none_is_withheld_text(self) -> None:
        """Not "unused": absent. There is no attribute to reach for."""
        names = {f.name for f in fields(DocumentInput)}
        assert names == {"item_id", "benchmark", "document"}
        for forbidden in ("candidate", "query", "gold_3class", "gold_binary",
                          "verdict", "claim"):
            assert forbidden not in names

    def test_the_projection_drops_everything_but_the_document(self) -> None:
        source = document_input(item(
            evidence=DOC_SENTINEL, candidate=CAND_SENTINEL, query=QUERY_SENTINEL))
        assert source.document == DOC_SENTINEL
        assert CAND_SENTINEL not in str(source)
        assert QUERY_SENTINEL not in str(source)

    def test_it_refuses_an_unhydrated_item(self) -> None:
        with pytest.raises(GraphPromptError, match="Hydrate the item first"):
            document_input(item(evidence=None))          # type: ignore[arg-type]

    def test_render_refuses_anything_but_a_document_input(self) -> None:
        prompts = load_graph_extract_prompts()
        for wrong in ({"document": "x"}, "a string", 42, None):
            with pytest.raises(GraphPromptError, match="blindness guarantee"):
                prompts.render(wrong)                     # type: ignore[arg-type]


class TestMechanismTwoTheTemplate:

    def _dir_with(self, tmp_path: Path, *, system: str | None = None,
                  user: str | None = None) -> Path:
        for name, override in ((EXTRACT_SYSTEM_FILE, system),
                               (EXTRACT_USER_FILE, user)):
            text = (PROMPT_DIR / name).read_text(encoding="utf-8")
            (tmp_path / name).write_text(
                text if override is None else override, encoding="utf-8")
        return tmp_path

    def test_the_shipped_template_loads(self) -> None:
        assert load_graph_extract_prompts().prompt_sha256

    @pytest.mark.parametrize("slot", ["{{CLAIM}}", "{{CANDIDATE}}", "{{QUERY}}",
                                      "{{VERDICT}}", "{{GOLD}}"])
    def test_an_extra_double_brace_slot_is_refused(self, tmp_path: Path,
                                                   slot: str) -> None:
        """A whitelist, not a blocklist: a slot nobody thought to forbid fails too."""
        user = (PROMPT_DIR / EXTRACT_USER_FILE).read_text(encoding="utf-8") + \
            f"\n<claim>\n{slot}\n</claim>\n"
        with pytest.raises(GraphPromptError, match="slots are"):
            load_graph_extract_prompts(
                prompt_dir=self._dir_with(tmp_path, user=user))

    def test_a_missing_document_slot_is_refused(self, tmp_path: Path) -> None:
        user = (PROMPT_DIR / EXTRACT_USER_FILE).read_text(
            encoding="utf-8").replace("{{DOCUMENT}}", "the document")
        with pytest.raises(GraphPromptError, match="Missing"):
            load_graph_extract_prompts(
                prompt_dir=self._dir_with(tmp_path, user=user))

    @pytest.mark.parametrize("token", ["{candidate}", "{query}", "{claim}",
                                       "{verdict}", "{evidence}"])
    def test_a_format_style_token_is_refused_in_either_file(self, tmp_path: Path,
                                                            token: str) -> None:
        """Nothing calls ``format`` on this template, so such a token could never be
        filled — its presence means the prompt was written as though it could be."""
        user = (PROMPT_DIR / EXTRACT_USER_FILE).read_text(encoding="utf-8") + \
            f"\nThe claim is {token}.\n"
        with pytest.raises(GraphPromptError, match="DOCUMENT ALONE"):
            load_graph_extract_prompts(
                prompt_dir=self._dir_with(tmp_path, user=user))
        system = (PROMPT_DIR / EXTRACT_SYSTEM_FILE).read_text(encoding="utf-8") + \
            f"\nThe claim is {token}.\n"
        with pytest.raises(GraphPromptError):
            load_graph_extract_prompts(
                prompt_dir=self._dir_with(tmp_path, system=system))

    def test_a_missing_file_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(GraphPromptError, match="missing"):
            load_graph_extract_prompts(prompt_dir=tmp_path)


class TestMechanismThreeTheRenderedRequest:
    """The decisive one: what actually goes on the wire."""

    def test_two_items_differing_only_in_withheld_text_render_identically(self) -> None:
        prompts = load_graph_extract_prompts()
        a = prompts.render(document_input(item(
            "climatecheck:test:claim0001:abs0000001",
            evidence=DOC_SENTINEL, candidate="claim one", query=None)))
        b = prompts.render(document_input(item(
            "climatecheck:test:claim0002:abs0000002",
            evidence=DOC_SENTINEL, candidate=CAND_SENTINEL, query=QUERY_SENTINEL,
            benchmark="triviaplus")))
        assert a == b, (
            "two items sharing a document but differing in candidate, query, item id "
            "AND benchmark rendered different extraction requests — something other "
            "than the document reached the prompt")

    @pytest.mark.parametrize("sentinel", [CAND_SENTINEL, QUERY_SENTINEL, GOLD_SENTINEL])
    def test_no_withheld_sentinel_ever_appears_in_the_request(self,
                                                              sentinel: str) -> None:
        row = item(evidence=DOC_SENTINEL, candidate=CAND_SENTINEL,
                   query=QUERY_SENTINEL)
        row["gold_3class"] = GOLD_SENTINEL
        messages = load_graph_extract_prompts().render(document_input(row))
        blob = "".join(m["content"] for m in messages)
        assert sentinel not in blob
        assert DOC_SENTINEL in blob

    def test_the_benchmark_never_reaches_the_prompt(self) -> None:
        """A prompt that branches on the corpus bakes a domain difference
        into the instrument that measures domain differences. ``benchmark`` is recorded
        on the input for the store's bookkeeping and is deliberately never rendered."""
        prompts = load_graph_extract_prompts()
        cc = prompts.render(document_input(item(evidence="X", benchmark="climatecheck")))
        tp = prompts.render(document_input(item(evidence="X", benchmark="triviaplus")))
        assert cc == tp
        blob = "".join(m["content"] for m in cc)
        assert "climatecheck" not in blob.lower()
        assert "triviaplus" not in blob.lower()

    def test_the_document_is_substituted_by_replace_not_format(self) -> None:
        """A document containing ``{`` would make ``str.format`` raise; more to the
        point, the prompt embeds the graph template, which is JSON."""
        braces = 'a document mentioning {"id": "c1"} and {not_a_field}'
        messages = load_graph_extract_prompts().render(
            document_input(item(evidence=braces)))
        assert braces in messages[1]["content"]

    def test_a_prompt_set_built_by_hand_still_dispatches_on_type(self) -> None:
        """Recognition is structural, so a copy made in a probe behaves identically."""
        copy = GraphExtractPromptSet("sys", "user {{DOCUMENT}}")
        assert copy.render(DocumentInput("i", "b", "DOC"))[1]["content"] == "user DOC"
        with pytest.raises(GraphPromptError):
            copy.render({"document": "DOC"})              # type: ignore[arg-type]
