"""CAP's papers as markdown (``src/loaders/cap_markdown.py``).

Synthetic folders test the rules (the declared cut, the picture links, no document no call, the
length, a copy holding part of the conversion); the real folder (``CAP/markdown``) is checked when it is on
disk: complete, the pinned digest, the papers of the final benchmark, J98-1004's cut, and the spaced-letter
question; in any copy, every CAP statement whose paper is present loads to its committed text checksum.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.loaders import cap_markdown as M

REPO = Path(__file__).resolve().parents[1]
REAL = REPO / M.DEFAULT_MARKDOWN_DIR
#: The tests that read the whole conversion need it complete; a published copy holds the papers the evaluation set
#: uses only.
needs_markdown = pytest.mark.skipif(not REAL.is_dir() or M.store_digest(REAL) != M.MARKDOWN_DIGEST,
                                    reason="the complete CAP conversion is not on disk here")
needs_any_markdown = pytest.mark.skipif(not REAL.is_dir(), reason="CAP's markdown is not on disk here")
H1, H2 = "a" * 64, "b" * 64


def _folder(tmp_path: Path, files: dict[str, str], images: tuple[str, ...] = (H1, H2)) -> Path:
    (tmp_path / "images").mkdir()
    for name in images:
        (tmp_path / "images" / f"{name}.jpg").write_bytes(b"\xff\xd8" + name.encode())
    for name, text in files.items():
        (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")
    return tmp_path


# ── the rules ─────────────────────────────────────────────────────────────────────────

def test_a_paper_keeps_its_links_and_lists_its_pictures_in_order(tmp_path):
    root = _folder(tmp_path, {"P1": f"# Title\n\nText.\n\n![Table 1](images/{H2}.jpg)  \nTable 1: x\n\n![](images/{H1}.jpg)\n"})
    paper = M.load_paper("P1", root, verify=False)
    assert f"![Table 1](images/{H2}.jpg)" in paper.text
    assert [i.path for i in paper.images] == [f"images/{H2}.jpg", f"images/{H1}.jpg"]
    assert [i.alt for i in paper.images] == ["Table 1", ""]
    assert all(i.media_type == "image/jpeg" and i.n_bytes > 0 and len(i.sha256) == 64 for i in paper.images)


def test_no_document_no_call(tmp_path):
    root = _folder(tmp_path, {"EMPTY": " \n\n"})
    with pytest.raises(M.CapMarkdownError, match="no document, no call"):
        M.load_paper("MISSING", root, verify=False)
    with pytest.raises(M.CapMarkdownError, match="empty"):
        M.load_paper("EMPTY", root, verify=False)


def test_a_link_to_a_missing_picture_stops(tmp_path):
    root = _folder(tmp_path, {"P1": f"x ![](images/{'c' * 64}.jpg) y"})
    with pytest.raises(M.CapMarkdownError, match="not in"):
        M.load_paper("P1", root, verify=False)


def test_a_link_of_another_form_stops_rather_than_travel_as_text(tmp_path):
    root = _folder(tmp_path, {"P1": "x ![fig](figures/one.png) y"})
    with pytest.raises(M.CapMarkdownError, match="not of the converter's form"):
        M.load_paper("P1", root, verify=False)


def test_the_declared_cut_removes_the_section_and_keeps_the_footnotes():
    text = "Body.\n\n## Appendix A: Singular Value Decomposition\n\nA formula.\n\n\n---\n\n## Footnotes\n\n- *(p1)* 1 note\n"
    out = M.apply_cut("J98-1004", text)
    assert out == "Body.\n\n---\n\n## Footnotes\n\n- *(p1)* 1 note\n"
    assert M.apply_cut("P1", text) == text
    with pytest.raises(M.CapMarkdownError, match="no\nlonger fits|no longer fits"):
        M.apply_cut("J98-1004", "Body without the section")


def test_the_length_drops_picture_links_and_counts_a_whitespace_run_once():
    text = f"Two  words\n\n![Table 1](images/{H1}.jpg)  \nend"
    assert M.markdown_length(text) == len("Two words end")


def test_spaced_letters_inside_formulas_are_not_counted():
    assert M.spaced_letters_outside_formulas("$$ A = U ~ d i a g ~ ( x ) $$ and $ d i a g $") == 0
    assert M.spaced_letters_outside_formulas("the characters s m e a r appear") == 1


def test_the_digest_covers_every_file_and_a_changed_byte_moves_it(tmp_path):
    root = _folder(tmp_path, {"P1": "text"})
    before = M.store_digest(root)
    assert M.store_digest(root) == before
    (root / "images" / f"{H1}.jpg").write_bytes(b"changed")
    assert M.store_digest(root) != before


def test_a_folder_that_is_not_the_pinned_conversion_stops(tmp_path):
    root = _folder(tmp_path, {"P1": "text"})
    M._verify_root.cache_clear()
    with pytest.raises(M.CapMarkdownError, match="not the conversion"):
        M.load_paper("P1", root)
    with pytest.raises(M.CapMarkdownError, match="not found"):
        M.load_paper("P1", tmp_path / "nowhere")


def test_the_file_list_is_the_pinned_conversion():
    """``PINNED_FILES`` hashes to ``MARKDOWN_DIGEST`` (``pinned_files`` refuses it otherwise)."""
    shas = M.pinned_files()
    assert len(shas) == M.EXPECTED_PAPERS + M.EXPECTED_IMAGES
    assert sum(rel.endswith(".md") for rel in shas) == M.EXPECTED_PAPERS


def _partial_world(tmp_path, monkeypatch):
    """A synthetic pinned conversion of three files, its digest put in place of the real one."""
    files = {"P1.md": b"one", "P2.md": b"two", f"images/{H1}.jpg": b"\xff\xd8pic"}
    full = tmp_path / "full"
    for rel, data in files.items():
        (full / rel).parent.mkdir(parents=True, exist_ok=True)
        (full / rel).write_bytes(data)
    shas = M._file_shas(full)
    monkeypatch.setattr(M, "MARKDOWN_DIGEST", M._digest_of(shas))
    monkeypatch.setattr(M, "pinned_files", lambda: shas)
    return files


def _copy(tmp_path, name, files):
    root = tmp_path / name
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def test_a_copy_holding_part_of_the_conversion_is_accepted_and_nothing_else(tmp_path, monkeypatch):
    files = _partial_world(tmp_path, monkeypatch)
    M._verify_root.cache_clear()
    M._verify_root(str(_copy(tmp_path, "whole", files)))                                   # all of it
    M._verify_root(str(_copy(tmp_path, "part", {k: v for k, v in files.items() if k != "P2.md"})))   # part of it
    for name, bad, match in (("added", {**files, "extra.md": b"x"}, "extra.md"),
                             ("changed", {**files, "P1.md": b"edited"}, "P1.md"),
                             ("empty", {}, "not the conversions")):
        root = _copy(tmp_path, name, bad)
        root.mkdir(exist_ok=True)
        with pytest.raises(M.CapMarkdownError, match=match):
            M._verify_root(str(root))
    M._verify_root.cache_clear()


@needs_any_markdown
def test_every_cap_statement_whose_paper_is_here_loads_to_its_committed_text():
    """What a reader of a published copy relies on: the paper text a CAP statement is judged against is the one the
    runs used, checked against the committed per-statement checksums (pictures included)."""
    import hashlib

    digests = {}
    for line in (REPO / "items" / "items_bandmatched_four_text_sha256.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        digests[row["item_id"]] = row
    rows = [json.loads(line) for line in (REPO / "items" / "items_bandmatched_four_scientific.jsonl")
            .read_text(encoding="utf-8").splitlines() if line.strip()]
    cap = [r for r in rows if r["benchmark"] == "cap" and (REAL / f"{r['strata']['paper']}.md").is_file()]
    assert cap, "no CAP paper of the final benchmark is in this copy"
    M._verify_root.cache_clear()
    for row in cap:
        paper = M.load_paper(row["strata"]["paper"], REAL)
        want = digests[row["item_id"]]
        assert hashlib.sha256(paper.text.encode("utf-8")).hexdigest() == want["evidence_sha256"], row["item_id"]
        assert [[i.path, i.sha256] for i in paper.images] == want["images"], row["item_id"]


# ── the real conversion ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def papers():
    return M.load_all(REAL)


@needs_markdown
def test_the_folder_is_the_pinned_conversion(papers):
    assert M.store_digest(REAL) == M.MARKDOWN_DIGEST
    assert len(papers) == M.EXPECTED_PAPERS
    assert sum(len(p.images) for p in papers.values()) == M.EXPECTED_IMAGES


@needs_markdown
def test_the_papers_are_caps_pool_and_cover_the_final_benchmark(papers):
    """Every paper of CAP's draw pool is converted (96 = 98 released minus the two Section 4
    removes whole), so the draw can band any answer it may pick by its markdown."""
    rows = [json.loads(line) for line in (REPO / "items" / "items_bandmatched_four_scientific.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    assert len(papers) == 96 and set(papers).isdisjoint({"2023.acl-long.669", "2024.acl-long.848"})
    assert {r["strata"]["paper"] for r in rows if r["benchmark"] == "cap"} <= set(papers)


@needs_markdown
def test_j98_1004_loses_its_appendix_and_keeps_its_footnotes(papers):
    text = papers["J98-1004"].text
    assert "Appendix A" not in text and "## Footnotes" in text and "*(p21)*" in text
    raw = (REAL / "J98-1004.md").read_text(encoding="utf-8")
    assert len(raw) - len(text) == 227


@needs_markdown
def test_the_two_other_appendix_lines_are_sentences(papers):
    for paper, start in (("2023.acl-long.36", "Appendix D shows"), ("2024.emnlp-main.1114", "Appendix Figure 3 shows")):
        lines = [line for line in papers[paper].text.splitlines() if line.startswith("Appendix")]
        assert len(lines) == 1 and lines[0].startswith(start) and not lines[0].startswith("#")


@needs_markdown
def test_the_scans_have_no_spaced_letters_left_outside_formulas(papers):
    """J96-1002's 64 matches (and J98-1004's 4, P98-1116's 8) are all inside LaTeX formulas, which the
    converter writes with spaced letters. Across the 86 papers one match is left outside a formula,
    and it is the paper's own text (it spells out the characters of a word)."""
    outside = {k: n for k, p in papers.items() if (n := M.spaced_letters_outside_formulas(p.text))}
    assert outside == {"2021.eacl-main.163": 1}
    assert len(M.SPACED_LETTERS.findall(papers["J96-1002"].text)) == 64


@needs_markdown
def test_every_paper_but_j95_2003_has_between_one_and_27_pictures(papers):
    counts = sorted(len(p.images) for p in papers.values())
    assert [k for k, p in papers.items() if not p.images] == ["J95-2003"]   # a 1995 scan, OCR'd
    assert counts[1] == 1 and counts[-1] == 27
    assert max(papers, key=lambda k: len(papers[k].images)) == "2024.acl-long.860"
