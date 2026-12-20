"""The research-paper package (``scripts/export_research_paper_subset.py``).

Without data: the selection keeps MSumBench rows on research articles only, plus every CovidQA and CAP row;
the article types must be the audit's; the TRIVIA+ match fills every (length step, label) cell exactly, is
reproducible from its seed, never pads a short cell and never draws from outside the general arm; rows stay
their source lines verbatim; the README explains every column and stops on a fact it would get wrong; the
written package and its zip are read back, and an existing package or the source's own folder is refused.
With data (``dataset``, when the self-contained file and the PMC cache are on disk): the real selection is
481 + 481, cell for cell, its texts the committed ones, and its README renders.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from scripts import export_research_paper_subset as E
from src.final_benchmark import FILE_FORMAT, serialize_rows

REPO = Path(__file__).resolve().parents[1]
RESEARCH_DOC = "PMC3150187"
CASE_DOC = "PMC2872831"
_STEPPED = ("20K-40K", "40K-60K", "60K-80K", ">=80K")


def _sha(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strata(part: str, step: str, label: str, cluster: str, src: str) -> dict:
    base = {"arm": "general" if part == E.GENERAL_PART else "scientific", "arm_source": part,
            "arm_band": ">=20K" if step in _STEPPED else step, "arm_step": step,
            "dup_group_id": None, "dup_copies_removed": 0}
    if part == E.MSUMBENCH_PART:
        return {**base, "doc_id": cluster.rsplit(":", 1)[1], "uid": "MSumBench_0001", "summarizer": "openai/gpt-4o",
                "sentence_idx": 0, "n_sentences_in_summary": 1, "fv_label": int(label == "supported"),
                "fv_error_type": "no error" if label == "supported" else "entity error"}
    if part in (E.COVIDQA_PART, E.GENERAL_PART):
        return {**base, "generator": "claude", "src": src, "src_raw": src, "split": "test", "sentence_idx": 0,
                "n_sentences_in_response": 1, "sentence_label_raw": "supports" if label == "supported" else "contradicts",
                "is_supplementary": False, "len_band": "long_gt5k"}
    if part == E.CAP_PART:
        return {**base, "paper": cluster.split(":", 1)[1], "index": "en-train-1", "split": "test",
                "answering_model": "lmsys/vicuna-7b-v1.5", "prompt_with_abstract": False,
                "has_factual_mistakes": "n" if label == "supported" else "y", "has_fluency_mistakes": "n",
                "gold_scheme": "binary_only", "length_source": "markdown"}
    return base


def _row(item_id: str, part: str, step: str, label: str, *, length: int = 6_000, cluster: str | None = None,
         evidence: str | None = None, images: list | None = None) -> dict:
    """A row with every column of the self-contained file, in its order (``subset_group`` added later)."""
    cluster = cluster or item_id.rsplit(":", 1)[0]
    evidence = evidence if evidence is not None else f"document of {cluster}"
    cap, msum = part == E.CAP_PART, part == E.MSUMBENCH_PART
    query = None if msum else "which one?"
    benchmark, domain, task = E.PART_FACTS.get(part, ("climatecheck", "scientific", "claim_verification"))
    return {
        "item_id": item_id, "arm": "general" if part == E.GENERAL_PART else "scientific", "source_part": part,
        "source_part_name": part, "dataset": part, "dataset_split": None if msum else "test",
        "versions": ["complete"],
        "cluster_id": cluster,
        "parent": {"kind": "response", "id": cluster, "text": "the whole answer", "sentence_index": 0,
                   "n_sentences": 1},
        "query": query, "candidate": "a statement", "evidence": evidence,
        "evidence_chars": len(evidence) if cap else length, "images": images or [], "length_chars": length,
        "length_band": ">=20K" if step in _STEPPED else step, "length_step": step,
        "markdown_length_chars": length if cap else None, "candidate_chars": 11,
        "gold_3class": None if cap else ("supported" if label == "supported" else "contradicted"),
        "gold_2class": label, "gold_binary": int(label != "supported"), "gold_raw": "raw",
        "gold_label_source": "field", "text_sha256": {"evidence": _sha(evidence), "query": _sha(query),
                                                       "candidate": _sha("a statement")},
        "benchmark": benchmark, "domain": domain, "task_type": task, "sample_weight": 1.0,
        "strata": _strata(part, step, label, cluster, "covid" if part == E.COVIDQA_PART else "nq"),
        "format": FILE_FORMAT,
    }


def _msum(doc: str, n: int, label: str = "supported", step: str = "5K-12K") -> dict:
    return _row(f"msumbench:pubmed:{doc}:bart:s{n:02d}", E.MSUMBENCH_PART, step, label,
                cluster=f"msumbench:pubmed:{doc}")


def _covid(n: int, step: str = "20K-40K", label: str = "supported", length: int = 25_000) -> dict:
    return _row(f"triviaplus:test:resp{n:04d}:sent00", E.COVIDQA_PART, step, label, length=length)


def _cap(n: int, step: str = "20K-40K", label: str = "supported", length: int = 30_000, paper: str = "P1",
         **kw) -> dict:
    return _row(f"cap:en-train-{n}", E.CAP_PART, step, label, length=length, cluster=f"cap:{paper}", **kw)


def _general(n: int, step: str, label: str, length: int = 6_000) -> dict:
    return _row(f"triviaplus:test:resp{n:04d}:sent00", E.GENERAL_PART, step, label, length=length)


# ── the selection ───────────────────────────────────────────────────────────────────────
def test_only_research_article_msumbench_rows_are_kept_with_every_covidqa_and_cap_row():
    rows = [_msum(RESEARCH_DOC, 0), _msum(CASE_DOC, 0), _msum(RESEARCH_DOC, 1, "unsupported"), _covid(1),
            _cap(1, ">=80K", "unsupported", 90_000),
            _row("climatecheck:test:claim0001:abs0000001", "climatecheck_test", "1K-2.5K", "supported"),
            _general(2, "5K-12K", "supported")]
    kept = E.select_paper_rows(rows, E.PMC_ARTICLE_TYPES)
    assert [r["item_id"] for r in kept] == [
        f"msumbench:pubmed:{RESEARCH_DOC}:bart:s00", f"msumbench:pubmed:{RESEARCH_DOC}:bart:s01",
        "triviaplus:test:resp0001:sent00", "cap:en-train-1"]


def test_an_msumbench_document_with_no_known_type_stops_the_selection():
    with pytest.raises(E.SubsetError, match="no article type"):
        E.select_paper_rows([_msum("PMC0000001", 0)], E.PMC_ARTICLE_TYPES)


def test_the_article_types_must_be_exactly_the_audits():
    assert Counter(E.PMC_ARTICLE_TYPES.values()) == {"research-article": 14, "case-report": 6,
                                                     "review-article": 4, "discussion": 1}
    E.check_article_types(dict(E.PMC_ARTICLE_TYPES))
    with pytest.raises(E.SubsetError, match=RESEARCH_DOC):
        E.check_article_types({**E.PMC_ARTICLE_TYPES, RESEARCH_DOC: "review-article"})
    with pytest.raises(E.SubsetError, match=CASE_DOC):
        E.check_article_types({d: t for d, t in E.PMC_ARTICLE_TYPES.items() if d != CASE_DOC})


def test_the_pmc_type_is_read_as_the_audit_reads_it(tmp_path):
    (tmp_path / f"{RESEARCH_DOC}.xml").write_text(
        '<pmc-articleset><article article-type="research-article"><front/></article></pmc-articleset>',
        encoding="utf-8")
    assert E.pmc_article_types(tmp_path, [RESEARCH_DOC, RESEARCH_DOC]) == {RESEARCH_DOC: "research-article"}
    with pytest.raises(E.SubsetError, match="not found"):
        E.pmc_article_types(tmp_path, [CASE_DOC])


def test_moved_source_sizes_stop_the_build():
    with pytest.raises(E.SubsetError, match="part sizes moved"):
        E.build_rows([_msum(RESEARCH_DOC, 0)], E.PMC_ARTICLE_TYPES)


# ── the TRIVIA+ match ───────────────────────────────────────────────────────────────────
def _pool() -> list[dict]:
    return ([_general(i, "5K-12K", "supported") for i in range(30)]
            + [_general(100 + i, "5K-12K", "unsupported") for i in range(10)]
            + [_general(200 + i, "20K-40K", "supported", length=25_000) for i in range(8)])


def _paper() -> list[dict]:
    return ([_msum(RESEARCH_DOC, i) for i in range(4)] + [_msum(RESEARCH_DOC, 10 + i, "unsupported") for i in range(2)]
            + [_cap(9)])


def test_the_match_fills_every_cell_exactly_from_the_general_arm_in_its_order():
    pool = _pool()
    match = E.match_general(_paper(), pool)
    assert Counter(E.cell_of(r) for r in match) == Counter(E.cell_of(r) for r in _paper())
    assert len({r["item_id"] for r in match}) == len(match) == 7
    order = [r["item_id"] for r in pool]
    assert [r["item_id"] for r in match] == sorted((r["item_id"] for r in match), key=order.index)


def test_the_match_is_reproducible_from_its_seed_whatever_the_pool_order():
    def ids(pool: list[dict], seed: int = E.SEED) -> list[str]:
        return [r["item_id"] for r in E.match_general(_paper(), pool, seed)]

    assert ids(_pool()) == ids(_pool())
    assert set(ids(list(reversed(_pool())))) == set(ids(_pool()))
    assert ids(_pool(), E.SEED + 1) != ids(_pool())


def test_a_short_cell_stops_the_match_and_nothing_is_padded():
    paper = _paper() + [_cap(20 + i, "40K-60K", "unsupported", 45_000, paper="P2") for i in range(3)]
    pool = _pool() + [_general(300, "40K-60K", "unsupported", length=45_000)]
    with pytest.raises(E.SubsetError, match="need 3, have 1"):
        E.match_general(paper, pool)


def test_a_row_from_outside_the_general_arm_is_refused():
    with pytest.raises(E.SubsetError, match="not a row of the general arm"):
        E.match_general(_paper(), _pool() + [_covid(999, "5K-12K", length=6_000)])


def test_a_row_that_is_not_its_source_line_is_caught():
    row = _msum(RESEARCH_DOC, 0)
    raw = {row["item_id"]: serialize_rows([row]).decode("utf-8")}
    E.check_verbatim([{**row, "subset_group": E.GROUP_PAPER}], raw)
    with pytest.raises(E.SubsetError, match="verbatim"):
        E.check_verbatim([{**row, "evidence_chars": 1, "subset_group": E.GROUP_PAPER}], raw)


# ── the package and its README ──────────────────────────────────────────────────────────
def _package_rows(source_dir: Path) -> list[dict]:
    """One row of every part (CAP with a picture) and their TRIVIA+ match, as build_rows makes them."""
    picture = b"\xff\xd8 a picture \xff\xd9"
    sha = hashlib.sha256(picture).hexdigest()
    (source_dir / "images").mkdir(parents=True, exist_ok=True)
    (source_dir / "images" / f"{sha}.jpg").write_bytes(picture)
    cap = _cap(9, evidence=f"text ![Table 1](images/{sha}.jpg) more",
               images=[{"path": f"images/{sha}.jpg", "sha256": sha, "bytes": len(picture),
                        "media_type": "image/jpeg", "alt": "Table 1"}])
    paper = [_msum(RESEARCH_DOC, 0), _covid(1), cap]
    match = E.match_general(paper, [_general(2, "5K-12K", "supported"),
                                    _general(3, "20K-40K", "supported", length=25_000),
                                    _general(4, "20K-40K", "supported", length=26_000)])
    return ([{**r, "subset_group": E.GROUP_PAPER} for r in paper]
            + [{**r, "subset_group": E.GROUP_MATCH} for r in match])


def test_the_readme_explains_every_column_and_how_to_run_a_detector(tmp_path):
    rows = _package_rows(tmp_path)
    readme = E.render_readme(rows, "f" * 64)
    for name, _ in E.COLUMNS:
        assert f"| `{name}` |" in readme
    for key in E._strata_keys():
        assert f"`{key}`" in readme
    assert "| CovidQA | `candidate` | `query` | `evidence` |" in readme
    assert "| MSumBench | `candidate` | none (`query` is `null`) | `evidence` |" in readme
    assert "holds 6 statements" in readme and "`" + "f" * 64 + "`" in readme
    assert "| 20K-40K | 2 | 0 | 2 | 0 |" in readme
    assert f"`{rows[0]['item_id']}`" in readme   # the example ids are real rows'
    assert "pipeline" not in readme.lower()


def test_the_readme_stops_on_a_fact_it_would_get_wrong(tmp_path):
    rows = _package_rows(tmp_path)
    E.check_readme_facts(rows)
    with pytest.raises(E.SubsetError, match="columns"):
        E.check_readme_facts([{**rows[0], "new_column": 1}, *rows[1:]])
    with pytest.raises(E.SubsetError, match="strata keys"):
        E.check_readme_facts([{**rows[0], "strata": {**rows[0]["strata"], "mystery": 1}}, *rows[1:]])
    with pytest.raises(E.SubsetError, match="only MSumBench has no question"):
        E.check_readme_facts([{**rows[0], "query": "a question?"}, *rows[1:]])
    with pytest.raises(E.SubsetError, match="a model the README does not name"):
        E.check_readme_facts([rows[0], {**rows[1], "strata": {**rows[1]["strata"], "generator": "gpt"}}, *rows[2:]])
    with pytest.raises(E.SubsetError, match="does not list"):
        E.check_readme_facts([rows[0], {**rows[1], "dataset_split": "dev"}, *rows[2:]])
    with pytest.raises(E.SubsetError, match="four parts"):
        E.check_readme_facts([r for r in rows if r["source_part"] != E.COVIDQA_PART])


def test_the_package_is_written_read_back_and_zipped(tmp_path):
    source_dir, out_dir = tmp_path / "source", tmp_path / "pkg"
    rows = _package_rows(source_dir)
    written = E.write_package(rows, source_dir=source_dir, out_dir=out_dir, force=False, make_zip=True)
    target = out_dir / E.FILE_NAME
    assert target.read_bytes() == serialize_rows(rows)
    assert (out_dir / "research_paper_subset.sha256").read_text(encoding="utf-8").split()[0] == written["sha256"]
    assert [json.loads(line)["subset_group"] for line in target.read_text(encoding="utf-8").splitlines()] == \
        ["research_paper"] * 3 + ["triviaplus_match"] * 3
    assert written["sha256"] in (out_dir / E.README_NAME).read_text(encoding="utf-8")
    assert sorted(p.name for p in (out_dir / "images").iterdir()) == [Path(rows[2]["images"][0]["path"]).name]
    with zipfile.ZipFile(written["zip"]["path"]) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == [f"pkg/{name}" for name in E.package_files(rows)]
        assert archive.read(f"pkg/{E.FILE_NAME}") == target.read_bytes()


def test_an_existing_package_is_not_overwritten_without_force(tmp_path):
    source_dir, out_dir = tmp_path / "source", tmp_path / "pkg"
    rows = _package_rows(source_dir)
    E.write_package(rows, source_dir=source_dir, out_dir=out_dir, force=False, make_zip=False)
    with pytest.raises(E.SubsetError, match="refusing to overwrite"):
        E.write_package(rows, source_dir=source_dir, out_dir=out_dir, force=False, make_zip=False)
    (out_dir / "images" / ("0" * 64 + ".jpg")).write_bytes(b"stale")
    (out_dir / "DATA_CARD.md").write_text("an earlier build's card", encoding="utf-8")
    E.write_package(rows, source_dir=source_dir, out_dir=out_dir, force=True, make_zip=False)
    assert len(list((out_dir / "images").iterdir())) == 1
    assert not (out_dir / "DATA_CARD.md").exists() and (out_dir / E.README_NAME).exists()


def test_the_source_folder_is_never_written_into(tmp_path):
    source_dir = tmp_path / "source"
    rows = _package_rows(source_dir)
    for out_dir in (source_dir, tmp_path):
        with pytest.raises(E.SubsetError, match="source's folder"):
            E.write_package(rows, source_dir=source_dir, out_dir=out_dir, force=True, make_zip=False)


def test_a_location_git_tracks_is_refused():
    with pytest.raises(E.SubsetError, match="git does not ignore it"):
        E._refuse_out_dir(REPO / "src" / "research_paper_subset_test", REPO / "data" / "final_matched_benchmark")


# ── the real selection ──────────────────────────────────────────────────────────────────
@pytest.mark.dataset
@pytest.mark.skipif(not (REPO / E.FINAL_BENCHMARK_FILE).is_file() or not E.DEFAULT_PMC_DIR.is_dir(),
                    reason="the self-contained file or the MSumBench PMC cache is not on disk here")
def test_the_real_selection_is_481_research_paper_statements_and_their_match():
    from src.final_benchmark import verify_texts

    source, raw = E.read_source(REPO / E.FINAL_BENCHMARK_FILE)
    types = E.pmc_article_types(E.DEFAULT_PMC_DIR, (E.msumbench_doc(r) for r in source
                                                    if r["source_part"] == E.MSUMBENCH_PART))
    rows = E.build_rows(source, types)
    paper = [r for r in rows if r["subset_group"] == E.GROUP_PAPER]
    match = [r for r in rows if r["subset_group"] == E.GROUP_MATCH]
    assert Counter(r["source_part"] for r in paper) == {"msumbench_medical": 221, "covidqa": 136, "cap_english": 124}
    assert len(match) == 481 and {r["source_part"] for r in match} == {E.GENERAL_PART}
    assert Counter(E.cell_of(r) for r in match) == Counter(E.cell_of(r) for r in paper)
    assert {types[E.msumbench_doc(r)] for r in paper if r["source_part"] == E.MSUMBENCH_PART} == {E.RESEARCH_ARTICLE}
    E.check_verbatim(rows, raw)
    assert verify_texts(rows, image_root=(REPO / E.FINAL_BENCHMARK_FILE).parent) == 962
    assert "| **all** | **352** | **129** | **352** | **129** |" in E.render_readme(rows, "0" * 64)
