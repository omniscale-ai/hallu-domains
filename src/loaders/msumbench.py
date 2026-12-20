"""MSumBench loader — the medical-literature (PubMed) part of the English release.

MSumBench (Min et al., ACL 2025) had eight models summarise 25 documents from each of six
sources; crowd workers, helped by an LLM debate, marked every summary sentence faithful or
unfaithful against the document. This module reads the one scientific source, the 25 PubMed
Central articles (``dataset == "pubmed"``), as standard items. What counts as a claim, what the
detector is shown and how length is measured follow the project's audit of this source:

* **claim** — one summary sentence, word for word (``summary_sentence[k]``);
* **document** — ``input_text`` exactly as shipped (lower-cased and pre-processed upstream;
  nothing joined or trimmed here). ``evidence_chars`` is its length;
* **no question** — ``query`` is ``None``, as on ClimateCheck;
* **cluster** — the document: the 37-51 claims written about one article are not
  independent tests (the audit's design effect is 3.46).

Labels. The file stores ``fv_label`` 1 = faithful and 0 = unfaithful — the reverse of this
project's ``gold_binary`` (1 = not supported). The three classes come from ``fv_error_type``,
whose categories the paper defines in its Appendix C:

    label 1, "no error"                                   -> supported
    label 0, "out-of-article error" (adds what the
             article never says)                          -> not_mentioned
    label 0, "entity error" / "relation error" /
             "sentence error"                             -> contradicted
    label 0, "no error"  (label and error type disagree)  -> NO CLASS: never an item

Any other error-type value, or a label-1 sentence carrying an error type, stops the load:
a value outside this table has no class in the mapping and must not be guessed at.

The two removal rules of the audit's Section 4 live here, in :func:`section4_removals`, and
the audit script imports them, so the rule a benchmark build applies and the rule the
audit reports are one piece of code.

Containment. The release is pinned: the file must hash to the one at commit ``6655fb5``
(19 December 2025), so a re-cloned, changed release stops the load instead of shifting
labels under a frozen item file. Item files carry ids, labels, strata and character counts
only; ``src/hydrate.py`` re-attaches the text from this loader at call time.

Fetch, from the repository root::

    git clone https://github.com/DISL-Lab/MSumBench.git data/msumbench/repo
    git -C data/msumbench/repo checkout 6655fb57fedc182110d84304af42bc10ec6a588a
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

from src.schema import Item, derive_gold_binary, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_FILE",
    "ERROR_TYPE_TO_GOLD3",
    "ID_PREFIX",
    "MSumBenchClaim",
    "MSumBenchDataError",
    "RELEASE_COMMIT",
    "SUMMARIZER_SLUGS",
    "claim_item",
    "claims_from_rows",
    "is_citation_fragment",
    "load_msumbench",
    "load_msumbench_claims",
    "section4_removals",
]

#: The English release, as cloned from github.com/DISL-Lab/MSumBench.
DEFAULT_FILE: Final[Path] = Path("data/msumbench/repo/dataset/msumbench_en_v2.jsonl")
#: The commit the audit read and this loader is pinned to (19 December 2025).
RELEASE_COMMIT: Final[str] = "6655fb57fedc182110d84304af42bc10ec6a588a"
#: sha256 of ``msumbench_en_v2.jsonl`` at that commit.
RELEASE_SHA256: Final[str] = "e47e8969e698b2d15027d6a373ab0fd0bd6b8ac30d43609cd5ce5022c02f0a3f"

MEDICAL_DATASET: Final[str] = "pubmed"            # `dataset` on the medical rows
MEDICAL_DOMAIN: Final[str] = "medical_literature"  # `domain` on the same rows

#: ``msumbench:pubmed:<doc_id>:<summarizer>:s<NN>`` — the PubMed Central id of the
#: document, the summarizer's slug below, and the sentence's 0-based position in its
#: summary. Unique (one summary per summarizer per document, asserted) and stable (every
#: part is read from the row, none is a counter).
ID_PREFIX: Final[str] = f"msumbench:{MEDICAL_DATASET}:"

#: ``summary_model`` -> the slug used in item ids. Fixed by hand so an id stays readable;
#: the live set must equal these keys exactly, so a ninth summarizer stops the load.
SUMMARIZER_SLUGS: Final[dict[str, str]] = {
    "models/gemini-1.5-pro-latest": "gemini15-pro",
    "anthropic/Claude-3.5-Sonnet": "claude35-sonnet",
    "openai/gpt-4o": "gpt-4o",
    "meta-llama/Llama-3.1-70B-Instruct": "llama31-70b",
    "Qwen/Qwen2.5-72B-Instruct": "qwen25-72b",
    "google/gemma-2-27b-it": "gemma2-27b",
    "facebook/bart-large-cnn": "bart-large-cnn",
    "csebuetnlp/mT5_multilingual_XLSum": "mt5-xlsum",
}

FAITHFUL: Final[int] = 1      # the file's convention: 1 = faithful, 0 = unfaithful
UNFAITHFUL: Final[int] = 0
NO_ERROR: Final[str] = "no error"

#: An unfaithful sentence's error type -> its class (paper, Appendix C).
ERROR_TYPE_TO_GOLD3: Final[dict[str, str]] = {
    "out-of-article error": "not_mentioned",
    "entity error": "contradicted",
    "relation error": "contradicted",
    "sentence error": "contradicted",
}
#: Every error-type value the mapping knows. Anything else stops the load.
KNOWN_ERROR_TYPES: Final[frozenset[str]] = frozenset({NO_ERROR, *ERROR_TYPE_TO_GOLD3})

# --- the live facts, asserted (fail loudly on drift, never adjust) -----------------------
EXPECTED_ROWS: Final[int] = 200            # 25 documents x 8 summarizers
EXPECTED_DOCUMENTS: Final[int] = 25
EXPECTED_CLAIMS: Final[int] = 1_071
#: label x error type over all 1,071 claims.
EXPECTED_LABEL_ERROR_PAIRS: Final[dict[tuple[int, str], int]] = {
    (FAITHFUL, NO_ERROR): 863,
    (UNFAITHFUL, "out-of-article error"): 75,
    (UNFAITHFUL, "entity error"): 44,
    (UNFAITHFUL, "relation error"): 29,
    (UNFAITHFUL, "sentence error"): 28,
    (UNFAITHFUL, NO_ERROR): 32,
}
#: The three-class mapping over all 1,071 claims, before any drop (``None`` = no class).
EXPECTED_GOLD_COUNTS: Final[dict[str | None, int]] = {
    "supported": 863, "contradicted": 101, "not_mentioned": 75, None: 32,
}
#: The audit's Table 2: band -> (claims, labelled faithful). Lengths are of ``input_text``.
EXPECTED_BAND_CLAIMS: Final[dict[str, tuple[int, int]]] = {
    "2.5K-5K": (50, 39), "5K-12K": (407, 344), "12K-20K": (388, 304), ">=20K": (226, 176),
}
#: The audit's Table 8: group -> (claims, faithful, unfaithful, documents).
EXPECTED_SECTION4: Final[dict[str, tuple[int, int, int, int]]] = {
    "repeats": (4, 2, 2, 2),
    "fragments": (2, 0, 2, 2),
}


class MSumBenchDataError(RuntimeError):
    """The release does not match what the audit and this loader assert about it."""


@dataclass(frozen=True)
class MSumBenchClaim:
    """One summary sentence with its document and both of its labels."""

    uid: str                 # the row's own id, e.g. "MSumBench_0200"
    doc_id: str              # PubMed Central id, e.g. "PMC2872831"
    summarizer: str          # `summary_model` as shipped
    sentence_idx: int        # 0-based position in the summary
    n_sentences: int         # sentences in that summary
    text: str                # the sentence, word for word
    document: str            # `input_text`, exactly as shipped
    fv_label: int            # 1 = faithful, 0 = unfaithful (the file's convention)
    fv_error_type: str
    gold_3class: str | None  # None: label 0 with error type "no error" — no class

    @property
    def item_id(self) -> str:
        return (f"{ID_PREFIX}{self.doc_id}:{SUMMARIZER_SLUGS[self.summarizer]}"
                f":s{self.sentence_idx:02d}")

    @property
    def cluster_id(self) -> str:
        return f"{ID_PREFIX}{self.doc_id}"


# --------------------------------------------------------------------------------------
# the label mapping
# --------------------------------------------------------------------------------------
def gold_of(fv_label: int, fv_error_type: str) -> str | None:
    """The three-class gold for one sentence, or ``None`` when it has no class.

    Raises:
        MSumBenchDataError: on a label outside {0, 1}, an error type the mapping does not
            know, or a faithful sentence that carries an error type.
    """
    if isinstance(fv_label, bool) or fv_label not in (FAITHFUL, UNFAITHFUL):
        raise MSumBenchDataError(f"fv_label must be 0 or 1, got {fv_label!r}")
    if fv_error_type not in KNOWN_ERROR_TYPES:
        raise MSumBenchDataError(
            f"unknown fv_error_type {fv_error_type!r}; the mapping knows "
            f"{sorted(KNOWN_ERROR_TYPES)}. STOP — a new error type needs a decision, "
            f"not a guess."
        )
    if fv_label == FAITHFUL:
        if fv_error_type != NO_ERROR:
            raise MSumBenchDataError(
                f"a sentence labelled faithful carries the error type {fv_error_type!r}"
            )
        return "supported"
    if fv_error_type == NO_ERROR:
        return None  # labelled unfaithful but "no error": the two disagree
    return ERROR_TYPE_TO_GOLD3[fv_error_type]


# --------------------------------------------------------------------------------------
# the audit's Section 4 removal rules — the one implementation, imported by the audit
# --------------------------------------------------------------------------------------
def is_citation_fragment(text: str) -> bool:
    """A sentence that is the summarisation prompt's "Text:" plus a bare citation.

    Two BART sentences consist of the word "Text:" carried over from the prompt followed by
    an author's name and "et al." — nothing in them to check.
    """
    return (text.startswith("Text:") and len(text.split()) <= 7
            and re.search(r"\bet al\s*\.\s*$", text) is not None)


def section4_removals(claims: Sequence[tuple[str, str, str, int]]) -> dict[str, list[int]]:
    """The audit's two removal groups, as indices into ``claims``.

    ``claims`` is a sequence of ``(doc_id, summary_model, sentence, fv_label)``.

    * ``repeats`` — every copy of a sentence written word for word more than once on the
      same document whose copies carry different labels: whatever a detector answers, one
      copy marks it wrong.
    * ``fragments`` — :func:`is_citation_fragment`.

    The audit's script imports it from here,
    so the rule a build applies is the rule the audit reports.
    """
    same_doc: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for d, model, s, x in claims:
        same_doc[(d, s)].append((model, x))
    conflict_texts = {k for k, v in same_doc.items() if len({x for _, x in v}) > 1}
    return {
        "repeats": [i for i, c in enumerate(claims) if (c[0], c[2]) in conflict_texts],
        "fragments": [i for i, c in enumerate(claims) if is_citation_fragment(c[2])],
    }


# --------------------------------------------------------------------------------------
# rows -> claims
# --------------------------------------------------------------------------------------
def claims_from_rows(rows: Sequence[dict[str, Any]]) -> list[MSumBenchClaim]:
    """Gate the medical rows and explode them into claims, in file then sentence order.

    Checks what every claim relies on, whatever the release: the medical rows are
    identifiable, every sentence carries exactly one label and one error type, the label
    direction holds (each row's stored faithfulness score equals its share of 1s), every
    document has exactly one summary per summarizer and identical stored copies of its
    text, and every summarizer has a slug. Census counts are :func:`load_msumbench_claims`'s.
    """
    datasets = {r.get("dataset") for r in rows}
    if MEDICAL_DATASET not in datasets:
        raise MSumBenchDataError(f"no `dataset` == {MEDICAL_DATASET!r} rows; found {sorted(map(str, datasets))}")
    med = [r for r in rows if r.get("dataset") == MEDICAL_DATASET]
    if {r["uid"] for r in med} != {r["uid"] for r in rows if r.get("domain") == MEDICAL_DOMAIN}:
        raise MSumBenchDataError(
            f"`dataset` == {MEDICAL_DATASET!r} and `domain` == {MEDICAL_DOMAIN!r} select different rows"
        )
    if len({r["uid"] for r in med}) != len(med):
        raise MSumBenchDataError("`uid` is not unique on the medical rows")

    for r in rows:  # the label direction, on every row of the file
        labels = r["fv_label"]
        if labels and abs(r["fv_faithfulness"] - sum(labels) / len(labels)) > 1e-9:
            raise MSumBenchDataError(
                f"{r['uid']}: the faithfulness score is not the share of label 1 — the "
                f"label direction (1 = faithful) cannot be confirmed"
            )

    unknown = sorted({r["summary_model"] for r in med} - set(SUMMARIZER_SLUGS))
    if unknown:
        raise MSumBenchDataError(f"summarizers without an id slug: {unknown}")
    if len(set(SUMMARIZER_SLUGS.values())) != len(SUMMARIZER_SLUGS):
        raise MSumBenchDataError("two summarizers share an id slug")

    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in med:
        by_doc[r["doc_id"]].append(r)
    models = sorted({r["summary_model"] for r in med})
    for doc, rs in by_doc.items():
        got = Counter(r["summary_model"] for r in rs)
        if sorted(got) != models or set(got.values()) != {1}:
            raise MSumBenchDataError(f"{doc}: summarizers {dict(got)}, expected one of each of {models}")
        if len({r["input_text"] for r in rs}) != 1:
            raise MSumBenchDataError(f"{doc}: the stored copies of the document text differ")

    claims: list[MSumBenchClaim] = []
    for r in med:
        sentences, labels, errors = r["summary_sentence"], r["fv_label"], r["fv_error_type"]
        if not isinstance(sentences, list) or not sentences:
            raise MSumBenchDataError(f"{r['uid']}: no summary sentences")
        if not (len(sentences) == len(labels) == len(errors)):
            raise MSumBenchDataError(
                f"{r['uid']}: {len(sentences)} sentences, {len(labels)} labels, "
                f"{len(errors)} error types"
            )
        for k, (sentence, x, e) in enumerate(zip(sentences, labels, errors, strict=True)):
            if not isinstance(sentence, str) or not sentence.strip():
                raise MSumBenchDataError(f"{r['uid']}: sentence {k} is empty")
            claims.append(MSumBenchClaim(
                uid=r["uid"], doc_id=r["doc_id"], summarizer=r["summary_model"],
                sentence_idx=k, n_sentences=len(sentences), text=sentence,
                document=r["input_text"], fv_label=x, fv_error_type=e,
                gold_3class=gold_of(x, e),
            ))
    if len({c.item_id for c in claims}) != len(claims):
        raise MSumBenchDataError("item_id is not unique across the medical claims")
    return claims


def _band(n_chars: int) -> str:
    # The project's six bands. Imported when needed, so that hydration, which loads this
    # module, does not also import the matched-arms sampler and its dependencies.
    from src.sample_matched_arms import arm_band
    return arm_band(n_chars)


def _check_census(claims: Sequence[MSumBenchClaim]) -> None:
    """The audit's counts, asserted. A drift means the release changed: stop."""
    def stop(what: str, got: Any, expected: Any) -> MSumBenchDataError:
        return MSumBenchDataError(
            f"MSumBench {what} changed: expected {expected}, got {got}. STOP and report — "
            f"do not adjust the expectation."
        )
    rows = len({c.uid for c in claims})
    docs = len({c.doc_id for c in claims})
    if rows != EXPECTED_ROWS:
        raise stop("medical summaries", rows, EXPECTED_ROWS)
    if docs != EXPECTED_DOCUMENTS:
        raise stop("documents", docs, EXPECTED_DOCUMENTS)
    if len(claims) != EXPECTED_CLAIMS:
        raise stop("claims", len(claims), EXPECTED_CLAIMS)
    pairs = dict(Counter((c.fv_label, c.fv_error_type) for c in claims))
    if pairs != EXPECTED_LABEL_ERROR_PAIRS:
        raise stop("label x error type counts", pairs, EXPECTED_LABEL_ERROR_PAIRS)
    gold = dict(Counter(c.gold_3class for c in claims))
    if gold != EXPECTED_GOLD_COUNTS:
        raise stop("three-class mapping", gold, EXPECTED_GOLD_COUNTS)
    bands: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for c in claims:
        cell = bands[_band(len(c.document))]
        cell[0] += 1
        cell[1] += c.fv_label == FAITHFUL
    got_bands = {b: tuple(v) for b, v in bands.items()}
    if got_bands != EXPECTED_BAND_CLAIMS:
        raise stop("claims per length band (claims, faithful)", got_bands, EXPECTED_BAND_CLAIMS)
    groups = section4_removals([(c.doc_id, c.summarizer, c.text, c.fv_label) for c in claims])
    got_s4 = {
        name: (len(idx), sum(claims[i].fv_label == FAITHFUL for i in idx),
               sum(claims[i].fv_label == UNFAITHFUL for i in idx),
               len({claims[i].doc_id for i in idx}))
        for name, idx in groups.items()
    }
    if got_s4 != EXPECTED_SECTION4:
        raise stop("Section 4 removal groups (claims, faithful, unfaithful, documents)",
                   got_s4, EXPECTED_SECTION4)
    if set(groups["repeats"]) & set(groups["fragments"]):
        raise MSumBenchDataError("a claim falls in both Section 4 removal groups")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_msumbench_claims(path: Path | str = DEFAULT_FILE) -> list[MSumBenchClaim]:
    """All 1,071 medical claims, in file then sentence order, with every census check.

    Raises:
        MSumBenchDataError: if the file is missing, is not the pinned release, or does not
            reproduce the audit's counts.
    """
    path = Path(path)
    if not path.is_file():
        raise MSumBenchDataError(
            f"{path} not found. Clone the release (see this module's docstring): "
            f"git clone https://github.com/DISL-Lab/MSumBench.git data/msumbench/repo"
        )
    digest = _sha256(path)
    if digest != RELEASE_SHA256:
        raise MSumBenchDataError(
            f"{path} has sha256 {digest}, not the release at commit {RELEASE_COMMIT[:7]} "
            f"({RELEASE_SHA256}). The release changed under the item files — stop."
        )
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    claims = claims_from_rows(rows)
    _check_census(claims)
    logger.info("loaded %d MSumBench medical claims over %d documents from %s",
                len(claims), len({c.doc_id for c in claims}), path)
    return claims


def claim_item(claim: MSumBenchClaim, *, with_text: bool = True) -> Item:
    """A claim with a class as a standard item. A claim without one is refused."""
    if claim.gold_3class is None:
        raise MSumBenchDataError(
            f"{claim.item_id} has no class (label {claim.fv_label}, error type "
            f"{claim.fv_error_type!r}) and cannot be an item"
        )
    item: Item = {
        "item_id": claim.item_id,
        "benchmark": "msumbench",
        # PubMed Central articles, like TRIVIA+'s CovidQA slice.
        "domain": "biomedical",
        "task_type": "summary_faithfulness",
        # One document carries 37-51 claims; they are not independent tests.
        "cluster_id": claim.cluster_id,
        "evidence": claim.document if with_text else None,
        "query": None,
        "candidate": claim.text if with_text else None,
        "gold_3class": claim.gold_3class,
        "gold_binary": derive_gold_binary(claim.gold_3class),
        "gold_label_source": (
            f"field=fv_label[{claim.sentence_idx}] value={claim.fv_label}; "
            f"field=fv_error_type[{claim.sentence_idx}] value={claim.fv_error_type!r}"
        ),
        "strata": {
            "uid": claim.uid,
            "doc_id": claim.doc_id,
            "summarizer": claim.summarizer,
            "sentence_idx": claim.sentence_idx,
            "n_sentences_in_summary": claim.n_sentences,
            "fv_label": claim.fv_label,
            "fv_error_type": claim.fv_error_type,
        },
        "evidence_chars": len(claim.document),
        "candidate_chars": len(claim.text),
        "sample_weight": 1.0,
    }
    validate_item(item)
    return item


def load_msumbench(*, with_text: bool = True, path: Path | str = DEFAULT_FILE) -> list[Item]:
    """Every medical claim that has a class, as standard items ordered by ``item_id``.

    1,039 of the 1,071: the 32 sentences labelled unfaithful with error type "no error"
    have no class and are not items. Nothing else is dropped here — the audit's Section 4
    rules and the de-duplication are a sampler's decision (:func:`section4_removals`).
    """
    claims = load_msumbench_claims(path)
    items = [claim_item(c, with_text=with_text) for c in claims if c.gold_3class is not None]
    items.sort(key=lambda i: i["item_id"])
    return items


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", default=str(DEFAULT_FILE))
    parser.add_argument("--limit", type=int, default=2, help="how many sample records to print")
    parser.add_argument("--no-text", action="store_true",
                        help="emit the committable form, with source text stripped")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    items = load_msumbench(with_text=not args.no_text, path=args.path)
    print(f"items      : {len(items)}")
    print(f"documents  : {len({i['cluster_id'] for i in items})}")
    print(f"gold_3class: {dict(Counter(i['gold_3class'] for i in items))}")
    print()
    for item in items[: args.limit]:
        shown: dict[str, Any] = dict(item)
        for field in ("evidence", "candidate"):
            value = shown[field]
            if isinstance(value, str) and len(value) > 200:
                shown[field] = value[:200] + f"  ... [{len(value)} chars total]"
        print(json.dumps(shown, indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
