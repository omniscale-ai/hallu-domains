"""The final matched benchmark as one self-contained file, and the digests every text is checked against.

The item files (``items/items_bandmatched_four_*.jsonl``) carry ids, labels, strata and lengths, and no
text: ``src.hydrate`` attaches the text at run time from the original datasets. This module adds three
things beside them, and changes nothing about them:

* **the text digests** (``items/items_bandmatched_four_text_sha256.jsonl``, committed): for every
  statement, the sha256 of its document, question and statement as the detector is given them, and of
  each picture a CAP document links. Hashes only, no text. Both ways of getting the text are checked
  against them, and a run stops on any difference: hydrate, and the file below.
* **the self-contained file** (``data/final_matched_benchmark/final_matched_benchmark.jsonl``, gitignored:
  it holds TRIVIA+ text, CC BY-NC-ND 4.0): one row per statement, both arms, every text included, both
  versions marked, usable with no code from this repository. CAP's pictures travel beside it in
  ``images/``, each row listing its own in reading order. ``DATA_CARD.md`` defines every
  field. Every text in it is taken from hydrate (the existing loaders), never from a new extraction, and the
  file is checked against a fresh hydrate before it is written.
* ``texts_from_file`` lets ``src.run --text-from`` take the text from that file instead of hydrate, checked
  against the same digests.

The final-benchmark pilot (``items/items_final_pilot_*.jsonl``) is 300 + 300 verbatim rows of the
complete version, so every run path treats its files exactly like the benchmark's (``is_final_family_file``):
the same digests, the same pictures, a fresh cache, both versions' tables; ``--check-run`` holds a pilot run to
the pilot's statements.

The big pilot (``items/items_final_bigpilot_*.jsonl``, 479 + 491 verbatim rows, the final-benchmark
pilot's 600 among them) is the statement set the paper reports. Its files take the same run
path, and ``--check-run`` holds a big-pilot run to its 970 statements. ``--check-run --cut-to-bigpilot`` checks a
run reused from the full benchmark (``STATEMENT_SETS``): the rows of runs made on the complete version are cut to
the big pilot by item id, the rows of runs made on the big pilot are taken whole, and every one of the 970 must
have exactly one row (a refusal row counts as present). ``--check-run --cut-to-pilot`` does the same onto the
final-benchmark pilot's 600 (GPT-6 Luna's pilot run 1 is its big-pilot run, cut).

    python -m src.final_benchmark --write-digests   # hydrate both files; write the committed digests (once)
    python -m src.final_benchmark --build           # hydrate, check the digests, write the file + card + images
    python -m src.final_benchmark --verify          # re-hydrate and compare with the written file

This module makes no API call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.artifacts import read_items, sha256_bytes, sha256_file, sidecar_path, write_sha256, write_text_retry
from src.loaders import cap_markdown
from src.paths import (FINAL_BENCHMARK_DIR, FINAL_BENCHMARK_FILE, FINAL_BENCHMARK_ITEMS, FINAL_BENCHMARK_SHA256,
                       FINAL_BENCHMARK_TEXT_DIGESTS, FINAL_BENCHMARK_THREECLASS_ITEMS,
                       FINAL_BENCHMARK_THREECLASS_SHA256, FINAL_BIGPILOT_ITEMS, FINAL_BIGPILOT_SHA256,
                       FINAL_PILOT_ITEMS, FINAL_PILOT_SHA256, OLDER_PILOT_ITEMS, OLDER_PILOT_SHA256)
from src.schema import TEXT_FIELDS, is_binary_only

logger = logging.getLogger(__name__)

__all__ = [
    "ALLOW_PILOTS_ENV",
    "CONTAINED_IN",
    "FinalBenchmarkError",
    "LENIENT_OF",
    "OLDER_PILOT_NAMES",
    "PILOT_RUN1_IS_CUT_MODELS",
    "PUBLISHED_ROWS_FIELD",
    "PLAIN_CONDITION",
    "ROUTE_NAMES",
    "SOURCE_PARTS",
    "STATEMENT_SETS",
    "VERSION_COMPLETE",
    "VERSION_THREE_CLASS",
    "bigpilot_items",
    "build_rows",
    "digest_record",
    "gold_2class",
    "is_final_benchmark_file",
    "is_final_bigpilot_file",
    "is_final_family_file",
    "is_final_pilot_file",
    "older_pilot_note",
    "older_pilot_of",
    "original_prompt_refusal",
    "pilot_items",
    "route_of",
    "rows_in_run",
    "run_refusal",
    "set_items",
    "statement_set_of",
    "read_text_digests",
    "refused_run",
    "texts_from_file",
    "three_class_ids",
    "verify_file",
    "verify_texts",
]

VERSION_COMPLETE: Final[str] = "complete"
VERSION_THREE_CLASS: Final[str] = "three_class"
#: The final grid's configurations run on the lenient + list prompt.
#: Each original condition -> its lenient + list version; this table is the one place that names them. The
#: originals are kept, untouched, and run only when asked for by name and with --original-prompt
#: (ORIGINAL_PROMPT=1 in the driver): `original_prompt_refusal` stops them on the final benchmark and its pilot.
#: Read by src/run.py (the refusal, and AN as the default condition there), scripts/run_final_benchmark.sh,
#: src/report_final.py (which domain gap is a main comparison) and analysis/final_benchmark_main.py (which run may
#: be registered under a configuration). The RefChecker wrapper (RC) keeps RefChecker's own prompts and is not
#: here, deliberately; the summary graph's judges are chosen by its runners, not by a condition.
LENIENT_OF: Final[dict[str, str]] = {"A": "AN", "AR": "ARN", "AC": "ACN", "BR": "BRN"}
#: The plain (raw) detector's condition on the final benchmark and its pilot: the lenient + list prompt.
PLAIN_CONDITION: Final[str] = LENIENT_OF["A"]


def original_prompt_refusal(condition: str, items_path: Path | str | None) -> str | None:
    """Why ``condition`` may not run on ``items_path`` unless asked for with --original-prompt, or None.

    On the final benchmark and its pilot every switched configuration runs its lenient + list condition by default;
    its original condition (a key of LENIENT_OF) is refused there, because a full run on the wrong prompt is an
    expensive mistake that raises no error. Any other item file, and any other condition, is not this check's
    business."""
    if condition not in LENIENT_OF or not is_final_family_file(items_path):
        return None
    return (f"--condition {condition} is an ORIGINAL prompt. On the final matched benchmark and its pilot this "
            f"configuration runs {LENIENT_OF[condition]}, the lenient + list prompt: use --condition "
            f"{LENIENT_OF[condition]}, or pass --original-prompt to run the original deliberately.")
ARMS: Final[tuple[str, str]] = ("scientific", "general")
FILE_FORMAT: Final[str] = "final_matched_benchmark/1"
IMAGES_DIRNAME: Final[str] = cap_markdown.IMAGES_SUBDIR
DATA_CARD: Final[Path] = FINAL_BENCHMARK_DIR / "DATA_CARD.md"

#: ``strata.arm_source`` -> (readable name, dataset, what a row's parent is). The order is the tables'.
SOURCE_PARTS: Final[dict[str, tuple[str, str, str]]] = {
    "climatecheck_test": ("ClimateCheck, test split", "ClimateCheck (rabuahmad/climatecheck)", "claim"),
    "climatecheck_train2026": ("ClimateCheck, train 2026 portion", "ClimateCheck (rabuahmad/climatecheck)", "claim"),
    "msumbench_medical": ("MSumBench medical", "MSumBench (DISL-Lab/MSumBench), medical domain", "summary"),
    "covidqa": ("TRIVIA+ CovidQA", "TRIVIA+ (amazon-science), CovidQA source", "response"),
    "cap_english": ("CAP English", "CAP (Helsinki-NLP/shroom_cap), English", "question"),
    "triviaplus_general": ("TRIVIA+ without CovidQA", "TRIVIA+ (amazon-science), every source but CovidQA",
                           "response"),
}


#: The source's own split where the row's strata do not carry one: ClimateCheck's two parts are its test
#: split and its train split's 2026 portion; MSumBench has no split.
_DATASET_SPLIT: Final[dict[str, str | None]] = {
    "climatecheck_test": "test", "climatecheck_train2026": "train", "msumbench_medical": None,
}


class FinalBenchmarkError(RuntimeError):
    """The texts, the digests, the file or the item files disagree. Never written past."""


# ---------------------------------------------------------------------------------------
# the item files, the versions, the digests
# ---------------------------------------------------------------------------------------
def _read_pinned(path: Path, want: str) -> list[dict[str, Any]]:
    got = sha256_file(path)
    if got != want:
        raise FinalBenchmarkError(f"{path} has sha256 {got}, not the frozen file ({want}) — stop")
    return read_items(path)


def complete_items() -> dict[str, list[dict[str, Any]]]:
    """Both arms of the complete version, as frozen."""
    return {arm: _read_pinned(FINAL_BENCHMARK_ITEMS[arm], FINAL_BENCHMARK_SHA256[arm]) for arm in ARMS}


def three_class_ids() -> set[str]:
    """The item ids of the three-class version, from its frozen files."""
    return {r["item_id"] for arm in ARMS
            for r in _read_pinned(FINAL_BENCHMARK_THREECLASS_ITEMS[arm], FINAL_BENCHMARK_THREECLASS_SHA256[arm])}


def is_final_benchmark_file(path: Path | str | None) -> bool:
    """Is ``path`` one of the complete version's item files — by name, or by content anywhere?"""
    if not path:
        return False
    path = Path(path)
    if path.name in {p.name for p in FINAL_BENCHMARK_ITEMS.values()}:
        return True
    return path.is_file() and sha256_file(path) in set(FINAL_BENCHMARK_SHA256.values())


def pilot_items() -> dict[str, list[dict[str, Any]]]:
    """Both halves of the final-benchmark pilot, as frozen."""
    return {arm: _read_pinned(FINAL_PILOT_ITEMS[arm], FINAL_PILOT_SHA256[arm]) for arm in ARMS}


def is_final_pilot_file(path: Path | str | None) -> bool:
    """Is ``path`` one of the final-benchmark pilot's two files — by name, or by content anywhere?"""
    if not path:
        return False
    path = Path(path)
    if path.name in {p.name for p in FINAL_PILOT_ITEMS.values()}:
        return True
    return path.is_file() and sha256_file(path) in set(FINAL_PILOT_SHA256.values())


def bigpilot_items() -> dict[str, list[dict[str, Any]]]:
    """Both halves of the big pilot, as frozen."""
    return {arm: _read_pinned(FINAL_BIGPILOT_ITEMS[arm], FINAL_BIGPILOT_SHA256[arm]) for arm in ARMS}


def is_final_bigpilot_file(path: Path | str | None) -> bool:
    """Is ``path`` one of the big pilot's two files — by name, or by content anywhere?"""
    if not path:
        return False
    path = Path(path)
    if path.name in {p.name for p in FINAL_BIGPILOT_ITEMS.values()}:
        return True
    return path.is_file() and sha256_file(path) in set(FINAL_BIGPILOT_SHA256.values())


def is_final_family_file(path: Path | str | None) -> bool:
    """The final benchmark's complete files, its pilot's or the big pilot's. The pilots' rows are
    verbatim rows of the benchmark, so every run path treats all three alike: the text digests, the pictures, a
    fresh cache, both versions' tables."""
    return is_final_benchmark_file(path) or is_final_pilot_file(path) or is_final_bigpilot_file(path)


#: The statement sets a run of the final family is made on, as named in messages and tables. ``final`` is
#: the complete version's 3,965 statements, ``pilot`` the final-benchmark pilot's 600, ``bigpilot`` the big
#: pilot's 970 (the statement set the paper reports).
STATEMENT_SETS: Final[dict[str, str]] = {"final": "the final benchmark", "pilot": "the final-benchmark pilot",
                                         "bigpilot": "the big pilot"}


def statement_set_of(path: Path | str | None) -> str | None:
    """Which statement set an item file holds: ``final``, ``pilot``, ``bigpilot``, or None for any other file.
    A path as a manifest records it (Windows separators included) is read as a path."""
    if not path:
        return None
    path = Path(str(path).replace("\\", "/"))
    if is_final_pilot_file(path):
        return "pilot"
    if is_final_bigpilot_file(path):
        return "bigpilot"
    if is_final_benchmark_file(path):
        return "final"
    return None


#: What each route is called where a comparison or a table names the route an answer came from (the model
#: key's ``provider_api``); a model key the registry does not know is shown as it is.
ROUTE_NAMES: Final[dict[str, str]] = {"claude_cli": "Claude Code CLI", "anthropic": "Anthropic API",
                                      "openai": "OpenAI API", "openrouter": "OpenRouter"}


def route_of(model_key: str | None) -> str:
    """``"claude-sonnet-5-5-cc (Claude Code CLI)"``: a prediction row's model key and the route it names."""
    from src.models import MODELS

    if not model_key:
        return "unknown route"
    spec = MODELS.get(model_key)
    return f"{model_key} ({ROUTE_NAMES.get(spec.provider_api, spec.provider_api)})" if spec else model_key


def set_items(statement_set: str) -> dict[str, list[dict[str, Any]]]:
    """The two halves of a statement set (``STATEMENT_SETS``), as frozen."""
    if statement_set == "pilot":
        return pilot_items()
    if statement_set == "bigpilot":
        return bigpilot_items()
    if statement_set == "final":
        return complete_items()
    raise FinalBenchmarkError(f"unknown statement set {statement_set!r}; expected one of {sorted(STATEMENT_SETS)}")


#: The statement sets each one lies inside. Every row of a set is a verbatim row of the sets named for it
#: (the final-benchmark pilot's 600 are among the big pilot's 970, and both among the final benchmark's 3,965), so a run
#: made on a larger set holds every statement of a smaller one and is cut to it by item id, with no call.
CONTAINED_IN: Final[dict[str, tuple[str, ...]]] = {"final": (), "bigpilot": ("final",), "pilot": ("bigpilot", "final")}

#: The models whose run 1 on the final-benchmark pilot is their big-pilot run cut to the pilot's
#: 600 statements, never a fresh run (their pilot runs 2 and 3 are made there). Pilot run 1 is refused for them alone.
PILOT_RUN1_IS_CUT_MODELS: Final[frozenset[str]] = frozenset({"gpt-6-luna"})


def refused_run(model: str, statement_set: str, run: int | str | None) -> str | None:
    """Why run ``run`` of ``model`` on ``statement_set`` (``STATEMENT_SETS``) is refused, or None when it may run.
    Every model runs on every statement set, on every route: the whole matched evaluation set (``final``), the
    evaluation subset (``bigpilot``) and the final-benchmark pilot. The one exception is run 1 of a
    ``PILOT_RUN1_IS_CUT_MODELS`` model on the final-benchmark pilot (a run number that is not given, or not a number,
    never counts as run 1)."""
    if statement_set not in STATEMENT_SETS:
        raise FinalBenchmarkError(f"unknown statement set {statement_set!r}; expected one of {sorted(STATEMENT_SETS)}")
    if statement_set == "pilot" and model in PILOT_RUN1_IS_CUT_MODELS:
        try:
            first = int(str(run).strip()) == 1
        except ValueError:
            first = False
        if first:
            return (f"{model}'s run 1 on the final-benchmark pilot is its big-pilot run cut to the pilot's 600 statements "
                    "(python -m src.report --cut with the pilot's two item files and the big-pilot run's two predictions "
                    "files), never a fresh run. Its pilot runs 2 and 3 are made here (RUN=2, RUN=3).")
    return None


#: Only the final-benchmark pilot and the big pilot run by default: the older pilots (`src.paths.OLDER_PILOT_ITEMS`)
#: are refused for every model on every route. A run on one is made only when that pilot is named explicitly, by
#: setting ``ALLOW_PILOTS`` to its name for that run (``og``, ``mirror``, or both, comma-separated). The
#: final-benchmark pilot and the big pilot are not older pilots.
#: Only a model call is refused: reports and analyses of finished runs read these files as before.
OLDER_PILOT_NAMES: Final[dict[str, str]] = {"og": "the original balanced pilot", "mirror": "the mirrored pilot"}
ALLOW_PILOTS_ENV: Final[str] = "ALLOW_PILOTS"


def older_pilot_of(path: Path | str | None) -> str | None:
    """Which older pilot an item file is (``og``, ``mirror``), by name or by content anywhere, or None."""
    if not path:
        return None
    path = Path(str(path).replace("\\", "/"))
    for name, files in OLDER_PILOT_ITEMS.items():
        if path.name in {p.name for p in files}:
            return name
    if path.is_file():
        digest = sha256_file(path)
        for name, digests in OLDER_PILOT_SHA256.items():
            if digest in digests:
                return name
    return None


def _allowed_pilots(environ: Mapping[str, str] | None) -> tuple[set[str], set[str]]:
    raw = (os.environ if environ is None else environ).get(ALLOW_PILOTS_ENV, "")
    names = {n.lower() for n in re.split(r"[,\s]+", raw) if n}
    return names & set(OLDER_PILOT_NAMES), names - set(OLDER_PILOT_NAMES)


def run_refusal(model: str, items_path: Path | str | None, run: int | str | None = None, *,
                environ: Mapping[str, str] | None = None) -> str | None:
    """Why ``model`` may not make calls on ``items_path``, or None when it may: the one check every entry point that
    calls a model over an item file asks before anything is read (src.run, src.generate_briefs, src.summary_graph.run,
    the graph generators, the summary-graph runners). A final-family file goes to `refused_run` (the drivers also pass
    the run number there, which these entry points do not know); an older pilot is refused unless ``ALLOW_PILOTS``
    names it. Any other item file is never refused."""
    statement_set = statement_set_of(items_path)
    if statement_set is not None:
        return refused_run(model, statement_set, run)
    pilot = older_pilot_of(items_path)
    if pilot is None:
        return None
    allowed, unknown = _allowed_pilots(environ)
    if unknown:
        return (f"{ALLOW_PILOTS_ENV} names {', '.join(sorted(unknown))}, which is not an older pilot; the older pilots "
                f"are {', '.join(OLDER_PILOT_NAMES)}.")
    if pilot in allowed:
        return None
    return (f"{items_path} is {OLDER_PILOT_NAMES[pilot]}. Only the final-benchmark pilot and the big pilot are run now"
            f"; an older pilot is run only when it is asked for by name, and then with "
            f"{ALLOW_PILOTS_ENV}={pilot} set for that run.")


def older_pilot_note(items_path: Path | str | None, *, environ: Mapping[str, str] | None = None) -> str:
    """The line a run on an older pilot records when ``ALLOW_PILOTS`` let it start ('' for any other file)."""
    pilot = older_pilot_of(items_path)
    if pilot is None or statement_set_of(items_path) is not None:
        return ""
    return (f"{items_path} is {OLDER_PILOT_NAMES[pilot]}, an older pilot, run because "
            f"{ALLOW_PILOTS_ENV}={pilot} was set (it was asked for by name)")


def text_sha256(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _images(item: Mapping[str, Any], image_root: Path | None) -> list[list[str]]:
    """``[[path, sha256], ...]`` for the pictures a CAP document links, in reading order."""
    if item["benchmark"] != "cap":
        return []
    root = cap_markdown.DEFAULT_MARKDOWN_DIR if image_root is None else image_root
    out = []
    for match in cap_markdown.IMAGE_LINK.finditer(item["evidence"] or ""):
        path = root / match.group(2)
        if not path.is_file():
            raise FinalBenchmarkError(f"{item['item_id']}: picture {match.group(2)} is not in {root}")
        out.append([match.group(2), sha256_file(path)])
    return out


def digest_record(item: Mapping[str, Any], image_root: Path | None = None) -> dict[str, Any]:
    """A hydrated statement's digests: its three texts, and each picture a CAP document links."""
    if any(item[f] is None for f in ("evidence", "candidate")):
        raise FinalBenchmarkError(f"{item['item_id']}: not hydrated")
    return {"item_id": item["item_id"],
            **{f"{f}_sha256": text_sha256(item[f]) for f in TEXT_FIELDS},
            "images": _images(item, image_root)}


def read_text_digests(path: Path = FINAL_BENCHMARK_TEXT_DIGESTS) -> dict[str, dict[str, Any]]:
    """The committed digests, keyed by item id; their sidecar is checked first."""
    from src.artifacts import verify_sha256

    if not path.exists():
        raise FinalBenchmarkError(f"{path} not found: write it once with `python -m src.final_benchmark "
                                  f"--write-digests`")
    if not verify_sha256(path):
        raise FinalBenchmarkError(f"{path} does not match its .sha256 sidecar — stop")
    return {r["item_id"]: r for r in read_items(path)}


def verify_texts(hydrated: Iterable[Mapping[str, Any]], *, digests: Mapping[str, Mapping[str, Any]] | None = None,
                 image_root: Path | None = None) -> int:
    """Stop unless every hydrated statement's texts and pictures are the committed ones. Returns how many."""
    digests = read_text_digests() if digests is None else digests
    bad, n = [], 0
    for item in hydrated:
        n += 1
        want = digests.get(item["item_id"])
        got = digest_record(item, image_root)
        if want != got:
            fields = sorted(k for k in got if want is None or want.get(k) != got[k])
            bad.append(f"{item['item_id']}: {', '.join(fields) or 'not in the digest file'}")
    if bad:
        raise FinalBenchmarkError(
            f"{len(bad)} statement(s) differ from the committed text digests ({FINAL_BENCHMARK_TEXT_DIGESTS}); "
            f"first few: {bad[:5]}. The text a detector would read is not the benchmark's — stop.")
    return n


def refuse_three_class_file(items_path: Path | str) -> None:
    """Stop on one of the three-class version's item files: it is never run on its own. For runners
    outside ``src.run`` (the summary-graph runners), which make the check ``src.run`` makes itself."""
    from src.paths import is_final_benchmark_threeclass_items

    path = Path(items_path)
    if is_final_benchmark_threeclass_items(path) or (
            path.is_file() and sha256_file(path) in set(FINAL_BENCHMARK_THREECLASS_SHA256.values())):
        raise FinalBenchmarkError(
            f"{path} is the final matched benchmark's THREE-CLASS version, which is never run on its own. Run "
            "the complete version's file (both halves): both versions' tables come from that one run.")


def check_runner_texts(items_path: Path | str, hydrated: Iterable[Mapping[str, Any]], spec: Any, *,
                       image_root: Path | None = None) -> str | None:
    """For runners outside ``src.run``, after hydration: on a final-benchmark item file (or its pilot's),
    stop unless every hydrated text is the committed one and, when a document carries pictures, the
    model reads them. Returns a line for the run's log, or None for any other item file (nothing is checked).

    ``image_root`` is the folder the pictures are read from: the self-contained file's folder when the texts
    came from it (``--text-from``). Pass it then: the default is ``CAP/markdown``, which a copy holding the
    self-contained file alone does not have, so it would stop on its first CAP picture."""
    if not is_final_family_file(items_path):
        return None
    hydrated = list(hydrated)
    n = verify_texts(hydrated, image_root=image_root)
    if any(cap_markdown.IMAGE_LINK.search(h.get("evidence") or "") for h in hydrated):
        from src.media import require_support
        require_support(spec)
    what = ("final-benchmark pilot" if is_final_pilot_file(items_path)
            else "big pilot" if is_final_bigpilot_file(items_path) else "final matched benchmark")
    return f"{what}: {n} hydrated statement(s) match the committed text digests"


# ---------------------------------------------------------------------------------------
# the labels, the parent
# ---------------------------------------------------------------------------------------
def gold_2class(item: Mapping[str, Any]) -> str:
    """``supported`` / ``unsupported``, from ``gold_binary`` (CAP's own label on its rows)."""
    from src.score import two_class_gold

    return "supported" if two_class_gold(dict(item)) == "0" else "unsupported"


def gold_raw(item: Mapping[str, Any]) -> str:
    """The label as the source dataset writes it."""
    strata, part = item["strata"], item["strata"]["arm_source"]
    if part in ("climatecheck_test", "climatecheck_train2026"):
        source = item["gold_label_source"]
        if not source.startswith("field=annotation value="):
            raise FinalBenchmarkError(f"{item['item_id']}: unexpected label source {source!r}")
        return source.split("value=", 1)[1].strip("'")
    if part in ("covidqa", "triviaplus_general"):
        return strata["sentence_label_raw"]
    if part == "msumbench_medical":
        return f"fv_label={strata['fv_label']}; fv_error_type={strata['fv_error_type']}"
    if part == "cap_english":
        return f"has_factual_mistakes={strata['has_factual_mistakes']}"
    raise FinalBenchmarkError(f"{item['item_id']}: unknown source part {part!r}")


def _parent_sources(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The parents' texts the item records do not carry, read through the loaders' own readers:
    TRIVIA+'s full answers, MSumBench's summaries, CAP's paper titles."""
    from src.loaders.cap_english import DEFAULT_REPO, load_release, paper_id
    from src.loaders.msumbench import SUMMARIZER_SLUGS, load_msumbench_claims
    from src.loaders.triviaplus import DEFAULT_PARQUET, _read_parquet

    parts = {i["strata"]["arm_source"] for i in items}
    out: dict[str, Any] = {"answers": {}, "summaries": {}, "titles": {}}
    if parts & {"covidqa", "triviaplus_general"}:
        df = _read_parquet(Path(DEFAULT_PARQUET))
        out["answers"] = {f"triviaplus:resp{int(r.response_id):04d}": r.answer for r in df.itertuples(index=False)}
    if "msumbench_medical" in parts:
        groups: dict[str, list[Any]] = defaultdict(list)
        for claim in load_msumbench_claims():
            groups[f"msumbench:pubmed:{claim.doc_id}:{SUMMARIZER_SLUGS[claim.summarizer]}"].append(claim)
        for key, claims in groups.items():
            claims.sort(key=lambda c: c.sentence_idx)
            if [c.sentence_idx for c in claims] != list(range(claims[0].n_sentences)):
                raise FinalBenchmarkError(f"{key}: the summary's sentences are not all there")
            out["summaries"][key] = [c.text for c in claims]
    if "cap_english" in parts:
        titles: dict[str, set[str]] = defaultdict(set)
        for row in load_release(Path(DEFAULT_REPO)):
            titles[paper_id(row)[0]].add(row["title"])
        if any(len(v) != 1 for v in titles.values()):
            raise FinalBenchmarkError("a CAP paper carries two titles")
        out["titles"] = {k: next(iter(v)) for k, v in titles.items()}
    return out


def parent_of(item: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """What the statement was taken from (DATA_CARD.md, "parent")."""
    strata, part = item["strata"], item["strata"]["arm_source"]
    kind = SOURCE_PARTS[part][2]
    if kind == "claim":
        return {"kind": "claim", "id": item["cluster_id"], "text": item["candidate"],
                "sentence_index": None, "n_sentences": None}
    if kind == "response":
        text = extra["answers"].get(item["cluster_id"])
        if text is None:
            raise FinalBenchmarkError(f"{item['item_id']}: no TRIVIA+ answer for {item['cluster_id']}")
        return {"kind": "response", "id": item["cluster_id"], "text": text,
                "sentence_index": strata["sentence_idx"], "n_sentences": strata["n_sentences_in_response"]}
    if kind == "summary":
        summary_id = item["item_id"].rsplit(":", 1)[0]
        sentences = extra["summaries"].get(summary_id)
        if sentences is None or sentences[strata["sentence_idx"]] != item["candidate"]:
            raise FinalBenchmarkError(f"{item['item_id']}: the summary does not hold this sentence where it says")
        return {"kind": "summary", "id": summary_id, "text": " ".join(sentences),
                "sentence_index": strata["sentence_idx"], "n_sentences": strata["n_sentences_in_summary"]}
    title = extra["titles"].get(strata["paper"])
    if title is None:
        raise FinalBenchmarkError(f"{item['item_id']}: no title for paper {strata['paper']}")
    return {"kind": "question", "id": item["cluster_id"], "text": item["query"], "sentence_index": None,
            "n_sentences": None, "answer_index": strata["index"], "paper_id": strata["paper"],
            "paper_title": title}


# ---------------------------------------------------------------------------------------
# the rows
# ---------------------------------------------------------------------------------------
def _image_entries(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    if item["benchmark"] != "cap":
        return []
    paper = cap_markdown.load_paper(item["strata"]["paper"])
    if paper.text != item["evidence"]:
        raise FinalBenchmarkError(f"{item['item_id']}: its evidence is not its paper's markdown")
    return [{"path": img.path, "sha256": img.sha256, "bytes": img.n_bytes, "media_type": img.media_type,
             "alt": img.alt} for img in paper.images]


def file_row(item: Mapping[str, Any], arm: str, versions: Sequence[str], extra: Mapping[str, Any]) -> dict[str, Any]:
    """One statement as the self-contained file writes it (field order is the data card's)."""
    strata, part = item["strata"], item["strata"]["arm_source"]
    if strata.get("arm") != arm or part not in SOURCE_PARTS:
        raise FinalBenchmarkError(f"{item['item_id']}: arm {strata.get('arm')!r} / part {part!r}")
    cap = item["benchmark"] == "cap"
    if cap != is_binary_only(item):
        raise FinalBenchmarkError(f"{item['item_id']}: CAP and the binary-only marker disagree")
    return {
        "item_id": item["item_id"],
        "arm": arm,
        "source_part": part,
        "source_part_name": SOURCE_PARTS[part][0],
        "dataset": SOURCE_PARTS[part][1],
        "dataset_split": _DATASET_SPLIT.get(part, strata.get("split")),
        "versions": list(versions),
        "cluster_id": item["cluster_id"],
        "parent": parent_of(item, extra),
        "query": item["query"],
        "candidate": item["candidate"],
        "evidence": item["evidence"],
        "evidence_chars": len(item["evidence"]),
        "images": _image_entries(item),
        "length_chars": item["evidence_chars"],
        "length_band": strata["arm_band"],
        "length_step": strata["arm_step"],
        "markdown_length_chars": cap_markdown.markdown_length(item["evidence"]) if cap else None,
        "candidate_chars": item["candidate_chars"],
        "gold_3class": item["gold_3class"],
        "gold_2class": gold_2class(item),
        "gold_binary": item["gold_binary"],
        "gold_raw": gold_raw(item),
        "gold_label_source": item["gold_label_source"],
        "text_sha256": {f: text_sha256(item[f]) for f in TEXT_FIELDS},
        "benchmark": item["benchmark"],
        "domain": item["domain"],
        "task_type": item["task_type"],
        "sample_weight": item["sample_weight"],
        "strata": strata,
        "format": FILE_FORMAT,
    }


def _hydrate_complete() -> dict[str, list[dict[str, Any]]]:
    from src.hydrate import hydrate

    return {arm: hydrate(rows) for arm, rows in complete_items().items()}


def build_rows(hydrated: Mapping[str, Sequence[Mapping[str, Any]]] | None = None) -> list[dict[str, Any]]:
    """Every statement of both arms as a file row, scientific arm first, each arm in its item file's order.
    The texts are hydrate's and are checked against the committed digests first."""
    hydrated = _hydrate_complete() if hydrated is None else hydrated
    for arm in ARMS:
        verify_texts(hydrated[arm])
    three = three_class_ids()
    extra = _parent_sources([i for arm in ARMS for i in hydrated[arm]])
    rows = []
    for arm in ARMS:
        for item in hydrated[arm]:
            versions = [VERSION_COMPLETE] + ([VERSION_THREE_CLASS] if item["item_id"] in three else [])
            rows.append(file_row(item, arm, versions, extra))
    if sum(VERSION_THREE_CLASS in r["versions"] for r in rows) != len(three):
        raise FinalBenchmarkError("the three-class version names a statement the complete version lacks")
    return rows


def serialize_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """One row per line, keys in the data card's order (insertion), compact."""
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


# ---------------------------------------------------------------------------------------
# the file's reader (src.run --text-from)
# ---------------------------------------------------------------------------------------
_ITEM_FIELDS: Final[tuple[str, ...]] = ("benchmark", "domain", "task_type", "cluster_id", "gold_3class",
                                        "gold_binary", "gold_label_source", "strata", "candidate_chars",
                                        "sample_weight")


def texts_from_file(path: Path | str, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``items`` (rows of the complete version's item files) with their texts taken from the self-contained
    file instead of hydrate. Every row must agree with its item record field by field, and every text and
    picture with the committed digests; the pictures are read from the ``images/`` folder beside the file."""
    path = Path(path)
    if not path.is_file():
        raise FinalBenchmarkError(f"{path} not found")
    sidecar = sidecar_path(path)
    if sidecar.exists() and sha256_file(path) != sidecar.read_text(encoding="utf-8").split()[0]:
        raise FinalBenchmarkError(f"{path} does not match its .sha256 sidecar — stop")
    by_id = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("format") != FILE_FORMAT:
                raise FinalBenchmarkError(f"{path}: a row of format {row.get('format')!r}, not {FILE_FORMAT}")
            by_id[row["item_id"]] = row
    out = []
    for item in items:
        row = by_id.get(item["item_id"])
        if row is None:
            raise FinalBenchmarkError(f"{item['item_id']} is not in {path}")
        differ = [f for f in _ITEM_FIELDS if row[f] != item[f]]
        if row["length_chars"] != item["evidence_chars"]:
            differ.append("length_chars")
        if differ:
            raise FinalBenchmarkError(f"{item['item_id']}: the file and the item file disagree on {differ}")
        filled = dict(item)
        for field in TEXT_FIELDS:
            filled[field] = row[field]
        out.append(filled)
    verify_texts(out, image_root=path.parent)
    return out


# ---------------------------------------------------------------------------------------
# writing and checking the file
# ---------------------------------------------------------------------------------------
def write_digests(force: bool = False) -> str:
    """Hydrate both complete files and write the committed digest file (refuses to overwrite)."""
    path = FINAL_BENCHMARK_TEXT_DIGESTS
    if path.exists() and not force:
        raise FinalBenchmarkError(f"{path} exists: the digests are written once. --force only after deciding the "
                                  f"benchmark's text has changed (a new benchmark, with fresh caches)")
    hydrated = _hydrate_complete()
    records = [digest_record(i) for arm in ARMS for i in hydrated[arm]]
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for r in records)
    write_text_retry(path, text)
    digest = write_sha256(path)
    logger.info("wrote %d digests to %s (sha256 %s)", len(records), path, digest)
    return digest


def write_file(rows: Sequence[Mapping[str, Any]], *, out_dir: Path = FINAL_BENCHMARK_DIR,
               force: bool = False) -> str:
    """Write the file, its sidecar, the pictures and the data card. Returns the file's sha256."""
    target = out_dir / FINAL_BENCHMARK_FILE.name
    if target.exists() and not force:
        raise FinalBenchmarkError(f"{target} exists — refusing to overwrite (pass --force after deciding to)")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = serialize_rows(rows)
    target.write_bytes(payload)
    digest = write_sha256(target)
    if digest != sha256_bytes(payload):
        raise FinalBenchmarkError(f"{target}: the bytes written and their sidecar disagree")
    images_dir = out_dir / IMAGES_DIRNAME
    images_dir.mkdir(exist_ok=True)
    wanted = {img["path"]: img["sha256"] for r in rows for img in r["images"]}
    for rel, sha in sorted(wanted.items()):
        source = cap_markdown.DEFAULT_MARKDOWN_DIR / rel
        dest = out_dir / rel
        if not dest.exists() or sha256_file(dest) != sha:
            shutil.copyfile(source, dest)
        if sha256_file(dest) != sha:
            raise FinalBenchmarkError(f"{dest}: the copied picture is not the one the rows name")
    stray = sorted(p.name for p in images_dir.iterdir() if f"{IMAGES_DIRNAME}/{p.name}" not in wanted)
    if stray and force:   # a rebuild after a redraw: the pictures of papers no longer drawn (copies of
        for name in stray:  # CAP/markdown's, in this build-output folder) go, so the folder is the rows'
            (images_dir / name).unlink()
        logger.info("removed %d picture(s) no row names from %s", len(stray), images_dir)
        stray = []
    if stray:
        raise FinalBenchmarkError(f"{images_dir} holds pictures no row names: {stray[:3]}")
    write_text_retry(out_dir / DATA_CARD.name, render_data_card(rows, digest))
    return digest


def verify_file(path: Path = FINAL_BENCHMARK_FILE, rows: Sequence[Mapping[str, Any]] | None = None) -> str:
    """Re-hydrate (unless ``rows`` are given) and require the written file to be those rows byte for byte, with
    every picture beside it. Returns the file's sha256."""
    rows = build_rows() if rows is None else rows
    if path.read_bytes() != serialize_rows(rows):
        raise FinalBenchmarkError(f"{path} differs from a fresh hydrate of both item files — stop")
    for row in rows:
        for img in row["images"]:
            if sha256_file(path.parent / img["path"]) != img["sha256"]:
                raise FinalBenchmarkError(f"{row['item_id']}: picture {img['path']} is missing or changed")
    return sha256_file(path)


# ---------------------------------------------------------------------------------------
# the data card (rendered; never hand-edited)
# ---------------------------------------------------------------------------------------
def _counts_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["| Arm | Source part | Complete version | Three-class version | Supported | Unsupported | "
             "Contradicted | Not mentioned |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for part, (name, _, _) in SOURCE_PARTS.items():
            sel = [r for r in rows if r["arm"] == arm and r["source_part"] == part]
            if not sel:
                continue
            two = Counter(r["gold_2class"] for r in sel)
            three = Counter(r["gold_3class"] for r in sel)
            lines.append(f"| {arm} | {name} | {len(sel):,} | {sum(VERSION_THREE_CLASS in r['versions'] for r in sel):,} | "
                         f"{two['supported']:,} | {two['unsupported']:,} | "
                         f"{three['contradicted'] if part != 'cap_english' else '–'} | "
                         f"{three['not_mentioned'] if part != 'cap_english' else '–'} |")
        sel = [r for r in rows if r["arm"] == arm]
        lines.append(f"| **{arm}** | **all** | **{len(sel):,}** | "
                     f"**{sum(VERSION_THREE_CLASS in r['versions'] for r in sel):,}** | | | | |")
    return lines


def render_data_card(rows: Sequence[Mapping[str, Any]], file_sha256: str) -> str:
    n_images = len({img["path"] for r in rows for img in r["images"]})
    out = [
        "# Final matched benchmark: data card",
        "",
        "One file, `final_matched_benchmark.jsonl`, holds every statement of the benchmark with all its text, one "
        "JSON object per line. CAP's documents link pictures (tables and figures) that sit in `images/` beside the "
        "file; nothing else is needed to use it.",
        "",
        f"- **Rows:** {len(rows):,} (scientific arm first, then general).",
        f"- **Pictures:** {n_images} in `images/`.",
        f"- **sha256 of the file:** `{file_sha256}`.",
        "",
        "## The two versions",
        "",
        "- **Complete version** (`\"complete\"` in `versions`): every row. Graded on two labels, *supported* and "
        "*unsupported* (`gold_2class`).",
        "- **Three-class version** (`\"three_class\"` in `versions`): a subset, graded on *supported*, *contradicted* "
        "and *not mentioned* (`gold_3class`). It leaves out every CAP answer (CAP gives only two labels) and some "
        "general statements of the two longest length bands, so that both arms keep the same length and label mix.",
        "",
        *_counts_table(rows),
        "",
        "## Fields",
        "",
        "| Field | Meaning |",
        "|---|---|",
        "| `item_id` | The statement's identifier, the source's own ids joined: e.g. `climatecheck:test:claim0025:abs0010248`, "
        "`triviaplus:test:resp2579:sent00`, `msumbench:pubmed:PMC2872831:bart-large-cnn:s00`, `cap:en-train-0`. |",
        "| `arm` | `scientific` or `general`. |",
        "| `source_part` / `source_part_name` | Which source and partition the statement comes from (six parts, table "
        "above). |",
        "| `dataset` / `dataset_split` | The original dataset, and its own split (`null` for MSumBench, which has "
        "none). For ClimateCheck the train split's rows are its 2026 portion. |",
        "| `versions` | `[\"complete\"]` or `[\"complete\", \"three_class\"]`. |",
        "| `cluster_id` | The group of statements that are not independent tests: a claim (ClimateCheck), a model "
        "answer (TRIVIA+, CovidQA), an article (MSumBench) or a paper (CAP). Uncertainty is estimated by resampling "
        "whole clusters. |",
        "| `parent` | What the statement was taken from (next section): `kind`, `id`, `text`, and `sentence_index` / "
        "`n_sentences` where the statement is one sentence of it. |",
        "| `query` | The question the statement answers; `null` where there is none (ClimateCheck, MSumBench). |",
        "| `candidate` | The statement being judged. |",
        "| `evidence` | The full document the statement is judged against. For CAP, the paper's main text as "
        "markdown, its tables and figures linked in place as `![alt](images/<name>.jpg)`. |",
        "| `evidence_chars` | Characters in `evidence` as given here. |",
        "| `images` | CAP only (empty elsewhere): every picture `evidence` links, in reading order, with `path` "
        "(relative to this folder), `sha256`, `bytes`, `media_type` and the link's `alt` text. |",
        "| `length_chars` | The document length the benchmark's length groups use. Equal to `evidence_chars` except "
        "for CAP, where it is the length of the paper's markdown, counted as `markdown_length_chars` counts it "
        "(picture links removed, every run of whitespace counted as one character). |",
        "| `length_band` / `length_step` | The length group: `<1K`, `1K-2.5K`, `2.5K-5K`, `5K-12K`, `12K-20K`, "
        "`>=20K`; inside `>=20K` the step `20K-40K`, `40K-60K`, `60K-80K` or `>=80K` (below 20K the step is the "
        "band). |",
        "| `markdown_length_chars` | CAP only: the markdown's length with picture links removed and every run of "
        "whitespace counted as one character. `null` elsewhere. |",
        "| `candidate_chars` | Characters in `candidate`. |",
        "| `gold_3class` | `supported`, `contradicted` or `not_mentioned`; `null` for CAP. |",
        "| `gold_2class` | `supported` or `unsupported` (contradicted and not mentioned are both unsupported; a CAP "
        "answer with a factual mistake is unsupported). |",
        "| `gold_binary` | `gold_2class` as a number: 0 supported, 1 unsupported. |",
        "| `gold_raw` | The label as the source dataset writes it. |",
        "| `gold_label_source` | Which field of the source the label was read from. |",
        "| `text_sha256` | sha256 of `evidence`, `query` and `candidate`, to check a copy. |",
        "| `benchmark` / `domain` / `task_type` | The source benchmark, its domain, and the kind of statement. |",
        "| `sample_weight` | 1.0 for every row. |",
        "| `strata` | Every grouping field of the source, as built (for example ClimateCheck's narrative codes, "
        "TRIVIA+'s generating model, MSumBench's summarizer and error type, CAP's answering model). |",
        "| `format` | The file's format version. |",
        "",
        "## What `parent` is, per source",
        "",
        "| Source | `parent.kind` | `parent.text` | Position |",
        "|---|---|---|---|",
        "| ClimateCheck | `claim` | the claim; the statement is the claim itself, checked against one abstract | – |",
        "| TRIVIA+ (and its CovidQA part) | `response` | the model's whole answer | `sentence_index` of "
        "`n_sentences` |",
        "| MSumBench | `summary` | the model's whole summary: its sentences as the benchmark ships them, joined "
        "with single spaces | `sentence_index` of `n_sentences` |",
        "| CAP | `question` | the question the answer was written to; `answer_index` is the answer's own id in "
        "CAP, `paper_id` the paper's ACL Anthology ID, `paper_title` its title | – |",
        "",
        "## Licences",
        "",
        "- **TRIVIA+** (both TRIVIA+ parts): CC BY-NC-ND 4.0. No derivative may be shared publicly; this file "
        "contains TRIVIA+ text and is for private use and private sharing only.",
        "- **ClimateCheck**: MIT (the dataset's Hugging Face metadata).",
        "- **MSumBench**: its release states no licence.",
        "- **CAP**: its GitHub release has no licence file; its Hugging Face copy is MPL-2.0. The papers' text is the "
        "papers' own, under the licences the ACL Anthology states for them.",
        "",
    ]
    return "\n".join(out)


#: Conditions whose every answered statement is exactly one cached call (no extraction, no generation
#: stage sharing the cache), so the cache must hold one entry per answered statement.
#: MGN too — MVKG's extraction runs on MVKG's server, so this run's cache holds its judge calls only.
ONE_CALL_CONDITIONS: Final[frozenset[str]] = frozenset({"A", "AR", "AC", "AL", "AN", "ARN", "ACN", "MGN", "UN"})
#: parse_status values whose call left no cache entry: failures are never cached, a skip made no call.
#: (A time-limit skip, a --skip-item and an exhausted retry are all written as "client_error".)
_UNCACHED_STATUSES: Final[frozenset[str]] = frozenset({"client_error"})


def _manifest_set(path: Path | str, manifest_dir: Path | str) -> str | None:
    """The statement set the run behind one predictions file was made on, from its manifest's item file
    (``statement_set_of``); None when no manifest is on disk."""
    from src.report import run_id_from_predictions

    rid = run_id_from_predictions(Path(path))
    manifest = Path(manifest_dir) / f"{rid}.json" if rid else None
    if manifest is None or not manifest.is_file():
        return None
    items_path = json.loads(manifest.read_text(encoding="utf-8")).get("items_path")
    return statement_set_of(items_path) or "final"


#: A copy of the repository may publish only part of a run's prediction rows (its rows for one statement set). The
#: run's manifest then records how many rows the whole run had under this field, so a cut reports the same counts as it
#: does on the whole run.
PUBLISHED_ROWS_FIELD: Final[str] = "published_rows"


def rows_in_run(path: Path | str, n_rows: int, manifest_dir: Path | str = "manifest") -> int:
    """How many prediction rows the run behind one predictions file holds: ``n_rows`` (the rows in the file), or the
    whole run's count its manifest records when the file holds only part of the run (:data:`PUBLISHED_ROWS_FIELD`)."""
    from src.report import run_id_from_predictions

    rid = run_id_from_predictions(Path(path))
    manifest = Path(manifest_dir) / f"{rid}.json" if rid else None
    if manifest is None or not manifest.is_file():
        return n_rows
    whole = (json.loads(manifest.read_text(encoding="utf-8")).get(PUBLISHED_ROWS_FIELD) or {}).get("rows_in_run")
    return whole if isinstance(whole, int) and not isinstance(whole, bool) and whole >= n_rows else n_rows


def run_benchmark(predictions: Sequence[Path | str], manifest_dir: Path | str = "manifest") -> str:
    """Which statement set a run was made on, from the item files its manifests name: ``"pilot"`` when every
    half ran on the final-benchmark pilot, ``"bigpilot"`` when every half ran on the big pilot,
    else ``"final"`` (also when no manifest is on disk, as before the pilots existed). Stops on halves made on
    different ones (a full-benchmark run reused on the big pilot is checked with ``cut_to="bigpilot"``, a run reused
    on the final-benchmark pilot with ``cut_to="pilot"``)."""
    kinds = {k for k in (_manifest_set(path, manifest_dir) for path in predictions) if k is not None}
    if len(kinds) > 1:
        names = " and ".join(STATEMENT_SETS[k] for k in sorted(kinds))
        if "pilot" in kinds:
            hint = ("; a run reused on the final-benchmark pilot (cut from the big pilot or the full benchmark) is "
                    "checked with --cut-to-pilot")
        elif "bigpilot" in kinds:
            hint = "; a full-benchmark run reused on the big pilot is checked with --cut-to-bigpilot"
        else:
            hint = ""
        raise FinalBenchmarkError(f"the halves were run on different statement sets ({names}): a run's halves are "
                                  "one statement set" + hint)
    return kinds.pop() if kinds else "final"


def check_run(predictions: Sequence[Path | str], cache_dir: Path | str | None,
              manifest_dir: Path | str = "manifest", *, cut_to: str | None = None) -> tuple[list[str], list[str]]:
    """After a run on the final matched benchmark, its pilot or the big pilot (both halves): ``(problems, report
    lines)``.

    * every statement of the run's statement set (by the runs' manifests: the complete version's 3,965, the
      pilot's 600 or the big pilot's 970) has exactly one prediction row, and no row lies outside it;
    * the run's cache holds one entry per answered statement when the condition makes one call per statement
      (a cache shared with an earlier run would hold more, and its answers would have been re-served).

    ``cut_to="bigpilot"``: a run reused on the big pilot. The rows of every file whose run was made on
    the complete version are cut to the big pilot's statements by item id (the rows left out are counted, never a
    problem); a file whose run was made on the big pilot is taken whole. Every one of the 970 must still have
    exactly one row (a refusal row counts as present). The cache is checked against the rows of the files made on
    the big pilot only (a cut file's answers were checked when its own run was made); with no such file there is
    nothing new to check, and ``cache_dir`` may be None.
    ``cut_to="pilot"``: the same onto the final-benchmark pilot's 600, from runs made on a set it lies
    inside (``CONTAINED_IN``: the big pilot or the complete version), as GPT-6 Luna's pilot run 1 is.
    """
    from src.paths import resolve_cache_dir

    made_on_name = {"final": "the final matched benchmark", "bigpilot": "the big pilot"}
    fresh: list[dict[str, Any]] = []         # rows of files made on the statement set itself
    cut_kept: list[dict[str, Any]] = []      # rows of files made on a set containing it, cut (cut_to only)
    cut_total, cut_files, cut_from = 0, [], set()
    if cut_to is not None:
        if cut_to not in ("bigpilot", "pilot"):
            raise FinalBenchmarkError(f"a cut is defined onto the big pilot or the final-benchmark pilot only, not "
                                      f"{cut_to!r}")
        benchmark = cut_to
        want = {r["item_id"] for arm in ARMS for r in set_items(cut_to)[arm]}
        for path in predictions:
            made_on = _manifest_set(path, manifest_dir)
            rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
            if made_on in CONTAINED_IN[cut_to]:
                cut_total += rows_in_run(path, len(rows), manifest_dir)
                cut_kept += [r for r in rows if r["item_id"] in want]
                cut_files.append(Path(path).name)
                cut_from.add(made_on)
            elif made_on == cut_to:
                fresh += rows
            else:
                takes = ("the final matched benchmark's complete files (cut) or on the big pilot (whole) only"
                         if cut_to == "bigpilot" else
                         "the big pilot or the final matched benchmark's complete files (cut) or on the "
                         "final-benchmark pilot (whole) only")
                raise FinalBenchmarkError(
                    f"{Path(path).name}: " + ("no manifest on disk" if made_on is None else
                                              f"its run was made on {STATEMENT_SETS[made_on]}")
                    + f": a cut to {STATEMENT_SETS[cut_to]} takes runs made on {takes}")
    else:
        benchmark = run_benchmark(predictions, manifest_dir)
        for path in predictions:
            fresh += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
                      if line.strip()]
        want = {r["item_id"] for arm in ARMS for r in set_items(benchmark)[arm]}
    rows = cut_kept + fresh
    ids = [r["item_id"] for r in rows]
    what = STATEMENT_SETS[benchmark]
    problems: list[str] = []
    dup = sorted(i for i, n in Counter(ids).items() if n > 1)
    missing, outside = want - set(ids), set(ids) - want
    if dup:
        problems.append(f"{len(dup)} statement(s) have more than one prediction row (first: {dup[:3]})")
    if missing:
        every = "every big-pilot statement" if cut_to == "bigpilot" else f"every statement of {what}"
        problems.append(f"{len(missing)} statement(s) have no prediction row: a half is missing or unfinished"
                        + (f" (a cut run must hold {every}: stop and ask before going on)"
                           if cut_to is not None and cut_kept else ""))
    if outside:
        problems.append(f"{len(outside)} prediction row(s) are for statements outside {what}")
    status = Counter(r.get("parse_status") for r in rows)
    lines = [f"{what}: {len(set(ids) & want):,} of {len(want):,} statements have a prediction row; "
             f"by status: {dict(sorted(status.items(), key=lambda kv: str(kv[0])))}"]
    if cut_to is not None:
        sources = " and ".join(made_on_name[s] for s in ("final", "bigpilot") if s in cut_from) or made_on_name["final"]
        section, kind = ("", "big-pilot") if cut_to == "bigpilot" else ("", "final-benchmark pilot")
        lines.append(f"cut{section}: {len(cut_kept):,} of the {cut_total:,} rows of {len(cut_files)} file(s) made on "
                     f"{sources} are {kind} statements and are kept, the other "
                     f"{cut_total - len(cut_kept):,} are left out ({', '.join(cut_files) or 'none'}); "
                     f"{len(fresh):,} row(s) from file(s) made on {what}")
    if cut_to is not None and not fresh:
        lines.append(f"no file was made on {what}: no new call to check against a cache")
        return problems, lines
    if cache_dir is None:
        raise FinalBenchmarkError("--check-run needs the run's --cache-dir")
    status = Counter(r.get("parse_status") for r in fresh)
    answered = sum(n for s, n in status.items() if s not in _UNCACHED_STATUSES)
    root = resolve_cache_dir(str(cache_dir))
    # (a name starting with '.' is no entry: macOS writes '._<name>' companions on exFAT disks and network shares)
    entries = sum(1 for p in root.rglob("*.json") if not p.name.startswith(".")) if root.is_dir() else 0
    conditions = {r.get("prompt_condition") for r in fresh} | {None}
    detectors = {r.get("detector") or "direct" for r in fresh}
    one_call = conditions - {None} <= ONE_CALL_CONDITIONS and detectors == {"direct"}
    lines.append(f"cache {root}: {entries:,} entries; answered statements (a cached call each): {answered:,}")
    if one_call and entries != answered:
        problems.append(f"the cache holds {entries:,} entries for {answered:,} answered statements: it is not one "
                        "to one, so it was shared with another run or holds calls this run did not score")
    elif not one_call:
        lines.append("this condition makes more than one call per statement: the cache is not checked one to one")
    return problems, lines


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-digests", action="store_true", help="write the committed text digests (once)")
    mode.add_argument("--build", action="store_true", help="write the self-contained file, its pictures and card")
    mode.add_argument("--verify", action="store_true", help="re-hydrate and compare with the written file")
    mode.add_argument("--check-run", nargs="+", metavar="PREDICTIONS",
                      help="after a run: both halves' predictions files (with --cache-dir)")
    parser.add_argument("--cache-dir", help="the run's own cache (for --check-run)")
    cut = parser.add_mutually_exclusive_group()
    cut.add_argument("--cut-to-bigpilot", action="store_true",
                     help="with --check-run: a run REUSED on the big pilot. Files of runs made on the "
                          "final matched benchmark are cut to the big pilot's statements, files of runs made on "
                          "the big pilot are taken whole, and every big-pilot statement must have one row. "
                          "--cache-dir is then needed only when a file was made on the big pilot")
    cut.add_argument("--cut-to-pilot", action="store_true",
                     help="with --check-run: a run REUSED on the final-benchmark pilot (GPT-6 Luna's "
                          "pilot run 1 is its big-pilot run). Files of runs made on the big pilot or the final "
                          "matched benchmark are cut to the pilot's 600 statements, files of runs made on the pilot "
                          "are taken whole; --cache-dir as with --cut-to-bigpilot")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    cut_to = "bigpilot" if args.cut_to_bigpilot else "pilot" if args.cut_to_pilot else None
    if cut_to is not None and not args.check_run:
        parser.error(f"--cut-to-{cut_to} goes with --check-run")
    # (before the check too: its warning-sign lines would stop a cp1252 console that no driver set to UTF-8)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.check_run:
        if not args.cache_dir and cut_to is None:
            parser.error("--check-run needs the run's --cache-dir")
        try:
            problems, lines = check_run(args.check_run, args.cache_dir, cut_to=cut_to)
        except FinalBenchmarkError as exc:
            print(f"⛔ {exc}")
            return 1
        print("\n".join(lines))
        for problem in problems:
            print(f"⛔ {problem}")
        return 1 if problems else 0
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        if args.write_digests:
            print(f"wrote {FINAL_BENCHMARK_TEXT_DIGESTS} (sha256 {write_digests(force=args.force)})")
        elif args.build:
            rows = build_rows()
            digest = write_file(rows, force=args.force)
            print(f"wrote {FINAL_BENCHMARK_FILE} ({len(rows):,} rows, sha256 {digest}), its pictures and data card")
            print(f"checked against a fresh hydrate: sha256 {verify_file(rows=rows)}")
        else:
            print(f"{FINAL_BENCHMARK_FILE} matches a fresh hydrate: sha256 {verify_file()}")
    except (FinalBenchmarkError, cap_markdown.CapMarkdownError) as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
