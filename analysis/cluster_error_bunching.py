"""Do statements that share a source go wrong together? A group-by-group count against random shuffles.

The question: is the cluster bootstrap's grouping backed by the data? For every source of the final matched
benchmark, count the groups (claims, articles, papers, answers, documents) Sonnet 5.5 got completely right and the
groups it got more than half wrong, and compare both counts with what random spreading of the same errors gives.

* Right or wrong: the three-class answer against the three-class gold label; CAP, which has two labels only, on
  supported vs. unsupported (``FB.gold_2class``).
* Groups: the benchmark's own ``cluster_id`` (ClimateCheck claim, MSumBench article, CAP paper, TRIVIA+ and CovidQA
  answer) and, for TRIVIA+ and CovidQA, the document (``evidence_sha256`` in the committed text digests).
* Counts: over groups of two or more statements, those with no wrong statement and those with more than half wrong.
* The shuffle: inside one source, the right/wrong marks of the statements that share a gold label (and, in the length
  checks, a length band or a tenth of that source's length range) are dealt back to those statements in a random
  order; 5,000 shuffles, seed 20260731. Every group keeps its size and labels, every label keeps its errors.
  p = (1 + shuffles with a count at least the real one) / (1 + shuffles), one-sided.
* The doc's summary is written prose. ``check_prose`` stops the render when a result no longer reads the way the
  prose says (rewrite the prose then; never loosen the check to let a stale sentence through).

Renders the write-up cluster-error-bunching-sonnet55.md. Reads committed files only; makes no API call.

    python -m analysis.cluster_error_bunching            # writes the doc
    python -m analysis.cluster_error_bunching --dry-run  # prints it, writes nothing
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Final, Hashable, Mapping, Sequence

import numpy as np

from analysis.climatecheck_partitions import LABEL_WORDS, _table
from analysis.domain_gap_least_exposed import CONFIG, CONFIG_WORDS, GEN_PREDICTIONS, SCI_PREDICTIONS
from analysis.final_benchmark_stats import load_run
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src.artifacts import configure_console, write_text_retry
from src.paths import final_md
from src.report import run_id_from_predictions
from src.sample_matched_arms import ARM_BAND_NAMES
from src.score import SEED

__all__ = ["SHUFFLES", "check_prose", "deal", "group_counts", "main", "render", "shuffle_test"]

logger = logging.getLogger(__name__)

DOC_STEM: Final[str] = "cluster-error-bunching-sonnet55"
MARKER: Final[str] = ("<!-- Rendered by `python -m analysis.cluster_error_bunching`: "
                      "edit the script, not this file. -->")

SHUFFLES: Final[int] = 5_000
ALPHA: Final[float] = 0.05
#: Below this many groups of two or more statements, a count says little either way; such rows are marked.
MIN_GROUPS: Final[int] = 20

SOURCE_WORDS: Final[dict[str, str]] = {
    "climatecheck_test": "ClimateCheck test", "climatecheck_train2026": "ClimateCheck train-2026",
    "msumbench_medical": "MSumBench medical", "cap_english": "CAP", "covidqa": "CovidQA",
    "triviaplus_general": "TRIVIA+"}
BAND_WORDS: Final[dict[str, str]] = dict(zip(
    ARM_BAND_NAMES, ("under 1K", "1K to 2.5K", "2.5K to 5K", "5K to 12K", "12K to 20K", "20K and over"), strict=True))


@dataclass(frozen=True)
class Grouping:
    source: str
    key: str            # "cluster" (the benchmark's cluster_id) or "document" (the evidence text's sha256)
    one: str            # what one group is, e.g. "claim"
    many: str           # plural, e.g. "claims"

    @property
    def name(self) -> str:
        return f"{SOURCE_WORDS[self.source]} {self.many}"


GROUPINGS: Final[tuple[Grouping, ...]] = (
    Grouping("climatecheck_test", "cluster", "claim", "claims"),
    Grouping("climatecheck_train2026", "cluster", "claim", "claims"),
    Grouping("msumbench_medical", "cluster", "article", "articles"),
    Grouping("cap_english", "cluster", "paper", "papers"),
    Grouping("covidqa", "cluster", "answer", "answers"),
    Grouping("covidqa", "document", "document", "documents"),
    Grouping("triviaplus_general", "cluster", "answer", "answers"),
    Grouping("triviaplus_general", "document", "document", "documents"),
)
CC_TEST, CC_TRAIN, _MSUM, _CAP, _COVID_ANSWER, _COVID_DOC, TP_ANSWER, TP_DOC = GROUPINGS
EXAMPLE: Final[Grouping] = CC_TEST
#: What the prose says about each grouping (``reading``). ``check_prose`` stops the render on any difference.
EXPECTED: Final[dict[Grouping, str]] = {
    CC_TEST: "together", CC_TRAIN: "together", _MSUM: "no sign", _CAP: "too few", _COVID_ANSWER: "too few",
    _COVID_DOC: "no sign", TP_ANSWER: "mixed", TP_DOC: "together"}

#: (key, words): what the shuffle keeps fixed besides the source.
VARIANTS: Final[tuple[tuple[str, str], ...]] = (
    ("label", "label kept"), ("band", "label and length band kept"), ("tenth", "label and tenth of length kept"))


class BunchingError(RuntimeError):
    """The runs or the items are not what this doc is about, or the results no longer match its prose. Stop."""


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
@dataclass
class Statement:
    source: str
    cluster: str
    document: str
    label: str          # gold label: three classes, or supported / unsupported on a two-class source (CAP)
    two_class: bool
    wrong: int
    band: str
    chars: int
    tenth: int = -1


def load(sci: Path, gen: Path, manifest_dir: Path) -> tuple[list[Statement], Counter, list[str]]:
    """(answered statements, prediction-file order; missing answers per source; run ids)."""
    run = load_run([sci, gen], manifest_dir=manifest_dir)            # final benchmark, one configuration, no repeats
    for path in (sci, gen):
        manifest = json.loads((manifest_dir / f"{run_id_from_predictions(path)}.json").read_text(encoding="utf-8"))
        for field_name, want in CONFIG.items():
            if manifest.get(field_name) != want:
                raise BunchingError(f"{path}: {field_name} is {manifest.get(field_name)!r}, not {want!r}")
    complete = FB.complete_items()                                   # pinned by sha256
    items = {r["item_id"]: r for arm in FB.ARMS for r in complete[arm]}
    digests = FB.read_text_digests()                                 # checked against its sidecar
    rows: list[Statement] = []
    missing: Counter = Counter()
    seen: set[str] = set()
    for path in (sci, gen):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pred = json.loads(line)
            item = items.get(pred["item_id"])
            if item is None:
                raise BunchingError(f"{path}: {pred['item_id']} is not in the final benchmark")
            seen.add(item["item_id"])
            if pred.get("gold_3class") != item["gold_3class"]:
                raise BunchingError(f"{item['item_id']}: prediction row gold {pred.get('gold_3class')!r} != item file's")
            source = item["strata"]["arm_source"]
            verdict = run.verdicts.get(item["item_id"])
            if verdict is None:
                missing[source] += 1
                continue
            if item["gold_3class"] is not None:
                label, two, wrong = item["gold_3class"], False, int(verdict != item["gold_3class"])
            else:                                                    # binary-only (CAP): supported vs. unsupported
                label, two = FB.gold_2class(item), True
                wrong = int(label != ("supported" if verdict == "supported" else "unsupported"))
            rows.append(Statement(source=source, cluster=item["cluster_id"],
                                  document=digests[item["item_id"]]["evidence_sha256"], label=label, two_class=two,
                                  wrong=wrong, band=item["strata"]["arm_band"], chars=int(item["evidence_chars"])))
    for item_id, item in items.items():
        if item_id not in seen:
            missing[item["strata"]["arm_source"]] += 1
    covered = {g.source for g in GROUPINGS}
    present = {r.source for r in rows}
    if present != covered:
        raise BunchingError(f"sources in the run {sorted(present)} are not the ones this doc covers {sorted(covered)}")
    for source in present:                                           # a tenth of each source's own length range
        chars = [r.chars for r in rows if r.source == source]
        cuts = np.percentile(chars, np.arange(10, 100, 10))
        for r in rows:
            if r.source == source:
                r.tenth = int(np.searchsorted(cuts, r.chars, side="right"))
    return rows, missing, list(run.run_ids)


# ---------------------------------------------------------------------------------------
# the test
# ---------------------------------------------------------------------------------------
def group_counts(group: np.ndarray, wrong: np.ndarray, sizes: np.ndarray) -> tuple[int, int]:
    """(groups of two or more with no wrong statement, groups of two or more with more than half wrong)."""
    per_group = np.bincount(group, weights=wrong, minlength=len(sizes))
    multi = sizes >= 2
    return int(((per_group == 0) & multi).sum()), int(((per_group > sizes / 2) & multi).sum())


def deal(wrong: np.ndarray, blocks: Sequence[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One shuffle: inside every block (statements that share what is kept fixed), the right/wrong marks are dealt
    back to the block's statements in a random order."""
    out = wrong.copy()
    for idx in blocks:
        out[idx[rng.permutation(len(idx))]] = wrong[idx]
    return out


@dataclass
class Test:
    n_statements: int
    n_groups: int
    multi_groups: int
    multi_statements: int
    real: tuple[int, int]
    chance: tuple[float, float]
    low: tuple[float, float]
    high: tuple[float, float]
    p: tuple[float, float]
    tracked: np.ndarray | None = None            # the tracked group's wrong marks in every shuffle

    @property
    def excess(self) -> tuple[float, float]:
        return self.real[0] - self.chance[0], self.real[1] - self.chance[1]


def shuffle_test(groups: Sequence[str], wrong: Sequence[int], strata: Sequence[Hashable], *,
                 shuffles: int = SHUFFLES, seed: int = SEED, track: str | None = None) -> Test:
    keys = sorted(set(groups))
    index = {k: i for i, k in enumerate(keys)}
    g = np.asarray([index[k] for k in groups], dtype=np.int64)
    w = np.asarray(wrong, dtype=float)
    sizes = np.bincount(g, minlength=len(keys)).astype(float)
    order: dict[Hashable, list[int]] = {}
    for i, s in enumerate(strata):
        order.setdefault(s, []).append(i)
    blocks = [np.asarray(v, dtype=np.int64) for v in order.values()]
    real = group_counts(g, w, sizes)
    rng = np.random.default_rng(seed)
    sims = np.empty((shuffles, 2))
    tracked = np.empty(shuffles) if track is not None else None
    members = g == index[track] if track is not None else None
    for b in range(shuffles):
        dealt = deal(w, blocks, rng)
        sims[b] = group_counts(g, dealt, sizes)
        if tracked is not None:
            tracked[b] = dealt[members].sum()
    low = np.percentile(sims, 2.5, axis=0)
    high = np.percentile(sims, 97.5, axis=0)
    p = tuple(float((1 + (sims[:, k] >= real[k]).sum()) / (shuffles + 1)) for k in range(2))
    return Test(n_statements=len(g), n_groups=len(keys), multi_groups=int((sizes >= 2).sum()),
                multi_statements=int(sizes[sizes >= 2].sum()), real=real,
                chance=(float(sims[:, 0].mean()), float(sims[:, 1].mean())),
                low=(float(low[0]), float(low[1])), high=(float(high[0]), float(high[1])), p=p, tracked=tracked)


def _group_of(grouping: Grouping) -> Callable[[Statement], str]:
    return (lambda r: r.cluster) if grouping.key == "cluster" else (lambda r: r.document)


def _stratum_of(variant: str) -> Callable[[Statement], Hashable]:
    return {"label": lambda r: r.label, "band": lambda r: (r.label, r.band),
            "tenth": lambda r: (r.label, r.tenth)}[variant]


def example_group(rows: Sequence[Statement]) -> str:
    """The example source's largest group (ties: the first by key)."""
    sizes = Counter(_group_of(EXAMPLE)(r) for r in rows if r.source == EXAMPLE.source)
    return max(sorted(sizes), key=lambda k: sizes[k])


def compute(rows: Sequence[Statement], *, shuffles: int = SHUFFLES, seed: int = SEED
            ) -> dict[tuple[Grouping, str], Test]:
    out = {}
    track = example_group(rows)
    for grouping in GROUPINGS:
        sub = [r for r in rows if r.source == grouping.source]
        for variant, _ in VARIANTS:
            out[(grouping, variant)] = shuffle_test(
                [_group_of(grouping)(r) for r in sub], [r.wrong for r in sub], [_stratum_of(variant)(r) for r in sub],
                shuffles=shuffles, seed=seed,
                track=track if (grouping is EXAMPLE and variant == "label") else None)
    return out


def reading(test: Test) -> str:
    if test.multi_groups < MIN_GROUPS:
        return "too few"
    above = [p < ALPHA for p in test.p]
    return "together" if all(above) else "no sign" if not any(above) else "mixed"


def check_prose(results: Mapping[tuple[Grouping, str], Test]) -> None:
    """Every claim the written prose makes, checked against the results. Raises ``BunchingError`` on any miss."""
    for g, want in EXPECTED.items():
        got = reading(results[(g, "label")])
        if got != want:
            raise BunchingError(f"{g.name} now reads {got!r}, the prose says {want!r}: rewrite the prose")
    answers = results[(TP_ANSWER, "label")]
    if not answers.p[1] < ALPHA <= answers.p[0]:
        raise BunchingError("TRIVIA+ answers: the prose says more mostly-wrong answers than chance, but not more "
                            "completely right ones")
    together = [g for g, want in EXPECTED.items() if want == "together"]
    for g in together:
        for variant in ("band", "tenth"):
            if reading(results[(g, variant)]) != "together":
                raise BunchingError(f"{g.name}: holding length fixed ({variant}) removes the bunching; the prose "
                                    "says it does not")
    moved = max(abs(results[(g, v)].chance[k] - results[(g, "label")].chance[k])
                for g in (CC_TEST, CC_TRAIN) for v in ("band", "tenth") for k in (0, 1))
    if moved >= 1:
        raise BunchingError(f"ClimateCheck's chance counts move by {moved:.1f} with length held fixed; the prose "
                            "says less than one group")
    ex = {v: results[(TP_DOC, v)].excess for v, _ in VARIANTS}
    if not round(ex["tenth"][0]) < round(ex["label"][0]):
        raise BunchingError("TRIVIA+ documents: the prose says length explains part of the extra completely right "
                            "documents")
    if len({round(ex[v][1]) for v in ex}) != 1:
        raise BunchingError("TRIVIA+ documents: the prose says length explains none of the extra mostly wrong "
                            "documents")


# ---------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------
def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def _p_words(p: float) -> str:
    return f"p {fmt_p(p)}" if p < 0.001 else f"p = {fmt_p(p)}"


def _join(xs: Sequence[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _chance(test: Test, k: int) -> str:
    return f"{test.chance[k]:.1f} ({test.low[k]:.0f} to {test.high[k]:.0f})"


def _share(n: float, total: float) -> str:
    return f"{100 * n / total:.1f}%"


def _row_name(g: Grouping) -> str:
    return f"{SOURCE_WORDS[g.source]}, {g.many}"


def _number_word(n: int) -> str:
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[n] if 0 <= n < len(words) else f"{n:,}"


def summary(results: Mapping[tuple[Grouping, str], Test]) -> list[str]:
    """The opening paragraphs. Written prose: ``check_prose`` has checked every claim in it."""
    ex = results[(EXAMPLE, "label")]
    answers = results[(TP_ANSWER, "label")]
    return [
        "On the final benchmark, our 95% intervals redraw whole groups of statements that share a source, such as a "
        "ClimateCheck claim with all its abstracts or a CAP paper with all its answers. That is only needed if the "
        "model tends to get a group's statements right or wrong together. This page checks, group by group, whether "
        "Sonnet 5.5 does.",
        "",
        f"It does for ClimateCheck claims (in both test and train-2026) and for TRIVIA+ documents: more of these "
        f"groups come out completely right, and more come out more than half wrong, than chance would give. In "
        f"ClimateCheck test, for example, {ex.real[0]} of the {ex.multi_groups} claims with two or more statements "
        f"were completely right, against {ex.chance[0]:.0f} by chance, and {ex.real[1]} were more than half wrong, "
        f"against {ex.chance[1]:.0f}. Holding the source's length fixed does not remove the effect. MSumBench "
        f"articles and CovidQA documents show no sign of it. TRIVIA+ answers are mixed: more of them are mostly wrong "
        f"than chance gives, but not more are completely right. CAP papers and CovidQA answers are too few to tell.",
        "",
        f"This is why the final benchmark's intervals redraw TRIVIA+ and CovidQA statements by the document they were "
        f"written from, not by answer. An answer almost never has more than one sentence ({answers.n_groups:,} "
        f"answers for {answers.n_statements:,} statements), so redrawing answers would treat sentences from the same "
        f"document as independent, although they go wrong together. All results here come from one run of one "
        f"configuration ({CONFIG_WORDS}).",
    ]


def _reached(p: float, shuffles: int) -> int:
    """How many shuffles reached the real count, from p = (1 + that number) / (1 + shuffles)."""
    return int(round(p * (shuffles + 1))) - 1


#: The results that the "Reading p" paragraph says sit far below 0.05 (as printed: "< 0.001" or "0.001").
FAR_BELOW: Final[tuple[Grouping, ...]] = (CC_TEST, TP_DOC)


def reading_p(results: Mapping[tuple[Grouping, str], Test], shuffles: int) -> list[str]:
    """What p is and how to read it, with this table's own numbers. Checks the claims it makes."""
    cc, msum, train = results[(CC_TEST, "label")], results[(_MSUM, "label")], results[(CC_TRAIN, "label")]
    n_p = 2 * len(GROUPINGS)
    false_alarms = n_p * ALPHA
    if not 0.5 <= false_alarms < 1.5:
        raise BunchingError(f"{n_p} p-values at {ALPHA} give {false_alarms:.1f} false alarms, not about one")
    far = [results[(g, "label")] for g in FAR_BELOW]
    if any(fmt_p(p) not in ("< 0.001", "0.001") for t in far for p in t.p):
        raise BunchingError("the prose says ClimateCheck test and TRIVIA+ documents show p of 0.001 or less")
    return [
        "p says how often chance alone reaches the real count. A small p means chance rarely gets there, so the "
        "group's statements really do go right or wrong together. A large p means chance gets there easily, so the "
        f"real count proves nothing. The usual line is {ALPHA}. For example, {_reached(cc.p[0], shuffles):,} of the "
        f"{shuffles:,} shuffles reached ClimateCheck test's {cc.real[0]} completely right claims ({_p_words(cc.p[0])}), "
        f"while {_reached(msum.p[0], shuffles):,} reached MSumBench's {msum.real[0]} completely right articles "
        f"({_p_words(msum.p[0])}).",
        "",
        f"The real data counts as one of the shuffles, so p is never 0: the smallest possible value is 1 in "
        f"{shuffles + 1:,}, shown as < 0.001. A p of 1.00 means the real count is at or below chance; the test only "
        "asks whether there are more such groups than chance gives. p also says how surprising a count is, not how "
        f"large the effect is. For the size, compare the real count with the chance count ({cc.real[0]} against "
        f"{cc.chance[0]:.0f} for ClimateCheck test).",
        "",
        f"The table holds {n_p} p-values, so about one could fall below {ALPHA} by luck alone. ClimateCheck test and "
        f"TRIVIA+ documents are far below that line (0.001 or less); ClimateCheck train-2026 is closer "
        f"({fmt_p(train.p[0])} and {fmt_p(train.p[1])}).",
    ]


def render(rows: Sequence[Statement], results: Mapping[tuple[Grouping, str], Test], missing: Counter,
           run_ids: Sequence[str], *, shuffles: int, seed: int) -> str:
    check_prose(results)
    lines = [MARKER, "", "# Do statements that share a source go wrong together?", ""] + summary(results) + [""]

    # --- the groups -----------------------------------------------------------------------
    body = []
    for g in GROUPINGS:
        t = results[(g, "label")]
        used = g.key == ("document" if g.source in SB.DOC_SOURCES else "cluster")   # the post-stratified bootstrap's grouping
        body.append([SOURCE_WORDS[g.source], g.one, "yes" if used else "no", f"{t.n_statements:,}",
                     f"{t.n_groups:,}", f"{t.multi_groups:,} ({t.multi_statements:,})"])
    lines += ["## The groups", ""]
    lines += _table(["Source", "Group", "Used by the intervals", "Statements", "Groups",
                     "Groups of 2+ (statements in them)"], body, "lllrrr") + [""]
    lines += ["Only groups of two or more statements are counted, since a single statement cannot go wrong together "
              "with anything; every statement still takes part in the shuffles. TRIVIA+ and CovidQA are also grouped "
              "by document, because one answer almost never has more than one sentence, while several answers "
              "(written by different models) come from the same document. CAP has only two labels (an answer has a "
              "factual mistake or not), so its statements are graded as supported or unsupported.", ""]

    # --- how ------------------------------------------------------------------------------
    cc = [r for r in rows if r.source == EXAMPLE.source]
    rate = sum(r.wrong for r in cc) / len(cc)
    lines += ["## How the test works", "",
              "1. Each statement is marked right or wrong. It is right when the model's answer (supported, "
              "contradicted or not mentioned) matches the gold label; for CAP, when its supported-or-not answer "
              "matches.",
              "2. In every group of two or more statements, we count the wrong ones, then count two kinds of groups: "
              "completely right (none wrong) and more than half wrong (2 of 2, 2 of 3, 3 of 4, and so on). When "
              "errors bunch, both counts go up, because the errors crowd into fewer groups and leave more groups "
              "with none.",
              f"3. Within one source, we take the right/wrong marks of all statements with the same gold label, "
              f"shuffle them like a deck of cards, and deal them back to those statements in random order. After "
              f"doing this for every label, we count the two kinds of groups again. This is repeated "
              f"{shuffles:,} times.",
              f"4. We compare the real counts with the shuffled ones. In the tables, *by chance* is the average over "
              f"the {shuffles:,} shuffles, with the middle 95% of shuffles in brackets, and p is the share of "
              f"shuffles that reached at least the real count (with the real data counted as one shuffle). A small "
              f"p means chance rarely produces a count that high.", "",
              "The shuffle keeps each group's size and labels, and each label's number of errors. It only breaks the "
              "link between an error and the group it belongs to.", "",
              f"We need the shuffles because some groups look bad by luck alone. At "
              f"{SOURCE_WORDS[EXAMPLE.source]}'s error rate ({_share(rate, 1)}), a {EXAMPLE.one} with three "
              f"statements has all three wrong {_share(rate ** 3, 1)} of the time. Labels also differ in difficulty:",
              ""]
    label_rows = []
    for lab in LABEL_WORDS:
        n = sum(1 for r in cc if r.label == lab)
        w = sum(r.wrong for r in cc if r.label == lab)
        label_rows.append([LABEL_WORDS[lab], f"{n:,}", f"{w:,}", _share(w, n)])
    lines += _table([f"Gold label ({SOURCE_WORDS[EXAMPLE.source]})", "Statements", "Wrong", "Share wrong"],
                    label_rows, "lrrr") + [""]
    lines += [f"A {EXAMPLE.one} whose statements are mostly contradicted therefore collects more errors from its "
              "labels alone. The shuffle reproduces both luck and label difficulty, so only bunching beyond them can "
              "show up.", ""]
    track = example_group(rows)
    members = [r for r in cc if _group_of(EXAMPLE)(r) == track]
    comp = Counter(r.label for r in members)
    tracked = results[(EXAMPLE, "label")].tracked
    first = [f"{int(x)}" for x in tracked[:3]]
    if len(comp) == 1:
        (lab,) = comp
        pile = [r for r in cc if r.label == lab]
        what = f"{len(members)} statements, all {LABEL_WORDS[lab]}"
        drawn = (f", each drawn from {SOURCE_WORDS[EXAMPLE.source]}'s {len(pile):,} {LABEL_WORDS[lab]} statements "
                 f"({sum(r.wrong for r in pile):,} of them wrong)")
    else:
        what = f"{len(members)} statements (" + _join([f"{comp[lab]} {LABEL_WORDS[lab]}" for lab in LABEL_WORDS
                                                       if comp[lab]]) + ")"
        drawn = ", each drawn from the statements of its own label"
    lines += [f"Take {SOURCE_WORDS[EXAMPLE.source]}'s largest {EXAMPLE.one}: {what}, "
              f"{sum(r.wrong for r in members)} of them wrong. In the first three shuffles it was dealt {first[0]}, "
              f"{first[1]} and {first[2]} wrong marks{drawn}, and over all {shuffles:,} shuffles it averaged "
              f"{tracked.mean():.1f}. Every {EXAMPLE.one} is dealt marks this way in each shuffle, and the two counts "
              f"are taken from the result.", ""]

    # --- results --------------------------------------------------------------------------
    body = []
    for g in GROUPINGS:
        t = results[(g, "label")]
        name = _row_name(g) + (" (too few)" if reading(t) == "too few" else "")
        body.append([name, f"{t.multi_groups:,}", f"{t.real[0]}", _chance(t, 0), fmt_p(t.p[0]), f"{t.real[1]}",
                     _chance(t, 1), fmt_p(t.p[1])])
    lines += ["## Results", ""]
    lines += _table(["Source and group", "Groups of 2+", "Completely right", "By chance", "p", "More than half wrong",
                     "By chance", "p"], body, "lrrrrrrr") + [""]
    lines += [f"*Too few*: fewer than {MIN_GROUPS} groups of two or more statements, not enough for the counts to "
              "mean much.", ""]
    lines += ["### Reading p", ""] + reading_p(results, shuffles) + [""]

    # --- length ---------------------------------------------------------------------------
    gen = [r for r in rows if r.source == TP_DOC.source]
    band_rows = []
    for band in ARM_BAND_NAMES:
        sub = [r for r in gen if r.band == band]
        if sub:
            band_rows.append([BAND_WORDS[band], f"{len(sub):,}", _share(sum(r.wrong for r in sub), len(sub))])
    lines += ["## Is it the length?", "",
              "Longer sources tend to be harder, as TRIVIA+ shows (length in characters, 1K = 1,000):", ""]
    lines += _table(["Length", "Statements", "Share wrong"], band_rows, "lrr") + [""]
    together = [g for g, want in EXPECTED.items() if want == "together"]
    lines += ["Statements that share a document also share its length, so length alone could make them go wrong "
              "together. To test this, we repeat the shuffles with stricter rules. In one, marks are dealt only among "
              "statements with the same label and the same length band (the benchmark's six bands). In the other, "
              "they are dealt among statements with the same label and the same tenth of the source's length range "
              "(each tenth holds 10% of that source's statements). If length explained the bunching, the real counts "
              f"would drop to chance. For the {_number_word(len(together))} groupings that bunch:", ""]
    body = []
    for g in together:
        for k, count in ((0, "completely right"), (1, "more than half wrong")):
            body.append([_row_name(g), count, f"{results[(g, 'label')].real[k]}"]
                        + [f"{results[(g, v)].chance[k]:.1f} ({_p_words(results[(g, v)].p[k])})" for v, _ in VARIANTS])
    lines += _table(["Source and group", "Count", "Real", "By chance, label kept", "By chance, label and band kept",
                     "By chance, label and tenth kept"], body, "llrrrr") + [""]
    ex = {v: results[(TP_DOC, v)].excess for v, _ in VARIANTS}
    lines += ["Holding length fixed moves ClimateCheck's chance counts by less than one group. For TRIVIA+ documents "
              f"it shrinks the excess of completely right documents over chance from {ex['label'][0]:.0f} to "
              f"{ex['tenth'][0]:.0f}, while the excess of mostly wrong ones stays at {ex['tenth'][1]:.0f}. So length "
              "explains part of TRIVIA+'s bunching, and every count stays above chance with length held fixed.", ""]

    # --- how computed ---------------------------------------------------------------------
    missing_text = ("none" if not missing else
                    _join([f"{n} {SOURCE_WORDS.get(s, s)}" for s, n in sorted(missing.items())]))
    lines += ["## How this was computed", "",
              "- The items are the final benchmark's frozen item files, both halves. A group is the item's "
              "`cluster_id`, or the sha256 of its source text from the committed text digests. The length band is "
              "`strata.arm_band` and the length `evidence_chars`.",
              f"- The answers are from runs `{run_ids[0]}` (scientific half) and `{run_ids[1]}` (general half), "
              f"{CONFIG_WORDS} (`{CONFIG['model_key']}`, condition `{CONFIG['prompt_condition']}`, "
              f"`{CONFIG['sub_condition']}`). Statements without an answer are left out: {missing_text}.",
              f"- Each row and rule uses {shuffles:,} shuffles with seed {seed}. p is one-sided: (1 + shuffles "
              f"reaching the real count) / (1 + {shuffles:,}).",
              "- `python -m analysis.cluster_error_bunching` renders this page and makes no API call.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scientific-predictions", type=Path, default=SCI_PREDICTIONS)
    parser.add_argument("--general-predictions", type=Path, default=GEN_PREDICTIONS)
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifest"))
    parser.add_argument("--out", type=Path, default=final_md(DOC_STEM))
    parser.add_argument("--shuffles", type=int, default=SHUFFLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="print the doc, write nothing")
    args = parser.parse_args(argv)
    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        rows, missing, run_ids = load(args.scientific_predictions, args.general_predictions, args.manifest_dir)
        results = compute(rows, shuffles=args.shuffles, seed=args.seed)
        for (g, variant), t in results.items():
            logger.info("%-34s %-6s groups %4d | right %4d vs %7.1f p=%.4f | half wrong %3d vs %6.1f p=%.4f | %s",
                        g.name, variant, t.multi_groups, t.real[0], t.chance[0], t.p[0], t.real[1], t.chance[1],
                        t.p[1], reading(t))
        text = render(rows, results, missing, run_ids, shuffles=args.shuffles, seed=args.seed)
    except BunchingError as exc:
        logger.error("%s", exc)
        return 2
    if args.dry_run:
        print(text)
        return 0
    if args.out.exists() and not args.out.read_text(encoding="utf-8").startswith(MARKER):
        logger.error("%s exists and was not rendered by this script; refusing to overwrite it", args.out)
        return 2
    write_text_retry(args.out, text + "\n")
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
