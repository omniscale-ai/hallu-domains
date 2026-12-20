"""The weighted comparisons' shared helpers: scores from a (weighted) confusion matrix, the weights that give one
side another side's cell mix, Kish's effective sample size, and the cluster draw.

Moved here from ``analysis.climatecheck_partitions`` (``confusion_of``, ``scores``, ``weights_to``, ``kish``) and
``analysis.final_benchmark_stats`` (``_draw``, here ``draw``), unchanged, so the final report's T2
(``src.report_final``) and the paper's weighted comparisons (``analysis.climatecheck_partitions``,
``analysis.domain_gap_least_exposed``) run the very same functions.

A side's statements are counted per cell (gold label x length group) and predicted label: an array of shape
(cells, 3), the cells gold-major (``gold * n_bands + band``), so ``confusion_of`` folds the bands away.
"""

from __future__ import annotations

from typing import Final, Sequence

import numpy as np

from src.schema import GOLD_3CLASS
from src.score import _macro_f1, _prf

__all__ = ["LABELS", "confusion_of", "draw", "kish", "scores", "weights_to"]

LABELS: Final[tuple[str, str, str]] = GOLD_3CLASS
NAN: Final[float] = float("nan")


def confusion_of(cells: np.ndarray, n_bands: int, w: np.ndarray | None = None) -> np.ndarray:
    """3x3, gold x predicted, from a (cells, 3) matrix, each cell's statements counted ``w`` times."""
    x = cells if w is None else cells * w[:, None]
    return x.reshape(len(LABELS), n_bands, len(LABELS)).sum(axis=1)


def scores(m: np.ndarray, labels: Sequence[str] = LABELS) -> dict[str, float]:
    """Every score from one (weighted) confusion matrix, through ``src.score``'s metric functions. A per-label
    precision or recall with nothing in its denominator is NaN (``score._prf`` would write 0.0). ``labels`` names
    the matrix's rows and columns in order (the three classes unless given)."""
    total = float(m.sum())
    out = {"accuracy": float(np.trace(m)) / total if total else NAN}
    out["macro_f1"] = _macro_f1(m)
    for i, lab in enumerate(labels):
        predicted, actual = float(m[:, i].sum()), float(m[i, :].sum())
        p, r, f = _prf(m, i)
        out[f"{lab}:precision"] = p if predicted else NAN
        out[f"{lab}:recall"] = r if actual else NAN
        out[f"{lab}:f1"] = f if (predicted or actual) else NAN
    return out


def weights_to(target: np.ndarray, source: np.ndarray) -> np.ndarray | None:
    """Per-cell weight on ``source`` that gives it ``target``'s cell shares: (target share) / (source share),
    0 where the target has none. ``None`` when a target cell has no source statement: it cannot be matched."""
    t, s = target.sum(axis=1), source.sum(axis=1)
    if np.any((t > 0) & (s == 0)) or not t.sum() or not s.sum():
        return None
    w = np.zeros(len(t), dtype=float)
    ok = s > 0
    w[ok] = (t[ok] / t.sum()) / (s[ok] / s.sum())
    return w


def kish(cells: np.ndarray, w: np.ndarray) -> float:
    """Kish's effective sample size, (sum w)^2 / sum w^2, over the statements of a weighted side."""
    n = cells.sum(axis=1)
    return float((n @ w) ** 2 / (n @ (w * w)))


def draw(rng: np.random.Generator, n_clusters: int) -> np.ndarray:
    """How often each cluster is drawn in one resample. Consumes the generator exactly as
    ``score._resample_indices`` does (one ``integers`` call of size ``n_clusters``), so the same seed draws
    the same clusters as the report's intervals."""
    return np.bincount(rng.integers(0, n_clusters, size=n_clusters), minlength=n_clusters)
