"""Shared fixtures.

The dataset-backed fixtures hit the HuggingFace cache, not the network, after the first
run. They are session-scoped so the parquet is parsed once for the whole suite.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import huggingface_hub
import pytest

from src.loaders import climatecheck as _cc_loader
from src.loaders import climatecheck_train2025 as _train_loader
from src.loaders.climatecheck import load_climatecheck
from src.loaders.triviaplus import load_triviaplus


#: The test files that run the real bash drivers in a sandbox repository (each Python call in a
#: driver starts a real interpreter): ~5-7 s a test on Windows, 825 of the 1,118 s a full run took
#: when measured. Every test in them is marked `slow` here, new ones included, so
#: `python -m pytest -q -m "not slow" -n 3` is the quick run; the full run is needed when a change
#: touches what these drivers run. Only whole sandbox-driver files belong here: never a byte-for-byte
#: rebuild check, which is verification the quick run must keep.
SLOW_MODULES = frozenset({"test_api_drivers.py", "test_bigpilot_drivers.py"})

#: The tests that read the runs of the knowledge-graph configuration (MVKG), which the paper does not report and the
#: data archive does not include. They are skipped when those runs are absent.
MVKG_RUNS = Path(__file__).resolve().parent.parent / "results" / "mvkg_comparison_research142"
MVKG_DATA_MODULES = frozenset({"test_report_subset.py", "test_mvkg_vs_raw_scores.py", "test_mvkg_vs_raw_counts.py"})
MVKG_DATA_TESTS = frozenset({
    "test_the_committed_map_holds_the_test_papers_by_title_and_the_trial_by_upload",
})


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "dataset: test requires the benchmark data (HF cache or local parquet)"
    )
    config.addinivalue_line(
        "markers", "slow: runs the real bash drivers in a sandbox (seconds each); "
                   "skipped by -m 'not slow'"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.name in SLOW_MODULES:
            item.add_marker(pytest.mark.slow)
        if not MVKG_RUNS.exists() and (item.path.name in MVKG_DATA_MODULES or item.originalname in MVKG_DATA_TESTS):
            item.add_marker(pytest.mark.skip(reason="needs the MVKG runs, which the data archive does not include"))


def _resolve_once_per_session(
    real: Callable[[str | None], tuple[str, str]],
) -> Callable[[str | None], tuple[str, str]]:
    """Memoise a ClimateCheck parquet resolver for the rest of the test session.

    Every resolve is ~0.3 s of live Hugging Face API traffic (``dataset_info``,
    ``list_repo_files`` and ``hf_hub_download``'s freshness check), even when the parquet
    is already cached on disk: measured 34 calls = 11.7 s of a ~75 s suite. The first
    call per revision still goes out live, so the dataset is checked against upstream
    once per run; the loaders still parse and assert on every call; only the repeated
    round trip is skipped.

    Steps aside whenever a test has patched ``huggingface_hub`` (the train-file spy in
    ``test_loader_climatecheck.py`` does), so such a test still sees the real call.
    """
    pristine = (huggingface_hub.HfApi, huggingface_hub.hf_hub_download)
    resolved: dict[str | None, tuple[str, str]] = {}

    def cached(revision: str | None) -> tuple[str, str]:
        if (huggingface_hub.HfApi, huggingface_hub.hf_hub_download) != pristine:
            return real(revision)
        if revision not in resolved:
            resolved[revision] = real(revision)
        return resolved[revision]

    return cached


@pytest.fixture(scope="session", autouse=True)
def _hf_resolution_cache() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        for module, name in ((_cc_loader, "_download_test_parquet"),
                             (_train_loader, "_download_train_parquet")):
            mp.setattr(module, name, _resolve_once_per_session(getattr(module, name)))
        yield


@pytest.fixture(scope="session")
def cc_items():
    """The full ClimateCheck test split as items, with source text attached."""
    return load_climatecheck(with_text=True)


@pytest.fixture(scope="session")
def tp_items():
    """All 3,558 TRIVIA+ sentence items, unfiltered, with source text attached."""
    return load_triviaplus(with_text=True)
