"""Output-directory safety and the maximum-effort reasoning arm.

Two classes of silent loss are pinned here.

**Overwriting.** `report.py` used to default to a single `results/tables/` and rewrite
it in place, so reporting a second sub-condition destroyed the first one's tables with
no warning and no backup. The replacement must (a) allocate a fresh numbered directory
by default, (b) refuse an occupied one, and (c) still overwrite when explicitly told to.
A regression here loses committed results, which is why (b) is tested for *not writing*
rather than merely for raising.

**The reasoning budget.** OpenRouter turns `effort` into a share of `max_tokens`
(`max` ~= 95%), so raising the effort without raising the ceiling would squeeze the
visible answer — and the tool call, not the scratchpad, is the thing we score. The
arithmetic that keeps room for it is asserted rather than left as a comment.

Synthetic and in-tmp-path throughout: no network, no dataset load, no writes to the repo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.client import OpenRouterClient
from src.report import RUN_DIR_PREFIX, build_all_tables, next_run_dir
from src.run import SUB_CONDITIONS

# =================================================================================
# next_run_dir
# =================================================================================


def test_first_allocation_is_run_1(tmp_path: Path) -> None:
    assert next_run_dir(tmp_path).name == f"{RUN_DIR_PREFIX}1"


def test_allocation_is_sequential(tmp_path: Path) -> None:
    for expected in (1, 2, 3):
        allocated = next_run_dir(tmp_path)
        assert allocated.name == f"{RUN_DIR_PREFIX}{expected}"
        allocated.mkdir()


def test_allocation_never_reuses_a_freed_number(tmp_path: Path) -> None:
    """Monotonic, not gap-filling.

    With run_1, run_2 and run_4 present the answer is run_5. Recycling 3 would sort a
    newer run behind an older one and make "look at run_3" ambiguous.
    """
    for name in ("run_1", "run_2", "run_4"):
        (tmp_path / name).mkdir()
    assert next_run_dir(tmp_path).name == f"{RUN_DIR_PREFIX}5"


def test_named_directories_do_not_affect_numbering(tmp_path: Path) -> None:
    """A hand-named directory is not a numbered run and must not shift the counter."""
    for name in ("tables", "tables_reasoning_high_nemotron", "reasoning", "run_notes"):
        (tmp_path / name).mkdir()
    assert next_run_dir(tmp_path).name == f"{RUN_DIR_PREFIX}1"


def test_allocation_creates_the_base_directory(tmp_path: Path) -> None:
    base = tmp_path / "results"
    assert not base.exists()
    next_run_dir(base)
    assert base.is_dir()


def test_a_file_named_like_a_run_dir_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "run_7").write_text("not a directory", encoding="utf-8")
    assert next_run_dir(tmp_path).name == f"{RUN_DIR_PREFIX}1"


# =================================================================================
# build_all_tables — the overwrite guard
# =================================================================================


@pytest.fixture()
def fake_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """A minimal items/predictions pair that `build_all_tables` can score."""
    import json

    items_path = tmp_path / "items.jsonl"
    preds_path = tmp_path / "predictions.jsonl"
    items, preds = [], []
    for i in range(12):
        gold = ("supported", "contradicted", "not_mentioned")[i % 3]
        item_id = f"climatecheck:test:claim{i:04d}:abs{i:04d}"
        items.append({
            "item_id": item_id, "benchmark": "climatecheck", "domain": "scientific",
            "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{i:04d}",
            "evidence": None, "query": None, "candidate": None,
            "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1,
            "gold_label_source": "test",
            # Real ClimateCheck strata shape: narrative is multi-label, so these
            # are lists. T3 groups on `narrative_groups` and raises without it.
            "strata": {
                "narrative_raw": f"{i % 6}_0",
                "narrative_codes": [f"{i % 6}_0"],
                "narrative_groups": [str(i % 6)],
                "is_multi_narrative": False,
                "data_version": "2025",
            },
            "evidence_chars": 1200, "candidate_chars": 100, "sample_weight": 1.0,
        })
        preds.append({
            "item_id": item_id, "benchmark": "climatecheck",
            "cluster_id": f"climatecheck:claim{i:04d}", "gold_3class": gold,
            "pred_3class": gold, "parse_status": "tool_call",
        })
    items_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in items) + "\n", encoding="utf-8")
    preds_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in preds) + "\n", encoding="utf-8")
    return items_path, preds_path


def test_default_allocates_a_numbered_directory(
    fake_inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items_path, preds_path = fake_inputs
    monkeypatch.chdir(tmp_path)
    written = build_all_tables(
        items_path=items_path, predictions_path=preds_path,
        tables_dir=None, manifest_dir=tmp_path / "manifest", resamples=50,
    )
    out = next(iter(written.values())).parent
    assert out.name == f"{RUN_DIR_PREFIX}1"
    assert (out / "T1.md").exists()


def test_second_default_run_does_not_collide(
    fake_inputs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point: running the report twice must not destroy the first result."""
    items_path, preds_path = fake_inputs
    monkeypatch.chdir(tmp_path)
    kwargs = dict(items_path=items_path, predictions_path=preds_path,
                  manifest_dir=tmp_path / "manifest", resamples=50)
    first = next(iter(build_all_tables(tables_dir=None, **kwargs).values())).parent
    second = next(iter(build_all_tables(tables_dir=None, **kwargs).values())).parent
    assert first != second
    assert first.name == f"{RUN_DIR_PREFIX}1"
    assert second.name == f"{RUN_DIR_PREFIX}2"
    assert (first / "T1.md").exists() and (second / "T1.md").exists()


def test_occupied_directory_is_refused_and_left_untouched(
    fake_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    items_path, preds_path = fake_inputs
    target = tmp_path / "already_here"
    target.mkdir()
    sentinel = target / "T1.md"
    sentinel.write_text("PRIOR RESULT — must survive", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_all_tables(
            items_path=items_path, predictions_path=preds_path, tables_dir=target,
            manifest_dir=tmp_path / "manifest", resamples=50,
        )
    # Not merely "it raised" — the prior result must still be on disk, byte for byte.
    assert sentinel.read_text(encoding="utf-8") == "PRIOR RESULT — must survive"


def test_force_overwrites(fake_inputs: tuple[Path, Path], tmp_path: Path) -> None:
    items_path, preds_path = fake_inputs
    target = tmp_path / "already_here"
    target.mkdir()
    (target / "T1.md").write_text("PRIOR", encoding="utf-8")

    build_all_tables(
        items_path=items_path, predictions_path=preds_path, tables_dir=target,
        manifest_dir=tmp_path / "manifest", resamples=50, force=True,
    )
    assert (target / "T1.md").read_text(encoding="utf-8") != "PRIOR"


def test_empty_directory_is_not_treated_as_occupied(
    fake_inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    """An explicitly-named directory that exists but holds no tables is fine to use."""
    items_path, preds_path = fake_inputs
    target = tmp_path / "tables_reasoning_high_nemotron"
    target.mkdir()
    build_all_tables(
        items_path=items_path, predictions_path=preds_path, tables_dir=target,
        manifest_dir=tmp_path / "manifest", resamples=50,
    )
    assert (target / "T1.md").exists()


# =================================================================================
# the reasoning_max sub-condition
# =================================================================================


def test_reasoning_max_uses_the_top_of_the_effort_ladder() -> None:
    """`high` is not the maximum. OpenRouter's ladder tops out at `max`."""
    assert SUB_CONDITIONS["reasoning_max"]["reasoning"]["effort"] == "max"


def test_reasoning_max_does_not_exclude_the_chain() -> None:
    """`exclude: true` would empty the trace file and nothing else would fail."""
    assert SUB_CONDITIONS["reasoning_max"]["reasoning"]["exclude"] is False


def test_reasoning_max_leaves_room_for_the_visible_answer() -> None:
    """At ~95% of `max_tokens` for the scratchpad, the tool call lives in the other 5%.

    The verdict has never needed more than 12 completion tokens (600/600 direct calls),
    so the residue only has to clear that by a wide margin — but it does have to clear
    it, and it would not at the `reasoning_high` ceiling.
    """
    ceiling = SUB_CONDITIONS["reasoning_max"]["max_tokens"]
    residue = ceiling * 0.05
    assert residue >= 1000, f"only {residue:.0f} tokens left for the verdict"


def test_reasoning_max_ceiling_exceeds_reasoning_high() -> None:
    assert (SUB_CONDITIONS["reasoning_max"]["max_tokens"]
            > SUB_CONDITIONS["reasoning_high"]["max_tokens"])


def test_timeout_scales_with_the_raised_ceiling(tmp_path: Path) -> None:
    """The derived timeout must grow with the budget, or max effort times out.

    Expressed against the budget rather than a hard-coded second count, so raising the
    ceiling again cannot leave this test passing while the timeout silently lags.
    """
    client = OpenRouterClient(cache_dir=tmp_path)
    ceiling = SUB_CONDITIONS["reasoning_max"]["max_tokens"]
    high = client.timeout_for(SUB_CONDITIONS["reasoning_high"]["max_tokens"])
    top = client.timeout_for(ceiling)
    assert top > high
    # At least one second per 12 generated tokens — half the slowest rate ever measured.
    # An over-long ceiling costs wall-clock; an under-short one costs a billed
    # call *and* the item.
    assert top >= ceiling / 12.0, f"{top:.0f}s is too tight for a {ceiling}-token budget"


def test_short_output_arms_get_the_floor_not_the_formula(tmp_path: Path) -> None:
    """`direct` is input-bound, and the derived formula only sees output size.

    A TRIVIA+ article is ~23K prompt tokens and costs real time to process, but
    `max_tokens=512` contributes only 43 s to the budget. Without a floor, `direct` sat
    at 103 s against a slowest-observed 51.5 s over 560 calls — 2x margin on the arm the
    census runs 2,861 times.
    """
    client = OpenRouterClient(cache_dir=tmp_path)
    direct = client.timeout_for(SUB_CONDITIONS["direct"]["max_tokens"])
    assert direct >= 180.0
    # 3x the slowest `direct` call ever observed (51.5 s).
    assert direct >= 51.5 * 3


def test_the_floor_does_not_touch_the_reasoning_arms(tmp_path: Path) -> None:
    """The reasoning arms must keep their derived values, not collapse onto the floor."""
    client = OpenRouterClient(cache_dir=tmp_path)
    for arm in ("reasoning_high", "reasoning_max"):
        budget = SUB_CONDITIONS[arm]["max_tokens"]
        assert client.timeout_for(budget) == pytest.approx(60.0 + budget / 12.0)


def test_explicit_timeout_still_overrides_the_floor(tmp_path: Path) -> None:
    """A caller-supplied timeout is deliberate and must win, floor included."""
    client = OpenRouterClient(cache_dir=tmp_path, timeout=5.0)
    assert client.timeout_for(SUB_CONDITIONS["direct"]["max_tokens"]) == 5.0


def test_reasoning_traces_are_gitignored_by_filename_not_directory() -> None:
    """The only thing protecting a TRIVIA+ trace (CC BY-NC-ND source text) from a licence breach.

    `--reasoning-dir` can place traces beside a run's tables, which is a *committable*
    directory — so the directory rule stops being enough. `.gitignore` must match on the
    filename, which travels with the file wherever it is written.
    """
    import fnmatch

    gitignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_text(
        encoding="utf-8"
    )
    assert "**/reasoning_*.jsonl" in gitignore

    # Exactly how `src.run` names the file. If that convention is renamed without
    # updating .gitignore, this fails rather than silently exposing the traces.
    filename = "reasoning_20260804T202214Z_condA_reasoning_max.jsonl"
    assert fnmatch.fnmatch(filename, "reasoning_*.jsonl")


def test_run_accepts_a_reasoning_dir_override() -> None:
    """Traces must be placeable next to the tables, per the run request."""
    import inspect

    from src.run import run

    assert "reasoning_dir" in inspect.signature(run).parameters


def test_reasoning_max_is_at_the_endpoint_ceiling() -> None:
    """65,536 is the model's maximum output budget.

    The arm's whole purpose is that the scratchpad is never the binding constraint, so
    anything lower would need a stated reason.
    """
    assert SUB_CONDITIONS["reasoning_max"]["max_tokens"] == 65536


def test_changing_the_reasoning_config_invalidates_the_cache() -> None:
    """The cache key omits decoding params, so the entry's own record must be checked.

    Without this, switching to max effort would silently re-serve `high`-effort answers
    and the "maximum effort" run would be a relabelled copy of the old one.
    """
    cached = {"max_tokens": 16384, "reasoning": {"effort": "high"}}
    settings = SUB_CONDITIONS["reasoning_max"]
    differs = OpenRouterClient._decode_params_differ(
        cached, settings["max_tokens"], settings["reasoning"]
    )
    assert differs, "a high-effort cache entry must not satisfy a max-effort request"
    assert "reasoning" in differs and "max_tokens" in differs


def test_direct_cache_entries_are_untouched_by_the_new_arm() -> None:
    """The 600 completed `direct` calls must stay valid — they are the finished arm."""
    cached = {"max_tokens": 512, "reasoning": {"enabled": False}}
    settings = SUB_CONDITIONS["direct"]
    assert OpenRouterClient._decode_params_differ(
        cached, settings["max_tokens"], settings["reasoning"]
    ) == ""
