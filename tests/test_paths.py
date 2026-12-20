"""`src/paths.py` is the single source of truth for where generated artifacts go.

The failure this guards against is silent: a misfiled run does not error, it just stops
being found. So the tests below pin the derivation itself, and - more importantly - pin it
against the directories that are actually on disk, so the rule and the repository cannot
drift apart without a test going red.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.paths import (
    COMPARISONS_DIR,
    CONTAMINATION_DIR,
    DETECTOR_BY_CONDITION,
    DOCS_DIR,
    MVKG_COMPARISON_DIR,
    MVKG_COMPARISON_REPORTS,
    RESULTS_DIR,
    CacheDirConflict,
    auto_tables_name,
    cache_roots,
    comparison_json,
    comparison_md,
    condition_of,
    detector_folder,
    is_comparison_json_path,
    is_final_bigpilot_items, is_final_pilot_items, is_full_benchmark_items, is_mirror_pilot_items,
    resolve_cache_dir, tables_dir_for, tier_for,
)

REPO = Path(__file__).resolve().parent.parent


# =====================================================================================
# 1. the derivation
# =====================================================================================

class TestTheDetectorComesFromTheRunId:
    """It is a lookup on the condition, never a guess from the directory name."""

    @pytest.mark.parametrize("run_id, expected", [
        ("20260802T172009Z_condA_direct", "raw_llm"),
        ("20260815T001219Z_condRC_reasoning_max", "llm_with_wrapper"),
        ("20260827T052536Z_condAR_reasoning_max", "llm_with_rationale"),
        ("20260828T122619Z_condAC_reasoning_max", "llm_with_critic"),
    ])
    def test_each_condition_maps_to_its_folder(self, run_id, expected) -> None:
        assert detector_folder(run_id) == expected

    def test_a_run_id_with_no_condition_raises(self) -> None:
        """Guessing here would file the run somewhere plausible and wrong."""
        with pytest.raises(ValueError, match="no `cond<X>` segment"):
            condition_of("20260802T172009Z_direct")

    def test_an_unknown_condition_names_the_fix(self) -> None:
        with pytest.raises(ValueError, match="DETECTOR_BY_CONDITION"):
            detector_folder("20260802T172009Z_condZZ_direct")


class TestTheTierComesFromTheItemCount:

    @pytest.mark.parametrize("n, expected", [
        (40, "smoke_tests"),                      # the smoke-test gate size, exactly
        (1, "probe_runs"), (10, "probe_runs"),    # small but not a gate
        (39, "probe_runs"), (41, "probe_runs"), (100, "probe_runs"),
        (101, "full_og_pilot_runs"), (299, "full_og_pilot_runs"),
        (300, "full_og_pilot_runs"), (600, "full_og_pilot_runs"),
    ])
    def test_boundaries(self, n, expected) -> None:
        assert tier_for(n) == expected

    def test_a_caller_that_knows_it_is_a_gate_can_say_so(self) -> None:
        """Size cannot express intent; an explicit flag can."""
        assert tier_for(37, smoke=True) == "smoke_tests"

    @pytest.mark.parametrize("n", [300, 600])
    def test_the_mirrored_pilot_gets_its_own_tier(self, n) -> None:
        """A mirror half is 300 items, exactly an OG half's size, so only the flag
        can tell the two apart."""
        assert tier_for(n, mirror_pilot=True) == "full_mirror_pilot_runs"
        assert tier_for(n) == "full_og_pilot_runs"

    def test_the_mirror_flag_does_not_override_the_small_tiers(self) -> None:
        assert tier_for(40, mirror_pilot=True) == "smoke_tests"
        assert tier_for(50, mirror_pilot=True) == "probe_runs"

    def test_full_benchmark_and_mirror_together_raise(self) -> None:
        with pytest.raises(ValueError):
            tier_for(600, full_benchmark=True, mirror_pilot=True)

    @pytest.mark.parametrize("n", [300, 600])
    def test_the_final_pilot_gets_its_own_tier(self, n) -> None:
        """A final-pilot half is 300 items too, so only the flag tells it apart."""
        assert tier_for(n, final_pilot=True) == "full_final_pilot_runs"
        assert tier_for(40, final_pilot=True) == "smoke_tests"

    @pytest.mark.parametrize("flags", [{"final_pilot": True, "mirror_pilot": True},
                                       {"final_pilot": True, "full_benchmark": True},
                                       {"final_bigpilot": True, "final_pilot": True},
                                       {"final_bigpilot": True, "full_benchmark": True}])
    def test_two_item_set_flags_together_raise(self, flags) -> None:
        with pytest.raises(ValueError):
            tier_for(600, **flags)

    @pytest.mark.parametrize("n", [479, 491, 970])
    def test_the_big_pilot_gets_its_own_tier(self, n) -> None:
        """The big pilot's tier, by the flag, never by the size."""
        assert tier_for(n, final_bigpilot=True) == "full_final_bigpilot_runs"
        assert tier_for(n) == "full_og_pilot_runs"
        assert tier_for(40, final_bigpilot=True) == "smoke_tests"

    @pytest.mark.parametrize("path, expected", [
        ("items/items_final_bigpilot_scientific.jsonl", True),
        ("items\\items_final_bigpilot_general.jsonl", True),     # a manifest's Windows form
        ("items/items_final_pilot_general.jsonl", False),
        ("items/items_bandmatched_four_general.jsonl", False),
        (None, False),
    ])
    def test_is_final_bigpilot_items(self, path, expected) -> None:
        assert is_final_bigpilot_items(path) is expected
        assert not is_final_pilot_items(path) or not expected

    @pytest.mark.parametrize("path, expected", [
        ("items/items_final_pilot_scientific.jsonl", True),
        ("items\\items_final_pilot_general.jsonl", True),     # a manifest's Windows form
        ("items/items_bandmatched_four_scientific.jsonl", False),
        ("items/items_mirror_pilot_general.jsonl", False),
        (None, False),
    ])
    def test_is_final_pilot_items(self, path, expected) -> None:
        assert is_final_pilot_items(path) is expected

    @pytest.mark.parametrize("path, expected", [
        ("items/items_mirror_pilot_scientific.jsonl", True),
        ("items\\items_mirror_pilot_general.jsonl", True),     # a manifest's Windows form
        ("items/items_pilot.jsonl", False),
        ("items/items_arm_general.jsonl", False),
        (None, False),
    ])
    def test_is_mirror_pilot_items(self, path, expected) -> None:
        assert is_mirror_pilot_items(path) is expected

    def test_zero_or_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            tier_for(0)


class TestTablesDirFor:

    def test_it_composes_tier_and_detector(self) -> None:
        got = tables_dir_for("20260828T122619Z_condAC_reasoning_max", 600,
                             "tables_reasoning_max_critic_pilot_ultra")
        assert got == Path("results/full_og_pilot_runs/llm_with_critic/"
                           "tables_reasoning_max_critic_pilot_ultra")

    def test_a_mirror_run_is_filed_in_the_mirror_tier(self) -> None:
        got = tables_dir_for("20260928T155240Z_condA_reasoning_max", 300,
                             "tables_reasoning_max_mirror_pilot_ultra_run1",
                             mirror_pilot=True)
        assert got == Path("results/full_mirror_pilot_runs/raw_llm/"
                           "tables_reasoning_max_mirror_pilot_ultra_run1")

    def test_a_final_pilot_run_is_filed_in_its_tier(self) -> None:
        got = tables_dir_for("20261009T120000Z_condA_effort_high", 300,
                             "tables_effort_high_final_pilot_sonnet55_run1", final_pilot=True)
        assert got == Path("results/full_final_pilot_runs/raw_llm/"
                           "tables_effort_high_final_pilot_sonnet55_run1")

    def test_a_big_pilot_run_is_filed_in_its_tier(self) -> None:
        got = tables_dir_for("20261029T120000Z_condARN_effort_xhigh", 491,
                             "tables_effort_xhigh_rationale_lenient2_final_bigpilot_sonnet55_run1", final_bigpilot=True)
        assert got == Path("results/full_final_bigpilot_runs/llm_with_rationale/"
                           "tables_effort_xhigh_rationale_lenient2_final_bigpilot_sonnet55_run1")

    def test_contamination_overrides_the_tier(self) -> None:
        """299 items would be `full_og_pilot_runs`; the probe folder wins."""
        got = tables_dir_for("20260810T190526Z_condA_reasoning_max", 299,
                             "tables_reasoning_max_contamination_cc2025_ultra",
                             contamination=True)
        assert got == CONTAMINATION_DIR / "tables_reasoning_max_contamination_cc2025_ultra"

    def test_a_name_without_the_tables_prefix_raises(self) -> None:
        """`analysis/index_runs.py` scans for that prefix; without it the run vanishes."""
        with pytest.raises(ValueError, match="tables_<arm>_<model>"):
            tables_dir_for("20260802T172009Z_condA_direct", 600, "thinking_off_ultra")

    def test_the_mvkg_comparison_has_its_own_folder_outside_the_tiers(self) -> None:
        """Like the contamination probes: two subset reports and their README in one folder, which the run index
        scans as its own section (it cannot be reached through the tier tree)."""
        from analysis.index_runs import MVKG_COMPARISON, TIERS

        assert MVKG_COMPARISON_DIR == RESULTS_DIR / "mvkg_comparison_research142" == RESULTS_DIR / MVKG_COMPARISON
        assert MVKG_COMPARISON not in {tier for tier, _ in TIERS}
        assert MVKG_COMPARISON_REPORTS == ("mvkg_sonnet55_effort_high_run1", "raw_sonnet55_effort_high_cut")


class TestComparisonPaths:

    def test_json_goes_to_results_comparisons(self) -> None:
        assert comparison_json("domain_delta_direct_pilot") == \
            COMPARISONS_DIR / "domain_delta_direct_pilot.json"

    def test_the_writeup_goes_to_docs_not_results(self) -> None:
        """The point of the layout: prose lives apart from the results."""
        got = comparison_md("domain_delta_direct_pilot")
        assert got == DOCS_DIR / "domain_delta_direct_pilot.md"
        assert "results" not in got.parts

    @pytest.mark.parametrize("bad", ["x.json", "x.md", "a/b", "a\\b", ""])
    def test_a_stem_carrying_an_extension_or_directory_raises(self, bad) -> None:
        with pytest.raises(ValueError):
            comparison_json(bad)

    def test_is_comparison_json_path_warns_not_refuses(self) -> None:
        assert is_comparison_json_path("results/comparisons/x.json")
        assert not is_comparison_json_path("results/contamination/x.json")


# =====================================================================================
# 2. against the repository as it actually is - this is the half that catches drift
# =====================================================================================

class TestTheRuleMatchesWhatIsOnDisk:
    """If someone refiles a run by hand, or adds a condition, these go red."""

    def test_every_detector_folder_on_disk_is_a_known_one(self) -> None:
        known = set(DETECTOR_BY_CONDITION.values())
        for tier in ("smoke_tests", "probe_runs", "full_og_pilot_runs", "full_mirror_pilot_runs",
                     "full_final_pilot_runs", "full_final_bigpilot_runs", "full_benchmarks_run"):
            tier_dir = REPO / "results" / tier
            if not tier_dir.is_dir():
                continue
            for d in tier_dir.iterdir():
                if d.is_dir():
                    assert d.name in known, f"{d} is not a known detector folder"

    def test_every_filed_run_sits_where_the_rule_would_put_it(self) -> None:
        """The derivation is checked against all 28 tiered run directories on disk."""
        import json
        import re

        run_id_re = re.compile(r"202\d{5}T\d{6}Z_cond[A-Z]+_[a-z_0-9]+")
        checked = 0
        for t9 in (REPO / "results").glob("*/*/tables_*/T9.md"):
            text = t9.read_text(encoding="utf-8")
            found = run_id_re.search(text)
            if not found:
                continue
            # a run reused on the big pilot (`src.report --cut`) names the full-benchmark run it was cut
            # from, whose manifest names the full benchmark; its tables are the big pilot's all the same
            cut = ("**The answers behind these tables.** These tables report the big pilot's" in text
                   or "cut to the big pilot.**" in text)
            run_id = found.group(0)
            preds = (REPO / "results" / "predictions"
                     / f"predictions_{run_id}.jsonl")
            if not preds.exists():
                continue  # a known gap: super-pilot's raw output is not on disk
            n = sum(1 for line in preds.read_text(encoding="utf-8").splitlines()
                    if line.strip())
            # Whether a run is a full-benchmark run is a property of the item file it
            # was given, not of its size - so it is read off the manifest, exactly as
            # `report.py` reads it when auto-placing. Without this the matched arms
            # (1,248 and 2,550 items) would be expected in `full_og_pilot_runs` beside the
            # 600-item pilots, and a future arm run misfiled there would pass silently.
            # The same holds for the mirrored pilot, whose halves are 300 items each.
            manifest_path = REPO / "manifest" / f"{run_id}.json"
            items_path = None
            if manifest_path.exists():
                items_path = json.loads(
                    manifest_path.read_text(encoding="utf-8")).get("items_path")
            expected = tables_dir_for(
                run_id, n, t9.parent.name,
                full_benchmark=is_full_benchmark_items(items_path) and not cut,
                mirror_pilot=is_mirror_pilot_items(items_path),
                final_pilot=is_final_pilot_items(items_path),
                final_bigpilot=cut or is_final_bigpilot_items(items_path))
            actual = t9.parent.relative_to(REPO)
            assert Path(*expected.parts) == actual, (
                f"{actual} is filed as {actual.parts[1]}/{actual.parts[2]} but "
                f"run {run_id} with {n} items belongs in {expected}"
            )
            checked += 1
        assert checked >= 20, f"only {checked} runs checked - did the tree move?"

    def test_the_comparisons_folder_holds_only_json(self) -> None:
        d = REPO / "results" / "comparisons"
        if not d.is_dir():
            pytest.skip("no comparisons folder here")
        offenders = [p.name for p in d.iterdir() if p.suffix != ".json"]
        assert not offenders, f"non-JSON in results/comparisons/: {offenders}"

    def test_the_mvkg_comparison_folder_holds_its_two_subset_reports_and_a_readme(self) -> None:
        """What is on disk there is exactly the two pinned-subset reports (both versions' tables and a top-level T9
        naming the 142-statement pin) and the README: nothing else is filed in it."""
        d = REPO / MVKG_COMPARISON_DIR
        if not d.is_dir():
            pytest.skip("no MVKG comparison folder here")
        assert sorted(p.name for p in d.iterdir()) == sorted([*MVKG_COMPARISON_REPORTS, "README.md"])
        for name in MVKG_COMPARISON_REPORTS:
            report = d / name
            for version in ("three_class_version", "complete_version"):
                assert (report / version / "T1.md").is_file() and (report / version / "T9.md").is_file(), name
            assert ("These tables report the 142 statements of the pinned subset "
                    "`results/subsets/mvkg_research_142.jsonl`") in (report / "T9.md").read_text(encoding="utf-8")


class TestAutoTablesName:
    """The generated name is the fallback that stops a report being lost, not the goal."""

    @pytest.mark.parametrize("kwargs, expected", [
        (dict(sub_condition="reasoning_max", model_key="nemotron"),
         "tables_reasoning_max_nemotron"),
        (dict(sub_condition="reasoning_max", model_key="nemotron", detector="refchecker"),
         "tables_refchecker_reasoning_max_nemotron"),
        (dict(sub_condition="effort_xhigh", model_key="claude-sonnet-5-cc",
              prompt_condition="AC"),
         "tables_critic_effort_xhigh_claude_sonnet_5_cc"),
        (dict(sub_condition="reasoning_max", model_key="nemotron", prompt_condition="AR"),
         "tables_rationale_reasoning_max_nemotron"),
        (dict(sub_condition="effort_medium", model_key="nemotron-super"),
         "tables_effort_medium_nemotron_super"),
    ])
    def test_names(self, kwargs, expected) -> None:
        assert auto_tables_name(**kwargs) == expected

    def test_condition_A_and_detector_direct_add_nothing(self) -> None:
        """They are the defaults; naming them would make every name longer for nothing."""
        assert auto_tables_name("direct", "nemotron",
                                detector="direct", prompt_condition="A") == \
            "tables_direct_nemotron"

    def test_RC_is_not_doubled(self) -> None:
        """A condRC run already carries detector='refchecker'; saying both is noise."""
        assert auto_tables_name("reasoning_max", "nemotron",
                                detector="refchecker", prompt_condition="RC") == \
            "tables_refchecker_reasoning_max_nemotron"

    def test_the_result_is_always_a_valid_run_directory_name(self) -> None:
        """It must satisfy `tables_dir_for`'s prefix check, or auto-placement breaks."""
        name = auto_tables_name("effort_high", "claude-opus-5-cc", prompt_condition="AR")
        assert tables_dir_for("20260819T203303Z_condAR_effort_high", 600, name)

    @pytest.mark.parametrize("bad", [("", "nemotron"), ("direct", "")])
    def test_missing_components_raise_rather_than_naming_half_a_run(self, bad) -> None:
        with pytest.raises(ValueError):
            auto_tables_name(bad[0], bad[1])


class TestCacheRoots:
    """Every cache root but the shared `cache/` lives in `caches/`.

    The failure guarded here is silent: a resumed run handed an empty cache re-asks every
    statement and reports nothing wrong. So a root left at the old place must be used in
    place, and a root in both places must stop the run rather than pick one.
    """

    NAME = "cache_run9_mirror_x"

    def test_a_new_bare_name_is_filed_under_caches(self, tmp_path: Path) -> None:
        assert resolve_cache_dir(self.NAME, root=tmp_path) == tmp_path / "caches" / self.NAME

    def test_the_caches_prefixed_form_names_the_same_root(self, tmp_path: Path) -> None:
        assert resolve_cache_dir(f"caches/{self.NAME}", root=tmp_path) == \
            resolve_cache_dir(self.NAME, root=tmp_path)

    def test_the_shared_cache_stays_at_the_root(self, tmp_path: Path) -> None:
        assert resolve_cache_dir("cache", root=tmp_path) == tmp_path / "cache"
        assert resolve_cache_dir("cache") == Path("cache")

    @pytest.mark.parametrize("given", ["cache/replicate_refchecker_tp", "results/x/y",
                                       "caches/a/b"])
    def test_a_path_with_its_own_directory_part_is_used_as_given(self, tmp_path: Path,
                                                                 given: str) -> None:
        assert resolve_cache_dir(given, root=tmp_path) == tmp_path / given

    def test_an_absolute_path_outside_this_checkout_is_used_as_given(self, tmp_path: Path) -> None:
        target = tmp_path / "elsewhere" / self.NAME
        assert resolve_cache_dir(target, root=tmp_path / "other") == target

    def test_an_absolute_path_into_the_top_level_is_filed_like_the_bare_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A script building ``ROOT / "cache_x"`` by hand must not pile caches up at the top."""
        monkeypatch.setattr("src.paths._REPO_ROOT", tmp_path.resolve())
        assert resolve_cache_dir(tmp_path / self.NAME) == tmp_path / "caches" / self.NAME
        assert resolve_cache_dir(tmp_path / "caches" / self.NAME) == \
            tmp_path / "caches" / self.NAME
        assert resolve_cache_dir(tmp_path / "cache") == tmp_path / "cache"
        (tmp_path / self.NAME).mkdir()          # a root left at the old place: used in place
        for given in (tmp_path / self.NAME, tmp_path / "caches" / self.NAME):
            assert resolve_cache_dir(given) == tmp_path / self.NAME

    def test_where_a_new_root_went_is_logged_once(self, tmp_path: Path,
                                                   caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("INFO", logger="src.paths"):
            for _ in range(3):
                resolve_cache_dir(self.NAME, root=tmp_path)
        said = [r.getMessage() for r in caplog.records if r.name == "src.paths"]
        assert said == [f"cache root: {tmp_path / 'caches' / self.NAME}"]

    def test_a_root_still_at_the_old_place_is_used_in_place(self, tmp_path: Path) -> None:
        (tmp_path / self.NAME).mkdir()
        for given in (self.NAME, f"caches/{self.NAME}"):
            assert resolve_cache_dir(given, root=tmp_path) == tmp_path / self.NAME

    def test_a_moved_root_is_found_in_caches(self, tmp_path: Path) -> None:
        (tmp_path / "caches" / self.NAME).mkdir(parents=True)
        assert resolve_cache_dir(self.NAME, root=tmp_path) == tmp_path / "caches" / self.NAME

    def test_a_root_in_both_places_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / self.NAME).mkdir()
        (tmp_path / "caches" / self.NAME).mkdir(parents=True)
        with pytest.raises(CacheDirConflict):
            resolve_cache_dir(self.NAME, root=tmp_path)

    def test_resolving_creates_nothing(self, tmp_path: Path) -> None:
        resolve_cache_dir(self.NAME, root=tmp_path)
        assert list(tmp_path.iterdir()) == []

    def test_the_default_root_is_the_current_directory(self, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        assert resolve_cache_dir(self.NAME) == Path("caches") / self.NAME
        (tmp_path / self.NAME).mkdir()
        assert resolve_cache_dir(self.NAME) == Path(self.NAME)

    def test_cache_roots_lists_every_place_a_root_can_be(self, tmp_path: Path) -> None:
        for d in ("cache", "cache_run9_old", "caches/cache_run9_new", "caches/cache_probe_y",
                  "results"):
            (tmp_path / d).mkdir(parents=True)
        assert cache_roots(tmp_path) == [
            tmp_path / "cache", tmp_path / "cache_run9_old",
            tmp_path / "caches" / "cache_probe_y", tmp_path / "caches" / "cache_run9_new",
        ]

    def test_a_client_files_a_bare_name_under_caches(self, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
        from src.client import OpenRouterClient
        monkeypatch.chdir(tmp_path)
        client = OpenRouterClient(cache_dir=self.NAME, api_key="k", min_interval_s=0.0)
        assert client.cache_dir == Path("caches") / self.NAME
        assert (tmp_path / "caches" / self.NAME).is_dir()
        assert not (tmp_path / self.NAME).exists()

    def test_a_client_given_an_absolute_top_level_path_files_it_under_caches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from src.client import OpenRouterClient
        monkeypatch.setattr("src.paths._REPO_ROOT", tmp_path.resolve())
        client = OpenRouterClient(cache_dir=tmp_path / self.NAME, api_key="k",
                                  min_interval_s=0.0)
        assert client.cache_dir == tmp_path / "caches" / self.NAME
        assert not (tmp_path / self.NAME).exists()

    def test_a_client_resumes_from_a_root_left_at_the_old_place(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from src.client import OpenRouterClient
        monkeypatch.chdir(tmp_path)
        (tmp_path / self.NAME).mkdir()
        client = OpenRouterClient(cache_dir=self.NAME, api_key="k", min_interval_s=0.0)
        assert client.cache_dir == Path(self.NAME)
        assert not (tmp_path / "caches").exists()

    def test_caches_is_gitignored(self) -> None:
        """Cache bodies quote source text, TRIVIA+ included (CC BY-NC-ND): never commit."""
        lines = {ln.strip() for ln in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()}
        assert "caches/" in lines
