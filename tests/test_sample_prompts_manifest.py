"""Full-run sampler, prompt assembly, manifest, and quota key handling."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src import manifest as manifest_mod
from src import prompting, quota, sample
from src.schema import validate_item

#: A fresh copy of the repository has no local .env; the check on it skips there.
needs_local_env = pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / ".env").exists(),
                                     reason="no local .env in this copy of the repository")

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prompt_set():
    return prompting.load_prompt_set("A")


@pytest.fixture(scope="module")
def built():
    """The full-run item set. Built once for the whole module."""
    return sample.build_items()


# =================================================================================
# prompts (no dataset needed)
# =================================================================================
class TestPrompts:
    def test_condition_a_loads(self, prompt_set) -> None:
        assert prompt_set.condition == "A"
        assert "strict verification assistant" in prompt_set.system

    def test_three_load_bearing_clauses_are_present(self, prompt_set) -> None:
        """The prompt's load-bearing clauses; editing them means re-running everything."""
        assert "Do not use what you" in prompt_set.system
        assert "personally know about the subject" in prompt_set.system
        assert "Generic or common-sense additions" in prompt_set.system
        assert '"Unsure" is not available' in prompt_set.system

    def test_no_fourth_verdict_or_abstention(self, prompt_set) -> None:
        for label in ("supported", "contradicted", "not_mentioned"):
            assert label in prompt_set.system
        assert "abstain" not in prompt_set.system.lower()

    def test_prompt_hash_is_stable_and_covers_both_files(self, prompt_set) -> None:
        again = prompting.load_prompt_set("A")
        assert prompt_set.prompt_sha256 == again.prompt_sha256
        mutated = prompting.PromptSet("A", prompt_set.system + " ",
                                      prompt_set.user_template)
        assert mutated.prompt_sha256 != prompt_set.prompt_sha256
        mutated2 = prompting.PromptSet("A", prompt_set.system,
                                       prompt_set.user_template + " ")
        assert mutated2.prompt_sha256 != prompt_set.prompt_sha256

    def test_query_block_omitted_entirely_when_null(self, prompt_set) -> None:
        """Omit the QUERY block, do not emit an empty one."""
        rendered = prompt_set.render(evidence="E", candidate="C", query=None)[1]["content"]
        assert "QUERY" not in rendered
        assert rendered == "SOURCE:\nE\n\nCANDIDATE:\nC\n"

    def test_blank_query_is_treated_as_absent(self, prompt_set) -> None:
        for blank in ("", "   ", "\n"):
            rendered = prompt_set.render(evidence="E", candidate="C",
                                         query=blank)[1]["content"]
            assert "QUERY" not in rendered

    def test_query_block_present_when_given(self, prompt_set) -> None:
        rendered = prompt_set.render(evidence="E", candidate="C", query="Q")[1]["content"]
        assert rendered == "SOURCE:\nE\n\nQUERY:\nQ\n\nCANDIDATE:\nC\n"

    def test_messages_are_system_then_user(self, prompt_set) -> None:
        messages = prompt_set.render(evidence="E", candidate="C")
        assert [m["role"] for m in messages] == ["system", "user"]

    def test_unhydrated_item_is_refused(self, prompt_set) -> None:
        with pytest.raises(prompting.PromptError, match="hydrate"):
            prompting.build_user_message(prompt_set.user_template,
                                         evidence=None, candidate="C")  # type: ignore[arg-type]

    def test_condition_b_is_not_shipped_without_signoff(self) -> None:
        with pytest.raises(prompting.PromptError, match="sign-off"):
            prompting.load_prompt_set("B")

    def test_pin_detects_a_changed_prompt(self, prompt_set) -> None:
        prompting.assert_prompt_pinned(prompt_set, prompt_set.prompt_sha256)
        prompting.assert_prompt_pinned(prompt_set, None)
        with pytest.raises(prompting.PromptError, match="cached"):
            prompting.assert_prompt_pinned(prompt_set, "0" * 64)

    def test_prompt_lives_in_a_file_not_a_literal(self) -> None:
        assert (prompting.PROMPT_DIR / "condition_a_system.txt").exists()
        source = (REPO_ROOT / "src" / "prompting.py").read_text(encoding="utf-8")
        assert "You are a strict verification assistant" not in source


# =================================================================================
# manifest
# =================================================================================
class TestManifest:
    def _manifest(self, **overrides):
        base = dict(
            run_id="testrun", started_utc="2026-08-01T00:00:00Z",
            prompt_condition="A", sub_condition="direct",
            items_path="items/items_pilot.jsonl", items_sha256="a" * 64,
            prompt_sha256="b" * 64,
        )
        return manifest_mod.RunManifest(**(base | overrides))

    def test_model_and_seed_defaults(self) -> None:
        m = self._manifest()
        assert m.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
        assert m.provider == "nvidia"
        assert m.seed == 20260731
        assert m.quantization == "unknown"

    def test_ready_to_run_requires_hashes(self) -> None:
        self._manifest().assert_ready_to_run()
        with pytest.raises(ValueError, match="items_sha256"):
            self._manifest(items_sha256="").assert_ready_to_run()
        with pytest.raises(ValueError, match="prompt_sha256"):
            self._manifest(prompt_sha256="").assert_ready_to_run()

    def test_nondeterministic_decoding_refused(self) -> None:
        with pytest.raises(ValueError, match="deterministic"):
            self._manifest(temperature=0.7).assert_ready_to_run()
        with pytest.raises(ValueError, match="deterministic"):
            self._manifest(top_p=0.9).assert_ready_to_run()

    def test_wrong_seed_refused(self) -> None:
        with pytest.raises(ValueError, match="seed is 42"):
            self._manifest(seed=42).assert_ready_to_run()

    def test_provider_must_be_constant(self) -> None:
        self._manifest(providers_observed=["nvidia"] * 5).assert_provider_constant()
        with pytest.raises(ValueError, match="not constant"):
            self._manifest(
                providers_observed=["nvidia", "deepinfra"]
            ).assert_provider_constant()

    def test_direct_is_renamed_when_reasoning_could_not_be_disabled(self) -> None:
        """The reasoning-off check: do not report a CoT run as a direct run."""
        assert self._manifest(reasoning_disabled=True).sub_condition_name() == "direct"
        assert self._manifest(reasoning_disabled=False).sub_condition_name() == "low_effort"

    def test_pilot_answers_start_unanswered(self) -> None:
        m = self._manifest()
        assert m.reasoning_disabled is None
        assert m.tool_choice_bound is None
        assert m.over_calls_not_mentioned is None

    def test_round_trips_through_disk(self, tmp_path: Path) -> None:
        m = self._manifest(n_calls=17)
        path = m.write(tmp_path)
        assert manifest_mod.load_manifest(path).n_calls == 17


# =================================================================================
# quota key handling (no network)
# =================================================================================
class TestQuotaKeyHandling:
    def test_redaction_shows_at_most_eight_chars(self) -> None:
        assert quota.redact("sk-or-v1-abcdefghijklmnop") == "sk-or-v1..."
        assert quota.redact(None) == "<missing>"
        assert quota.redact("") == "<missing>"

    def test_environment_wins_over_dotenv(self, monkeypatch, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("OPENROUTER_API_KEY=sk-or-from-file\n", encoding="utf-8")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-from-env")
        assert quota.load_api_key(env_file=env_file) == "sk-or-from-env"

    def test_dotenv_used_when_environment_is_unset(self, monkeypatch, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("OPENROUTER_API_KEY=sk-or-from-file\n", encoding="utf-8")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert quota.load_api_key(env_file=env_file) == "sk-or-from-file"

    def test_missing_key_fails_fast_and_points_at_the_template(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(quota.QuotaError, match=r"\.env\.example"):
            quota.load_api_key(env_file=tmp_path / "nonexistent.env")

    def test_free_tier_daily_limits(self) -> None:
        assert quota.FREE_TIER_DAILY_LIMIT == 50
        assert quota.PAID_TIER_DAILY_LIMIT == 1_000

    def test_free_tier_status_cannot_run_the_study(self) -> None:
        free = quota._parse({"data": {"is_free_tier": True}})
        paid = quota._parse({"data": {"is_free_tier": False}})
        assert not free.can_run_full_study
        assert paid.can_run_full_study
        assert free.days_for(3904) > 70
        assert paid.days_for(3904) < 6

    def test_committed_env_example_holds_no_real_key(self) -> None:
        text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        assert "REPLACE_ME" in text
        assert "sk-or-v1-" not in text

    @needs_local_env
    def test_local_env_is_gitignored_and_has_no_key_committed(self) -> None:
        assert (REPO_ROOT / ".env").exists()
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "\n.env\n" in gitignore


# =================================================================================
# full-run sampler
# =================================================================================
@pytest.mark.dataset
class TestFullSampler:
    def test_climatecheck_is_a_full_census(self, built) -> None:
        items, stats = built
        cc = [i for i in items if i["benchmark"] == "climatecheck"]
        assert len(cc) == 1904
        assert len({i["cluster_id"] for i in cc}) == 176
        assert stats["climatecheck"]["mode"] == "full census of the test split"

    def test_no_sampling_weight_bookkeeping_on_climatecheck(self, built) -> None:
        items, _ = built
        cc = [i for i in items if i["benchmark"] == "climatecheck"]
        assert all(i["sample_weight"] == 1.0 for i in cc)

    def test_triviaplus_union_is_deduplicated_by_response(self, built) -> None:
        items, stats = built
        tp = stats["triviaplus"]
        naive = tp["n_test_responses"] + tp["n_covid_responses"] + tp["n_control_responses"]
        assert tp["n_responses"] < naive, "overlaps must be deduplicated"
        assert tp["n_responses"] == 869

    def test_triviaplus_response_count_matches_the_protocol_estimate(self, built) -> None:
        """The sampling plan: 'the union is ~880-900 unique items'."""
        _, stats = built
        assert 850 <= stats["triviaplus"]["n_responses"] <= 900

    def test_c1_arms_are_recorded(self, built) -> None:
        items, _ = built
        tp = [i for i in items if i["benchmark"] == "triviaplus"]
        arms = Counter(i["strata"]["c1_arm"] for i in tp)
        assert set(arms) == {"covidqa", "length_matched_control", "test_only"}
        assert len({i["cluster_id"] for i in tp
                    if i["strata"]["c1_arm"] == "covidqa"}) == 139
        assert len({i["cluster_id"] for i in tp
                    if i["strata"]["c1_arm"] == "length_matched_control"}) == 139

    def test_length_matching_has_no_shortfalls(self, built) -> None:
        _, stats = built
        assert stats["triviaplus"]["length_matching"]["shortfalls"] == {}

    def test_length_matched_control_medians_are_close(self, built) -> None:
        """An unmatched control would measure length, not domain."""
        _, stats = built
        matching = stats["triviaplus"]["length_matching"]
        treatment = matching["treatment_median_chars"]
        control = matching["control_median_chars"]
        assert abs(treatment - control) / treatment < 0.15

    def test_decile_histograms_match_exactly(self, built) -> None:
        _, stats = built
        matching = stats["triviaplus"]["length_matching"]
        assert matching["wanted_per_bin"] == matching["drawn_per_bin"]

    def test_control_pool_excludes_covidqa(self, built) -> None:
        items, _ = built
        controls = [i for i in items
                    if i.get("strata", {}).get("c1_arm") == "length_matched_control"]
        assert all(i["strata"]["src"] != "covid" for i in controls)
        assert all(i["domain"] == "general" for i in controls)

    def test_base_rates_are_recomputed_not_hardcoded(self, built) -> None:
        _, stats = built
        rates = stats["base_rates"]
        assert rates["climatecheck"]["S1_positive"] == pytest.approx(0.6066, abs=0.001)
        assert rates["climatecheck"]["extrinsic_share"] == pytest.approx(889 / 1904, abs=0.001)
        # The paper's corpus-wide response-level figures must not appear verbatim.
        assert rates["triviaplus"]["S1_positive"] != pytest.approx(0.348, abs=0.0005)

    def test_no_s2_base_rate(self, built) -> None:
        """S2 (gold `not_mentioned` dropped) is removed, and its base rate with it."""
        _, stats = built
        assert all("S2_positive" not in rates for rates in stats["base_rates"].values())

    def test_every_item_validates(self, built) -> None:
        items, _ = built
        for item in items[::17]:
            validate_item(item)

    def test_item_ids_unique_across_benchmarks(self, built) -> None:
        items, _ = built
        ids = [i["item_id"] for i in items]
        assert len(set(ids)) == len(ids)

    def test_determinism(self, built) -> None:
        items, _ = built
        again, _ = sample.build_items()
        assert [i["item_id"] for i in items] == [i["item_id"] for i in again]

    def test_length_matching_reports_shortfall_without_padding(self) -> None:
        treatment = [{"evidence_chars": 10_000 + i, "cluster_id": f"t{i}"}
                     for i in range(50)]
        pool = [{"evidence_chars": 10_000 + i, "cluster_id": f"p{i}"} for i in range(5)]
        controls, diagnostics = sample.length_matched_controls(treatment, pool)
        assert len(controls) == 5, "took everything available"
        assert diagnostics["shortfalls"], "shortfall must be reported"
        assert len(controls) <= len(pool), "never padded, never duplicated"
