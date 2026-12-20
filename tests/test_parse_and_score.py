"""Parser and scorer.

These need no dataset and no network — they run on constructed responses and synthetic
predictions, which is the point: the scorer is where a silent bug is most expensive and
least visible, so its behaviour is pinned against hand-computed values.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import parse, score
from src.parse import PARSE_FAILURE, parse_response


def _tool_response(verdict, *, name="submit_verdict", as_dict=False, extra=None):
    arguments = {"verdict": verdict} | (extra or {})
    payload = arguments if as_dict else __import__("json").dumps(arguments)
    return {
        "choices": [{"message": {"content": "", "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": payload}}
        ]}}],
        "provider": "nvidia",
    }


def _prose_response(text, reasoning=None):
    message = {"content": text}
    if reasoning:
        message["reasoning"] = reasoning
    return {"choices": [{"message": message}]}


# =================================================================================
# parser
# =================================================================================
class TestParserToolCall:
    @pytest.mark.parametrize("verdict", ["supported", "contradicted", "not_mentioned"])
    def test_each_enum_value(self, verdict) -> None:
        result = parse_response(_tool_response(verdict))
        assert result.verdict == verdict
        assert result.status == "tool_call"
        assert result.ok and not result.is_parse_failure

    def test_arguments_as_decoded_dict(self) -> None:
        """Some providers hand back an object instead of a JSON string."""
        assert parse_response(_tool_response("supported", as_dict=True)).verdict == "supported"

    def test_casing_is_normalised_with_a_warning(self) -> None:
        result = parse_response(_tool_response("Supported"))
        assert result.verdict == "supported"
        assert any("normalised" in w for w in result.warnings)

    def test_out_of_enum_verdict_is_a_parse_failure(self) -> None:
        result = parse_response(_tool_response("unsure"))
        assert result.is_parse_failure
        assert "outside the enum" in result.detail

    def test_no_abstention_option_exists(self) -> None:
        for verdict in ["unsure", "abstain", "unknown", "n/a"]:
            assert parse_response(_tool_response(verdict)).is_parse_failure

    def test_wrong_tool_name_fails(self) -> None:
        result = parse_response(_tool_response("supported", name="other_tool"))
        assert result.is_parse_failure
        assert "submit_verdict" in result.detail

    def test_missing_verdict_key_fails(self) -> None:
        response = {"choices": [{"message": {"tool_calls": [
            {"function": {"name": "submit_verdict", "arguments": '{"x": 1}'}}]}}]}
        assert parse_response(response).is_parse_failure

    def test_extra_keys_warn_but_parse(self) -> None:
        result = parse_response(_tool_response("supported", extra={"why": "because"}))
        assert result.verdict == "supported"
        assert any("extra keys" in w for w in result.warnings)

    def test_malformed_json_is_salvaged_by_regex(self) -> None:
        response = {"choices": [{"message": {"tool_calls": [{"function": {
            "name": "submit_verdict", "arguments": '{"verdict": "supported"'}}]}}]}
        result = parse_response(response)
        assert result.verdict == "supported"
        assert result.status == "tool_args_regex"

    def test_malformed_json_without_a_verdict_fails(self) -> None:
        response = {"choices": [{"message": {"tool_calls": [{"function": {
            "name": "submit_verdict", "arguments": "{{{"}}]}}]}
        assert parse_response(response).is_parse_failure


class TestParserRegexFallback:
    def test_prose_response_is_recovered(self) -> None:
        result = parse_response(_prose_response("The verdict is supported."))
        assert result.verdict == "supported"
        assert result.status == "content_regex"
        assert any("prose" in w for w in result.warnings)

    def test_repeated_same_token_is_fine(self) -> None:
        result = parse_response(_prose_response("not_mentioned. Truly not_mentioned."))
        assert result.verdict == "not_mentioned"

    def test_ambiguous_prose_fails_rather_than_guessing(self) -> None:
        """'not contradicted, it is supported' must not be scored as contradicted."""
        result = parse_response(
            _prose_response("This is not contradicted, it is supported.")
        )
        assert result.is_parse_failure
        assert "ambiguous" in result.detail

    def test_case_insensitive(self) -> None:
        assert parse_response(_prose_response("SUPPORTED")).verdict == "supported"

    def test_word_boundaries_are_respected(self) -> None:
        assert parse_response(_prose_response("unsupportedness")).is_parse_failure

    def test_no_verdict_token_fails(self) -> None:
        assert parse_response(_prose_response("I cannot determine this.")).is_parse_failure


class TestParserFailureModes:
    def test_empty_response(self) -> None:
        assert parse_response({}).is_parse_failure

    def test_error_field(self) -> None:
        result = parse_response({"error": {"code": 429, "message": "rate limited"}})
        assert result.is_parse_failure
        assert "error field" in result.detail

    def test_non_dict(self) -> None:
        assert parse_response("nope").is_parse_failure  # type: ignore[arg-type]

    def test_reasoning_consumed_the_budget(self) -> None:
        """The output-budget check: empty content + reasoning tokens means max_tokens was eaten."""
        response = {"choices": [{"message": {
            "content": "", "reasoning": "Let me think about this at length..."}}]}
        result = parse_response(response)
        assert result.is_parse_failure
        assert "max_tokens" in result.detail


class TestPilotGateHelpers:
    def test_reasoning_absent_means_disabled(self) -> None:
        assert parse.reasoning_text(_tool_response("supported")) == ""

    def test_reasoning_present_is_detected(self) -> None:
        assert parse.reasoning_text(_prose_response("x", reasoning="step 1...")) != ""

    def test_reasoning_details_list_form(self) -> None:
        response = {"choices": [{"message": {
            "reasoning_details": [{"text": "abc"}, {"text": "def"}]}}]}
        assert parse.reasoning_text(response) == "abcdef"

    def test_provider_extracted_for_the_constant_assertion(self) -> None:
        assert parse.extract_provider(_tool_response("supported")) == "nvidia"
        assert parse.extract_provider({}) is None

    def test_usage_including_reasoning_tokens(self) -> None:
        response = {"usage": {"prompt_tokens": 10, "completion_tokens": 5,
                              "total_tokens": 15,
                              "completion_tokens_details": {"reasoning_tokens": 3}}}
        assert parse.extract_usage(response) == {
            "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
            "reasoning_tokens": 3,
        }


# =================================================================================
# scopes
# =================================================================================
class TestScopes:
    PAIRS = [
        ("supported", "supported"),
        ("supported", "contradicted"),
        ("contradicted", "contradicted"),
        ("contradicted", "not_mentioned"),
        ("not_mentioned", "not_mentioned"),
        ("not_mentioned", "supported"),
    ]

    def test_s1_keeps_everything_and_binarises(self) -> None:
        gold, pred, labels = score.select_scope(self.PAIRS, "S1")
        assert len(gold) == 6
        assert gold == ["0", "0", "1", "1", "1", "1"]
        assert pred == ["0", "1", "1", "1", "1", "0"]
        assert labels == ["0", "1"]

    def test_s2_is_removed_and_refused_with_the_reason(self) -> None:
        """S2 dropped every gold `not_mentioned` statement, so it
        is gone. A stale caller is told why, not handed a KeyError."""
        assert score.SCOPES == ("S1", "S3")
        with pytest.raises(ValueError, match="every score keeps every statement"):
            score.select_scope(self.PAIRS, "S2")

    def test_every_scope_keeps_every_statement(self) -> None:
        """No scope drops a statement on its gold label (or on its prediction)."""
        for scope in score.SCOPES:
            gold, pred, _ = score.select_scope(self.PAIRS, scope)
            assert len(gold) == len(pred) == len(self.PAIRS), scope

    def test_s3_is_native_three_class(self) -> None:
        gold, pred, labels = score.select_scope(self.PAIRS, "S3")
        assert len(gold) == 6
        assert labels == ["supported", "contradicted", "not_mentioned"]

    def test_unknown_scope_raises(self) -> None:
        with pytest.raises(ValueError):
            score.select_scope(self.PAIRS, "S9")

    def test_one_call_yields_every_scope(self) -> None:
        for scope in score.SCOPES:
            gold, pred, _ = score.select_scope(self.PAIRS, scope)
            assert len(gold) == len(pred) > 0


# =================================================================================
# metrics, pinned against hand-computed values
# =================================================================================
class TestMetrics:
    def test_perfect_prediction(self) -> None:
        records = [
            {"gold_3class": g, "pred_3class": g, "cluster_id": f"c{i}"}
            for i, g in enumerate(["supported", "contradicted", "not_mentioned"] * 5)
        ]
        result = score.score_cell(records, scope="S3", with_ci=False)
        assert result.balanced_accuracy == 1.0
        assert result.macro_f1 == 1.0
        assert result.accuracy == 1.0

    def test_balanced_accuracy_is_mean_recall_not_accuracy(self) -> None:
        """90 supported all correct, 10 contradicted all wrong: acc 0.90, BA 0.50."""
        records = (
            [{"gold_3class": "supported", "pred_3class": "supported",
              "cluster_id": f"a{i}"} for i in range(90)]
            + [{"gold_3class": "contradicted", "pred_3class": "supported",
                "cluster_id": f"b{i}"} for i in range(10)]
        )
        result = score.score_cell(records, scope="S1", with_ci=False)
        assert result.accuracy == pytest.approx(0.90)
        assert result.balanced_accuracy == pytest.approx(0.50)

    def test_binary_positive_class_is_unsupported(self) -> None:
        """1 = unsupported. Recall is over gold-positive (unsupported) items."""
        records = (
            [{"gold_3class": "contradicted", "pred_3class": "contradicted",
              "cluster_id": f"a{i}"} for i in range(8)]
            + [{"gold_3class": "contradicted", "pred_3class": "supported",
                "cluster_id": f"b{i}"} for i in range(2)]
            + [{"gold_3class": "supported", "pred_3class": "supported",
                "cluster_id": f"c{i}"} for i in range(10)]
        )
        result = score.score_cell(records, scope="S1", with_ci=False)
        assert result.binary_recall == pytest.approx(0.8)
        assert result.binary_precision == pytest.approx(1.0)
        assert result.binary_f1 == pytest.approx(2 * 1.0 * 0.8 / 1.8)
        assert result.base_rate_positive == pytest.approx(0.5)

    def test_constant_prediction_scores_chance_balanced_accuracy(self) -> None:
        records = [
            {"gold_3class": g, "pred_3class": "supported", "cluster_id": f"c{i}"}
            for i, g in enumerate(["supported", "contradicted"] * 10)
        ]
        result = score.score_cell(records, scope="S1", with_ci=False)
        assert result.balanced_accuracy == pytest.approx(0.5)

    def test_no_mcc_anywhere(self) -> None:
        """The Matthews correlation coefficient is not computed."""
        records = [{"gold_3class": "supported", "pred_3class": "supported", "cluster_id": "a"}]
        result = score.score_cell(records, scope="S3", with_ci=False)
        assert not hasattr(result, "mcc") and "mcc" not in result.to_dict()
        assert not hasattr(score, "_mcc")
        assert "mcc" not in score._metrics(["supported"], ["supported"], ["supported"])

    def test_confusion_matrix_shape_and_totals(self) -> None:
        records = [
            {"gold_3class": g, "pred_3class": p, "cluster_id": f"c{i}"}
            for i, (g, p) in enumerate(TestScopes.PAIRS)
        ]
        result = score.score_cell(records, scope="S3", with_ci=False)
        assert set(result.confusion) == set(score.GOLD_3CLASS)
        assert sum(sum(row.values()) for row in result.confusion.values()) == 6

    def test_weighted_prf_only_on_three_class(self) -> None:
        records = [
            {"gold_3class": g, "pred_3class": p, "cluster_id": f"c{i}"}
            for i, (g, p) in enumerate(TestScopes.PAIRS)
        ]
        three = score.score_cell(records, scope="S3", with_ci=False)
        binary = score.score_cell(records, scope="S1", with_ci=False)
        assert three.weighted_f1 is not None and not np.isnan(three.weighted_f1)
        assert binary.weighted_f1 is None or np.isnan(binary.weighted_f1)


class TestParseFailures:
    def _records(self, n_fail: int, n_ok: int = 100):
        return (
            [{"gold_3class": "supported", "pred_3class": PARSE_FAILURE,
              "cluster_id": f"f{i}"} for i in range(n_fail)]
            + [{"gold_3class": "supported", "pred_3class": "supported",
                "cluster_id": f"o{i}"} for i in range(n_ok)]
        )

    def test_excluded_from_metrics_but_counted(self) -> None:
        result = score.score_cell(self._records(10), scope="S1", with_ci=False)
        assert result.n == 110
        assert result.n_scored == 100
        assert result.n_parse_failures == 10
        assert result.parse_failure_rate == pytest.approx(10 / 110)

    def test_none_prediction_counts_as_failure(self) -> None:
        records = [{"gold_3class": "supported", "pred_3class": None, "cluster_id": "x"}]
        result = score.score_cell(records, scope="S1", with_ci=False)
        assert result.n_parse_failures == 1

    def test_stratum_voided_above_five_percent(self) -> None:
        assert score.score_cell(self._records(10, 100), scope="S1",
                                with_ci=False).stratum_void
        assert not score.score_cell(self._records(2, 100), scope="S1",
                                    with_ci=False).stratum_void

    def test_invalid_prediction_label_raises(self) -> None:
        records = [{"gold_3class": "supported", "pred_3class": "maybe",
                    "cluster_id": "x"}]
        with pytest.raises(ValueError, match="outside"):
            score.score_cell(records, scope="S1", with_ci=False)


# =================================================================================
# cluster bootstrap
# =================================================================================
class TestClusterBootstrap:
    @staticmethod
    def _clustered(n_clusters: int, per_cluster: int, correct: bool = False):
        """Every item in a cluster shares its fate — the ClimateCheck failure mode.

        Each cluster carries both gold classes, and a cluster is either handled
        correctly throughout or collapses to ``supported`` throughout. That is what a
        detector misreading a *claim* looks like across its abstracts, and it is what
        makes the cluster bootstrap's variance genuinely larger than the item one's.
        """
        records = []
        for c in range(n_clusters):
            good = correct or (c % 2 == 0)
            for j in range(per_cluster):
                gold = "supported" if j % 2 == 0 else "contradicted"
                records.append({
                    "gold_3class": gold,
                    "pred_3class": gold if good else "supported",
                    "cluster_id": f"cluster{c}",
                })
        return records

    def test_cluster_intervals_are_wider_than_item_intervals(self) -> None:
        """The whole reason the cluster bootstrap exists."""
        records = self._clustered(40, 10)
        gold, pred, labels = score.select_scope(
            [(r["gold_3class"], r["pred_3class"]) for r in records], "S1"
        )
        clusters = [r["cluster_id"] for r in records]
        interval, deff, n_eff = score.bootstrap_metric(
            gold, pred, clusters, labels,
            lambda g, p, l: score._balanced_accuracy(score._confusion(g, p, l)),
            resamples=400, seed=score.SEED,
        )
        assert deff > 1.5, "clustered data must inflate the variance"
        assert n_eff < len(gold)

    def test_design_effect_near_one_when_clusters_are_singletons(self) -> None:
        """One item per cluster: the cluster bootstrap reduces to the item bootstrap."""
        records = []
        for i in range(200):
            gold = "supported" if i % 2 == 0 else "contradicted"
            # Imperfect on both classes, so balanced accuracy actually varies under
            # resampling — a constant metric would make the design effect vacuous.
            wrong = (i % 7 == 0) if gold == "supported" else (i % 5 == 0)
            other = "contradicted" if gold == "supported" else "supported"
            records.append({"gold_3class": gold, "pred_3class": other if wrong else gold,
                            "cluster_id": f"c{i}"})
        gold, pred, labels = score.select_scope(
            [(r["gold_3class"], r["pred_3class"]) for r in records], "S1"
        )
        _, deff, _ = score.bootstrap_metric(
            gold, pred, [r["cluster_id"] for r in records], labels,
            lambda g, p, l: score._balanced_accuracy(score._confusion(g, p, l)),
            resamples=400, seed=score.SEED,
        )
        assert 0.7 < deff < 1.4

    def test_bootstrap_is_deterministic_under_the_seed(self) -> None:
        records = self._clustered(20, 6)
        gold, pred, labels = score.select_scope(
            [(r["gold_3class"], r["pred_3class"]) for r in records], "S1"
        )
        clusters = [r["cluster_id"] for r in records]
        fn = lambda g, p, l: score._balanced_accuracy(score._confusion(g, p, l))  # noqa: E731
        a = score.bootstrap_metric(gold, pred, clusters, labels, fn,
                                   resamples=200, seed=score.SEED)
        b = score.bootstrap_metric(gold, pred, clusters, labels, fn,
                                   resamples=200, seed=score.SEED)
        assert a[0] == b[0] and a[1] == b[1]

    def test_seed_is_20260731(self) -> None:
        assert score.SEED == 20260731
        assert score.BOOTSTRAP_RESAMPLES == 10_000

    def test_interval_brackets_the_point_estimate(self) -> None:
        records = self._clustered(30, 4)
        result = score.score_cell(records, scope="S1", resamples=300)
        interval = result.ci["balanced_accuracy"]
        assert interval.lo <= interval.point <= interval.hi
        assert result.effective_n["balanced_accuracy"] <= result.n_scored * 1.5
        assert result.n_clusters == 30

    def test_every_scope_keeps_every_statement_and_its_cluster(self) -> None:
        """A gold `not_mentioned` statement is scored at every scope, cluster and all."""
        records = [
            {"gold_3class": "not_mentioned", "pred_3class": "supported",
             "cluster_id": "silent"},
            {"gold_3class": "supported", "pred_3class": "supported", "cluster_id": "a"},
            {"gold_3class": "contradicted", "pred_3class": "contradicted",
             "cluster_id": "b"},
        ]
        for scope in score.SCOPES:
            result = score.score_cell(records, scope=scope, with_ci=False)
            assert result.n_scored == 3, scope
            assert result.n_clusters == 3, scope


class TestDelta:
    def test_delta_ci_reports_a_difference(self) -> None:
        strong = [("supported", "supported")] * 50 + [("contradicted", "contradicted")] * 50
        weak = [("supported", "supported")] * 50 + [("contradicted", "supported")] * 50
        ga, pa, labels = score.select_scope(strong, "S1")
        gb, pb, _ = score.select_scope(weak, "S1")
        ca = [f"a{i}" for i in range(len(ga))]
        cb = [f"b{i}" for i in range(len(gb))]
        interval = score.delta_with_ci(
            (ga, pa, ca), (gb, pb, cb), labels,
            lambda g, p, l: score._balanced_accuracy(score._confusion(g, p, l)),
            resamples=300,
        )
        assert interval.point == pytest.approx(0.5)
        assert interval.lo > 0, "a real difference should exclude zero"


class TestSummarise:
    def test_abstention_gate_reports_predicted_vs_gold_rate(self) -> None:
        """The over-call check: does the model over-call not_mentioned?"""
        records = (
            [{"benchmark": "climatecheck", "gold_3class": "supported",
              "pred_3class": "not_mentioned"} for _ in range(50)]
            + [{"benchmark": "climatecheck", "gold_3class": "not_mentioned",
                "pred_3class": "not_mentioned"} for _ in range(50)]
        )
        summary = score.summarise_predictions(records)
        cc = summary["benchmarks"]["climatecheck"]
        assert cc["gold_rate"]["not_mentioned"] == pytest.approx(0.5)
        assert cc["predicted_rate"]["not_mentioned"] == pytest.approx(1.0)

    def test_parse_failures_reported_per_benchmark(self) -> None:
        records = [
            {"benchmark": "triviaplus", "gold_3class": "supported",
             "pred_3class": PARSE_FAILURE},
            {"benchmark": "triviaplus", "gold_3class": "supported",
             "pred_3class": "supported"},
        ]
        summary = score.summarise_predictions(records)
        assert summary["benchmarks"]["triviaplus"]["parse_failure_rate"] == 0.5
