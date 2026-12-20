"""The group-by-group shuffle test behind the cluster error-bunching analysis, on made-up data."""

import numpy as np

from analysis.cluster_error_bunching import deal, group_counts, shuffle_test


def test_a_shuffle_keeps_every_blocks_marks() -> None:
    rng = np.random.default_rng(1)
    wrong = np.array([1, 0, 0, 1, 1, 0, 0, 0, 1, 0], dtype=float)
    blocks = [np.array([0, 2, 4, 6, 8]), np.array([1, 3, 5, 7, 9])]
    for _ in range(50):
        dealt = deal(wrong, blocks, rng)
        for idx in blocks:
            assert sorted(dealt[idx]) == sorted(wrong[idx])


def test_counts_use_groups_of_two_or_more_only() -> None:
    group = np.array([0, 0, 1, 1, 1, 2])
    wrong = np.array([0, 0, 1, 1, 0, 1], dtype=float)
    sizes = np.bincount(group).astype(float)
    # group 0: none wrong; group 1: 2 of 3 wrong; group 2 holds one statement and is not counted
    assert group_counts(group, wrong, sizes) == (1, 1)


def test_bunched_errors_are_flagged_and_evenly_spread_ones_are_not() -> None:
    groups = [f"g{i:02d}" for i in range(30) for _ in range(3)]
    labels = ["supported"] * 90
    # the same 30 errors either way: two in each of 15 groups, or one in every group
    bunched = [1 if i < 15 and j < 2 else 0 for i in range(30) for j in range(3)]
    spread = [1 if j == 0 else 0 for _ in range(30) for j in range(3)]
    hot = shuffle_test(groups, bunched, labels, shuffles=500, seed=7)
    flat = shuffle_test(groups, spread, labels, shuffles=500, seed=7)
    assert hot.real == (15, 15)
    assert hot.p[0] < 0.01 and hot.p[1] < 0.01
    assert flat.real == (0, 0)
    assert flat.p == (1.0, 1.0)


def test_the_shuffle_keeps_labels_apart() -> None:
    # every contradicted statement is wrong and every supported one right: dealing within labels cannot move an
    # error onto a supported statement, so each group's count is the same in every shuffle
    groups = ["a", "a", "b", "b", "c", "c"]
    labels = ["contradicted", "supported", "contradicted", "supported", "contradicted", "supported"]
    wrong = [1, 0, 1, 0, 1, 0]
    test = shuffle_test(groups, wrong, labels, shuffles=200, seed=3)
    assert test.real == (0, 0)
    assert test.chance == (0.0, 0.0)
