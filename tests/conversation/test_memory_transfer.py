# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic controls for the scorer, not measurements of an agent."""

import pytest

from auto_ontology_eval.memory_transfer import (
    Case,
    Observation,
    compare_pairs,
    compare_scores,
    ScoreSummary,
)


def test_equal_grades_do_not_hide_changed_actions_or_bad_evidence():
    plan = [
        Case("booking", frozenset({"booked"}), frozenset({"may10"})),
        Case("delivery", frozenset({"pickup", "mail"}), frozenset()),
    ]
    rows = [
        Observation("delivery", "history", "mail"),
        Observation("booking", "control", "booked"),
        Observation("delivery", "control", "pickup"),
        Observation(
            "booking",
            "history",
            "cancelled",
            shown=frozenset({"may10", "may20"}),
            cited=frozenset({"may20", "missing"}),
        ),
    ]
    booking, delivery = compare_pairs(plan, rows)
    assert booking.change == "regressed"
    assert booking.applicable_shown == {"may10"}
    assert not booking.applicable_cited
    assert booking.other_cited == {"may20"}
    assert booking.unseen_cited == {"missing"}
    assert delivery.change == "changed_tie"
    assert delivery.control_correct and delivery.history_correct


@pytest.mark.parametrize(
    "before, after, change",
    [
        ("retry", "stop", "improved"),
        ("stop", "stop", "unchanged"),
        ("retry", "retry", "unchanged"),
        ("retry", "wait", "changed_tie"),
        ("stop", "retry", "regressed"),
    ],
)
def test_citing_an_applicable_failure_does_not_determine_the_grade(
    before, after, change
):
    evidence = frozenset({"failure"})
    case = Case("retry", frozenset({"stop"}), evidence)
    rows = [
        Observation("retry", "control", before),
        Observation("retry", "history", after, shown=evidence, cited=evidence),
    ]
    (result,) = compare_pairs([case], rows)
    assert result.change == change
    assert result.applicable_cited == evidence
    assert result.history_correct == (after == "stop")


def test_unseen_reference_cannot_count_as_delivered():
    ids = frozenset({"success"})
    (result,) = compare_pairs(
        [Case("repeat", frozenset({"repeat"}), ids)],
        [
            Observation("repeat", "control", "review"),
            Observation("repeat", "history", "repeat", cited=ids),
        ],
    )
    assert result.change == "improved"
    assert result.unseen_cited == ids
    assert not result.applicable_cited


def test_reject_partial_duplicate_unexpected_and_contaminated_runs():
    plan = [Case("unknown", frozenset({"abstain"}), frozenset())]
    control = Observation("unknown", "control", "abstain")
    history = Observation("unknown", "history", "abstain")
    for rows in (
        [],
        [control],
        [history],
        [control, history, history],
        [control, history, Observation("extra", "history", "x")],
        [control, Observation("unknown", "history", " ")],
        [Observation("unknown", "control", "x", shown=frozenset({"x"})), history],
    ):
        with pytest.raises(ValueError):
            compare_pairs(plan, rows)
    with pytest.raises(ValueError, match="duplicate case"):
        compare_pairs(plan * 2, [control, history])
    with pytest.raises(ValueError, match="Empty plan"):
        compare_pairs([], [])


def test_partial_credit_and_opposing_changes_survive_a_tied_mean():
    result = compare_scores(
        ["first", "second", "third"],
        [("first", 1), ("second", 0.25), ("third", 0.25)],
        [("third", 0.25), ("first", 0.75), ("second", 0.5)],
    )
    assert result == ScoreSummary(0.5, 0.5, 1, 1, 1)


@pytest.mark.parametrize("score", [None, False, "0", -1, 2, float("nan"), float("inf")])
def test_invalid_grades_are_not_abstentions(score):
    with pytest.raises(ValueError, match="Invalid grade"):
        compare_scores(["a"], [("a", score)], [("a", 0)])


@pytest.mark.parametrize("keys", [[], ["x"], ["a", "a"], ["a", "x"]])
def test_graded_arms_must_match_the_frozen_plan(keys):
    rows = [(key, 1) for key in keys]
    with pytest.raises(ValueError):
        compare_scores(["a"], [("a", 1)], rows)
    with pytest.raises(ValueError):
        compare_scores(keys, rows, [("a", 1)])
