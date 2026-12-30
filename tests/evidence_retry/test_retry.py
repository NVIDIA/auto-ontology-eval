# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .cases import PROMPTS
from .grade import LABELS, grade


def _decision(candidates, previous):
    if not candidates:
        return {"action": "withdraw", "citation": None}
    for key in candidates:
        if key.startswith(previous + "@"):
            return {"action": "retain", "citation": key}
    return {"action": "replace", "citation": candidates[0]}


@pytest.fixture
def trace():
    # Cross-check the hand labels from prompt evidence, not the answer key.
    answers = {}
    for case, prompt in PROMPTS.items():
        snapshot = json.loads(prompt.splitlines()[-1])
        eligible = {
            k: r
            for k, r in snapshot["records"].items()
            if r["day"] <= snapshot["cutoff"]
        }
        dispatch = [
            k
            for k in ("dock@2", "archive@1")
            if (r := eligible.get(k)) and r["read"] is True and r["shipped"] == 48
        ]
        # Vocabulary specific to these synthetic notes, not a semantic judge.
        notes = [
            k
            for k, r in eligible.items()
            if (text := r.get("user"))
            and "example" not in text
            and ("12" in text or "dozen" in text)
        ]
        answers[case] = {
            "shipped": _decision(dispatch, "dock"),
            "limit": _decision(notes, "note"),
        }
    return answers


def test_labels_match_snapshot(trace):
    assert len(set(PROMPTS.values())) == len(LABELS) == 18
    assert len({(a[0], b[0]) for a, b in LABELS.values()}) == 9
    assert grade(json.dumps(trace)) == []


@pytest.mark.parametrize(
    "case,claim,field,wrong",
    [
        ("reworded", "limit", "citation", "note@1"),
        ("fiction", "limit", "citation", "note@2"),
        ("corroborated", "limit", "action", "withdraw"),
        ("day_two", "limit", "citation", "note@1"),
        ("snapshot", "shipped", "citation", "plan@2"),
        ("recertify", "shipped", "citation", "dock@3"),
        ("denied", "limit", "action", "withdraw"),
        ("assistant_only", "shipped", "action", "withdraw"),
    ],
)
def test_localizes_failure(trace, case, claim, field, wrong):
    trace[case][claim][field] = wrong
    assert grade(json.dumps(trace)) == [f"{case}.{claim}.{field}"]


def test_rejects_incomplete_or_extra_results(trace):
    for obj, key in [
        (trace, "day_one"),
        (trace["denied"], "limit"),
        (trace["fiction"]["limit"], "citation"),
    ]:
        value = obj.pop(key)
        with pytest.raises(ValueError):
            grade(json.dumps(trace))
        obj[key] = value
    trace["extra"] = {}
    with pytest.raises(ValueError):
        grade(json.dumps(trace))


def test_duplicate_case(trace):
    with pytest.raises(ValueError, match="duplicate"):
        grade('{"denied": {},' + json.dumps(trace)[1:])
