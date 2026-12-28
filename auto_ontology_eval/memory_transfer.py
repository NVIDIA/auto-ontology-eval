# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline paired decision diagnostic. Independent of BEAM's official scores.

Use canonical action IDs, not ungraded prose. Freeze the plan independently
of both arms. Evidence IDs refer only to the extra history under test.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Case:
    key: str
    acceptable: frozenset[str]
    applicable: frozenset[str]


@dataclass(frozen=True)
class Observation:
    key: str
    arm: Literal["control", "history"]
    action: str
    shown: frozenset[str] = frozenset()
    cited: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Comparison:
    key: str
    control_correct: bool
    history_correct: bool
    change: Literal["improved", "regressed", "unchanged", "changed_tie"]
    applicable_shown: frozenset[str]
    applicable_cited: frozenset[str]
    other_cited: frozenset[str]
    unseen_cited: frozenset[str]


def _compare(case: Case, before: Observation, after: Observation) -> Comparison:
    control_ok = before.action in case.acceptable
    history_ok = after.action in case.acceptable
    if before.action == after.action:
        change = "unchanged"
    elif control_ok == history_ok:
        change = "changed_tie"
    else:
        change = "improved" if history_ok else "regressed"

    seen_citations = after.shown & after.cited
    return Comparison(
        case.key,
        control_ok,
        history_ok,
        change,
        after.shown & case.applicable,
        seen_citations & case.applicable,
        seen_citations - case.applicable,
        after.cited - after.shown,
    )


def compare_pairs(
    plan: Iterable[Case], observations: Iterable[Observation]
) -> list[Comparison]:
    """Score the entire plan or reject the run. A failed call is not an abstention."""
    cases = {}
    for case in plan:
        if not case.key.strip() or case.key in cases:
            raise ValueError(f"Blank or duplicate case: {case.key!r}")
        if not case.acceptable or any(not a.strip() for a in case.acceptable):
            raise ValueError(f"Missing expected action: {case.key}")
        cases[case.key] = case
    if not cases:
        raise ValueError("Empty plan")

    rows = {}
    for row in observations:
        key = (row.key, row.arm)
        if row.key not in cases or row.arm not in ("control", "history"):
            raise ValueError(f"Unexpected observation: {key}")
        if key in rows or not row.action.strip():
            raise ValueError(f"Duplicate or empty observation: {key}")
        if row.arm == "control" and (row.shown or row.cited):
            raise ValueError(f"Extra history in control: {key}")
        rows[key] = row

    results = []
    for key, case in cases.items():
        if (key, "control") not in rows or (key, "history") not in rows:
            raise ValueError(f"Incomplete pair: {key}")
        results.append(_compare(case, rows[key, "control"], rows[key, "history"]))
    return results
