# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

import main
from auto_ontology_eval.gym.exec_match import (
    STRICT_COLUMN_ORDER_ENV,
    SqliteExecutor,
    beaver_result_match,
    column_order_free_match,
    execute_and_compare,
    matcher_for,
    result_sets_match,
)


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        ([(2, "A"), (3, "B")], True),
        ([(3, "B"), (2.0, "A"), (2.0, "A")], True),
        ([(3, "A"), (2, "B")], False),
        ([(2, "A", 0), (3, "B", 0)], False),
        ([(2,), (3,)], False),
    ],
)
def test_tiger_requires_one_permutation_for_all_rows(pred, expected):
    assert column_order_free_match([("A", 2), ("B", 3)], pred) is expected


def test_tiger_compares_unhashable_cells_after_reordering():
    assert column_order_free_match(
        [("A", [1, 2]), ("B", [])], [([], "B"), ([1, 2], "A")]
    )


def test_tiger_tries_alternative_permutations_for_identical_column_signatures():
    gold = [(0, 0, 1), (0, 1, 1), (1, 0, 0)]
    pred = [(1, 0, 0), (1, 0, 1), (0, 1, 0)]
    assert column_order_free_match(gold, pred)


@pytest.mark.parametrize("strict", [False, True])
def test_only_tiger_selects_matcher_by_column_order_mode(monkeypatch, strict):
    monkeypatch.delenv(STRICT_COLUMN_ORDER_ENV, raising=False)
    if strict:
        monkeypatch.setenv(STRICT_COLUMN_ORDER_ENV, "1")
    for dataset in ("tiger_sqlite", "tiger_postgres", "tiger_mysql"):
        assert matcher_for(dataset) is (
            result_sets_match if strict else column_order_free_match
        )
    assert matcher_for("bird") is result_sets_match
    assert matcher_for("beaverbench") is beaver_result_match


@pytest.mark.parametrize("strict", [False, True])
def test_tiger_sqlite_scores_reordered_columns_unless_strict(
    tmp_path, monkeypatch, strict
):
    monkeypatch.delenv(STRICT_COLUMN_ORDER_ENV, raising=False)
    if strict:
        monkeypatch.setenv(STRICT_COLUMN_ORDER_ENV, "1")
    (tmp_path / "fixture").mkdir()
    assert asyncio.run(
        execute_and_compare(
            SqliteExecutor(tmp_path),
            "fixture",
            "SELECT 'JOB-1', 1",
            "SELECT 1.0, 'JOB-1' UNION ALL SELECT 1.0, 'JOB-1'",
            "tiger_sqlite",
        )
    ) == (not strict, None, "nonempty_gold")


def test_cli_passes_strict_column_order_to_benchmark(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "stage_benchmark", lambda **kw: calls.append(kw))
    main.main(
        [
            "--database-name",
            "tiger_sqlite",
            "--skip-migrate",
            "--skip-ingest",
            "--skip-semantic",
            "--strict-column-order",
        ]
    )
    assert calls[0]["strict_column_order"] is True


def test_control_cache_rejects_tiger_output_with_different_or_unknown_mode(tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    output = tmp_path / "control.jsonl"
    for path in (tasks, output):
        path.write_text('{"task_id":"one"}\n')

    assert not main._control_can_be_reused(output, tasks, scoring="strict")
    main._record_control_tasks(output, tasks)
    assert not main._control_can_be_reused(output, tasks, scoring="strict")
    main._record_control_tasks(output, tasks, scoring="ignore")
    assert main._control_can_be_reused(output, tasks, scoring="ignore")
    assert not main._control_can_be_reused(output, tasks, scoring="strict")
