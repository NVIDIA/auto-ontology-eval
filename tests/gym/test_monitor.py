# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Gym board reports a partial beaver run and hides another dataset's captures."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import monitor_gym  # noqa: E402


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _capture(path: Path, question: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    call = {
        "dialect": "responses",
        "started_at": 10,
        "completed_at": 12,
        "latency_ms": 1000,
        "status_code": 200,
        "model_ref": {"name": "auto_ontology_reasoning_model"},
        "request": {
            "input": [
                {"role": "system", "content": "You are an expert SQL query builder."},
                {"role": "user", "content": f"### Question\n{question}\nWrite a single"},
            ]
        },
        "response": {
            "model": "test",
            "status": "completed",
            "usage": {"input_tokens": 10, "output_tokens": 4},
            "output": [{"type": "message", "content": "SELECT 1"}],
        },
    }
    path.write_text(json.dumps(call) + "\n")


def _board(root: Path) -> monitor_gym.Board:
    return monitor_gym.Board(root=root, dataset="beaverbench", refresh_s=30)


def test_partial_run_shows_the_delta_and_says_it_is_partial(tmp_path: Path) -> None:
    control = [
        {
            "task_id": "beaverbench-a",
            "reward": 0.0,
            "failure_reason": "wrong_result",
            "difficulty": "base",
            "question": "how many",
            "_ng_task_index": 0,
            "gold_result": "nonempty_gold",
        },
        {
            "task_id": "beaverbench-b",
            "reward": 1.0,
            "failure_reason": "none",
            "difficulty": "base",
            "question": "how few",
            "_ng_task_index": 1,
            "gold_result": "nonempty_gold",
        },
    ]
    treatment = [
        {
            "task_id": "beaverbench-a",
            "reward": 1.0,
            "failure_reason": "none",
            "difficulty": "base",
            "question": "how many",
            "_ng_task_index": 0,
            "gold_result": "nonempty_gold",
            "extracted_sql": "SELECT 1",
        }
    ]
    _write(tmp_path / "control" / "beaverbench.jsonl", control)
    _write(tmp_path / "treatment" / "beaverbench.jsonl", treatment)
    _write(
        tmp_path / "treatment" / "beaverbench_materialized_inputs.jsonl",
        [{"task_id": "beaverbench-a"}, {"task_id": "beaverbench-b"}],
    )
    _capture(
        tmp_path / "treatment" / "model_call_capture" / "0-0.capture.jsonl",
        "how many",
    )

    page = monitor_gym.render(_board(tmp_path))

    assert "1/1 (100.0%)" in page
    assert "fixed by ontology: 1" in page
    assert "1 question(s) with no result" in page
    assert "beaverbench-a" in page
    assert "Live chain" in page


def test_a_capture_from_before_this_run_is_left_out(tmp_path: Path) -> None:
    _write(tmp_path / "control" / "beaverbench.jsonl", [])
    _write(tmp_path / "treatment" / "beaverbench.jsonl", [])
    materialized = tmp_path / "treatment" / "beaverbench_materialized_inputs.jsonl"
    _write(materialized, [{"task_id": "beaverbench-new"}])
    old = tmp_path / "treatment" / "model_call_capture" / "0-0.capture.jsonl"
    new = tmp_path / "treatment" / "model_call_capture" / "1-0.capture.jsonl"
    _capture(old, "old bird question")
    _capture(new, "new beaver question")
    os.utime(old, (1, 1))
    os.utime(materialized, (10_000, 10_000))
    os.utime(new, (10_001, 10_001))

    page = monitor_gym.render(_board(tmp_path))

    assert "new beaver question" in page
    assert "old bird question" not in page
