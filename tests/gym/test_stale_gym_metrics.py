# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gym's cached metrics from an earlier run are cleared before an arm runs.

Gym collates each arm's tasks into ``<output stem>/preprocessed_datasets/`` and
aborts ("Found conflicting aggregate metrics") when the metrics it finds there
were computed for different tasks, which any change to the questions or their
hints causes.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

import main
from auto_ontology_eval.gym import compare as compare_module
from auto_ontology_eval.gym import tasks


def test_stale_preprocessed_metrics_are_removed_before_each_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    # main.py logs the task file relative to the repo, so it must sit inside it.
    task_dir = Path(tempfile.mkdtemp(dir=Path(main.__file__).parent))
    request.addfinalizer(lambda: shutil.rmtree(task_dir))
    monkeypatch.setattr(
        tasks, "task_file", lambda root, arm: task_dir / arm / "t.jsonl"
    )
    monkeypatch.setattr(tasks, "build_records", lambda *a, **kw: iter(()))
    monkeypatch.setattr(tasks, "write_jsonl", lambda records, path: 1)
    monkeypatch.setattr(compare_module, "compare", lambda control, treatment: 0)

    run_dir = tmp_path / "run"
    prepared = run_dir / "control" / "beaverbench" / "preprocessed_datasets"
    prepared.mkdir(parents=True)
    stale = [
        prepared / "validation_metrics.json",
        prepared / "validation_metrics_conflict.json",
    ]
    for path in stale:
        path.write_text("{}")
    kept = prepared / "validation.jsonl"
    kept.write_text("")

    seen: list[bool] = []

    def run(cmd: list[str], **kwargs: Any) -> None:
        seen.append(any(path.exists() for path in stale))

    monkeypatch.setattr(main.subprocess, "run", run)
    monkeypatch.setattr(main, "_record_control_tasks", lambda *a, **kw: None)

    main.stage_benchmark(database_name="beaverbench", run_dir=run_dir)

    assert seen == [False, False]
    assert kept.exists()
