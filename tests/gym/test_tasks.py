# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BEAVER's evidence can be left out of the tasks, and only BEAVER's.

The seed fills each BEAVER question's evidence from the benchmark's domain
knowledge, and both arms see it: the schema-only arm in its prompt, the
ontology arm from the task's ``evidence`` field. The BEAVER leaderboard's
Setting 0 gives no hints. BIRD's evidence is part of its standard setting, so
the option is refused there. ``--beaver-setting`` gives the hints of one
leaderboard setting in the evidence's place.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

import main
from auto_ontology_eval.gym.tasks import (
    DATASETS,
    REACT_TASK_METADATA_KEY,
    build_records,
)
from scripts import build_gym_tasks

QUESTION = {
    "question_id": "dw_1",
    "db_id": "dw",
    "question": "How many rooms does building 7 have?",
    "evidence": "rooms: FCLT_ROOMS.ROOM_COUNT",
    "SQL": "SELECT 1",
    "difficulty": "base",
    "annotations": {
        "tables": ["FCLT_BUILDING", "FCLT_ROOMS"],
        "join_keys": [["FCLT_BUILDING.KEY", "FCLT_ROOMS.BUILDING_KEY"]],
        "column_mapping": {"rooms": ["FCLT_ROOMS.ROOM_COUNT"]},
        "domain_knowledge": ['"building 7" is predicated by "BUILDING_NUMBER = 7"'],
        "sub_questions": ["Which building is building 7?"],
    },
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "datasets" / "beaverbench" / "evaluation.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([QUESTION]))
    return tmp_path


def _prompt(record: dict[str, Any]) -> str:
    return record["responses_create_params"]["input"][-1]["content"]


def test_beaver_tasks_keep_their_evidence_by_default(root: Path) -> None:
    [record] = build_records(DATASETS["beaverbench"], root, "auto_ontology")

    assert record["evidence"] == QUESTION["evidence"]
    assert f"### Evidence\n{QUESTION['evidence']}" in _prompt(record)


def test_no_evidence_leaves_it_out_of_the_prompt_and_the_task(root: Path) -> None:
    [record] = build_records(
        DATASETS["beaverbench"], root, "auto_ontology", evidence=False
    )

    assert record["evidence"] == ""
    assert "Evidence" not in _prompt(record)
    assert record["task_id"] == "beaverbench-dw_1"


def test_main_offers_no_evidence_for_beaver_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = main._parse_args(["--database-name", "beaverbench", "--no-evidence"])
    assert args.no_evidence

    with pytest.raises(SystemExit):
        main._parse_args(["--database-name", "bird", "--no-evidence"])
    assert "only for beaverbench, not bird" in capsys.readouterr().err


def test_build_gym_tasks_offers_no_evidence_for_beaver_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["build_gym_tasks.py", "--dataset", "bird", "--arm", "auto_ontology"]
    monkeypatch.setattr(sys, "argv", [*argv, "--no-evidence"])

    with pytest.raises(SystemExit):
        build_gym_tasks.main()
    assert "only for beaverbench, not bird" in capsys.readouterr().err


SCHEMA_LINKING = (
    "Tables: FCLT_BUILDING, FCLT_ROOMS\n\n"
    "Join keys:\n- FCLT_BUILDING.KEY = FCLT_ROOMS.BUILDING_KEY\n\n"
    'Column mapping:\n- "rooms": FCLT_ROOMS.ROOM_COUNT'
)


def test_beaver_setting_1_gives_the_schema_linking_annotations(root: Path) -> None:
    [record] = build_records(
        DATASETS["beaverbench"], root, "auto_ontology", beaver_setting=1
    )

    assert record["evidence"] == SCHEMA_LINKING
    assert f"### Evidence\n{SCHEMA_LINKING}" in _prompt(record)


def test_beaver_setting_2_adds_domain_knowledge_and_sub_questions(
    root: Path,
) -> None:
    [record] = build_records(
        DATASETS["beaverbench"], root, "auto_ontology", beaver_setting=2
    )

    assert record["evidence"] == (
        f"{SCHEMA_LINKING}\n\n"
        'Domain knowledge:\n- "building 7" is predicated by "BUILDING_NUMBER = 7"'
        "\n\nSub-questions:\n1. Which building is building 7?"
    )


def test_beaver_setting_0_gives_no_hints(root: Path) -> None:
    [record] = build_records(
        DATASETS["beaverbench"], root, "auto_ontology", beaver_setting=0
    )

    assert record["evidence"] == ""
    assert "Evidence" not in _prompt(record)


def test_beaver_setting_refuses_a_question_seeded_without_annotations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "datasets" / "beaverbench" / "evaluation.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps([{k: v for k, v in QUESTION.items() if k != "annotations"}])
    )

    with pytest.raises(ValueError, match="re-seed"):
        list(
            build_records(
                DATASETS["beaverbench"], tmp_path, "auto_ontology", beaver_setting=1
            )
        )


def test_main_offers_beaver_setting_for_beaver_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = main._parse_args(["--database-name", "beaverbench", "--beaver-setting", "2"])
    assert args.beaver_setting == 2
    assert main._parse_args(["--database-name", "beaverbench"]).beaver_setting == 0
    assert main._parse_args(["--database-name", "bird"]).beaver_setting is None

    with pytest.raises(SystemExit):
        main._parse_args(["--database-name", "bird", "--beaver-setting", "2"])
    assert (
        "--beaver-setting is only for beaverbench, not bird" in capsys.readouterr().err
    )

    with pytest.raises(SystemExit):
        main._parse_args(
            [
                "--database-name",
                "beaverbench",
                "--no-evidence",
                "--beaver-setting",
                "1",
            ]
        )
    assert "cannot be combined" in capsys.readouterr().err


def test_react_tasks_carry_the_task_in_the_activation_metadata(root: Path) -> None:
    """The ReAct agent reads the task from the activation's metadata, not from a prompt."""
    [record] = build_records(DATASETS["beaverbench"], root, "react")

    metadata = record["responses_create_params"]["metadata"]
    assert json.loads(metadata[REACT_TASK_METADATA_KEY]) == {
        "question": QUESTION["question"],
        "evidence": QUESTION["evidence"],
        "database": QUESTION["db_id"],
    }
    # The grader's fields stay, and no schema dump is built.
    assert record["gt_sql"] == QUESTION["SQL"]
    assert record["sql_context"] == ""


def test_other_arms_carry_no_task_metadata(root: Path) -> None:
    [record] = build_records(DATASETS["beaverbench"], root, "auto_ontology")

    assert "metadata" not in record["responses_create_params"]
