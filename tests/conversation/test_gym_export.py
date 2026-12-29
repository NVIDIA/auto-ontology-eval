# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from auto_ontology_eval.beam import gym_export

ANSWER = {
    "beam_arm": "turns-only",
    "reader_model": "reader-a",
    "conversation_id": "3",
    "ability": "event_ordering",
    "question_index": 1,
    "question": "In what order did I raise these?",
    "rubric": ["first", "second"],
    "response": "first\nsecond",
}


def test_rollout_row_carries_the_answer_and_the_rubric() -> None:
    row = gym_export.rollout_row(ANSWER, "100K", 4)
    meta = row["verifier_metadata"]
    assert meta["rubric"] == ["first", "second"]
    assert (meta["chat_size"], meta["conversation_id"], meta["question_index"]) == (
        "100K",
        "3",
        1,
    )
    assert row["response"]["output"][0]["content"][0]["text"] == "first\nsecond"
    assert row["_ng_task_index"] == 4
    assert (meta["beam_arm"], meta["reader_model"]) == ("turns-only", "reader-a")
    assert row["response"]["model"] == "reader-a"


def test_rollout_response_is_a_valid_gym_response() -> None:
    try:  # the module moved between nemo-gym 0.7.0 and later
        from nemo_gym.core import NeMoGymResponse
    except ImportError:
        from nemo_gym.openai_utils import NeMoGymResponse

    NeMoGymResponse.model_validate(
        gym_export.rollout_row(ANSWER, "100K", 0)["response"]
    )


def test_export_writes_matching_inputs_and_rollouts(tmp_path) -> None:
    scale_dir = tmp_path / "100K"
    scale_dir.mkdir()
    (scale_dir / "agent_answers.jsonl").write_text(json.dumps(ANSWER) + "\n")
    inputs, rollouts = gym_export.export("100K", "agent", results_dir=tmp_path)
    assert (
        json.loads(inputs.read_text())["verifier_metadata"]["ability"]
        == "event_ordering"
    )
    assert "response" in json.loads(rollouts.read_text())
