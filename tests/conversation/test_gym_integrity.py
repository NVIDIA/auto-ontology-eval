# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from auto_ontology_eval.beam import gym_score


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"question_index": 0},
        {"question_index": 4},
        {"n_judge_parse_failed": 1},
        {"nuggets": [None]},
        {"nuggets": []},
        {"nuggets": [1, 1]},
        {"score": 0},
        {"score": float("nan")},
        {"nugget_mean": 0},
    ],
)
def test_validate_scores(tmp_path, change):
    inputs = tmp_path / "inputs.jsonl"
    data = [
        dict(conversation_id="2", ability="abstention", question_index=i)
        for i in range(2)
    ]
    inputs.write_text(
        "".join(
            json.dumps(dict(verifier_metadata=dict(**m, rubric=["r"]))) + "\n"
            for m in data
        )
    )
    rows = [
        dict(**m, nuggets=[1], score=1, nugget_mean=1, n_judge_parse_failed=0)
        for m in data
    ]
    if change is None:
        gym_score._validate_scores(inputs, rows[::-1])
        return
    rows[1].update(change)
    with pytest.raises(RuntimeError):
        gym_score._validate_scores(inputs, rows)


def test_binding_rejects_wrong_answers_and_masked_rows(tmp_path):
    from auto_ontology_eval.beam.gym_export import rollout_row

    task = rollout_row(
        dict(
            question="q",
            ability="abstention",
            question_index=1,
            conversation_id="1",
            rubric=["r"],
            response="a",
            reader_model="reader",
            beam_arm="turns-only",
        ),
        "100K",
        0,
    )
    path = tmp_path / "rollout.jsonl"
    out = tmp_path / "scored.jsonl"
    path.write_text(json.dumps(task))
    gym_score._validate_rollouts(path, path)
    for update in (
        dict(mask_sample=True),
        dict(_ng_task_index=-1),
        dict(verifier_metadata={**task["verifier_metadata"], "beam_arm": "ao-hybrid"}),
        dict(response={"output": [{"content": [{"text": "changed"}]}]}),
    ):
        out.write_text(json.dumps({**task, **update}))
        with pytest.raises(RuntimeError):
            gym_score._validate_rollouts(path, out)


def test_ordering_uses_tau_not_rubric(tmp_path):
    inputs = tmp_path / "inputs.jsonl"
    k = dict(conversation_id="3", ability="event_ordering", question_index=0)
    inputs.write_text(
        json.dumps(dict(verifier_metadata=dict(**k, rubric=["first", "second"])))
    )
    r = dict(
        **k,
        nuggets=[1, 1],
        nugget_mean=1,
        score=0,
        ordering={"tau_norm": 0},
        n_judge_parse_failed=0,
    )
    gym_score._validate_scores(inputs, [r])
    r["score"] = 1
    with pytest.raises(RuntimeError):
        gym_score._validate_scores(inputs, [r])
