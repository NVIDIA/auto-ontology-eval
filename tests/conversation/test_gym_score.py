# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess

import pytest

from auto_ontology_eval.beam import gym_score


def _scored_row(ability: str, reward: float, nugget: float, **extra) -> dict:
    return {
        "verifier_metadata": {
            "conversation_id": "1",
            "ability": ability,
            "question_index": 0,
        },
        "reward": reward,
        "llm_judge_score": nugget,
        "rubric_scores": [1.0],
        **extra,
    }


def test_read_scored_keeps_the_reward_and_the_nugget_mean_apart(tmp_path) -> None:
    path = tmp_path / "scored.jsonl"
    path.write_text(
        json.dumps(
            _scored_row(
                "event_ordering",
                0.25,
                0.7,
                event_ordering={"tau_norm": 0.25},
                n_judge_parse_failed=1,
            )
        )
        + "\n"
    )
    (row,) = gym_score.read_scored(path)
    # Event ordering's reward is tau_norm; the rubric mean is kept beside it.
    assert (row["score"], row["nugget_mean"]) == (0.25, 0.7)
    assert row["ordering"] == {"tau_norm": 0.25}
    assert row["n_judge_parse_failed"] == 1
    assert row["conversation_id"] == "1"


def test_overall_is_the_mean_of_ability_means_not_of_questions() -> None:
    scored = [("1", "a", 1.0), ("1", "a", 1.0), ("1", "a", 1.0), ("1", "b", 0.0)]
    assert gym_score.ability_means(scored) == {"a": 1.0, "b": 0.0}
    assert gym_score.overall(scored) == pytest.approx(0.5)


def test_abilities_with_no_questions_are_absent_not_zero() -> None:
    assert "event_ordering" not in gym_score.ability_means([("1", "abstention", 1.0)])


def test_the_command_uses_the_upstream_preset_and_the_chosen_judge(tmp_path) -> None:
    command = gym_score.reverify_command(
        tmp_path,
        inputs=tmp_path / "i.jsonl",
        rollouts=tmp_path / "r.jsonl",
        output=tmp_path / "o.jsonl",
        judge_model="azure/openai/gpt-4.1-mini",
        extra=["+x=1"],
    )
    assert command[command.index("--config") + 1] == gym_score.PRESET
    assert "+judge_model_name=azure/openai/gpt-4.1-mini" in command
    assert "++policy_base_url=${judge_base_url}" in command
    assert "++policy_model_name=unused" in command
    assert "++policy_api_key=unused" in command
    assert "+judge_api_key=${oc.env:JUDGE_API_KEY}" in command
    assert command[-1] == "+x=1"


def test_scoring_needs_a_gym_checkout(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GYM_DIR", raising=False)
    with pytest.raises(SystemExit, match="GYM_DIR"):
        gym_score.score_answers("100K", "agent", tmp_path)

    monkeypatch.setenv("GYM_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="does not exist"):
        gym_score.score_answers("100K", "agent", tmp_path)


def test_a_question_gym_masked_fails_the_run(tmp_path, monkeypatch) -> None:
    """A score over the survivors would leave the failures out instead of counting them."""
    gym = tmp_path / "gym"
    (gym / gym_score.PRESET).parent.mkdir(parents=True)
    (gym / gym_score.PRESET).write_text("")
    monkeypatch.setenv("GYM_DIR", str(gym))
    monkeypatch.setenv("JUDGE_API_KEY", "k")

    answers = tmp_path / "100K"
    answers.mkdir()
    rows = [
        {
            "conversation_id": "1",
            "ability": "abstention",
            "question_index": i,
            "beam_arm": "full-context",
            "reader_model": "reader-a",
            "question": "q",
            "rubric": ["r"],
            "response": "a",
        }
        for i in range(2)
    ]
    (answers / "agent_answers.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )

    def fake_run(command, **kwargs):
        # Gym "scores" only one of the two answers.
        out = command[command.index("--output") + 1]
        with open(out, "w") as handle:
            handle.write(json.dumps(_scored_row("abstention", 1.0, 1.0)) + "\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gym_score.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="1 of 2"):
        gym_score.score_answers("100K", "agent", tmp_path)
