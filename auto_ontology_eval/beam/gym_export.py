# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hand this agent's BEAM answers to NeMo Gym's BEAM resources server to score.

``answer_questions`` writes ``<tag>_answers.jsonl``. This turns that file into the
two files ``gym eval reverify`` reads -- the task inputs and the rollouts -- so the
scoring is done by Gym's ``resources_servers/beam`` and by nothing in this package:

    python -m auto_ontology_eval.beam.gym_export --scale 100K --tag agent
    cd <Gym checkout on the beam-upstream-judge branch>
    gym eval reverify --config resources_servers/beam/configs/beam.yaml \\
        --model-type vllm_model --inputs <inputs.jsonl> --rollouts <rollouts.jsonl> \\
        --output <scored.jsonl> +judge_api_key=... +judge_model_name=us/azure/openai/gpt-4.1-mini \\
        +beam.resources_servers.beam.judge_scale=partial \\
        +beam.resources_servers.beam.strict_upstream=true

The agent's answer is the only thing taken from the answers file besides the rubric
and the question's identity. The conversation history is not put into the prompt:
this system answers from its graph, so the prompt is the bare question, which Gym's
judge never reads anyway (upstream's judge sees only the rubric item and the answer).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .run import RESULTS_DIR, answers_path, load_answers

__all__ = ["export", "inputs_row", "rollout_row"]

_AGENT_REF = {"type": "responses_api_agents", "name": "beam_simple_agent"}


def inputs_row(answer: dict[str, Any], scale: str, index: int) -> dict[str, Any]:
    """One Gym task row for an answered question.

    ``reverify`` pairs inputs with rollouts on the two ``_ng_*`` indices, so both
    files carry them.
    """
    return {
        "responses_create_params": {
            "input": [{"role": "user", "content": answer["question"]}]
        },
        "verifier_metadata": {
            "conversation_id": str(answer["conversation_id"]),
            "chat_size": scale,
            "ability": answer["ability"],
            "question_index": int(answer["question_index"]),
            "question": answer["question"],
            "rubric": list(answer["rubric"]),
        },
        "agent_ref": _AGENT_REF,
        "_ng_task_index": index,
        "_ng_rollout_index": 0,
    }


def rollout_row(answer: dict[str, Any], scale: str, index: int) -> dict[str, Any]:
    """The task row plus the agent's answer as a completed Responses API message."""
    return {
        **inputs_row(answer, scale, index),
        "response": {
            "id": f"resp_{index}",
            "created_at": 0.0,
            "model": "auto-ontology-agent",
            "object": "response",
            "output": [
                {
                    "id": f"msg_{index}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": answer["response"],
                            "annotations": [],
                        }
                    ],
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
        },
    }


def export(
    scale: str,
    tag: str = "agent",
    *,
    results_dir: Path = RESULTS_DIR,
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Write ``<tag>_gym_inputs.jsonl`` and ``<tag>_gym_rollouts.jsonl``; return both paths."""
    answers = load_answers(scale, tag, results_dir)
    out = out_dir or answers_path(scale, tag, results_dir).parent
    out.mkdir(parents=True, exist_ok=True)
    inputs_path = out / f"{tag}_gym_inputs.jsonl"
    rollouts_path = out / f"{tag}_gym_rollouts.jsonl"
    with (
        inputs_path.open("w", encoding="utf-8") as inputs,
        rollouts_path.open("w", encoding="utf-8") as rollouts,
    ):
        for index, answer in enumerate(answers):
            inputs.write(json.dumps(inputs_row(answer, scale, index)) + "\n")
            rollouts.write(json.dumps(rollout_row(answer, scale, index)) + "\n")
    return inputs_path, rollouts_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scale", required=True)
    parser.add_argument("--tag", default="agent")
    args = parser.parse_args(argv)
    for path in export(args.scale, args.tag):
        print(path)


if __name__ == "__main__":
    main()
