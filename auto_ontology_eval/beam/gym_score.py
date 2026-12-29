# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score BEAM answers with NeMo Gym's BEAM server, which is the only judge.

Nothing in this package judges an answer. ``score_answers`` exports the answers
(:mod:`.gym_export`), has ``gym eval reverify`` score them with the
``beam_upstream.yaml`` preset of a NeMo Gym checkout, and reads the result back.
The preset is BEAM's own evaluation -- the unified rubric judge, ``tau_norm`` for
event ordering, ``gpt-4.1-mini`` at temperature 0 over chat completions -- and it
was checked against upstream's ``compute_metrics.py`` run unchanged (see the
NeMo Gym pull request that added it).

Requirements, all from the environment so a run's command line stays what it was:

``GYM_DIR``
    A NeMo Gym checkout that has ``resources_servers/beam/configs/beam_upstream.yaml``.
``JUDGE_API_KEY``
    Key for the judge endpoint; falls back to ``DEFAULT_MODELS_API_KEY``.
``GYM_REVERIFY_ARGS``
    Optional extra arguments for ``gym eval reverify``, split on whitespace.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .gym_export import export

__all__ = [
    "ABILITIES",
    "DEFAULT_JUDGE_MODEL",
    "PRESET",
    "ability_means",
    "mean",
    "overall",
    "reverify_command",
    "score_answers",
]

#: BEAM's judge model, hardcoded upstream as ``gpt_llm`` in ``src/llm.py``:
#: ``model_name="gpt-4.1-mini"``, ``temperature=0``. The ``azure/`` prefix is how
#: the NVIDIA inference API names it.
DEFAULT_JUDGE_MODEL = "azure/openai/gpt-4.1-mini"

#: The ten memory abilities, in the order the paper's table lists them.
ABILITIES: tuple[str, ...] = (
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
)

#: The NeMo Gym config that judges as upstream does, relative to a checkout.
PRESET = "resources_servers/beam/configs/beam_upstream.yaml"


def mean(values: Iterable[float]) -> float:
    """Mean of *values*, or 0.0 when there are none."""
    collected = list(values)
    return sum(collected) / len(collected) if collected else 0.0


def ability_means(scored: Iterable[tuple[str, str, float]]) -> dict[str, float]:
    """Per-ability score from ``(conversation_id, ability, score)`` triples.

    Averages within a conversation first, then across conversations, so a
    conversation missing a question does not let the fuller ones count for more.
    Abilities with no questions are absent rather than zero: a partial run should
    look partial.
    """
    by_ability: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for conversation_id, ability, score in scored:
        by_ability[ability][conversation_id].append(score)
    return {
        ability: mean(mean(scores) for scores in conversations.values())
        for ability, conversations in by_ability.items()
    }


def overall(scored: Iterable[tuple[str, str, float]]) -> float:
    """The headline: the mean of the per-ability means, as BEAM reports it."""
    return mean(ability_means(scored).values())


def _gym_dir() -> Path:
    value = os.environ.get("GYM_DIR")
    if not value:
        raise SystemExit(
            "GYM_DIR is not set. BEAM is scored by NeMo Gym's BEAM server: point "
            f"GYM_DIR at a NeMo Gym checkout that has {PRESET}."
        )
    path = Path(value).expanduser()
    if not (path / PRESET).is_file():
        raise SystemExit(
            f"{path / PRESET} does not exist; GYM_DIR must be a NeMo Gym checkout with it."
        )
    return path


def reverify_command(
    gym_dir: Path,
    *,
    inputs: Path,
    rollouts: Path,
    output: Path,
    judge_model: str,
    extra: Sequence[str] = (),
) -> list[str]:
    """The ``gym eval reverify`` invocation. Resolve credentials in Gym, never in argv."""
    binary = gym_dir / ".venv" / "bin" / "gym"
    return [
        str(binary) if binary.is_file() else "gym",
        "eval",
        "reverify",
        "--config",
        PRESET,
        "--model-type",
        "vllm_model",
        "--inputs",
        str(inputs),
        "--rollouts",
        str(rollouts),
        "--output",
        str(output),
        "--overwrite",
        # --model-type registers a policy server even on reverify. It needs
        # a reachable base URL for startup, but must not generate any answers.
        "++policy_base_url=${judge_base_url}",
        "++policy_api_key=unused",
        "++policy_model_name=unused",
        "+judge_api_key=${oc.env:JUDGE_API_KEY}",
        f"+judge_model_name={judge_model}",
        *extra,
    ]


def read_scored(path: Path) -> list[dict[str, Any]]:
    """Gym's scored rollouts, one dict per question, in this package's row shape.

    ``score`` is the reward Gym assigns: the mean over rubric items for nine
    abilities and ``tau_norm`` for event ordering, which is BEAM's published
    metric. ``nugget_mean`` is the rubric mean for every ability, event ordering
    included, kept so a run can still be read against numbers that scored all ten
    by nuggets.
    """
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            meta = raw["verifier_metadata"]
            rows.append(
                {
                    "conversation_id": str(meta["conversation_id"]),
                    "ability": meta["ability"],
                    "question_index": int(meta["question_index"]),
                    "score": float(raw["reward"]),
                    "nugget_mean": float(raw["llm_judge_score"]),
                    "nuggets": raw.get("rubric_scores", []),
                    "ordering": raw.get("event_ordering"),
                    "n_judge_parse_failed": int(raw.get("n_judge_parse_failed", 0)),
                }
            )
    return rows


def _validate_scores(inputs: Path, rows: list[dict[str, Any]]) -> None:
    """Never trade a missing item for a duplicate, or a judge error for a zero."""
    expected = {}
    for line in inputs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)["verifier_metadata"]
        key = (
            str(meta["conversation_id"]),
            meta["ability"],
            int(meta["question_index"]),
        )
        if key in expected:
            raise RuntimeError(f"Duplicate BEAM input: {key}")
        expected[key] = len(meta["rubric"])
    if not expected or len(rows) != len(expected):
        raise RuntimeError(
            f"Gym scored {len(rows)} of {len(expected)} answers; check the judge failure sidecar."
        )
    for row in rows:
        key = (row["conversation_id"], row["ability"], row["question_index"])
        if key not in expected:
            raise RuntimeError(f"Duplicate or unexpected Gym result: {key}")
        scores = row["nuggets"]
        if (
            row["n_judge_parse_failed"]
            or not isinstance(scores, list)
            or not scores
            or len(scores) != expected.pop(key)
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in scores)
        ):
            raise RuntimeError(f"Invalid or incomplete Gym rubric scores: {key}")
        if not math.isclose(row["nugget_mean"], mean(scores), abs_tol=1e-8):
            raise RuntimeError(f"Inconsistent Gym rubric mean: {key}")
        reward = row["nugget_mean"]
        if row["ability"] == "event_ordering":
            reward = (row["ordering"] or {}).get("tau_norm")
        if (
            type(reward) not in (int, float)
            or not 0 <= reward <= 1
            or not math.isclose(row["score"], reward, abs_tol=1e-8)
        ):
            raise RuntimeError(f"Inconsistent Gym reward: {key}")


def _validate_rollouts(rollouts: Path, scored: Path) -> None:
    """Bind every verdict to its actual answer and task, not just a row count."""
    expected = [
        json.loads(line) for line in rollouts.read_text(encoding="utf-8").splitlines()
    ]
    seen = set()
    with scored.open(encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            index = raw.get("_ng_task_index")
            if (
                type(index) is not int
                or not 0 <= index < len(expected)
                or index in seen
                or raw.get("_ng_rollout_index") != 0
                or raw.get("mask_sample")
                or raw.get("failure_kind")
            ):
                raise RuntimeError(f"Invalid Gym rollout: {index}")
            seen.add(index)
            task = expected[index]
            meta = raw["verifier_metadata"]
            output = raw["response"]["output"]
            if (
                any(meta.get(k) != v for k, v in task["verifier_metadata"].items())
                or len(output) != 1
                or len(output[0]["content"]) != 1
                or output[0]["content"][0]["text"]
                != task["response"]["output"][0]["content"][0]["text"]
            ):
                raise RuntimeError(f"Gym changed BEAM task or answer at index {index}")


def score_answers(
    scale: str,
    tag: str,
    results_dir: Path,
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> list[dict[str, Any]]:
    """Judge ``<tag>_answers.jsonl`` with Gym and return one row per question.

    Raises if Gym did not score every answer: a row it masked after a judge
    failure is missing from the output, and a score over the rest would leave
    the failures out instead of counting them.
    """
    gym_dir = _gym_dir()
    key = os.environ.get("JUDGE_API_KEY") or os.environ.get("DEFAULT_MODELS_API_KEY")
    if not key:
        raise SystemExit(
            "Set JUDGE_API_KEY (or DEFAULT_MODELS_API_KEY) for the judge endpoint."
        )

    inputs, rollouts = export(scale, tag, results_dir=results_dir)
    out_dir = results_dir / scale
    scored_path = out_dir / f"{tag}_gym_scored.jsonl"
    command = reverify_command(
        gym_dir,
        inputs=inputs.resolve(),
        rollouts=rollouts.resolve(),
        output=scored_path.resolve(),
        judge_model=judge_model,
        extra=shlex.split(os.environ.get("GYM_REVERIFY_ARGS", "")),
    )
    log = out_dir / f"{tag}_gym_reverify.log"
    with log.open("w", encoding="utf-8") as handle:
        done = subprocess.run(
            command,
            cwd=gym_dir,
            env={**os.environ, "JUDGE_API_KEY": key},
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if done.returncode != 0 or not scored_path.is_file():
        raise RuntimeError(
            f"gym eval reverify failed (exit {done.returncode}); see {log}"
        )

    failures = scored_path.with_name(f"{tag}_gym_scored_failures.jsonl")
    if failures.exists() and failures.stat().st_size:
        raise RuntimeError(f"Gym reported failed verifications: {failures}")
    rows = read_scored(scored_path)
    _validate_scores(inputs, rows)
    _validate_rollouts(rollouts, scored_path)
    return rows
