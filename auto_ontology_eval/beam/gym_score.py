# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score BEAM answers with NeMo Gym's BEAM server, which is the only judge.

Nothing in this package judges an answer. ``score_answers`` exports the answers
(:mod:`.gym_export`), has ``gym eval reverify`` score them with the
``beam_upstream.yaml`` preset of the NeMo Gym this project pins, and reads the
result back.
The preset is BEAM's own evaluation -- the unified rubric judge, ``tau_norm`` for
event ordering, ``gpt-4.1-mini`` at temperature 0 over chat completions -- and it
was checked against upstream's ``compute_metrics.py`` run unchanged (see the
NeMo Gym pull request that added it).

Settings, all from the environment so a run's command line stays what it was:

``GYM_DIR``
    Optional NeMo Gym checkout to score with instead of the installed package.
``JUDGE_API_KEY``
    Key for the judge endpoint; falls back to ``DEFAULT_MODELS_API_KEY``.
``GYM_REVERIFY_ARGS``
    Optional extra arguments for ``gym eval reverify``, split on whitespace.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import nemo_gym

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

#: The NeMo Gym config that judges as upstream does, relative to Gym's root.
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
    """``GYM_DIR`` if set, else the root of the installed NeMo Gym.

    The installed package ships ``resources_servers`` beside ``nemo_gym``, so
    the pinned version scores without a separate checkout.
    """
    value = os.environ.get("GYM_DIR")
    path = (
        Path(value).expanduser()
        if value
        else Path(nemo_gym.__file__).resolve().parent.parent
    )
    if not (path / PRESET).is_file():
        fix = (
            "GYM_DIR must be a NeMo Gym checkout with it" if value else "run `uv sync`"
        )
        raise SystemExit(f"{path / PRESET} does not exist; {fix}.")
    return path


def reverify_command(
    gym_dir: Path,
    *,
    inputs: Path,
    rollouts: Path,
    output: Path,
    judge_model: str,
    judge_api_key: str,
    extra: Sequence[str] = (),
) -> list[str]:
    """The ``gym eval reverify`` invocation. The key is on the command line only here."""
    binary = gym_dir / ".venv" / "bin" / "gym"
    if not binary.is_file():
        binary = Path(sys.executable).with_name("gym")
    return [
        str(binary),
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
        f"+judge_api_key={judge_api_key}",
        f"+judge_model_name={judge_model}",
        # The preset leaves the policy model unset and Gym will not start without
        # it. ``reverify`` only judges, so nothing is ever sent to it.
        "++policy_base_url=http://unused.invalid/v1",
        "++policy_api_key=unused",
        "++policy_model_name=unused",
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
        judge_api_key=key,
        extra=shlex.split(os.environ.get("GYM_REVERIFY_ARGS", "")),
    )
    log = out_dir / f"{tag}_gym_reverify.log"
    with log.open("w", encoding="utf-8") as handle:
        done = subprocess.run(
            command, cwd=gym_dir, stdout=handle, stderr=subprocess.STDOUT, check=False
        )
    if done.returncode != 0 or not scored_path.is_file():
        raise RuntimeError(
            f"gym eval reverify failed (exit {done.returncode}); see {log}"
        )

    rows = read_scored(scored_path)
    answered = sum(
        1 for line in inputs.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    if len(rows) != answered:
        raise RuntimeError(
            f"Gym scored {len(rows)} of {answered} answers; the rest hit judge failures "
            f"and are listed beside {scored_path}. Re-run rather than score the survivors."
        )
    return rows
