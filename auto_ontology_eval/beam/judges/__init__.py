# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Other systems' BEAM judges, for scoring our answers the way they scored theirs.

Each published BEAM number was produced by its own judge: its own prompt, model
and snapping of a rubric item's score. Our answers judged by BEAM's judge are
not comparable to a number one of these judges produced, so a finished run's
answers can be judged again by the one a comparison needs. Only the judge
changes; the answers file is read as it is.

A score from here is a rerun of someone else's instrument, never their result.
Every verdict and summary names the judge, its source and its model, so a
number cannot be quoted without them.

Mastra, Cognee and mem0 publish their prompts under licences that allow a copy,
which sits beside this file. OmniMemEval's scoring and Hindsight's prompt are
read from a local checkout at run time: OmniMemEval's because its event
ordering is code, not a prompt, and Hindsight's because its repository carries
no licence.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .nugget import NUGGET_JUDGES, judge_with_nuggets
from .omnimem import judge_with_omnimem

logger = logging.getLogger(__name__)

#: Every judge ``--judge`` takes, besides BEAM's own.
JUDGES = (*sorted(NUGGET_JUDGES), "omnimem")

#: What the agent must answer with for a judge's score to be comparable to the
#: numbers published under it, as environment settings. Mastra's judge credits
#: an answer that quotes both sides of a contradiction and asks which is
#: correct, where BEAM's reads it as a refusal. OmniMemEval answers every
#: system with gpt-4.1-mini, which also turns on the answer-detail rule.
ANSWER_SETTINGS: dict[str, dict[str, str]] = {
    "mastra": {"CONVERSATION_CONTRADICTION_ASK_ENABLED": "true"},
    "omnimem": {
        "REASONING_MODEL": "azure/openai/gpt-4.1-mini",
        "NON_REASONING_MODEL": "azure/openai/gpt-4.1-mini",
    },
}

#: Written beside the answers, so a later judging can tell what they were made with.
SETTINGS_FILE = "answer_settings.json"


def apply_answer_settings(judge: str) -> dict[str, str]:
    """Set *judge*'s answer settings in the environment and return them.

    Called before the agent is loaded, since the models are read when it is.
    A setting already in the environment is replaced, and logged, because a
    run for this judge made with another value would not be comparable.
    """
    settings = ANSWER_SETTINGS.get(judge, {})
    for key, value in settings.items():
        if os.environ.get(key, value) != value:
            logger.warning(
                "%s=%s replaced by %s for the %s judge",
                key,
                os.environ[key],
                value,
                judge,
            )
        os.environ[key] = value
    return settings


def record_answer_settings(scale_dir: Path, judge: str) -> None:
    """Write the values every judge's answer settings had in this run."""
    keys = sorted({key for settings in ANSWER_SETTINGS.values() for key in settings})
    settings = {key: os.environ[key] for key in keys if key in os.environ}
    scale_dir.mkdir(parents=True, exist_ok=True)
    (scale_dir / SETTINGS_FILE).write_text(
        json.dumps({"judge": judge, "settings": settings}, indent=2)
    )


def missing_answer_settings(scale_dir: Path, judge: str) -> dict[str, str] | None:
    """*judge*'s settings the answers in *scale_dir* were not made with.

    ``None`` when the answers carry no record, which predates this file.
    """
    path = scale_dir / SETTINGS_FILE
    if not path.is_file():
        return None
    made_with = json.loads(path.read_text()).get("settings", {})
    return {
        key: value
        for key, value in ANSWER_SETTINGS.get(judge, {}).items()
        if made_with.get(key) != value
    }


__all__ = [
    "ANSWER_SETTINGS",
    "JUDGES",
    "SETTINGS_FILE",
    "apply_answer_settings",
    "judge_with_nuggets",
    "judge_with_omnimem",
    "missing_answer_settings",
    "record_answer_settings",
]
