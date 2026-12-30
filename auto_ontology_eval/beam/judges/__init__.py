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

from .nugget import NUGGET_JUDGES, judge_with_nuggets
from .omnimem import judge_with_omnimem

#: Every judge :func:`rejudge_with` knows, by the name ``--judge`` takes.
JUDGES = (*sorted(NUGGET_JUDGES), "omnimem")

__all__ = ["JUDGES", "judge_with_nuggets", "judge_with_omnimem"]
