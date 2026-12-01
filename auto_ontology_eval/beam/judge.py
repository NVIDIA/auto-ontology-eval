# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BEAM's own rubric judge, ported from ``src/evaluation``.

Four properties of it are worth knowing before a score is read, because
together they are most of the reason the published numbers sit where they do:

* **the judge is never shown the question** -- see :func:`judge_prompt`;
* no system message;
* verdicts are not snapped to three levels;
* event ordering is published as a rank correlation rather than as nuggets,
  though upstream computes both -- see :func:`score_question`.

The first of those is a bug in upstream's code rather than a property of their
method, and it is the one thing here we do not simply reproduce. Every
question is judged twice, once with their prompt and once with the question
supplied, so two model calls per nugget. Both scores are recorded; only the
first may be set beside BEAM's published table. :func:`judge_prompt` has the
evidence that it is a bug and the reason the other two are left alone.

The last is the one place our *reported* figure departs from theirs. Every
ability here scores by nuggets, event ordering included, because that is the
metric every published vendor result uses and a table of vendors is what this
number is read against. The tau is computed and kept on the row regardless,
and a run's summary carries ``overall_paper_metric`` alongside its headline --
that, and only that, is the figure comparable to LIGHT's 0.358.

The judge model is ``gpt-4.1-mini`` at temperature 0. The paper never states
it -- it says only "an LLM judge (Listing 20)" -- so this comes from upstream's
code, which hardcodes it in ``src/llm.py`` and passes that one client to all
ten ability evaluators.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from .endpoint import Ask, JudgeError, QuestionResult, Verdict, parse_verdict
from .prompts import EQUIVALENCE_SYSTEM, EQUIVALENCE_USER, JUDGE
from .scoring import ORDERING_ABILITY, mean, ordering_scores

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_JUDGE_MODEL",
    "align_events",
    "events_equivalent",
    "judge_nugget",
    "judge_prompt",
    "score_question",
]

#: BEAM's judge model, hardcoded upstream as ``gpt_llm`` in ``src/llm.py``:
#: ``model_name="gpt-4.1-mini"``, ``temperature=0``. The ``azure/`` prefix is
#: how ``REASONING_ENDPOINT`` serves it here, and is also what routes it
#: through ``ChatOpenAI`` rather than ``ChatNVIDIA``, which matters for a judge
#: whose whole output is JSON.
DEFAULT_JUDGE_MODEL = "azure/openai/gpt-4.1-mini"


def judge_prompt(*, nugget: str, response: str) -> str:
    """Fill in the nugget-scoring prompt, exactly as upstream does.

    ``str.replace`` rather than ``str.format``, as upstream: the prompt's
    output-format block contains literal braces that ``format`` would read as
    field names and raise on.
    """
    return JUDGE.replace("<rubric_item>", nugget).replace("<llm_response>", response)


def equivalence_prompt(*, first: str, second: str) -> str:
    """Fill in the user half of the equivalence check."""
    return EQUIVALENCE_USER.format(first_paragraph=first, second_paragraph=second)


def judge_nugget(
    nugget: str,
    response: str,
    ask: Ask,
    *,
    attempts: int = 3,
) -> Verdict:
    """Score one nugget against one response.

    Retried on a parse failure because at temperature 0 a malformed reply is
    almost always a formatting blip rather than a judgement, and a retry is far
    cheaper than discarding the question. Retried on nothing else: a refusal or
    a timeout is the endpoint's problem to surface.

    The one place this is deliberately *not* upstream: theirs calls
    ``json_repair`` and lets anything past it raise. Retrying a blank reply
    three times and then raising reports the same failures, and reports them as
    failures rather than as a system that answered badly.
    """
    prompt = judge_prompt(nugget=nugget, response=response)
    last: JudgeError | None = None
    for attempt in range(1, attempts + 1):
        try:
            score, reason = parse_verdict(ask(prompt))
        except JudgeError as exc:
            last = exc
            logger.warning("judge reply unparseable (attempt %d): %s", attempt, exc)
            continue
        return Verdict(nugget=nugget, score=score, reason=reason)

    assert last is not None
    raise last


def events_equivalent(first: str, second: str, ask: Ask) -> bool:
    """Whether two snippets name the same event.

    Upstream's test is ``"yes" in response.lower()``, which this keeps. It is
    looser than it looks -- a reply of "No, yesterday's build differs" contains
    "yes" -- but the classifier is told to answer in one word and tightening it
    would shift event-ordering scores away from the published ones.
    """
    reply = ask(
        equivalence_prompt(first=first, second=second), system=EQUIVALENCE_SYSTEM
    )
    return "yes" in reply.lower()


def align_events(
    reference: Sequence[str], system: Sequence[str], ask: Ask
) -> list[str]:
    """Rewrite *system*'s events in *reference*'s wording where they match.

    Greedy and order-sensitive, as upstream: each system event takes the first
    not-yet-claimed reference event it is equivalent to, so an earlier event
    that matches two rubric items consumes the earlier one. Unmatched events are
    left as they are, which is what makes them false positives downstream.

    Blank entries skip the model. A binary classifier asked whether "" and a
    rubric item describe the same event answers no, so the call only costs
    money; the blank still goes into the output and still counts against the
    answer, which is upstream's behaviour and part of why these scores are low.
    """
    claimed: set[int] = set()
    aligned: list[str] = []
    for event in system:
        matched: int | None = None
        if event.strip():
            for index, candidate in enumerate(reference):
                if index in claimed:
                    continue
                if events_equivalent(candidate, event, ask):
                    matched = index
                    break
        if matched is None:
            aligned.append(event)
        else:
            aligned.append(reference[matched])
            claimed.add(matched)
    return aligned


def score_question(
    *,
    conversation_id: str,
    ability: str,
    question: str,
    response: str,
    rubric: Sequence[str],
    ask: Ask,
) -> QuestionResult:
    """Score one answer against its rubric.

    Every ability, event ordering included, scores as the mean of its nugget
    verdicts. Upstream computes both numbers for event ordering -- see
    ``evaluate_event_ordering`` in ``compute_metrics.py``, which runs the tau
    calculation and then puts the same rubric through
    ``unified_llm_judge_base_prompt`` -- and ``report_results.py`` then takes
    ``tau_norm`` for that one ability and ``llm_judge_score`` for the other
    nine. Taking the nuggets here keeps one metric across all ten, and is what
    every published vendor result is scored on; see ``ordering`` for the tau
    this run would have reported instead.

    Event ordering costs extra model calls either way: one equivalence check
    per (rubric event, response line) pair until a match is found, before any
    ranking happens.
    """
    if not rubric:
        raise ValueError(f"{conversation_id}/{ability}: empty rubric")

    verdicts = tuple(judge_nugget(nugget, response, ask) for nugget in rubric)

    ordering: dict[str, float] | None = None
    if ability == ORDERING_ABILITY:
        # Upstream splits raw, keeping blank lines. See align_events.
        aligned = align_events(rubric, response.split("\n"), ask)
        ordering = ordering_scores(rubric, aligned)

    score = mean(v.score for v in verdicts)

    return QuestionResult(
        conversation_id=conversation_id,
        ability=ability,
        question=question,
        response=response,
        score=score,
        verdicts=verdicts,
        ordering=ordering,
    )
