# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The parts of judging that are not the instrument's.

Reaching an endpoint, surviving a dropped connection, and reading a score out
of whatever JSON-ish text comes back. None of it decides what an answer is
worth, which is why it is here and not in ``paper/`` beside the prompt and the
model that do.

The layering matters in one direction in particular. :func:`with_retry` sits at
the transport layer, below the point where a verdict is formed, because a
dropped connection is not a judgement and must not become one. Without the
retry below it, an endpoint blip would be indistinguishable from an answer
that failed its rubric, and a long run would quietly accumulate zeros. We
measured 17 such zeros in one 20-question round during an outage.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)

__all__ = [
    "Ask",
    "JudgeError",
    "QuestionResult",
    "Verdict",
    "make_ask",
    "parse_verdict",
    "resolve_judge_model",
    "with_retry",
]

#: Upstream admits only these. A model that answers 0.75 is answering a
#: question the prompt did not ask, but it is still inside the scale, so it is
#: taken at face value. Anything outside [0, 1] is a parse failure instead.
_VALID_RANGE = (0.0, 1.0)

_FENCE = re.compile(r"```(?:json)?\s*(\[.*\]|\{.*\})\s*```", re.DOTALL)
_OBJECT = re.compile(r"(\{.*?\}|\[.*?\])", re.DOTALL)
_SCORE = re.compile(r'"score"\s*:\s*"?([0-9]*\.?[0-9]+)', re.IGNORECASE)


class JudgeError(RuntimeError):
    """A judge reply could not be read as a score."""


class Ask(Protocol):
    """Send one prompt, get the raw reply text.

    Narrow by design: tests pass a plain function, and nothing in this module
    needs streaming, tools, or message history.
    """

    def __call__(self, prompt: str, *, system: str | None = None) -> str: ...


@dataclass(frozen=True)
class Verdict:
    """One nugget's result."""

    nugget: str
    score: float
    reason: str


@dataclass(frozen=True)
class QuestionResult:
    """One question's result.

    *score* is the mean of *verdicts* on every ability, event ordering
    included. Measured with BEAM's own judge prompt and judge model, so a
    verdict here is the same verdict their harness would record.

    The headline that *score* aggregates into is therefore not directly
    comparable to the paper's printed averages, which take ``tau_norm`` for
    event ordering and nuggets for the other nine. See *ordering*, which
    carries the tau for exactly that comparison.
    """

    conversation_id: str
    ability: str
    question: str
    response: str
    score: float
    verdicts: tuple[Verdict, ...]

    #: Rank-correlation detail, on event-ordering questions only, and kept
    #: out of *score*. This is what the paper puts in its table for this one
    #: ability, so it is reported beside the run rather than dropped: it is the
    #: only figure that can be read against the paper's 0.358.
    #: ``None`` elsewhere rather than an empty dict, so a row
    #: that simply was not scored that way is distinguishable from one that was
    #: and scored zero.
    ordering: dict[str, float] | None = field(default=None)

    def as_row(self) -> tuple[str, str, float]:
        """The triple ``scoring.ability_means`` and ``scoring.overall`` take."""
        return (self.conversation_id, self.ability, self.score)


def resolve_judge_model(model: str | None, default: str) -> str:
    """The judge model a run will actually use.

    ``BEAM_JUDGE_MODEL`` overrides the instrument's own default, but a run
    judged by anything other than *default* is not on the same instrument as
    the figure it is being compared to and should not be reported beside it as
    though it were. The resolved name is recorded on every row for that reason.
    """
    return model or os.environ.get("BEAM_JUDGE_MODEL") or default


def make_ask(
    *,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> Ask:
    """Build an :class:`Ask` backed by a real endpoint.

    Takes a resolved model name rather than a default of its own: the default
    is the instrument's, and a shared builder quietly supplying one would be a
    way for a run to be judged by a model nobody chose.

    The budget is far above what a verdict needs (a score and a sentence, well
    under 200 tokens) because a reasoning judge spends the same allowance on
    hidden reasoning tokens first and returns an empty string when it runs out
    -- which arrives as an unparseable reply, not as an error. ``gpt-5`` did
    exactly that on roughly 1 in 20 questions at 1024.

    Imported lazily: the test suite stubs ``auto_ontology`` out entirely, and
    the scoring half of this benchmark has no use for it.
    """
    from auto_ontology.utils.llm_invoke import get_llm_client
    from langchain_core.messages import HumanMessage, SystemMessage

    client = get_llm_client(model=model, temperature=temperature, max_tokens=max_tokens)

    def ask(prompt: str, *, system: str | None = None) -> str:
        messages = [HumanMessage(content=prompt)]
        if system is not None:
            messages.insert(0, SystemMessage(content=system))
        return str(with_retry(lambda: client.invoke(messages)).content)

    return ask


#: Attempts per model call, and the base for exponential backoff between them.
TRANSPORT_ATTEMPTS = 4
_BACKOFF_SECONDS = 2.0


def with_retry(call: Callable[[], Any]) -> Any:
    """Retry *call* through transient endpoint failures.

    Only connection-shaped failures are retried. A refusal, a context-length
    error or a bad model name will fail identically four times, so retrying
    them just delays the report.
    """
    delay = _BACKOFF_SECONDS
    for attempt in range(1, TRANSPORT_ATTEMPTS + 1):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - classified immediately below
            if not _is_transient(exc) or attempt == TRANSPORT_ATTEMPTS:
                raise
            logger.warning(
                "endpoint error (attempt %d/%d), retrying in %.0fs: %s",
                attempt,
                TRANSPORT_ATTEMPTS,
                delay,
                exc,
            )
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def _is_transient(exc: BaseException) -> bool:
    """Whether *exc* is worth another attempt.

    Matched on the exception's text rather than its type: the client wraps
    httpx, httpcore and openai errors in several layers and which one surfaces
    depends on where the failure happened, so the class is not a reliable
    signal while the message consistently is.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _TRANSIENT)


_TRANSIENT = (
    "connection error",
    "connection reset",
    "connection aborted",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "internal server error",
    "rate limit",
    "429",
    "500",
    "502",
    "503",
    "504",
    # Capacity exhaustion inside the endpoint's own connector, which it returns
    # as **401 AuthenticationError** with this in the message. Matched on the
    # text rather than the status for that reason: a 401 is otherwise exactly
    # the error that must not be retried, and classifying all of them as
    # transient would turn a wrong key into sixteen wrong-key attempts.
    "too many clients",
    "too many connections",
)


def parse_verdict(text: str) -> tuple[float, str]:
    """Pull ``(score, reason)`` out of a judge reply.

    Three fallbacks, loosening in order: the reply as JSON, the first JSON
    object embedded in it, then a bare regex for the score field. BEAM reaches
    for ``json_repair`` at the second step; the regex covers the same ground
    for a two-field object without taking on the dependency, and a reply
    mangled past that point is better raised than guessed at.
    """
    stripped = text.strip()
    fenced = _FENCE.search(stripped)
    if fenced:
        stripped = fenced.group(1).strip()

    for candidate in (stripped, *(m.group(1) for m in _OBJECT.finditer(stripped))):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict) and "score" in parsed:
            return _validate(parsed["score"]), str(parsed.get("reason", ""))

    scraped = _SCORE.search(stripped)
    if scraped:
        return _validate(scraped.group(1)), ""

    raise JudgeError(f"no score in judge reply: {text[:200]!r}")


def _validate(raw: object) -> float:
    """Coerce a reported score, rejecting anything off the scale."""
    try:
        score = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise JudgeError(f"non-numeric score {raw!r}") from exc
    if not _VALID_RANGE[0] <= score <= _VALID_RANGE[1]:
        raise JudgeError(f"score {score} outside {_VALID_RANGE}")
    return score
