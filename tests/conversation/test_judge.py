# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The judge, driven by a stub instead of an endpoint.

``Ask`` is a single-method protocol precisely so these can be plain functions.
Nothing here reaches a model, so nothing here needs credentials.

Several of these pin behaviour that is upstream's rather than ours, and that
would be tempting to "fix": the judge sends no system message and does not
round its verdicts. Fixing either puts our number on a scale the paper's table
is not on, so they are asserted instead.

The question being withheld from the judge is one of those: the prompt scores
on responsiveness to a question it is never given, and that is pinned here
rather than corrected.
"""

from __future__ import annotations


import pytest

from auto_ontology_eval.beam.endpoint import JudgeError, parse_verdict
from auto_ontology_eval.beam.judge import (
    align_events,
    events_equivalent,
    judge_nugget,
    judge_prompt,
    score_question,
)


class Replying:
    """An ``Ask`` returning canned replies in order, recording what it was sent.

    A class rather than a closure so the record is an attribute instead of a
    second return value: most of these tests do not look at it, and the ones
    that do read ``ask.sent`` where they use it.
    """

    def __init__(self, *replies: str) -> None:
        self._remaining = list(replies)
        self._last = replies[-1]
        self.sent: list[dict[str, str | None]] = []

    def __call__(self, prompt: str, *, system: str | None = None) -> str:
        self.sent.append({"prompt": prompt, "system": system})
        return self._remaining.pop(0) if self._remaining else self._last


def verdict(score: float) -> str:
    return f'{{"score": {score}, "reason": "because"}}'


def scoring_and_matching(score: float):
    """An ``Ask`` that answers the equivalence classifier and scores nuggets.

    Event ordering drives two different prompts through one ``Ask``: the
    classifier that pairs a rubric event with a response line, and the judge
    that scores the nuggets. One stub has to answer both.
    """

    def ask(prompt: str, *, system: str | None = None) -> str:
        return "yes" if system is not None else verdict(score)

    return ask


#: The three events the ordering tests use. Words rather than letters so the
#: stub below can find them in a prompt without matching the prompt's own text.
EVENTS = ("alpha", "beta", "gamma")


def pairing_identical_events(score: float):
    """An ``Ask`` whose equivalence classifier pairs only identical events.

    ``scoring_and_matching`` answers yes to every pair, which makes
    ``align_events`` hand the first response line the first rubric event and
    the second the second -- so the aligned list comes out in the rubric's own
    order whatever order the response was in, and any ordering under test is
    destroyed before it reaches the tau.
    """

    def ask(prompt: str, *, system: str | None = None) -> str:
        if system is None:
            return verdict(score)
        named = {event for event in EVENTS if event in prompt}
        return "yes" if len(named) == 1 else "no"

    return ask


class TestPrompt:
    def test_substitution_leaves_the_literal_json_braces_alone(self) -> None:
        """``str.replace``, not ``str.format``.

        The output-format block contains a literal ``{"score": ...}``, which
        ``str.format`` would read as a field name and raise on.
        """
        filled = judge_prompt(nugget="the nugget", response="the answer")
        assert "the nugget" in filled
        assert "the answer" in filled
        assert '{\n   "score":' in filled
        # What str.format would actually choke on, asserted directly rather
        # than inferred from the braces surviving.
        with pytest.raises((KeyError, IndexError, ValueError)):
            filled.format(nugget="x")


class TestParseVerdict:
    def test_a_bare_object(self) -> None:
        assert parse_verdict('{"score": 0.5, "reason": "partly"}') == (0.5, "partly")

    def test_a_fenced_object(self) -> None:
        text = '```json\n{"score": 1.0, "reason": "yes"}\n```'
        assert parse_verdict(text) == (1.0, "yes")

    def test_an_object_buried_in_prose(self) -> None:
        text = (
            'Here is my evaluation:\n{"score": 0.0, "reason": "no"}\nHope that helps.'
        )
        assert parse_verdict(text) == (0.0, "no")

    def test_a_score_with_no_parseable_object(self) -> None:
        """The regex fallback."""
        score, reason = parse_verdict('{"score": 0.5, "reason": "unterminated')
        assert score == 0.5
        assert reason == ""

    def test_a_string_score_is_still_a_score(self) -> None:
        assert parse_verdict('{"score": "1.0", "reason": "ok"}') == (1.0, "ok")

    def test_an_off_scale_score_is_a_failure_not_a_judgement(self) -> None:
        with pytest.raises(JudgeError, match="outside"):
            parse_verdict('{"score": 95, "reason": "percent, apparently"}')

    def test_prose_with_no_score_at_all(self) -> None:
        with pytest.raises(JudgeError, match="no score"):
            parse_verdict("The response seems fine to me.")


class TestScoreQuestion:
    def test_a_question_averages_its_nuggets(self) -> None:
        result = score_question(
            conversation_id="1",
            ability="information_extraction",
            question="what was the budget?",
            response="68k",
            rubric=["states 68,000", "names the currency"],
            ask=Replying(verdict(1.0), verdict(0.0)),
        )
        assert result.score == pytest.approx(0.5)
        assert [v.score for v in result.verdicts] == [1.0, 0.0]

    def test_an_empty_rubric_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty rubric"):
            score_question(
                conversation_id="1",
                ability="abstention",
                question="q",
                response="r",
                rubric=[],
                ask=Replying(verdict(1.0)),
            )

    def test_the_result_feeds_the_aggregators_directly(self) -> None:
        result = score_question(
            conversation_id="7",
            ability="summarization",
            question="q",
            response="r",
            rubric=["n"],
            ask=Replying(verdict(0.5)),
        )
        assert result.as_row() == ("7", "summarization", 0.5)


def test_with_retry_recovers_from_a_transient_error() -> None:
    from auto_ontology_eval.beam import endpoint as J

    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Connection error.")
        return "ok"

    J._BACKOFF_SECONDS = 0.0
    assert J.with_retry(flaky) == "ok"
    assert calls["n"] == 3


def test_with_retry_does_not_retry_a_real_failure() -> None:
    """A refusal fails the same way four times; retrying only delays it."""
    from auto_ontology_eval.beam import endpoint as J

    calls = {"n": 0}

    def refused() -> str:
        calls["n"] += 1
        raise ValueError("model not found: bogus/model")

    with pytest.raises(ValueError, match="model not found"):
        J.with_retry(refused)
    assert calls["n"] == 1


def test_transient_classifier_covers_the_outage_we_saw() -> None:
    from auto_ontology_eval.beam.endpoint import _is_transient

    assert _is_transient(RuntimeError("Connection error."))
    assert _is_transient(RuntimeError("503 Service Unavailable"))
    assert _is_transient(TimeoutError("request timed out"))
    assert not _is_transient(ValueError("context_length_exceeded"))


def test_endpoint_capacity_exhaustion_is_transient_despite_the_401() -> None:
    """The endpoint returns "too many clients" as an AuthenticationError."""
    from auto_ontology_eval.beam.endpoint import _is_transient

    exhausted = Exception(
        "Error code: 401 - {'error': {'message': 'Authentication Error, Error "
        "in connector: Error querying the database: FATAL: sorry, too many "
        "clients already', 'type': 'auth_error', 'code': '401'}}"
    )
    assert _is_transient(exhausted)
    # A genuine credential failure still must not be retried.
    assert not _is_transient(Exception("Error code: 401 - invalid api key"))


def test_the_judge_is_never_shown_the_question() -> None:
    """Upstream threads ``probing_question`` through all ten ability evaluators
    and then substitutes only the rubric item and the response. Reproduced
    deliberately, so it is asserted rather than left to be noticed.
    """
    ask = Replying(verdict(1.0))
    judge_nugget("mentions the refund", "They refunded him.", ask)

    prompt = ask.sent[0]["prompt"]
    assert "mentions the refund" in prompt
    assert "They refunded him." in prompt
    # The prompt talks about a QUESTION it is never given.
    assert "QUESTION" in prompt
    assert "<question>" not in prompt


def test_the_judge_sends_no_system_message() -> None:
    """The whole instruction is in the prompt; nothing is sent beside it."""
    ask = Replying(verdict(0.5))
    judge_nugget("x", "y", ask)
    assert ask.sent[0]["system"] is None


def test_a_verdict_is_not_snapped_to_three_levels() -> None:
    """Upstream does no rounding, so a judge off its own scale stays visible."""
    ask = Replying(verdict(0.8))
    assert judge_nugget("x", "y", ask).score == pytest.approx(0.8)


def test_an_unparseable_reply_is_retried_then_raised_not_scored_zero() -> None:
    """A judge that could not answer is not an answer that scored zero.

    Scoring a broken reply 0.0 would make a judge outage read as a system that
    answered badly, and a long run would quietly accumulate zeros -- we
    measured 17 in one 20-question round during an outage.
    """
    ask = Replying("not json at all", "still not json", verdict(1.0))
    assert judge_nugget("x", "y", ask).score == pytest.approx(1.0)
    assert len(ask.sent) == 3

    ask = Replying("nope")
    with pytest.raises(JudgeError, match="no score"):
        judge_nugget("x", "y", ask)
    assert len(ask.sent) == 3


def test_event_ordering_scores_by_nuggets_and_reports_tau_beside_it() -> None:
    """The one ability where the field and the paper disagree on the metric.

    Upstream computes both and prints ``tau_norm``; we score the nuggets, as
    every published vendor result does, and keep the tau on the row. Both have
    to survive, so both are asserted.
    """
    # Every nugget satisfied, but the events handed back in exactly the wrong
    # order. That is what tells the two numbers apart: nuggets see three events
    # that should be mentioned and are, tau sees a perfect inversion.
    ask = pairing_identical_events(1.0)
    result = score_question(
        conversation_id="7",
        ability="event_ordering",
        question="In what order?",
        response="\n".join(reversed(EVENTS)),
        rubric=list(EVENTS),
        ask=ask,
    )
    assert result.ordering is not None
    assert result.score == pytest.approx(1.0)
    assert result.ordering["tau_norm"] == pytest.approx(0.0)
    # The point of the test: the row carries the metric it is not scored on,
    # because that is the only figure comparable to the paper's table.
    assert result.score != pytest.approx(result.ordering["tau_norm"])


def test_equivalence_accepts_any_reply_containing_yes() -> None:
    """Upstream's test is ``"yes" in reply.lower()``, kept as-is.

    Looser than it looks, and left alone: tightening it would move
    event-ordering scores away from the published ones.
    """
    ask = Replying("YES")
    assert events_equivalent("a", "b", ask)
    ask = Replying("No")
    assert not events_equivalent("a", "b", ask)


def test_alignment_is_greedy_and_leaves_unmatched_events_alone() -> None:
    """An unmatched event stays as it is, which makes it a false positive."""
    replies = iter(["no", "yes", "no", "no"])

    def ask(prompt: str, *, system: str | None = None) -> str:
        return next(replies)

    assert align_events(["first", "second"], ["second-ish", "invented"], ask) == [
        "second",
        "invented",
    ]


def test_a_blank_line_costs_no_model_call_but_still_counts_against_the_answer() -> None:
    """Upstream splits the response raw, so blank lines arrive here."""
    calls = {"n": 0}

    def ask(prompt: str, *, system: str | None = None) -> str:
        calls["n"] += 1
        return "no"

    assert align_events(["a"], ["", "b"], ask) == ["", "b"]
    # One call, for "b" only.
    assert calls["n"] == 1
