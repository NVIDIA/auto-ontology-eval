# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The schema-only control's model call: retries and reading a clarifying question."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from auto_ontology_eval.bird_interact import schema_only
from auto_ontology_eval.bird_interact.session import AdapterSession


@pytest.mark.parametrize(
    "text, question",
    [
        ("ASK: Which year?", "Which year?"),
        ("ask: Which year?", "Which year?"),
        ("**ASK:** Which year?", "Which year?"),
        ("**Ask**: Which year?", "Which year?"),
        ("  ASK:\nWhich year?", "Which year?"),
        ("ASK: Which year?\n\n```sql\nSELECT 1\n```", "Which year?"),
        ("ASK:", None),
        ("**ASK:**", None),
        ("```sql\nSELECT 1\n```", None),
        ("I would ASK: which year, but here is SQL", None),
        ("Asking is not needed.\n```sql\nSELECT 1\n```", None),
    ],
)
def test_parse_ask(text, question):
    assert schema_only.parse_ask(text) == question


def _policy_reply(monkeypatch, responses, asks_left=1):
    """Run one decide() against a model that answers with ``responses`` in turn."""
    monkeypatch.setenv("GYM_MODEL", "reasoner")
    monkeypatch.setattr(schema_only, "_BACKOFF_SECONDS", 0.0)
    replies = iter(responses)
    calls = []

    def answer(request):
        calls.append(request)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def run():
        async with httpx.AsyncClient(
            base_url="https://model.test/v1", transport=httpx.MockTransport(answer)
        ) as model:
            policy = schema_only.SchemaOnly("CREATE TABLE t (n int)", "Count rows")
            return await policy.decide(
                model,
                AdapterSession(task_id="t", mode="c-interact", session_id="s"),
                asks_left,
                None,
            )

    return asyncio.run(run()), calls


def _ok(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_decide_reads_a_formatted_question(monkeypatch):
    result, _ = _policy_reply(monkeypatch, [_ok("**Ask:** Which year?")])
    assert result == ("ask_user", "Which year?")


def test_decide_ignores_a_question_with_no_asks_left(monkeypatch):
    result, _ = _policy_reply(monkeypatch, [_ok("ASK: Which year?")], asks_left=0)
    assert result == ("submit_sql", "")


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(429),
        httpx.Response(503),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
    ],
)
def test_decide_retries_transient_failures(monkeypatch, failure):
    result, calls = _policy_reply(
        monkeypatch, [failure, failure, _ok("```sql\nSELECT count(*) FROM t\n```")]
    )
    assert result == ("submit_sql", "SELECT count(*) FROM t")
    assert len(calls) == 3


def test_decide_gives_up_after_the_last_attempt(monkeypatch):
    with pytest.raises(httpx.HTTPStatusError):
        _policy_reply(monkeypatch, [httpx.Response(429)] * schema_only.ATTEMPTS)


@pytest.mark.parametrize("status", [400, 401, 404])
def test_decide_does_not_retry_a_request_error(monkeypatch, status):
    # A second attempt would get the SQL and not raise.
    with pytest.raises(httpx.HTTPStatusError):
        _policy_reply(
            monkeypatch, [httpx.Response(status), _ok("```sql\nSELECT 1\n```")]
        )
