# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transcripts are ingested as the eval user's, and BEAM asks as that user.

Conversation memory is per user in the library: a transcript with no upload
row is no one's, and a question with no user reads no memory. Either gap would
score every BEAM question as "nothing recorded" without an error.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from auto_ontology_eval.ingestion import conversation_ingest


@dataclass(frozen=True)
class _Turn:
    question: str
    answer: str


@dataclass(frozen=True)
class _Conversation:
    conversation_id: str
    turns: tuple[_Turn, ...]


_CONVERSATION = _Conversation("2", (_Turn("q1", "a1"), _Turn("q2", "a22")))


def _library(monkeypatch: pytest.MonkeyPatch, *, ingest: Any) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []
    upload = {"id": "u1"}

    def start_upload(**values: Any) -> Any:
        calls.append(("start", values))
        return types.SimpleNamespace(upload=upload)

    uploads = types.ModuleType("auto_ontology.dal.conversation_uploads")
    uploads.start_upload = start_upload
    uploads.finish_ingest = lambda held, *, turns: calls.append(("finish", turns))
    uploads.fail_upload = lambda held, *, error: calls.append(("fail", error))
    dal = types.ModuleType("auto_ontology.dal")
    dal.conversation_uploads = uploads
    ingest_module = types.ModuleType("auto_ontology.conversations.ingest")

    def run_conversation_ingest(
        conversation: Any, *, database_name: str, reset: bool
    ) -> int:
        calls.append(("ingest", (conversation.conversation_id, database_name, reset)))
        return ingest()

    ingest_module.run_conversation_ingest = run_conversation_ingest
    monkeypatch.setitem(sys.modules, "auto_ontology.dal", dal)
    monkeypatch.setitem(sys.modules, "auto_ontology.dal.conversation_uploads", uploads)
    monkeypatch.setitem(
        sys.modules, "auto_ontology.conversations.ingest", ingest_module
    )
    return calls


@pytest.mark.parametrize("reset", [True, False])
def test_a_transcript_is_ingested_as_the_eval_users(
    monkeypatch: pytest.MonkeyPatch, reset: bool
) -> None:
    calls = _library(monkeypatch, ingest=lambda: 2)

    written = conversation_ingest._ingest_owned(
        _CONVERSATION, database_name="beam_100K_2", reset=reset
    )

    assert written == 2
    assert [name for name, _ in calls] == ["start", "ingest", "finish"]
    start = calls[0][1]
    assert start["uploaded_by"] == conversation_ingest.EVAL_USER
    assert (start["database_name"], start["conversation_id"]) == ("beam_100K_2", "2")
    # A re-ingest takes over the eval user's own row.
    assert start["replace"] is True
    # *reset* still reaches the write: --no-reset keeps the old vectors.
    assert calls[1][1] == ("2", "beam_100K_2", reset)
    assert calls[2][1] == 2


def test_a_failed_ingest_marks_the_row_failed_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def down() -> int:
        raise RuntimeError("embedding endpoint down")

    calls = _library(monkeypatch, ingest=down)

    with pytest.raises(RuntimeError, match="endpoint down"):
        conversation_ingest._ingest_owned(
            _CONVERSATION, database_name="beam_100K_2", reset=True
        )

    assert calls[-1] == ("fail", "embedding endpoint down")


def test_an_interrupted_ingest_marks_the_row_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row left ingesting would refuse the next run for an hour."""

    def interrupted() -> int:
        raise KeyboardInterrupt

    calls = _library(monkeypatch, ingest=interrupted)

    with pytest.raises(KeyboardInterrupt):
        conversation_ingest._ingest_owned(
            _CONVERSATION, database_name="beam_100K_2", reset=True
        )

    assert calls[-1] == ("fail", "KeyboardInterrupt")


def test_beam_asks_as_the_user_its_transcripts_belong_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology_eval.beam import run

    asked: list[dict[str, Any]] = []
    main = types.ModuleType("auto_ontology.retrieval.text_to_sql.main")
    main.get_agent_response_with_state = lambda request: (
        asked.append(dict(request)) or {"response": "4,800", "path_state": {}}
    )
    state = types.ModuleType("auto_ontology.retrieval.text_to_sql.state")
    state.AgentRequest = dict
    monkeypatch.setitem(sys.modules, "auto_ontology.retrieval.text_to_sql.main", main)
    monkeypatch.setitem(sys.modules, "auto_ontology.retrieval.text_to_sql.state", state)

    assert run.agent_answer("rate cap?", "beam_100K_2") == ("4,800", [])
    assert run.agent_answer("What changed?", "beam_100K_7") == ("4,800", [])
    # Both transcripts have the same owner. Only the top-level target marks a
    # database as explicitly chosen; path_state alone lets AO search both.
    for request, scope in zip(asked, ["beam_100K_2", "beam_100K_7"], strict=True):
        assert request["user_id"] == conversation_ingest.EVAL_USER
        assert request["target_db"] == scope
