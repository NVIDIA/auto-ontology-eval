# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the matched readers with synthetic transcripts and no services."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine

import main
from auto_ontology_eval.beam import arms, run
from auto_ontology_eval.beam.prompts import transcript_text


@pytest.mark.parametrize(
    "arm, expected",
    [
        ("full-context", ["benchmark"]),
        ("turns-only", ["migrate", "empty", "ingest", "benchmark"]),
        ("ao-hybrid", ["migrate", "ingest", "semantic", "benchmark"]),
    ],
)
def test_cli_routes_stages(monkeypatch, arm, expected):
    calls = []
    monkeypatch.setattr("auto_ontology_eval.env.load_env", lambda: None)
    monkeypatch.setattr(
        "auto_ontology_eval.catalog_migrations.ensure_current",
        lambda: calls.append("migrate"),
    )
    monkeypatch.setattr(arms, "require_turns_only", lambda: calls.append("empty"))
    for name in ("ingest", "semantic", "benchmark"):
        monkeypatch.setattr(
            main, f"stage_conversation_{name}", lambda n=name, **kw: calls.append(n)
        )
    main.main(["--database-name", "beam", "--beam-arm", arm])
    assert calls == expected
    assert main._parse_args(["--database-name", "beam"]).beam_arm == "ao-hybrid"


@pytest.mark.parametrize(
    "name",
    [
        "conversation_node",
        "conversation_edge",
        "conversation_digest",
        "conversation_semantic",
        "1hop_pathes",
    ],
)
def test_graphless_catalog_rejects_any_stale_layer(name, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "auto_ontology.vdb",
        SimpleNamespace(
            VDB_SCHEMA="vdb",
            CONVERSATION_SEMANTIC_VDB_COLLECTION="conversation_semantic",
            ONE_HOP_PATH_VDB_COLLECTION="1hop_pathes",
        ),
    )
    # In-memory fixture only: simulate lazy pgvector tables in the vdb schema.
    with create_engine("sqlite://").connect() as conn:
        conn.exec_driver_sql("ATTACH DATABASE ':memory:' AS vdb")
        for relation in (
            "conversation_node",
            "conversation_edge",
            "conversation_digest",
        ):
            conn.exec_driver_sql(f'CREATE TABLE "{relation}" (id INTEGER)')
        arms.require_empty_graph(conn)
        if name in ("conversation_semantic", "1hop_pathes"):
            conn.exec_driver_sql(f'CREATE TABLE vdb."{name}" (id INTEGER)')
        conn.exec_driver_sql(f'INSERT INTO "{name}" VALUES (1)')
        with pytest.raises(RuntimeError, match=name):
            arms.require_empty_graph(conn)


def test_ingest_reserves_eval_ownership_without_queuing_graph(monkeypatch, tmp_path):
    from auto_ontology_eval.ingestion import conversation_ingest as ingest

    upload = {"id": "test", "uploaded_at": "now"}
    start = Mock(return_value=SimpleNamespace(upload=upload))
    write = Mock(return_value=2)
    finish = Mock()
    source = Mock()
    monkeypatch.setitem(
        sys.modules,
        "auto_ontology.dal.conversation_uploads",
        SimpleNamespace(start_upload=start, fail_upload=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "auto_ontology.conversations.ingest",
        SimpleNamespace(run_conversation_ingest=write),
    )
    monkeypatch.setitem(
        sys.modules,
        "auto_ontology.conversations.sources",
        SimpleNamespace(create_source=Mock(return_value=source)),
    )
    monkeypatch.setattr(ingest, "_finish_eval_upload", finish)
    assert (
        ingest.ingest_conversations(
            "chat", tmp_path, scope=lambda cid: f"beam_100K_{cid}", ids=["3"]
        )
        == 2
    )
    assert start.call_args.kwargs["uploaded_by"] == run.EVAL_USER
    assert start.call_args.kwargs["database_name"] == "beam_100K_3"
    write.assert_called_once_with(
        source.read.return_value, database_name="beam_100K_3", reset=True
    )
    finish.assert_called_once_with(upload, 2)


def test_agent_explicit_scope_and_owner(monkeypatch):
    agent = Mock(return_value={"response": " yes "})
    package = "auto_ontology.retrieval.text_to_sql"
    monkeypatch.setitem(
        sys.modules,
        package + ".main",
        SimpleNamespace(get_agent_response_with_state=agent),
    )
    monkeypatch.setitem(
        sys.modules, package + ".state", SimpleNamespace(AgentRequest=dict)
    )
    assert run.agent_answer("Q", "beam_100K_3") == ("yes", [])
    request = agent.call_args.args[0]
    assert request["target_db"] == "beam_100K_3"
    assert request["user_id"] == "auto-ontology-eval"
    assert (
        request["conversation"]
        and not request["calculation"]
        and not request["information"]
    )


def test_pooled_uploads_fail_before_reading(monkeypatch):
    store = SimpleNamespace(
        owned_transcripts=lambda user, scope: {(scope, "3"), (scope, "4")},
        turn_count=Mock(),
    )
    monkeypatch.setitem(sys.modules, "auto_ontology.conversations.store", store)
    with pytest.raises(RuntimeError, match="re-ingest"):
        run._require_transcript("beam_100K_3", "3")
    store.turn_count.assert_not_called()


@pytest.mark.parametrize("arm", arms.BEAM_ARMS)
def test_round_identity_evidence_and_scoring(tmp_path, monkeypatch, arm):
    question = dict(
        conversation_id="3",
        ability="event_ordering",
        question_index="0",
        question="Q?",
        difficulty="easy",
        rubric=["gold"],
    )
    monkeypatch.setattr(run, "load_questions", lambda *_: [question])
    monkeypatch.setattr(run, "DATA_DIR", tmp_path)
    monkeypatch.setenv("REASONING_MODEL", "reader")
    monkeypatch.setitem(
        sys.modules,
        "auto_ontology.utils.model_config",
        SimpleNamespace(resolve=lambda *_: "reader"),
    )
    transcript = tmp_path / "100K/conversations/3.json"
    transcript.parent.mkdir(parents=True)
    first = {"role": "user", "content": "é" * 120000, "time_anchor": "Tuesday"}
    last = {"role": "assistant", "content": "last"}
    transcript.write_text(
        json.dumps(
            {
                "conversation_id": 3,
                "chat": [[dict(first, question_type="hidden")], [last]],
            }
        )
    )
    with pytest.raises(ValueError):
        transcript_text(transcript, "4")
    reader = Mock()
    reader.invoke.return_value = AIMessage(
        content="answer", response_metadata={"finish_reason": "stop"}
    )
    direct = Mock(return_value=reader)
    agent = Mock(
        return_value=(
            "answer",
            [{"role": "tool", "content": '<turn conversation="3">'}],
        )
    )
    guard, ownership = Mock(), Mock()
    monkeypatch.setattr(run, "_direct_reader", direct)
    monkeypatch.setattr(run, "agent_answer", agent)
    monkeypatch.setattr(
        run,
        "agent_limits",
        lambda: {"reader_model": "reader", "react_max_tool_calls": 24},
    )
    monkeypatch.setattr(run, "require_turns_only", guard)
    monkeypatch.setattr(run, "_require_transcript", ownership)
    usage = SimpleNamespace(
        usage_metadata={
            "reader": {"input_tokens": 123, "output_tokens": 1, "total_tokens": 124}
        }
    )
    monkeypatch.setattr(run, "get_usage_metadata_callback", lambda: nullcontext(usage))
    graphs = Mock(return_value={"3": None})
    monkeypatch.setattr(run, "_graph_provenance", graphs)
    result = dict(
        conversation_id="3",
        question_index=0,
        ability="event_ordering",
        score=0.75,
        nugget_mean=0.5,
        ordering={"tau_norm": 0.75},
        n_judge_parse_failed=0,
    )
    monkeypatch.setattr(run, "score_answers", lambda *a, **kw: [result])
    summary = run.run_rounds(
        scale="100K", rounds=1, beam_arm=arm, tag="agent", results_dir=tmp_path
    )
    (row,) = run.load_answers("100K", "agent_r1", tmp_path)
    assert row["total_tokens"] == 124 and row["rubric"] == ["gold"]
    assert summary["overall"] == 0.75 and summary["overall_nugget_mean"] == 0.5
    assert summary["judge_prompt"] == "gym:beam_upstream"
    assert summary["judge_model"] == run.DEFAULT_JUDGE_MODEL
    assert summary["graphs"] == ({"3": None} if arm == "ao-hybrid" else {})
    assert graphs.called == (arm == "ao-hybrid")
    scored = json.loads((tmp_path / "100K/agent_r1.jsonl").read_text())
    for artifact in (row, scored, summary):
        assert artifact["beam_arm"] == arm and artifact["reader_model"] == "reader"
    if arm == "full-context":
        agent.assert_not_called()
        ownership.assert_not_called()
        direct.assert_called_once_with("reader")
        reader.invoke.assert_called_once()
        messages = reader.invoke.call_args.args[0]
        text = messages[1][1]
        assert json.loads(text.split("\n", 1)[1].split("\n\nQUESTION")[0]) == [
            [first],
            [last],
        ]
        assert text.endswith("QUESTION\nQ?") and "gold" not in text
        assert "react_max_tool_calls" not in row
    else:
        direct.assert_not_called()
        ownership.assert_called_once_with("beam_100K_3", "3")
        agent.assert_called_once_with("Q?", "beam_100K_3")
        assert row["react_max_tool_calls"] == 24
    assert guard.called == (arm == "turns-only")
    if arm == "turns-only":
        assert (row["top_k"], row["widen"]) == (5, 0)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"beam_arm": "legacy"},
        {"beam_arm": "turns-only"},
        {"reader_model": ""},
        {"reader_model": "other"},
    ],
)
def test_cannot_judge_mixed_or_legacy_answers(tmp_path, bad):
    valid = {"beam_arm": "ao-hybrid", "reader_model": "reader"}
    rows = [valid, {**valid, **bad} if bad else {}]
    path = run.answers_path("100K", "agent", tmp_path)
    path.parent.mkdir()
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        run.load_answers("100K", "agent", tmp_path)
    with pytest.raises(ValueError):
        run._answer_settings(rows)
