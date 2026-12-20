# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mocked tests for the BIRD-Interact adapter server.

All Auto Ontology and Bird HTTP calls are mocked — no external services needed.
"""

from __future__ import annotations

import os
import sys
import types
from contextlib import ExitStack, asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Inject mock modules for auto_ontology BEFORE any import of server.py
# (which imports auto_ontology.retrieval.interactive at module level).
# ---------------------------------------------------------------------------


def _ensure_auto_ontology_mocks() -> None:
    """Populate sys.modules with lightweight stubs if Auto Ontology is absent."""
    if "auto_ontology" in sys.modules:
        return  # already present (real package or previously injected)

    auto_ontology_mod = types.ModuleType("auto_ontology")
    auto_ontology_retrieval = types.ModuleType("auto_ontology.retrieval")
    auto_ontology_interactive = types.ModuleType("auto_ontology.retrieval.interactive")

    # Reached via server.py -> auto_ontology_eval.env, which falls back to
    # Auto Ontology's .env for anything this repo's own .env does not define.
    auto_ontology_env = types.ModuleType("auto_ontology.env")
    auto_ontology_env.load_env = MagicMock()  # type: ignore[attr-defined]

    auto_ontology_mod.retrieval = auto_ontology_retrieval  # type: ignore[attr-defined]
    auto_ontology_retrieval.interactive = auto_ontology_interactive  # type: ignore[attr-defined]
    auto_ontology_mod.env = auto_ontology_env  # type: ignore[attr-defined]

    sys.modules["auto_ontology"] = auto_ontology_mod
    sys.modules["auto_ontology.retrieval"] = auto_ontology_retrieval
    sys.modules["auto_ontology.retrieval.interactive"] = auto_ontology_interactive
    sys.modules["auto_ontology.env"] = auto_ontology_env


_ensure_auto_ontology_mocks()

# ---------------------------------------------------------------------------
# Now it is safe to import the server module.
# ---------------------------------------------------------------------------

import auto_ontology_eval.bird_interact.server as server_mod  # noqa: E402
from auto_ontology_eval.bird_interact.server import app  # noqa: E402
from auto_ontology_eval.bird_interact import session as session_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _noop_lifespan(app):  # type: ignore[no-untyped-def]
    """Replace the real lifespan so no Auto Ontology initialisation occurs."""
    yield


class _Status:
    PASSED = "passed"
    PHASE1_PASSED = "phase1_passed"
    FAILED = "failed"
    UNAFFORDABLE = "unaffordable"


class _Outcome:
    def __init__(self, status: str, message: str = "", follow_up: str = "") -> None:
        self.status = status
        self.message = message
        self.follow_up = follow_up


def _fake_interactive(script):
    """Auto Ontology's interactive package, with *script* as the episode.

    *script(task, hooks, seen)* drives the hooks the way an episode would and
    records what it saw in *seen*.
    """
    seen: dict = {"outcomes": []}

    def run_interactive_task(task, hooks):
        seen["task"] = task
        script(task, hooks, seen)
        return types.SimpleNamespace(
            reason="submitted",
            tool_calls=5,
            trajectory=[{"role": "system", "content": "rules"}],
            submitted=["SELECT 1"],
            asks=1,
            lookups={"knowledge": 2, "information": 1},
            lookups_before_first_ask=3,
        )

    knowledge = MagicMock()
    knowledge.from_formatted.return_value = "KB"
    module = types.SimpleNamespace(
        SubmitOutcome=_Outcome,
        SubmitStatus=_Status,
        InteractiveTask=lambda **kw: types.SimpleNamespace(**kw),
        InteractiveHooks=lambda **kw: types.SimpleNamespace(**kw),
        SessionKnowledge=knowledge,
        run_interactive_task=run_interactive_task,
    )
    return module, seen


def _ctx(
    monkeypatch,
    script,
    submits,
    phase_transition=None,
    ask_answer="the 2023 ones",
    connectors=None,
):
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS", "0")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CLIP_CATALOG", "true")
    module, seen = _fake_interactive(script)
    ctx = (
        patch.object(server_mod, "interactive", module),
        patch.object(server_mod, "_CONNECTORS", {"alien": connectors or [MagicMock()]}),
        patch(
            "auto_ontology_eval.bird_interact.bird_interact_http.get_all_knowledge",
            AsyncMock(return_value="[]"),
        ),
        patch(
            "auto_ontology_eval.bird_interact.bird_interact_http.ask_user",
            AsyncMock(return_value=ask_answer),
        ),
        patch(
            "auto_ontology_eval.bird_interact.bird_interact_http.submit_sql",
            AsyncMock(side_effect=submits),
        ),
        patch(
            "auto_ontology_eval.bird_interact.bird_interact_http.phase_transition",
            phase_transition or AsyncMock(),
        ),
        patch.object(app.router, "lifespan_context", _noop_lifespan),
    )
    return ctx, seen


def _init(client: TestClient, task_id: str, budget: float, **extra):
    return client.post(
        "/init_session",
        json={
            "task_id": task_id,
            "mode": "a-interact",
            "state": {
                "db_name": "alien",
                "user_query": "Find recent aliens",
                "initial_budget": budget,
            },
            **extra,
        },
    )


def _run(client: TestClient, task_id: str):
    return client.post(
        "/run_session",
        json={
            "task_id": task_id,
            "mode": "a-interact",
            "message": "User Query:\nFind recent aliens\n\n...",
        },
    )


def _run_task(ctx, budget: float, task_id: str = "a-001") -> dict:
    with ExitStack() as stack:
        for patcher in ctx:
            stack.enter_context(patcher)
        client = stack.enter_context(TestClient(app))
        assert _init(client, task_id, budget).status_code == 200
        resp = _run(client, task_id)
    assert resp.status_code == 200
    return resp.json()["state"]


_P1_PASSED_WITH_FOLLOW_UP = {
    "passed": True,
    "reward": 0.7,
    "phase_completed": 1,
    "has_follow_up": True,
    "follow_up_query": "Now by planet?",
    "message": "Phase 1 correct!",
}
_WRONG = {"passed": False, "reward": 0.0, "message": "Your SQL is not correct."}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_sessions():
    """Wipe the session store before each test to prevent state leakage."""
    session_mod._sessions.clear()
    yield
    session_mod._sessions.clear()


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


def test_health():
    with (
        patch.object(server_mod, "_CONNECTORS", {}),
        patch.object(app.router, "lifespan_context", _noop_lifespan),
    ):
        with TestClient(app) as client:
            resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["adk_available"] is True
    assert data["status"] == "healthy"


def test_init_session(monkeypatch):
    ctx, _ = _ctx(monkeypatch, lambda task, hooks, seen: None, [])
    with ExitStack() as stack:
        for patcher in ctx:
            stack.enter_context(patcher)
        client = stack.enter_context(TestClient(app))
        resp = _init(client, "task-001", 20.0)
    assert resp.status_code == 200
    data = resp.json()
    assert data["task_id"] == "task-001"
    assert data["mode"] == "a-interact"
    assert "session_id" in data
    assert data["adk_available"] is True


def test_only_a_interact_is_accepted(monkeypatch):
    ctx, _ = _ctx(monkeypatch, lambda task, hooks, seen: None, [])
    with ExitStack() as stack:
        for patcher in ctx:
            stack.enter_context(patcher)
        client = stack.enter_context(TestClient(app))
        resp = client.post(
            "/init_session",
            json={"task_id": "c-001", "mode": "c-interact", "state": {}},
        )
    assert resp.status_code == 400
    assert "a-interact" in resp.json()["detail"]


def test_a_task_takes_a_single_run_session_call(monkeypatch):
    ctx, _ = _ctx(monkeypatch, lambda task, hooks, seen: None, [])
    with ExitStack() as stack:
        for patcher in ctx:
            stack.enter_context(patcher)
        client = stack.enter_context(TestClient(app))
        _init(client, "once", 20.0)
        assert _run(client, "once").status_code == 200
        resp = _run(client, "once")
    assert resp.status_code == 400


def test_load_kb_children_rejects_unsafe_db_name():
    """db_name reaches a filesystem path straight from the request body, so
    anything outside the real name shape is refused and left uncached."""
    server_mod._kb_children_cache.clear()
    try:
        for unsafe in ("../../../etc", "foo/../bar", "a/b", "x\x00y"):
            assert server_mod._load_kb_children(unsafe) == {}
            assert unsafe not in server_mod._kb_children_cache

        # An empty name is routine (state with no db_name) and also yields {}.
        assert server_mod._load_kb_children("") == {}

        # A legitimate name is accepted and memoised whether or not the optional
        # local Full dataset is installed in the test checkout.
        children = server_mod._load_kb_children("labor_certification_applications")
        assert isinstance(children, dict)
        assert "labor_certification_applications" in server_mod._kb_children_cache
        assert (
            server_mod._kb_children_cache["labor_certification_applications"]
            is children
        )
    finally:
        server_mod._kb_children_cache.clear()


def test_missing_session_404():
    """run_session for an unknown task_id returns 404."""
    with (
        patch.object(server_mod, "_CONNECTORS", {}),
        patch.object(app.router, "lifespan_context", _noop_lifespan),
    ):
        with TestClient(app) as client:
            resp = client.post(
                "/run_session",
                json={"task_id": "no-such-task", "message": "hello"},
            )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


def test_budget_follows_reference_charging_rules():
    from auto_ontology_eval.bird_interact.budget import Budget

    budget = Budget.start(5.0)
    assert budget.charge("ask_user") and budget.remaining == 3.0
    assert budget.affordable_asks() == 0  # 2 more for an ask would leave < 3 to submit
    # A submit that spends the balance to zero is the last action.
    assert budget.charge("submit_sql") and budget.exhausted

    budget = Budget.start(1.5)
    assert not budget.charge("ask_user")
    assert budget.remaining == 1.5
    # An unaffordable submit is still allowed, as the free final exit.
    assert budget.charge("submit_sql") and budget.exhausted


def test_metered_connector_charges_queries_and_refuses_unaffordable_ones():
    from auto_ontology_eval.bird_interact.budget import (
        Budget,
        BudgetExhausted,
        MeteredConnector,
    )

    base = MagicMock(database_name="alien")
    seen = []
    conn = MeteredConnector(
        base, Budget.start(1.5), lambda sql, charged: seen.append((sql, charged))
    )

    conn.execute("SELECT 1", timeout_s=5)
    base.execute.assert_called_once_with("SELECT 1", timeout_s=5)
    with pytest.raises(BudgetExhausted):
        conn.execute("SELECT 2")
    assert base.execute.call_count == 1
    assert seen == [("SELECT 1", True), ("SELECT 2", False)]
    # Everything but execute() passes through uncharged.
    assert conn.database_name == "alien"


def _run_sql(sql, connector):
    """Stand-in for the text-to-SQL runner: any execution error becomes text."""

    class _Response:
        def __init__(self, error: str, statement: str) -> None:
            self.error = error
            self.statement = statement

    try:
        return connector.execute(sql)
    except Exception as e:
        return _Response(str(e), sql)


def test_budget_refusal_is_not_turned_into_a_sql_error():
    from auto_ontology_eval.bird_interact.budget import (
        BudgetExhausted,
        _patch_run_sql_to_reraise_budget,
    )

    module = types.ModuleType("fake_sql_execution")
    module._run_sql = _run_sql
    _patch_run_sql_to_reraise_budget(module)

    connector = MagicMock()
    connector.execute.side_effect = BudgetExhausted("no coins")
    with pytest.raises(BudgetExhausted):
        module._run_sql("SELECT 1", connector)

    connector.execute.side_effect = RuntimeError("column missing")
    response = module._run_sql("SELECT 1", connector)
    assert response.error and "column missing" in response.error


# ---------------------------------------------------------------------------
# Unified agent
# ---------------------------------------------------------------------------


def test_unified_runs_both_phases_in_one_episode(monkeypatch):
    def script(task, hooks, seen):
        seen["status"] = hooks.cost_status()
        seen["answer"] = hooks.ask_user("Which year?")
        for sql in ("SELECT 0", "SELECT 1", "SELECT 2"):
            seen["outcomes"].append(hooks.submit_sql(sql))
        seen["status_p2"] = hooks.cost_status()

    submits = [
        _WRONG,
        _P1_PASSED_WITH_FOLLOW_UP,
        {"passed": True, "reward": 0.3, "phase_completed": 2, "message": "Done!"},
    ]
    transition = AsyncMock()
    ctx, seen = _ctx(monkeypatch, script, submits, transition)

    state = _run_task(ctx, budget=20.0, task_id="u-both")

    assert seen["task"].question == "Find recent aliens"
    assert seen["task"].knowledge == "KB"
    assert seen["status"].startswith("BUDGET: 17 coins left.")
    assert seen["answer"] == "the 2023 ones"
    assert [o.status for o in seen["outcomes"]] == [
        "failed",
        "phase1_passed",
        "passed",
    ]
    follow_up = seen["outcomes"][1].follow_up
    assert follow_up.startswith("Now by planet?\n\nExecution requirements:")
    assert "Phase 1 SQL as authoritative" in follow_up
    assert "for this follow-up" in seen["status_p2"]
    transition.assert_awaited_once_with("u-both")
    assert state["bird_agent"] == "unified"
    assert state["stop_reason"] == "done"
    assert state["phase1_completed"] and state["phase2_completed"]
    assert state["total_reward"] == pytest.approx(1.0)
    # 3 setup + 2 ask + 3 submits of 3.
    assert state["budget_remaining"] == 6.0
    assert state["coins_by_tool"]["ask_user"] == 2.0
    assert state["coins_by_tool"]["submit_sql"] == 9.0
    assert state["agent_lookups_before_first_ask"] == 3
    assert [t["tool"] for t in state["tool_trajectory"]] == [
        "ask_user",
        "submit_sql",
        "submit_sql",
        "submit_sql",
    ]
    assert [t["phase"] for t in state["tool_trajectory"]] == [1, 1, 1, 2]


def test_unified_charges_auto_ontology_queries_as_execute_sql(monkeypatch):
    def script(task, hooks, seen):
        task.connectors[0].execute("SELECT DISTINCT planet FROM aliens")
        seen["outcomes"].append(hooks.submit_sql("SELECT 1"))

    passed = {**_P1_PASSED_WITH_FOLLOW_UP, "has_follow_up": False}
    ctx, _ = _ctx(monkeypatch, script, [passed])

    state = _run_task(ctx, budget=20.0, task_id="u-query")

    # 3 setup + 1 query + 3 submit.
    assert state["budget_remaining"] == 13.0
    query = state["tool_trajectory"][0]
    assert query["tool"] == "execute_sql"
    assert query["phase"] == 1 and query["charged"] is True
    assert state["coins_by_tool"]["execute_sql"] == 1.0


def test_unified_shows_the_catalog_unclipped(monkeypatch):
    ctx, _ = _ctx(monkeypatch, lambda task, hooks, seen: None, [])

    _run_task(ctx, budget=20.0, task_id="u-clip")

    assert os.environ["TEXT_TO_SQL_REACT_CLIP_CATALOG"] == "false"


def test_unified_asks_only_while_two_submissions_stay_affordable(monkeypatch):
    def script(task, hooks, seen):
        seen["before"] = hooks.can_ask()
        hooks.ask_user("Which year?")
        seen["after"] = hooks.can_ask()
        seen["refused"] = hooks.ask_user("Which year again?")
        seen["queries"] = hooks.can_run_queries()
        seen["outcomes"].append(hooks.submit_sql("SELECT 1"))

    ctx, seen = _ctx(monkeypatch, script, [_WRONG])

    # 11 - 3 setup leaves 8: one ask leaves the 6 two submissions need.
    state = _run_task(ctx, budget=11.0, task_id="u-asks")

    assert seen["before"] is True
    assert seen["after"] is False
    assert seen["refused"].startswith("Not asked")
    # A query may still spend below two submissions: it keeps one.
    assert seen["queries"] is True
    assert seen["outcomes"][0].status == "failed"
    asks = [t for t in state["tool_trajectory"] if t["tool"] == "ask_user"]
    assert [t["budget_after"] for t in asks] == [6.0]


def test_unified_first_submit_waits_until_ten_coins_are_left(monkeypatch):
    def script(task, hooks, seen):
        seen["held"] = hooks.submit_refusal()
        seen["status"] = hooks.cost_status()
        hooks.ask_user("Which year?")
        seen["at_eleven"] = hooks.submit_refusal()
        hooks.ask_user("Which columns?")
        seen["at_nine"] = hooks.submit_refusal()
        seen["outcomes"].append(hooks.submit_sql("SELECT 1"))

    ctx, seen = _ctx(monkeypatch, script, [_WRONG])

    # 16 - 3 setup leaves 13; two questions bring it to 9.
    _run_task(ctx, budget=16.0, task_id="u-first-submit")

    assert seen["held"].startswith("Not submitted: 13 coins are left")
    assert "Do not submit while more than 10 are left" in seen["status"]
    assert seen["at_eleven"] is not None
    assert seen["at_nine"] is None


def test_unified_first_submit_is_not_held_once_questions_are_blocked(monkeypatch):
    def script(task, hooks, seen):
        hooks.ask_user("Which year?")
        seen["held"] = hooks.submit_refusal()

    ctx, seen = _ctx(monkeypatch, script, [], ask_answer=server_mod._USER_SIM_FALLBACK)

    _run_task(ctx, budget=20.0, task_id="u-blocked")

    assert seen["held"] is None


def test_unified_grader_failure_is_a_502(monkeypatch):
    def script(task, hooks, seen):
        seen["outcomes"].append(hooks.submit_sql("SELECT 1"))

    ctx, seen = _ctx(monkeypatch, script, RuntimeError("db_env down"))
    with ExitStack() as stack:
        for patcher in ctx:
            stack.enter_context(patcher)
        client = stack.enter_context(TestClient(app))
        _init(client, "u-502", 20.0)
        resp = _run(client, "u-502")

    assert seen["outcomes"][0].status == "unaffordable"
    assert resp.status_code == 502


def test_unified_fails_loud_on_known_p1snap_collision(monkeypatch):
    """The ADK p1snap name-collision signature should be unreachable now that
    scripts/bird_interact/start_bird_services.sh mandatorily patches ADK before it starts
    (see known_issues.py) — seeing it means ADK was started some other way,
    or the patch stopped applying, so the run should fail loud, not silently
    reinterpret the crash as a pass.
    """
    collision = {
        "reward": 0.0,
        "phase_completed": None,
        "message": (
            "Error: Command ['createdb', '-h', '127.0.0.1', '-p', '5433', "
            "'-U', 'root', "
            "'labor_certification_applications__labor_certification_applicati"
            "ons_2__p1snap', '--template', "
            "'labor_certification_applications__labor_certification_applicati"
            "ons_2'] returned non-zero exit status 1."
        ),
    }

    def script(task, hooks, seen):
        seen["outcomes"].append(hooks.submit_sql("SELECT 1"))

    ctx, seen = _ctx(monkeypatch, script, [collision])
    with ExitStack() as stack:
        for patcher in ctx:
            stack.enter_context(patcher)
        client = stack.enter_context(TestClient(app))
        _init(client, "u-p1snap", 20.0)
        resp = _run(client, "u-p1snap")

    assert seen["outcomes"][0].status == "unaffordable"
    assert resp.status_code == 502
    assert "p1snap" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Schema-only control
# ---------------------------------------------------------------------------


def test_schema_only_runs_the_real_protocol_without_ontology_or_knowledge(
    monkeypatch,
):
    import json
    import httpx
    from scripts.bird_interact import run_all_bird_interact as runner

    monkeypatch.setenv("BIRD_SCHEMA_ONLY", "1")
    monkeypatch.setenv("GYM_MODEL", "reasoner")
    schema = "CREATE TABLE sales (yr int, sale_id int);"
    task = {
        "instance_id": "one",
        "amb_user_query": "Which sales?",
        "selected_database": "sales",
        "sol_sql": "hidden reference",
        "follow_up": {"query": "Count them", "sol_sql": "hidden follow-up"},
    }
    replies = iter(
        [
            "ASK: Which year?",
            "```sql\nSELECT bad FROM sales\n```",
            "```sql\nSELECT sale_id FROM sales WHERE yr=2023\n```",
            "```sql\nSELECT count(*) FROM sales WHERE yr=2023\n```",
        ]
    )
    prompts = []

    def answer(request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "reasoner"
        prompts.append(str(payload["messages"]))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": next(replies)}}]}
        )

    mock_client = httpx.AsyncClient(
        base_url="https://model.test/v1", transport=httpx.MockTransport(answer)
    )
    monkeypatch.setattr(server_mod.schema_only, "client", lambda: mock_client)
    forbidden = MagicMock(
        side_effect=AssertionError("unexpected ontology or knowledge access")
    )
    monkeypatch.setattr(server_mod, "_format_external_kb", forbidden)
    # Any attribute read raises: the control never touches Auto Ontology.
    monkeypatch.setattr(server_mod, "interactive", types.SimpleNamespace())
    monkeypatch.setattr(server_mod.bird_http, "get_all_knowledge", forbidden)
    monkeypatch.setattr(
        server_mod.bird_http, "get_schema", AsyncMock(return_value=schema)
    )
    ask = AsyncMock(return_value="Use 2023")
    submit = AsyncMock(
        side_effect=[
            {"message": "[exec_err_flg] bad column", "reward": 0},
            {
                "phase_completed": 1,
                "has_follow_up": True,
                "follow_up_query": "Count them",
                "message": "hidden grader feedback",
                "reward": 0.7,
            },
            {"phase_completed": 2, "reward": 0.3},
        ]
    )
    transition = AsyncMock()
    monkeypatch.setattr(server_mod.bird_http, "ask_user", ask)
    monkeypatch.setattr(server_mod.bird_http, "submit_sql", submit)
    monkeypatch.setattr(server_mod.bird_http, "phase_transition", transition)

    with TestClient(app) as client:

        def post(url, payload, **kwargs):
            if url.startswith("http://adapter/"):
                response = client.post(url, json=payload)
                response.raise_for_status()
                return response.json()
            if url.endswith("/schema"):
                return {"schema": schema}
            assert url.endswith(("/init_task", "/cleanup_task", "/phase_transition"))
            return {}

        monkeypatch.setattr(runner, "post", post)
        record = runner.run_task_ainteract(task, "http://adapter", 10, "full")
    assert record["bird_agent"] == "schema_only"
    assert record["coins_by_tool"] == {
        "get_schema": 1,
        "ask_user": 2,
        "submit_sql": 9,
    }
    assert record["queries"] == 0 and record["budget_used"] == 12
    assert record["total_reward"] == 1
    transition.assert_awaited_once_with("one")
    assert record["phase1_passed"] and record["phase2_passed"]
    assert record["turns_used"] == 1 and submit.await_count == 3
    forbidden.assert_not_called()
    ask.assert_awaited_once_with("one", "Which year?")
    assert all(
        schema in p and "Which sales?" in p and "hidden" not in p for p in prompts
    )
    assert "Use 2023" in prompts[1] and "bad column" in prompts[2]
    assert "Count them" not in prompts[2] and "Count them" in prompts[3]
    assert "Accepted SQL: SELECT sale_id" in prompts[3] and "ASK:" not in prompts[3]


def test_schema_only_cannot_ask_past_the_limit(monkeypatch):
    import httpx

    monkeypatch.setenv("BIRD_SCHEMA_ONLY", "1")
    monkeypatch.setenv("GYM_MODEL", "reasoner")
    monkeypatch.setattr(
        server_mod.bird_http,
        "get_schema",
        AsyncMock(return_value="CREATE TABLE t (n int)"),
    )
    ask = AsyncMock()
    submit = AsyncMock()
    monkeypatch.setattr(server_mod.bird_http, "ask_user", ask)
    monkeypatch.setattr(server_mod.bird_http, "submit_sql", submit)
    model = httpx.AsyncClient(
        base_url="https://model.test/v1",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": "ASK: More?"}}]}
            )
        ),
    )
    monkeypatch.setattr(server_mod.schema_only, "client", lambda: model)
    with TestClient(app) as client:
        task = {"task_id": "two", "mode": "a-interact"}
        # 5 - 1 for the schema leaves the 4-coin phase-1 floor: no asks.
        client.post(
            "/init_session", json={**task, "state": {"initial_budget": 5}}
        ).raise_for_status()
        result = client.post(
            "/run_session", json={**task, "message": "User Query:\nCount rows"}
        )
        state = result.json()["state"]
        assert state["total_reward"] == 0
        assert state["stop_reason"] == "empty_sql"
    ask.assert_not_awaited()
    submit.assert_not_awaited()


def test_schema_only_stops_instead_of_resubmitting_a_failed_sql(monkeypatch):
    import httpx

    monkeypatch.setenv("BIRD_SCHEMA_ONLY", "1")
    monkeypatch.setenv("GYM_MODEL", "reasoner")
    monkeypatch.setattr(
        server_mod.bird_http,
        "get_schema",
        AsyncMock(return_value="CREATE TABLE t (n int)"),
    )
    submit = AsyncMock(return_value=_WRONG)
    monkeypatch.setattr(server_mod.bird_http, "submit_sql", submit)
    model = httpx.AsyncClient(
        base_url="https://model.test/v1",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "```sql\nSELECT 1\n```"}}]},
            )
        ),
    )
    monkeypatch.setattr(server_mod.schema_only, "client", lambda: model)
    with TestClient(app) as client:
        task = {"task_id": "three", "mode": "a-interact"}
        client.post(
            "/init_session", json={**task, "state": {"initial_budget": 20}}
        ).raise_for_status()
        result = client.post(
            "/run_session", json={**task, "message": "User Query:\nCount rows"}
        )
    state = result.json()["state"]
    assert state["stop_reason"] == "repeated_sql"
    # 1 for the schema + one submission.
    assert state["budget_remaining"] == 20.0 - 1.0 - 3.0
    submit.assert_awaited_once()
