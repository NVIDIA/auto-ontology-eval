# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Auto Ontology Agent Server's session contract, with a fake sandbox."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from nemo_gym.base_responses_api_agent import AgentSeedSessionRequest
from nemo_gym.config_types import ModelServerRef
from nemo_gym.episode_types import EpisodeId, TaskId
from nemo_gym.openai_utils import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import SandboxExecResult, SandboxSpec
from nemo_gym.sandbox.access import DirectSandboxConnection, SandboxAccess
from nemo_gym.server_utils import ServerClient
from auto_ontology_eval.gym.react_runner import (
    MODEL_SERVER_API_KEY,
    episode_environment,
)
from responses_api_agents.auto_ontology_agent import app as agent_app
from responses_api_agents.auto_ontology_agent.app import (
    START_CATALOG,
    TASK_METADATA_KEY,
    AutoOntologyAgent,
    AutoOntologyAgentConfig,
    AutoOntologySessionState,
    answer_message,
)

# Async tests run on anyio's pytest plugin, which this repository already has.
pytestmark = pytest.mark.anyio

MODEL_URL = "http://10.0.0.1:9000/ng-rollout/rollout/v1"
TASK = {
    "question": "How many schools?",
    "database": "california_schools",
    "evidence": "school = row",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _agent(**kwargs: Any) -> AutoOntologyAgent:
    config = AutoOntologyAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="auto_ontology_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        sandbox_provider="auto_ontology_sandbox",
        sandbox_config={"image": "auto-ontology-eval/agent:bird"},
        environment={"DEFAULT_MODELS_API_KEY": "embed-key"},
        **kwargs,
    )
    return AutoOntologyAgent(config=config, server_client=MagicMock(spec=ServerClient))


def _seed(**kwargs: Any) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest(
        agent_session_id="session",
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="auto_ontology_react", task_id="bird-1"),
        **kwargs,
    )


def _body(
    task: dict[str, Any] | None = TASK, **kwargs: Any
) -> NeMoGymResponseCreateParamsNonStreaming:
    """An activation, with the task in its metadata as the task builder writes it."""
    metadata = {} if task is None else {TASK_METADATA_KEY: json.dumps(task)}
    return NeMoGymResponseCreateParamsNonStreaming(
        input="ignored: the agent writes its own prompts", metadata=metadata, **kwargs
    )


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The sandbox the agent starts: its commands succeed, and nothing else runs in it."""
    sandbox = AsyncMock()
    sandbox.provider = AsyncMock()
    sandbox.exec.return_value = SandboxExecResult(stdout="", stderr="", return_code=0)
    monkeypatch.setattr(
        AutoOntologyAgent, "resolve_model_base_url", lambda *args, **kwargs: MODEL_URL
    )
    monkeypatch.setattr(
        agent_app,
        "get_global_config_dict",
        lambda: {"auto_ontology_sandbox": {"docker": {}}},
    )
    monkeypatch.setattr(
        agent_app, "resolve_provider_config", lambda ref, config: config[ref]
    )
    monkeypatch.setattr(agent_app, "create_provider", lambda config: sandbox.provider)
    monkeypatch.setattr(agent_app, "AsyncSandbox", MagicMock(return_value=sandbox))
    return sandbox


async def test_a_seed_with_a_task_sandbox_is_refused(sandbox: AsyncMock) -> None:
    seed = _seed(
        sandbox_access=SandboxAccess(
            connection=DirectSandboxConnection(
                provider_config_ref="runtime", descriptor={"sandbox_id": "s"}
            ),
            workdir="/app",
        )
    )
    with pytest.raises(HTTPException, match="its own sandbox") as refused:
        await _agent()._seed_agent_session_state(seed)
    assert refused.value.status_code == 422
    sandbox.start.assert_not_awaited()


async def test_a_loopback_model_url_is_refused_for_a_remote_sandbox(
    sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        AutoOntologyAgent,
        "resolve_model_base_url",
        lambda *args, **kwargs: "http://127.0.0.1:9000/v1",
    )
    monkeypatch.setattr(
        agent_app,
        "resolve_provider_config",
        lambda ref, config: {"daytona": {}},
    )
    with pytest.raises(HTTPException, match="loopback") as refused:
        await _agent()._seed_agent_session_state(_seed())
    assert refused.value.status_code == 422
    sandbox.start.assert_not_awaited()


def test_a_loopback_model_url_is_rewritten_for_the_sandbox_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AutoOntologyAgent,
        "resolve_model_base_url",
        lambda *args, **kwargs: "http://127.0.0.1:9000/ng-rollout/r/v1",
    )
    assert (
        _agent(sandbox_model_host="host.docker.internal").sandbox_model_url("r")
        == "http://host.docker.internal:9000/ng-rollout/r/v1"
    )
    # Unset, the URL is Gym's own; a non-loopback URL is never rewritten.
    assert _agent().sandbox_model_url("r") == "http://127.0.0.1:9000/ng-rollout/r/v1"
    monkeypatch.setattr(
        AutoOntologyAgent, "resolve_model_base_url", lambda *a, **k: MODEL_URL
    )
    assert (
        _agent(sandbox_model_host="host.docker.internal").sandbox_model_url("r")
        == MODEL_URL
    )


async def test_an_activation_without_the_task_is_refused() -> None:
    with pytest.raises(HTTPException, match=TASK_METADATA_KEY) as refused:
        agent_app.parse_task(_body(task=None))
    assert refused.value.status_code == 422


async def test_an_activation_with_an_unknown_task_key_is_refused() -> None:
    with pytest.raises(HTTPException, match="schema") as refused:
        agent_app.parse_task(_body(task={**TASK, "schema": "CREATE TABLE t"}))
    assert refused.value.status_code == 422


async def test_an_activation_missing_a_task_field_is_refused() -> None:
    with pytest.raises(HTTPException, match="question") as refused:
        agent_app.parse_task(_body(task={"database": "california_schools"}))
    assert refused.value.status_code == 422


def _catalog_starts(sandbox: AsyncMock) -> list[Any]:
    return [c for c in sandbox.exec.await_args_list if c.args == (START_CATALOG,)]


async def test_seed_starts_the_image_and_its_catalog_and_close_stops_it(
    sandbox: AsyncMock,
) -> None:
    agent = _agent()

    state = await agent._seed_agent_session_state(_seed())

    [spec] = sandbox.start.await_args.args
    assert isinstance(spec, SandboxSpec)
    assert spec.image == "auto-ontology-eval/agent:bird"
    # Long enough for setup, the episode and its close.
    assert spec.ttl_s == 300 + 1800 + 2 * 60
    [start] = _catalog_starts(sandbox)
    assert start.kwargs["timeout_s"] == 300
    assert 20000 <= int(start.kwargs["env"]["POSTGRES_PORT"]) < 60000
    assert state.catalog_port == int(start.kwargs["env"]["POSTGRES_PORT"])
    assert state.session_dir.startswith("/tmp/auto-ontology-sessions/")
    sandbox.exec.assert_any_await(f"mkdir -p {state.session_dir}", timeout_s=300)

    closed = await agent._close_agent_session_state(state)

    sandbox.stop.assert_awaited_once()
    sandbox.provider.aclose.assert_awaited_once()
    # No episode ran, so nothing was captured.
    assert "observation_capture_failed" in {
        gap.code for gap in closed.agent_observations.gaps
    }


async def test_a_catalog_that_does_not_start_fails_the_seed_and_stops_the_sandbox(
    sandbox: AsyncMock,
) -> None:
    sandbox.exec.return_value = SandboxExecResult(
        stdout="", stderr="no PGDATA", return_code=1
    )

    # The session directory is the first command to fail here.
    with pytest.raises(RuntimeError, match="no PGDATA"):
        await _agent()._seed_agent_session_state(_seed())

    sandbox.stop.assert_awaited_once()
    sandbox.provider.aclose.assert_awaited_once()


async def test_each_catalog_attempt_takes_another_port_before_the_seed_gives_up(
    sandbox: AsyncMock,
) -> None:
    sandbox.exec.side_effect = [
        SandboxExecResult(stdout="", stderr="", return_code=0),
        *[SandboxExecResult(stdout="", stderr="no PGDATA", return_code=1)] * 3,
    ]

    with pytest.raises(RuntimeError, match="no PGDATA"):
        await _agent()._seed_agent_session_state(_seed())

    assert len(_catalog_starts(sandbox)) == 3
    sandbox.stop.assert_awaited_once()


async def test_a_taken_port_is_retried_on_another(sandbox: AsyncMock) -> None:
    sandbox.exec.side_effect = [
        SandboxExecResult(stdout="", stderr="", return_code=0),
        SandboxExecResult(
            stdout="", stderr="could not bind: address in use", return_code=1
        ),
        SandboxExecResult(stdout="", stderr="", return_code=0),
    ]

    state = await _agent()._seed_agent_session_state(_seed())

    ports = [int(c.kwargs["env"]["POSTGRES_PORT"]) for c in _catalog_starts(sandbox)]
    assert len(ports) == 2
    assert state.catalog_port == ports[1]


@pytest.fixture
def episode(sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Seat the agent's one seeded session, with a sandbox that runs the episode as the runner would."""

    files: dict[str, str] = {}
    runs: list[str] = []

    async def upload(local_path: Path, remote_path: str) -> None:
        files[remote_path] = Path(local_path).read_text(encoding="utf-8")

    async def download(remote_path: str, local_path: Path) -> None:
        Path(local_path).write_text(files[remote_path], encoding="utf-8")

    async def exec_(command: str, **kwargs: Any) -> SandboxExecResult:
        runs.append(command)
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    sandbox.upload.side_effect = upload
    sandbox.download.side_effect = download
    sandbox.exec.side_effect = exec_

    def seat(
        agent: AutoOntologyAgent, result: dict[str, Any]
    ) -> AutoOntologySessionState:
        state = AutoOntologySessionState(
            request=_seed(),
            provider=sandbox.provider,
            sandbox=sandbox,
            session_dir="/tmp/auto-ontology-sessions/s1",
            catalog_port=34567,
        )
        files[f"{state.session_dir}/result.json"] = json.dumps(result)
        monkeypatch.setattr(
            AutoOntologyAgent, "_require_agent_session", lambda self, session_id: state
        )
        monkeypatch.setattr(
            AutoOntologyAgent,
            "_agent_session_id_from_request",
            lambda self, request: "session",
        )
        return state

    seat.files = files  # type: ignore[attr-defined]
    seat.runs = runs  # type: ignore[attr-defined]
    return seat


def _request(rollout_id: str = "rollout") -> SimpleNamespace:
    return SimpleNamespace(path_params={"rollout_id": rollout_id})


async def test_the_activation_runs_one_episode_and_answers_with_its_query(
    episode,  # noqa: ANN001
) -> None:
    agent = _agent()
    state = episode(
        agent,
        {
            "sql": "SELECT COUNT(*) FROM schools ",
            "reason": "submitted",
            "tool_calls": 5,
        },
    )

    reply = await agent.responses(_request(), _body())
    again = await agent.responses(_request(), _body())

    assert episode.runs == [
        f"{agent_app.RUN_EPISODE} {state.session_dir}/task.json {state.session_dir}/result.json"
    ]
    assert reply.output_text == "```sql\nSELECT COUNT(*) FROM schools\n```"
    assert again.output_text == reply.output_text
    assert reply.metadata["auto_ontology_end_reason"] == "submitted"
    # The task the sandbox reads is the activation's, plus the policy and the catalog's port.
    assert json.loads(episode.files[f"{state.session_dir}/task.json"]) == {
        **TASK,
        "model": "openai/policy",
        "model_base_url": MODEL_URL,
        "environment": {
            "DEFAULT_MODELS_API_KEY": "embed-key",
            "POSTGRES_PORT": "34567",
        },
    }


async def test_a_failed_episode_fails_the_activation(
    episode,
    sandbox: AsyncMock,  # noqa: ANN001
) -> None:
    agent = _agent()
    episode(agent, {})
    sandbox.exec.side_effect = None
    sandbox.exec.return_value = SandboxExecResult(
        stdout="", stderr="Traceback", return_code=1
    )

    with pytest.raises(RuntimeError, match="exit 1"):
        await agent.responses(_request(), _body())


async def test_an_activation_without_the_task_is_refused_before_any_episode(
    episode,  # noqa: ANN001
) -> None:
    agent = _agent()
    episode(agent, {"sql": "SELECT 1", "reason": "submitted"})

    with pytest.raises(HTTPException) as refused:
        await agent.responses(_request(), _body(task=None))
    assert refused.value.status_code == 422
    assert episode.runs == []


async def test_a_different_second_activation_is_refused(episode) -> None:  # noqa: ANN001
    agent = _agent()
    episode(agent, {"sql": "SELECT 1", "reason": "submitted"})
    await agent.responses(_request(), _body())

    with pytest.raises(HTTPException) as refused:
        await agent.responses(_request(), _body(task={**TASK, "question": "Other?"}))
    assert refused.value.status_code == 409


async def test_an_activation_on_another_rollout_is_refused(episode) -> None:  # noqa: ANN001
    agent = _agent()
    episode(agent, {"sql": "SELECT 1", "reason": "submitted"})

    with pytest.raises(HTTPException) as refused:
        await agent.responses(_request("other"), _body())
    assert refused.value.status_code == 409
    assert episode.runs == []


async def test_close_cancels_a_running_episode(sandbox: AsyncMock) -> None:
    agent = _agent()
    state = await agent._seed_agent_session_state(_seed())
    state.activation = asyncio.create_task(asyncio.sleep(3600))

    await agent._close_agent_session_state(state)
    await asyncio.sleep(0)

    assert state.activation.cancelled()
    sandbox.stop.assert_awaited_once()


async def test_a_close_that_cannot_stop_the_sandbox_keeps_the_provider_open(
    sandbox: AsyncMock,
) -> None:
    agent = _agent()
    state = await agent._seed_agent_session_state(_seed())
    sandbox.stop.side_effect = RuntimeError("daemon down")

    with pytest.raises(RuntimeError, match="daemon down"):
        await agent._close_agent_session_state(state)

    # The same close can be retried: its provider is still there.
    sandbox.provider.aclose.assert_not_awaited()


def test_an_episode_without_a_query_says_why() -> None:
    message = answer_message({"sql": None, "reason": "budget_exhausted"})
    assert (
        message.content[0].text
        == "Auto Ontology submitted no query (budget_exhausted)."
    )


def test_the_episode_runs_on_the_policy_whatever_the_settings_say() -> None:
    """The agent's settings reach Auto Ontology, but never replace its model with another."""
    environment = episode_environment(
        {
            "model_base_url": MODEL_URL,
            "model": "openai/policy",
            "environment": {
                "REASONING_MODEL": "azure/other",
                "DEFAULT_MODELS_API_KEY": "embed-key",
            },
        }
    )

    assert environment == {
        "DEFAULT_MODELS_API_KEY": "embed-key",
        "REASONING_ENDPOINT": MODEL_URL,
        "REASONING_MODEL": "openai/policy",
        "REASONING_API_KEY": MODEL_SERVER_API_KEY,
    }
