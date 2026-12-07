# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Auto Ontology Agent Server: Auto Ontology's ReAct text-to-SQL agent, one sandbox per episode.

A Gym Environment Server seeds one agent session per task and activates it
once, with the question, its evidence and its database in the activation's
``metadata`` (``TASK_METADATA_KEY``, a JSON object). At the seed this server starts a sandbox from the Auto Ontology image
(Auto Ontology, the source databases and the catalog; see
``docker/auto_ontology_agent``) and starts the catalog's Postgres in it. At
the activation it runs one ReAct episode there
(``auto_ontology_eval.gym.react_runner``) and answers with the submitted query
in a fenced ``sql`` block, which the benchmark's Resources Server grades. At
the close it stops the sandbox.

The episode's model calls go from the sandbox to the policy's Gym Model
Server, on the rollout's route, so Gym serves and captures each of them.

This process imports only NeMo Gym: Auto Ontology runs in the sandbox.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from time import time
from typing import Any, Optional
from uuid import uuid4

from fastapi import Body, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nemo_gym.base_resources_server import BaseRunRequest
from nemo_gym.base_responses_api_agent import (
    AgentCloseSessionResponse,
    AgentSeedSessionRequest,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config_types import ModelServerRef
from nemo_gym.global_config import get_global_config_dict
from nemo_gym.openai_utils import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.rollout_observability import AgentObservationBundle, ObservationGap
from nemo_gym.sandbox import (
    AsyncSandbox,
    SandboxProvider,
    SandboxSpec,
    create_provider,
    resolve_provider_config,
)
from nemo_gym.server_utils import is_nemo_gym_fastapi_entrypoint

LOG = logging.getLogger(__name__)

# The image's scripts (docker/auto_ontology_agent).
START_CATALOG = "/opt/auto-ontology-eval/start-catalog"
RUN_EPISODE = "/opt/auto-ontology-eval/run-episode"

# The activation's metadata key that holds the task, as a JSON object. Gym's
# seed carries no task data, and an activation's metadata values must be strings.
TASK_METADATA_KEY = "auto_ontology_task"

# Providers whose sandboxes share the host's loopback, so a loopback model URL works.
_LOCAL_PROVIDERS = {"docker"}
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "::"}


class AutoOntologyTask(BaseModel):
    """The task, from the activation's metadata."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    # The source database's name, as the catalog knows it (BIRD's db_id).
    database: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    evidence: str = ""


class AutoOntologyAgentConfig(BaseResponsesAPIAgentConfig):
    """Settings of the Auto Ontology agent. See README.md."""

    # The Gym Model Server the episode runs on: the policy.
    model_server: ModelServerRef
    # The name Auto Ontology sends. Its openai/ prefix selects Auto Ontology's
    # OpenAI-compatible client; the Model Server sends its own model name.
    model: str = Field(default="openai/policy", pattern=r"^(openai|azure|aws)/")
    # A sandbox provider block of the global config, and the sandbox to start
    # with it: at least the Auto Ontology image.
    sandbox_provider: str
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    # Environment variables for Auto Ontology in the sandbox, which it reads at
    # import: the key of its embedding and reranking endpoints
    # (DEFAULT_MODELS_API_KEY), and the ReAct agent's limits
    # (TEXT_TO_SQL_REACT_MAX_TOOL_CALLS, ...). Its model is set apart: the policy.
    environment: dict[str, str] = Field(default_factory=dict)
    setup_timeout_seconds: float = Field(default=300, gt=0)
    episode_timeout_seconds: float = Field(default=1800, gt=0)
    close_timeout_seconds: float = Field(default=60, gt=0)
    # Episodes at once in this server: each holds a sandbox with a Postgres.
    max_concurrent_episodes: int = Field(default=8, gt=0)
    # The loopback ports a sandbox's catalog may take. Sandboxes on the host
    # network share loopback, so each takes its own, at random from this range.
    catalog_ports: tuple[int, int] = (20000, 60000)
    # The host a sandbox calls the Model Server at, in place of Gym's own
    # address when that is loopback. Docker Desktop (macOS, Windows) runs
    # sandboxes in a VM, where loopback is the VM's: set it to
    # host.docker.internal, with the sandbox on a bridge network. Unset on Linux.
    sandbox_model_host: Optional[str] = None
    catalog_port_attempts: int = Field(default=3, gt=0)


@dataclass(kw_only=True)
class AutoOntologySessionState(AgentSessionState):
    """One task's session: its sandbox, its catalog and its one activation."""

    provider: SandboxProvider
    sandbox: AsyncSandbox
    session_dir: str
    catalog_port: int
    activation: Optional[asyncio.Task[NeMoGymResponse]] = None
    activation_request: Optional[NeMoGymResponseCreateParamsNonStreaming] = None
    episode: Optional[dict[str, Any]] = None


def parse_task(body: NeMoGymResponseCreateParamsNonStreaming) -> AutoOntologyTask:
    """The task in the activation's metadata, or a 422 that says what is wrong with it."""
    raw = (body.metadata or {}).get(TASK_METADATA_KEY)
    if raw is None:
        raise HTTPException(
            422, f"The activation has no {TASK_METADATA_KEY!r} metadata"
        )
    try:
        return AutoOntologyTask.model_validate_json(raw)
    except ValidationError as error:
        raise HTTPException(
            422, f"Invalid {TASK_METADATA_KEY!r} metadata: {error}"
        ) from error


def check_model_url_reachable(
    model_base_url: str, provider_name: Optional[str]
) -> None:
    """Refuse a loopback model URL for a sandbox that does not share the host's loopback."""
    host = (urlsplit(model_base_url).hostname or "").lower().rstrip(".")
    loopback = host in _LOOPBACK_HOSTS
    if loopback and provider_name not in _LOCAL_PROVIDERS:
        raise HTTPException(
            422,
            f"The model URL {model_base_url} is a loopback address, which a {provider_name!r} "
            "sandbox cannot reach. Bind Gym to a reachable host (use_absolute_ip=true).",
        )


class AutoOntologyAgent(SimpleResponsesAPIAgent):
    config: AutoOntologyAgentConfig

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        self._episodes = asyncio.Semaphore(self.config.max_concurrent_episodes)

    # ----- agent session ----- #

    async def _seed_agent_session_state(
        self, body: AgentSeedSessionRequest
    ) -> AutoOntologySessionState:
        if body.sandbox_access is not None:
            raise HTTPException(
                422,
                "Auto Ontology runs in its own sandbox, from the Auto Ontology image, not in a task sandbox",
            )
        if required := [
            grant.name for grant in self.effective_tool_accesses(body) if grant.required
        ]:
            raise HTTPException(
                422,
                f"Auto Ontology uses its own tools and cannot use the grants {required}",
            )

        provider_config = resolve_provider_config(
            self.config.sandbox_provider, get_global_config_dict()
        )
        model_base_url = self.sandbox_model_url(body.episode_id.capture_key)
        check_model_url_reachable(model_base_url, next(iter(provider_config), None))

        provider = create_provider(provider_config)
        sandbox = AsyncSandbox(provider, owns_provider=False)
        try:
            sandbox_config = dict(self.config.sandbox_config)
            sandbox_config.setdefault(
                "ttl_s",
                self.config.setup_timeout_seconds
                + self.config.episode_timeout_seconds
                + 2 * self.config.close_timeout_seconds,
            )
            await sandbox.start(SandboxSpec(**sandbox_config))
            session_dir = f"/tmp/auto-ontology-sessions/{uuid4().hex}"
            made = await sandbox.exec(
                f"mkdir -p {session_dir}", timeout_s=self.config.setup_timeout_seconds
            )
            if made.error_type is not None or made.return_code != 0:
                raise RuntimeError(
                    f"Could not make {session_dir}: {made.stderr or made.stdout}"
                )
            catalog_port = await self._start_catalog(sandbox)
        except BaseException:
            await self._release(sandbox, provider)
            raise
        return AutoOntologySessionState(
            request=body,
            provider=provider,
            sandbox=sandbox,
            session_dir=session_dir,
            catalog_port=catalog_port,
        )

    def sandbox_model_url(self, rollout_id: str) -> str:
        """The rollout's Model Server URL, as the sandbox reaches it."""
        url = self.resolve_model_base_url(self.config.model_server.name, rollout_id)
        host = self.config.sandbox_model_host
        parts = urlsplit(url)
        if host and (parts.hostname or "") in _LOOPBACK_HOSTS:
            url = urlunsplit(
                parts._replace(netloc=f"{host}:{parts.port}" if parts.port else host)
            )
        return url

    async def _release(self, sandbox: AsyncSandbox, provider: SandboxProvider) -> None:
        """Stop the sandbox, then close its provider; the provider stays open if the stop fails."""
        await asyncio.wait_for(sandbox.stop(), self.config.close_timeout_seconds)
        await provider.aclose()

    async def _start_catalog(self, sandbox: AsyncSandbox) -> int:
        """Start the sandbox's catalog on a free loopback port, and return the port."""
        low, high = self.config.catalog_ports
        failures = []
        for _ in range(self.config.catalog_port_attempts):
            port = random.randrange(low, high)
            started = await sandbox.exec(
                START_CATALOG,
                env={"POSTGRES_PORT": str(port)},
                timeout_s=self.config.setup_timeout_seconds,
            )
            if started.error_type is None and started.return_code == 0:
                return port
            failures.append(
                f"port {port}: {started.error_type or f'exit {started.return_code}'}: "
                f"{(started.stderr or started.stdout or '')[-1000:]}"
            )
        raise RuntimeError("The catalog did not start; " + "; ".join(failures))

    async def _close_agent_session_state(
        self, state: AgentSessionState
    ) -> AgentCloseSessionResponse:
        if not isinstance(state, AutoOntologySessionState):
            raise TypeError("Expected Auto Ontology session state")
        if state.activation is not None and not state.activation.done():
            state.activation.cancel()
        # Raises when the sandbox cannot be stopped, which keeps the state for another close.
        await self._release(state.sandbox, state.provider)
        gaps = [
            # The episode's model calls are captured per rollout by the Model
            # Server; this server does not see them, so it reports no usage.
            ObservationGap(
                code="model_call_usage_unavailable",
                detail="Usage is in the Model Server's capture",
            ),
        ]
        if state.episode is None:
            gaps.append(ObservationGap(code="observation_capture_failed"))
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=AgentObservationBundle(
                source="auto_ontology", gaps=gaps
            ),
        )

    # ----- the episode ----- #

    async def _run_episode(
        self,
        state: AutoOntologySessionState,
        task: AutoOntologyTask,
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> NeMoGymResponse:
        task_path = f"{state.session_dir}/task.json"
        result_path = f"{state.session_dir}/result.json"
        payload = {
            **task.model_dump(),
            "model": self.config.model,
            # The sandbox calls the Model Server itself, on the rollout's route.
            "model_base_url": self.sandbox_model_url(
                state.request.episode_id.capture_key
            ),
            # The sandbox's own catalog port wins over the configured settings.
            "environment": {
                **self.config.environment,
                "POSTGRES_PORT": str(state.catalog_port),
            },
        }

        async with self._episodes:
            with tempfile.TemporaryDirectory(prefix="auto-ontology-agent-") as tmp:
                local_task = Path(tmp) / "task.json"
                local_task.write_text(json.dumps(payload), encoding="utf-8")
                await state.sandbox.upload(local_task, task_path)
                ran = await state.sandbox.exec(
                    f"{RUN_EPISODE} {task_path} {result_path}",
                    timeout_s=self.config.episode_timeout_seconds,
                )
                if ran.error_type is not None or ran.return_code != 0:
                    log = f"{ran.stdout or ''}\n{ran.stderr or ''}"
                    LOG.error(
                        "Auto Ontology episode failed for %s (%s):\n%s",
                        state.request.task_id.task_id,
                        ran.error_type or f"exit {ran.return_code}",
                        log[-4000:],
                    )
                    raise RuntimeError(
                        f"The Auto Ontology episode failed: {ran.error_type or f'exit {ran.return_code}'}"
                    )
                local_result = Path(tmp) / "result.json"
                await state.sandbox.download(result_path, local_result)
                state.episode = json.loads(local_result.read_text(encoding="utf-8"))
        return NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model,
            object="response",
            output=[answer_message(state.episode)],
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=False,
            metadata={
                **(body.metadata or {}),
                "auto_ontology_end_reason": str(state.episode.get("reason")),
                "auto_ontology_tool_calls": str(state.episode.get("tool_calls")),
            },
        )

    # ----- routes ----- #

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        agent_session_id = self._agent_session_id_from_request(request)
        if agent_session_id is None:
            raise HTTPException(
                409,
                "Auto Ontology runs only in agent sessions; use an Environment Server",
            )
        state = self._require_agent_session(agent_session_id)
        if not isinstance(state, AutoOntologySessionState):
            raise TypeError("Expected Auto Ontology session state")
        rollout_id = request.path_params.get("rollout_id")
        if rollout_id != state.request.episode_id.capture_key:
            raise HTTPException(
                409, "The activation's rollout does not match the seeded session"
            )
        if state.activation is None:
            # No await before the activation is installed: a retry joins it.
            task = parse_task(body)
            state.activation_request = body.model_copy(deep=True)
            state.activation = asyncio.create_task(self._run_episode(state, task, body))
        elif body != state.activation_request:
            raise HTTPException(
                409,
                "An Auto Ontology session has one activation; retry the same request",
            )
        # A waiter that disconnects must not cancel the episode; close does.
        return (await asyncio.shield(state.activation)).model_copy(deep=True)

    async def run(self, request: Request, body: BaseRunRequest = Body()) -> None:
        raise HTTPException(
            409, "Auto Ontology runs only in agent sessions; use an Environment Server"
        )


def answer_message(episode: dict[str, Any]) -> NeMoGymResponseOutputMessage:
    """The agent's answer: the submitted query in a fenced ``sql`` block, or why the episode has none."""
    sql = episode.get("sql")
    if sql:
        text = f"```sql\n{str(sql).strip()}\n```"
    else:
        text = f"Auto Ontology submitted no query ({episode.get('reason')})."
    return NeMoGymResponseOutputMessage(
        id=f"msg_{uuid4().hex}",
        role="assistant",
        status="completed",
        type="message",
        content=[
            NeMoGymResponseOutputText(type="output_text", text=text, annotations=[])
        ],
    )


if __name__ == "__main__":
    AutoOntologyAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AutoOntologyAgent.run_webserver()  # noqa: F401
