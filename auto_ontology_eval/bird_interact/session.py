"""Per-task adapter session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .budget import Budget

if TYPE_CHECKING:
    from .schema_only import SchemaOnly


@dataclass
class AdapterSession:
    task_id: str
    mode: str
    session_id: str
    # Frozen copy of Bird's init_session state (returned verbatim in run_session responses)
    bird_state: dict = field(default_factory=dict)
    # Phase tracking
    phase1_completed: bool = False
    phase2_completed: bool = False
    task_done: bool = False
    total_reward: float = 0.0
    _last_submit_raw: str = ""
    # An a-Interact task takes a single /run_session call; a second one is refused.
    _seen_first_run_session: bool = False
    # The bird-coin ledger (see budget.py).
    budget: Budget | None = None
    # The phase being worked on, so queries Auto Ontology runs can be recorded
    # against it.
    phase: int = 1
    # Metered connectors for this task.
    query_connectors: list = field(default_factory=list)
    # Set when the user simulator returns its failure fallback. Further asks
    # would be charged and still carry no information.
    clarify_blocked: bool = False
    # Conversation history (returned to orchestrator)
    dialogue_history: list = field(default_factory=list)
    tool_trajectory: list = field(default_factory=list)
    schema_only: SchemaOnly | None = None
    # "schema_only" for the control arm, otherwise "unified".
    agent: str = "unified"
    # Unified only: the task's database, the question's knowledge base as a
    # searchable Auto Ontology SessionKnowledge, and the episode's statistics.
    db_name: str = ""
    knowledge: Any = None
    agent_stats: dict = field(default_factory=dict)


# Module-level session store
_sessions: dict[str, AdapterSession] = {}


def get_session(task_id: str) -> AdapterSession:
    if task_id not in _sessions:
        raise KeyError(f"No session for task_id={task_id!r}")
    return _sessions[task_id]


def put_session(sess: AdapterSession) -> None:
    _sessions[sess.task_id] = sess


def clear_session(task_id: str) -> None:
    _sessions.pop(task_id, None)
