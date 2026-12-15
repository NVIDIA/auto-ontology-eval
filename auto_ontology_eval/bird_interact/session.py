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
    _submitted_this_phase: bool = False
    _last_submit_raw: str = ""
    # Turn-type classification for the *next* /run_session call, derived from
    # the previous submit_sql response's structured phase_completed field (and,
    # for a still-failing submission, the [exec_err_flg] marker in its message)
    # right when that response arrives — rather than re-deriving it later by
    # pattern-matching the orchestrator's own next message. See
    # auto_ontology.retrieval.interactive.coordinator.step()'s turn_type/debug_error params.
    _next_turn_type: str | None = None  # "debug" | "follow_up" | None (= initial)
    _next_debug_error: str | None = None  # set only for the exec-error DEBUG case
    # True once this session's first /run_session call has been handled. Used
    # (instead of inferring from _next_turn_type, which is ambiguous between
    # "still initial" and "task already done") to know unambiguously when the
    # incoming message is the c-interact protocol's very first "User Query:
    # ..." message, so it can be classified as INITIAL up front rather than
    # via Auto Ontology's text-pattern fallback.
    _seen_first_run_session: bool = False
    # Bird's max_turn for this task, as handed to Auto Ontology's
    # max_clarify_turns. Kept
    # here so /run_session can bound its own clarification loop rather than
    # trusting Auto Ontology to always stop asking.
    max_turn: int = 5
    # a-Interact only: the bird-coin ledger (see budget.py). None in c-Interact,
    # whose only limit is max_turn.
    budget: Budget | None = None
    # a-Interact only: the phase being worked on, so queries Auto Ontology runs
    # mid-step can be recorded against it.
    phase: int = 1
    # Metered connectors for this task. Phase 1 sets their reserve to the
    # query floor; entering phase 2 clears it so those coins can be spent.
    query_connectors: list = field(default_factory=list)
    # Set when the user simulator returns its failure fallback. Further asks
    # would be charged and still carry no information.
    clarify_blocked: bool = False
    # Conversation history (returned to orchestrator)
    dialogue_history: list = field(default_factory=list)
    tool_trajectory: list = field(default_factory=list)
    # Auto Ontology interactive session handle
    auto_ontology_session: Any = None
    schema_only: SchemaOnly | None = None
    # "schema_only" in either protocol, otherwise "coordinator" or
    # the a-Interact "unified" agent selected via AO_BIRD_AGENT.
    agent: str = "coordinator"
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
