"""a-Interact bird-coin budget, mirroring the reference ADK's accounting.

The a-interact orchestrator (orchestrator/ainteract.py in the reference ADK)
hands the system agent a per-task budget and nothing else; the agent's own
callbacks (system_agent/callbacks.py) then charge every tool call against it.
Grading never checks the budget — it only bounds how many asks, schema/KB
lookups, queries and submissions the agent gets — so matching those
callbacks' rules exactly is what keeps our numbers comparable with other
a-Interact agents. ``charge`` does that, including the submission that spends
the wallet to zero.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable

# Same costs as TOOL_COSTS in the reference system_agent/callbacks.py, limited
# to the tools this adapter actually calls.
TOOL_COSTS = {
    "execute_sql": 1.0,
    "get_schema": 1.0,
    "get_all_column_meanings": 1.0,
    "get_all_knowledge_definitions": 1.0,
    "ask_user": 2.0,
    "submit_sql": 3.0,
}

# What a Phase 2 attempt needs: a submission (3), the query that checks it (1),
# and two queries to look at the data first.
PHASE2_RESERVE = 6.0

# What the unified agent's questions must leave: two submissions. A wrong
# submission costs more than a question, so it asks until only two are left.
ASK_KEEP = 2 * TOOL_COSTS["submit_sql"]

# The unified agent's first submission in a phase waits until no more than this
# is left, while a question can still be asked: a budget this large is sized
# for questions (2 coins per ambiguity), and a first guess wastes it.
FIRST_SUBMIT_MAX_LEFT = 10.0

# The reference agent's MAX_MODEL_TURNS: a hard stop independent of budget.
MAX_AGENT_STEPS = 60

# The schema-only control's phase-1 asks stop once this many coins are left.
# The coins stay in the same wallet: a submission can spend them, and phase 2
# has no floor.
PHASE1_QUERY_FLOOR = 4.0


class BudgetExhausted(RuntimeError):
    """A query the remaining budget can't pay for; the reference tool refuses it too."""


@dataclass
class Budget:
    initial: float
    remaining: float
    # Auto Ontology can run queries from worker threads mid-step (see
    # MeteredConnector), so charges are serialized.
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    @classmethod
    def start(cls, initial: float) -> "Budget":
        return cls(initial=initial, remaining=initial)

    @property
    def exhausted(self) -> bool:
        # The reference uses -1 as its stop signal, never a real balance.
        return self.remaining < 0

    def charge(self, tool: str, reserve: float = 0.0) -> bool:
        """Deduct *tool*'s cost; False when the call is refused.

        A submission is never refused: when the balance can't cover it, or it
        spends the balance down to zero, it goes through as the agent's final
        action and the budget reads exhausted afterwards. Any other tool the
        balance can't cover is refused. *reserve* is a floor those other tools
        must leave behind; a submission ignores it.
        """
        with self._lock:
            return self._charge_unlocked(tool, reserve)

    def _charge_unlocked(self, tool: str, reserve: float = 0.0) -> bool:
        cost = TOOL_COSTS[tool]
        if tool != "submit_sql" and self.remaining - cost < reserve:
            return False
        if self.remaining < cost:
            if tool == "submit_sql":
                self.remaining = -1.0
                return True
            return False
        self.remaining -= cost
        if tool == "submit_sql" and self.remaining <= 0:
            self.remaining = -1.0
        return True

    def can_afford(self, tool: str, keep: float = 0.0) -> bool:
        """Whether *tool* can be paid for with at least *keep* coins left after it."""
        with self._lock:
            return self.remaining - TOOL_COSTS[tool] >= keep

    def first_submit_refusal(self) -> str | None:
        """Why a phase's first submission waits, or None once it may be graded."""
        left = self.remaining
        if left <= FIRST_SUBMIT_MAX_LEFT:
            return None
        return (
            f"Not submitted: {left:g} coins are left, and the first submit waits "
            f"until no more than {FIRST_SUBMIT_MAX_LEFT:g} are. Ask the user about "
            "what the lookups left open -- a term several columns could answer, "
            "a definition that does not fit the data, the output columns -- or "
            "run_sql to check the draft, then submit."
        )

    def status_line(self, phase: int = 1, first_submit_held: bool = False) -> str:
        """The balance and prices, for an agent that budgets its own tool calls.

        Read after every tool call, so the agent decides with the current
        balance: what to look up for free, whether a question is worth 2 coins,
        and when to stop checking and submit.
        """
        left = self.remaining
        if left < 0:
            return "BUDGET: spent. Nothing more can be asked or submitted."
        prices = (
            f"Prices: ask_user {TOOL_COSTS['ask_user']:g} coins, submit "
            f"{TOOL_COSTS['submit_sql']:g} (a wrong submission is charged in "
            f"full, as is one that errors), run_sql "
            f"{TOOL_COSTS['execute_sql']:g}; retrieve is free. A question costs "
            f"less than a wrong submission: ask while one still leaves "
            f"{ASK_KEEP:g} coins, enough for two submits."
        )
        if first_submit_held and left > FIRST_SUBMIT_MAX_LEFT:
            prices += (
                f" Do not submit while more than {FIRST_SUBMIT_MAX_LEFT:g} are "
                "left: ask or run_sql first."
            )
        if phase != 1:
            return f"BUDGET: {left:g} coins left for this follow-up. {prices}"
        return (
            f"BUDGET: {left:g} coins left. {prices} A correct answer is followed "
            "by a follow-up question paid from the same coins, so keep "
            f"{PHASE2_RESERVE:g} for it when you can."
        )

    def affordable_asks(self, reserve: float = 0.0) -> int:
        """Asks that still leave one submission, or *reserve* if that is more.

        The phase-1 floor is not stacked on top of the submission. The balance
        kept is whichever of the two is larger, which at 4 coins still pays
        for one submission.
        """
        keep = max(reserve, TOOL_COSTS["submit_sql"])
        spare = self.remaining - keep
        return max(0, int(spare // TOOL_COSTS["ask_user"]))


class MeteredConnector:
    """A connector whose queries are charged as the reference's execute_sql.

    Auto Ontology queries the database itself while it grounds values and
    validates SQL. The reference agent can only do that through execute_sql
    at 1 coin a query, so each execute() here is charged the same, and one the
    budget can't cover raises BudgetExhausted instead of running. Everything
    else (schema introspection, qualify, ...) passes through uncharged: the
    schema is in Auto Ontology's semantic layer.

    *on_query* is told about every query, charged or refused, so the session
    can record it in its trajectory.
    """

    def __init__(
        self,
        base: Any,
        budget: Budget,
        on_query: Callable[[str, bool], None],
    ) -> None:
        self._base = base
        self._budget = budget
        self._on_query = on_query

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        charged = self._budget.charge("execute_sql")
        self._on_query(sql, charged)
        if not charged:
            raise BudgetExhausted(
                f"Query refused ({self._budget.remaining:.1f} remaining)."
            )
        return self._base.execute(sql, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def install_budget_refusal_submits_current_sql() -> None:
    """A query the budget refuses must not be reported as a bad SQL statement.

    ``_run_sql`` turns every execution error into a query result for the agent
    to fix. ``BudgetExhausted`` leaving ``_run_sql`` instead reaches the agent
    as a failed tool call, so it reads the refusal rather than rewriting SQL
    that was never wrong.

    Tests stub ``auto_ontology.retrieval`` before this process imports the real
    package. Skipping the patch there is fine: those tests never execute SQL.
    """
    try:
        import auto_ontology.retrieval.text_to_sql.agents.sql_execution as sql_execution
    except (ModuleNotFoundError, ImportError):
        return
    _patch_run_sql_to_reraise_budget(sql_execution)


def _patch_run_sql_to_reraise_budget(module: Any) -> None:
    import inspect
    import textwrap

    if getattr(module, "_budget_refusal_installed", False):
        return
    source = textwrap.dedent(inspect.getsource(module._run_sql))
    old = "    except Exception as e:\n"
    new = "    except BudgetExhausted:\n        raise\n    except Exception as e:\n"
    if source.count(old) != 1:
        raise RuntimeError(
            "sql_execution._run_sql no longer has one 'except Exception'; "
            "the budget-refusal fallback was not installed"
        )
    # The re-raised name is resolved in that module, not in this one.
    module.BudgetExhausted = BudgetExhausted
    exec(source.replace(old, new, 1), module.__dict__)
    module._budget_refusal_installed = True
