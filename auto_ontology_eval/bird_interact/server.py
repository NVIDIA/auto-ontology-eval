"""FastAPI service on port 6000 — Bird system agent interface for a-Interact."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
import warnings
from collections.abc import Iterable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load Auto Ontology's .env before importing any auto_ontology.* module: some
# read feature-flag env vars at import time via module-level constants, so
# this must run first or those flags silently fall back to defaults.
from auto_ontology_eval.env import load_env

load_env()

from auto_ontology.retrieval import interactive  # noqa: E402
from . import bird_interact_http as bird_http  # noqa: E402
from .budget import (  # noqa: E402
    ASK_KEEP,
    MAX_AGENT_STEPS,
    PHASE1_QUERY_FLOOR,
    TOOL_COSTS,
    Budget,
    MeteredConnector,
    install_budget_refusal_submits_current_sql,
)
from .known_issues import is_p1snap_collision  # noqa: E402
from . import schema_only  # noqa: E402
from .session import AdapterSession, get_session, put_session  # noqa: E402

# A query the budget refuses must reach the agent as a refusal, not as a SQL
# error to fix.
install_budget_refusal_submits_current_sql()

# ── Logging setup ─────────────────────────────────────────────────────────────
# Suppress noisy third-party warnings
warnings.filterwarnings("ignore", category=UserWarning, module="langchain")

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
# Our adapter logs at INFO; silence uvicorn access noise
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.getLogger("auto_ontology.retrieval.data_access").setLevel(logging.INFO)
logging.getLogger("auto_ontology.retrieval.text_to_sql").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
# ─────────────────────────────────────────────────────────────────────────────

_CONNECTORS: dict[str, list] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("BIRD_SCHEMA_ONLY") == "1":
        async with schema_only.client() as client:
            app.state.schema_model = client
            yield
        return

    from auto_ontology_eval.ingestion.ingest import database_name_for, create_connector

    # CONNECTION_STRINGS is the eval .env (BIRD Dev sqlite). BIRD-Interact
    # Postgres URLs are passed separately so that overlay does not drop them.
    connection_strings = [
        cs.strip()
        for key in ("CONNECTION_STRINGS", "BIRD_INTERACT_CONNECTION_STRINGS")
        for cs in os.environ.get(key, "").split(",")
        if cs.strip()
    ]
    bird_interact_strings = {
        cs.strip()
        for cs in os.environ.get("BIRD_INTERACT_CONNECTION_STRINGS", "").split(",")
        if cs.strip()
    }
    bird_interact_dbs: list[str] = []
    for cs in connection_strings:
        db_name = database_name_for(cs)
        try:
            _CONNECTORS[db_name] = [create_connector(cs)]
            if cs in bird_interact_strings:
                bird_interact_dbs.append(db_name)
        except Exception as e:
            logger.warning("[startup] failed connector for %s: %s", cs, e)

    # Only the BIRD-Interact databases have KB files to check.
    _check_kb_children(bird_interact_dbs)
    logger.info("[startup] ready — %d connectors loaded", len(_CONNECTORS))
    yield


app = FastAPI(title="BIRD-Interact Auto Ontology Adapter", lifespan=lifespan)


def _extract_initial_question(message: str) -> str:
    """Extract the user question from the orchestrator's "User Query:" message.

    Only a fallback: the question normally arrives as ``user_query`` in the
    init_session state.
    """
    match = re.search(r"User Query:\s*\n(.*?)(?:\n\n|$)", message, re.DOTALL)
    return match.group(1).strip() if match else ""


_FOLLOW_UP_EXECUTION_GUIDANCE = """\
Execution requirements:
- Treat the accepted Phase 1 SQL as authoritative for the prior result set, formulas, joins, filters, ranking, and tie behavior. Preserve every part the follow-up does not explicitly replace.
- Apply only the requested change. References such as "the same", "those", "top N", or "from that list" must use the Phase 1 result as the base relation before extending it.
- Return exactly the requested columns, in the requested order and grain, with no extra columns. Preserve requested rounding, scale, NULL handling, and sorting."""


def _with_follow_up_guidance(question: str) -> str:
    """Add deterministic guardrails for extending the accepted Phase 1 query."""
    question = question.strip()
    if not question:
        return question
    return f"{question}\n\n{_FOLLOW_UP_EXECUTION_GUIDANCE}"


_MAX_KG_CHILDREN = 5

# The only protocol this adapter speaks; the reference orchestrator sends it as
# the request's mode.
_MODE = "a-interact"

# The user simulator's reply when it has nothing to parse, a failed call included.
_USER_SIM_FALLBACK = "I'm not sure I understand your question."

# Root of the (symlinked) BIRD-Interact dataset checkout. children_knowledge is a
# dataset field the upstream db_environment /knowledge endpoint does not expose to
# agents (see KNOWLEDGE_VISIBLE_FIELDS in db_environment/server.py, which we leave
# untouched), so we read it straight from the local *_kb.jsonl files ourselves
# instead of asking upstream to relay it.
_ADK_DIR = Path(
    os.environ.get(
        "BIRD_INTERACT_ADK_DIR",
        str(
            Path(__file__).resolve().parents[2]
            / "third_party"
            / "BIRD-Interact"
            / "BIRD-Interact-ADK"
        ),
    )
)

_kb_children_cache: dict[str, dict[int, list[int]]] = {}
# The KB problem last logged per database ("missing" or "unreadable"), so a
# problem is logged when it starts rather than on every call.
_kb_warned: dict[str, str] = {}
# Databases already warned about having a KB file in both lite and full.
_kb_both_warned: set[str] = set()
_KB_DATASETS = ("bird-interact-lite", "bird-interact-full")


# db_name arrives in the /init_session request body and is interpolated into a
# filesystem path below, so it is constrained to the shape BIRD-Interact
# database names actually take. Anything else would let a caller walk out of
# _ADK_DIR (and poison the cache under a key no real database can produce).
_SAFE_DB_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def _load_kb_children(db_name: str) -> dict[int, list[int]]:
    """Read {db_name}_kb.jsonl directly and return {id: children_knowledge} for entries that declare it.

    This mirrors upstream's own kb.jsonl loading (db_environment/server.py
    _load_db_data) but only ever reads the field locally — it never depends on
    upstream relaying children_knowledge over the /knowledge HTTP endpoint.
    """
    return _read_kb_children(db_name)[1]


def _read_kb_children(db_name: str) -> tuple[str, dict[int, list[int]]]:
    """Return (status, children map) for one database.

    status is "read", "missing" (no KB file), "unreadable" or "rejected" (a
    name that fails _SAFE_DB_NAME). Anything but "read" comes with an empty
    map, never a partial one.
    """
    if not _SAFE_DB_NAME.match(db_name):
        # Empty is routine (a task whose state carries no db_name); anything
        # else non-conforming is worth surfacing.
        if db_name:
            logger.warning("[kb] refusing to load kb for unsafe db_name %r", db_name)
        return "rejected", {}
    if db_name in _kb_children_cache:
        return "read", _kb_children_cache[db_name]
    kb_paths = _kb_paths(db_name)
    if not kb_paths:
        _warn_kb_once(
            db_name,
            "missing",
            "[kb] no %s_kb.jsonl under %s/{%s}/%s, so this database gets no "
            "children_knowledge links (re-run the seeder, or check "
            "BIRD_INTERACT_ADK_DIR)",
            db_name,
            _ADK_DIR,
            ",".join(_KB_DATASETS),
            db_name,
        )
        return "missing", {}
    kb_path = kb_paths[0]
    if len(kb_paths) > 1 and db_name not in _kb_both_warned:
        _kb_both_warned.add(db_name)
        logger.warning(
            "[kb] %s has a KB file in both %s; reading %s",
            db_name,
            " and ".join(p.parents[1].name for p in kb_paths),
            kb_path,
        )
    result: dict[int, list[int]] = {}
    try:
        with open(kb_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError("a line is not a JSON object")
                children = entry.get("children_knowledge")
                if entry.get("id") is not None and isinstance(children, list):
                    if any(isinstance(c, (list, dict)) for c in children):
                        raise TypeError("children_knowledge holds a list or object")
                    result[entry["id"]] = children
    except (OSError, ValueError, TypeError, RecursionError) as e:
        # TypeError: an id that can't be a dict key, such as a list.
        _warn_kb_once(
            db_name,
            "unreadable",
            "[kb] failed to read %s (%s), so this database gets no "
            "children_knowledge links",
            kb_path,
            e,
        )
        return "unreadable", {}
    _kb_warned.pop(db_name, None)
    # Only a complete read is cached. A missing or unreadable file is looked
    # for again on the next call, so a fix made while the adapter runs is
    # picked up.
    _kb_children_cache[db_name] = result
    return "read", result


def _warn_kb_once(db_name: str, problem: str, msg: str, *args: object) -> None:
    """Log a KB problem when it starts for a database, not on every call."""
    if _kb_warned.get(db_name) != problem:
        _kb_warned[db_name] = problem
        logger.warning(msg, *args)


def _kb_paths(db_name: str) -> list[Path]:
    """Every ``<dataset>/<db_name>/<db_name>_kb.jsonl`` file under _ADK_DIR, lite first."""
    paths = (_ADK_DIR / d / db_name / f"{db_name}_kb.jsonl" for d in _KB_DATASETS)
    return [p for p in paths if _is_file(p)]


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # e.g. no permission to search a parent directory
        return False


def _check_kb_children(db_names: Iterable[str]) -> int:
    """Load the KB children map for each database and log one line on what loaded.

    Returns the number of children_knowledge links found. When
    BIRD_INTERACT_REQUIRE_KB_CHILDREN is 1 or true, raises RuntimeError if
    there are none, so the adapter refuses to start without them. Otherwise a
    problem with a KB file never stops startup.
    """
    names = sorted(set(db_names))
    by_status: dict[str, list[str]] = {
        "read": [],
        "missing": [],
        "unreadable": [],
        "rejected": [],
    }
    with_links = parents = links = 0
    for name in names:
        try:
            status, children = _read_kb_children(name)
        except Exception as e:  # a startup report must not stop startup
            logger.warning("[kb] failed to check %s: %s", name, e)
            status, children = "unreadable", {}
        by_status[status].append(name)
        db_links = sum(len(c) for c in children.values())
        if db_links:
            with_links += 1
            parents += sum(1 for c in children.values() if c)
            links += db_links
    logger.info(
        "[kb] startup: %d databases under %s: %d read, %d with children_knowledge "
        "links (%d parents, %d links); no KB file: %s; unreadable: %s; "
        "rejected names: %s",
        len(names),
        _ADK_DIR,
        len(by_status["read"]),
        with_links,
        parents,
        links,
        ", ".join(by_status["missing"]) or "none",
        ", ".join(by_status["unreadable"]) or "none",
        ", ".join(by_status["rejected"]) or "none",
    )
    required = os.environ.get("BIRD_INTERACT_REQUIRE_KB_CHILDREN", "")
    if links == 0 and required.strip().lower() in ("1", "true"):
        raise RuntimeError(
            f"no children_knowledge links loaded for {len(names)} BIRD-Interact "
            "database(s) (from BIRD_INTERACT_CONNECTION_STRINGS) "
            f"under {_ADK_DIR}; unset BIRD_INTERACT_REQUIRE_KB_CHILDREN to start "
            "without them"
        )
    return links


def _format_external_kb(
    raw_json: str, db_name: str = ""
) -> tuple[str, dict[str, list[str]]]:
    """Parse Bird's knowledge JSON array into a formatted bullet list and a children map.

    Returns (formatted_kb, children_map) where children_map maps each parent entry
    name to the full formatted texts of its declared children_knowledge entries.
    """
    try:
        items = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return "", {}
    if not items:
        return "", {}

    id_to_name: dict[int, str] = {}
    id_to_text: dict[int, str] = {}
    for item in items:
        item_id = item.get("id")
        name = item.get("knowledge", "")
        desc = item.get("description", "")
        defn = item.get("definition", "")
        parts = [f"- {name}"] if name else []
        if desc:
            parts.append(f"  Description: {desc}")
        if defn:
            parts.append(f"  Definition: {defn}")
        if parts and item_id is not None:
            id_to_name[item_id] = name
            id_to_text[item_id] = "\n".join(parts)

    formatted_kb = "\n".join(id_to_text.values())

    kb_children = _load_kb_children(db_name) if db_name else {}
    children_map: dict[str, list[str]] = {}
    for item in items:
        item_id = item.get("id")
        name = item.get("knowledge", "")
        raw_children = kb_children.get(item_id, -1)
        if not name or raw_children == -1 or not isinstance(raw_children, list):
            continue
        child_texts = [
            id_to_text[cid]
            for cid in raw_children[:_MAX_KG_CHILDREN]
            if cid in id_to_text
        ]
        if child_texts:
            children_map[name] = child_texts

    return formatted_kb, children_map


# ── Request models ────────────────────────────────────────────────────────────


class InitSessionRequest(BaseModel):
    task_id: str
    mode: str = _MODE
    state: Dict[str, Any] = {}
    reset: bool = True


class RunSessionRequest(BaseModel):
    task_id: str
    mode: str = _MODE
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────


def _raise_on_p1snap_collision(turn: int, msg: str) -> None:
    # This ADK crash signature (see known_issues.py) should be
    # unreachable: scripts/bird_interact/start_bird_services.sh mandatorily patches
    # ADK's create_task_db() before ADK's services ever start, so a
    # run reaching here has an unpatched/bypassed ADK setup — a setup
    # bug worth stopping the run for, not a score to silently correct.
    if not is_p1snap_collision(msg):
        return
    logger.error(
        "[turn %d] ADK p1snap name-collision signature seen despite "
        "the mandatory patch (see known_issues.py) — ADK services were "
        "likely started without scripts/bird_interact/start_bird_services.sh, or the "
        "patch stopped applying after an ADK update.",
        turn,
    )
    raise HTTPException(
        status_code=500,
        detail=(
            "ADK p1snap name-collision bug detected; this should be "
            "impossible with the patch applied — see known_issues.py"
        ),
    )


def _record_query(sess: AdapterSession, sql: str, charged: bool) -> None:
    """Log one of Auto Ontology's own queries in the a-Interact trajectory."""
    budget = sess.budget
    assert budget is not None
    sess.tool_trajectory.append(
        {
            "tool": "execute_sql",
            "phase": sess.phase,
            "input": {"sql": sql[:2000]},
            "charged": charged,
            "budget_after": budget.remaining,
        }
    )


def _exec_error(submit_message: str) -> str | None:
    if "[exec_err_flg]" in submit_message:
        return submit_message.split("[exec_err_flg]", 1)[-1].strip()
    return None


async def _run_schema_only_session(
    sess: AdapterSession, req: RunSessionRequest
) -> dict:
    """Run a whole schema-only a-Interact task in one call.

    The control sees only the ADK schema, the question and public grader
    feedback, under the same grader, simulator and budget ledger as Auto
    Ontology. Phase 1, its debug retries, the user simulator's phase
    transition, then the follow-up and its retries all happen here. The
    bird-coin budget, not a fixed retry count, decides how many submissions
    each phase gets. Phase 1 asks leave 4 coins for a submission, and phase 2
    has no floor. A submission that spends the wallet to zero ends the task.
    """
    if sess._seen_first_run_session:
        raise HTTPException(
            status_code=400,
            detail=f"a-Interact task_id={req.task_id!r} already ran — "
            "it takes a single run_session call.",
        )
    sess._seen_first_run_session = True
    budget = sess.budget
    policy = sess.schema_only
    assert budget is not None and policy is not None
    if not policy.question:
        policy.question = sess.bird_state.get(
            "user_query"
        ) or _extract_initial_question(req.message)

    debug_error: str | None = None
    sess.phase = 1
    submitted_this_phase: set[str] = set()
    phase_secs: dict[int, float] = {}
    t_phase = t_start = time.time()
    stop_reason = "max_agent_steps"

    for turn in range(1, MAX_AGENT_STEPS + 1):
        asks_left = (
            0
            if sess.phase1_completed or sess.clarify_blocked
            else budget.affordable_asks(PHASE1_QUERY_FLOOR)
        )
        t0 = time.time()
        tool, text = await policy.decide(
            app.state.schema_model, sess, asks_left, debug_error
        )
        elapsed = time.time() - t0

        if tool == "ask_user":
            if not budget.charge("ask_user", reserve=PHASE1_QUERY_FLOOR):
                stop_reason = "ask_unaffordable"
                logger.error("[turn %d] ask_user unaffordable — ending task", turn)
                break
            logger.info(
                "[turn %d | %.1fs | P%d | budget %.1f] ASK: %s",
                turn,
                elapsed,
                sess.phase,
                budget.remaining,
                text,
            )
            try:
                answer = await bird_http.ask_user(req.task_id, text)
            except Exception as e:
                logger.error("[turn %d] ask_user failed: %r", turn, e)
                raise HTTPException(
                    status_code=502, detail=f"ask_user error: {type(e).__name__}: {e}"
                )
            logger.info("  └─ user answer: %s", answer)
            # user_simulator/server.py returns this exact string when the
            # response generator has nothing to parse, including a failed call.
            if answer.strip() == _USER_SIM_FALLBACK:
                sess.clarify_blocked = True
                logger.warning(
                    "[turn %d] user simulator returned its failure fallback; "
                    "no further asks",
                    turn,
                )
            sess.dialogue_history.append({"role": "agent", "content": text})
            sess.dialogue_history.append({"role": "user", "content": answer})
            sess.tool_trajectory.append(
                {
                    "tool": "ask_user",
                    "phase": sess.phase,
                    "input": {"question": text},
                    "output": {"answer": answer},
                    "budget_after": budget.remaining,
                }
            )
            continue

        sql = text.strip()
        if not sql:
            stop_reason = "empty_sql"
            logger.error(
                "[turn %d] P%d generated no SQL; refusing an empty paid submit",
                turn,
                sess.phase,
            )
            break
        if sql in submitted_this_phase:
            # The grader is deterministic, so a resubmission can only fail again.
            stop_reason = "repeated_sql"
            logger.info(
                "[turn %d] P%d debug produced an already-failed SQL", turn, sess.phase
            )
            break
        submitted_this_phase.add(sql)
        budget.charge("submit_sql")
        logger.info(
            "[turn %d | %.1fs | P%d | budget %.1f] SUBMIT:\n%s",
            turn,
            elapsed,
            sess.phase,
            budget.remaining,
            sql,
        )
        try:
            result = await bird_http.submit_sql(req.task_id, sql)
        except Exception as e:
            logger.error("[turn %d] submit_sql failed: %s", turn, e)
            raise HTTPException(status_code=502, detail=f"submit_sql error: {e}")
        msg = result.get("message", "")
        logger.info("  └─ %s", msg)
        _raise_on_p1snap_collision(turn, msg)

        sess._last_submit_raw = msg
        sess.total_reward += float(result.get("reward") or 0.0)
        sess.tool_trajectory.append(
            {
                "tool": "submit_sql",
                "phase": sess.phase,
                "input": {"sql": sql},
                "output": result,
                "budget_after": budget.remaining,
            }
        )

        phase_completed = result.get("phase_completed")
        if phase_completed is not None:
            phase_secs[sess.phase] = time.time() - t_phase
            t_phase = time.time()
        if phase_completed == 1:
            sess.phase1_completed = True
            if not result.get("has_follow_up"):
                sess.task_done = True
                stop_reason = "done"
                break
            await bird_http.phase_transition(req.task_id)
            sess.phase = 2
            submitted_this_phase = set()
            policy.follow_up = result.get("follow_up_query", "")
            debug_error = None
        elif phase_completed == 2:
            sess.phase2_completed = True
            sess.task_done = True
            stop_reason = "done"
            break
        else:
            debug_error = _exec_error(msg)

        if budget.exhausted:
            stop_reason = "budget_exhausted"
            break

    if sess.phase not in phase_secs:
        phase_secs[sess.phase] = time.time() - t_phase
    return _ainteract_response(sess, req, stop_reason, phase_secs, t_start)


def _coins_by_tool(sess: AdapterSession) -> dict[str, float]:
    """Include only the resources actually purchased at session start."""
    coins = {tool: TOOL_COSTS[tool] for tool in _initial_tools(sess.agent)}
    for entry in sess.tool_trajectory:
        tool = entry.get("tool")
        if tool in TOOL_COSTS and entry.get("charged", True):
            coins[tool] = coins.get(tool, 0.0) + TOOL_COSTS[tool]
    return coins


def _ainteract_response(
    sess: AdapterSession,
    req: RunSessionRequest,
    stop_reason: str,
    phase_secs: dict[int, float],
    t_start: float,
) -> dict:
    budget = sess.budget
    assert budget is not None
    logger.info(
        "[done] %s | %s P1=%s P2=%s reward=%.2f budget=%.1f/%.1f stop=%s (%.1fs)",
        req.task_id,
        sess.agent,
        sess.phase1_completed,
        sess.phase2_completed,
        sess.total_reward,
        budget.remaining,
        budget.initial,
        stop_reason,
        time.time() - t_start,
    )

    out_state = {
        **sess.bird_state,
        "phase1_completed": sess.phase1_completed,
        "phase2_completed": sess.phase2_completed,
        "total_reward": sess.total_reward,
        "budget_remaining": budget.remaining,
        "initial_budget": budget.initial,
        "dialogue_history": sess.dialogue_history,
        "tool_trajectory": sess.tool_trajectory,
        "_last_submit_raw": sess._last_submit_raw,
        "task_done": sess.task_done,
        "stop_reason": stop_reason,
        "adk_events": [],
        "timing_phase1_secs": phase_secs.get(1),
        "timing_phase2_secs": phase_secs.get(2),
        "bird_agent": sess.agent,
        "coins_by_tool": _coins_by_tool(sess),
        **sess.agent_stats,
    }
    return {
        "task_id": req.task_id,
        "mode": req.mode,
        "session_id": sess.session_id,
        "state": out_state,
        "response": f"Task ended: {stop_reason}",
        "adk_available": True,
    }


async def _run_unified_session(sess: AdapterSession, req: RunSessionRequest) -> dict:
    """Run a whole a-Interact task as one budget-aware Auto Ontology episode.

    The episode decides what to look up, whether to ask, and when to submit,
    reading the balance after every tool call. This adapter only charges the
    reference prices, relays asks and submissions to the ADK services, and runs
    the phase transition when phase 1 passes. The episode runs in a worker
    thread; its hooks call back into this event loop for the ADK's HTTP calls.
    """
    if sess._seen_first_run_session:
        raise HTTPException(
            status_code=400,
            detail=f"a-Interact task_id={req.task_id!r} already ran — "
            "it takes a single run_session call.",
        )
    sess._seen_first_run_session = True
    budget = sess.budget
    assert budget is not None
    outcome_for = interactive.SubmitOutcome
    status = interactive.SubmitStatus
    loop = asyncio.get_running_loop()
    question = sess.bird_state.get("user_query") or _extract_initial_question(
        req.message
    )
    sess.phase = 1
    phase_secs: dict[int, float] = {}
    t_start = time.time()
    clock = {"phase": t_start}
    stop: dict[str, Any] = {"reason": None, "error": None}

    def call(coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def end_phase() -> None:
        phase_secs[sess.phase] = time.time() - clock["phase"]
        clock["phase"] = time.time()

    def ask_user(question_text: str) -> str:
        if not budget.charge("ask_user", reserve=ASK_KEEP):
            return "Not asked: the budget cannot pay for it and still submit twice."
        try:
            answer = call(bird_http.ask_user(req.task_id, question_text))
        except Exception as e:  # noqa: BLE001 — the episode answers without it
            logger.error("ask_user failed: %r", e)
            sess.clarify_blocked = True
            answer = _USER_SIM_FALLBACK
        if answer.strip() == _USER_SIM_FALLBACK:
            sess.clarify_blocked = True
        logger.info(
            "[P%d | budget %.1f] ASK: %s\n  └─ %s",
            sess.phase,
            budget.remaining,
            question_text,
            answer,
        )
        sess.dialogue_history.append({"role": "agent", "content": question_text})
        sess.dialogue_history.append({"role": "user", "content": answer})
        sess.tool_trajectory.append(
            {
                "tool": "ask_user",
                "phase": sess.phase,
                "input": {"question": question_text},
                "output": {"answer": answer},
                "budget_after": budget.remaining,
            }
        )
        return answer

    def submit_sql(sql: str) -> Any:
        if budget.exhausted:
            stop["reason"] = "budget_exhausted"
            return outcome_for(status.UNAFFORDABLE, "No coins left to submit.")
        budget.charge("submit_sql")
        try:
            result = call(bird_http.submit_sql(req.task_id, sql))
        except Exception as e:  # noqa: BLE001 — re-raised once the episode ends
            logger.error("submit_sql failed: %s", e)
            stop["error"] = f"submit_sql error: {e}"
            return outcome_for(status.UNAFFORDABLE, "The grader is unavailable.")
        msg = result.get("message", "")
        logger.info(
            "[P%d | budget %.1f] SUBMIT:\n%s\n  └─ %s",
            sess.phase,
            budget.remaining,
            sql,
            msg,
        )
        try:
            _raise_on_p1snap_collision(0, msg)
        except HTTPException as e:
            stop["error"] = e.detail
            return outcome_for(status.UNAFFORDABLE, "The grader failed.")
        sess._last_submit_raw = msg
        sess.total_reward += float(result.get("reward") or 0.0)
        sess.tool_trajectory.append(
            {
                "tool": "submit_sql",
                "phase": sess.phase,
                "input": {"sql": sql},
                "output": result,
                "budget_after": budget.remaining,
            }
        )
        phase_completed = result.get("phase_completed")
        if phase_completed == 2 or (
            phase_completed == 1 and not result.get("has_follow_up")
        ):
            end_phase()
            sess.phase1_completed = True
            sess.phase2_completed = phase_completed == 2
            sess.task_done = True
            stop["reason"] = "done"
            return outcome_for(status.PASSED, msg)
        if phase_completed == 1:
            end_phase()
            sess.phase1_completed = True
            try:
                call(bird_http.phase_transition(req.task_id))
            except Exception as e:  # noqa: BLE001 — re-raised once the episode ends
                stop["error"] = f"phase_transition error: {e}"
                return outcome_for(status.UNAFFORDABLE, "The follow-up is unavailable.")
            sess.phase = 2
            if budget.exhausted:
                stop["reason"] = "budget_exhausted"
                return outcome_for(status.UNAFFORDABLE, msg)
            follow_up = _with_follow_up_guidance(result.get("follow_up_query", ""))
            return outcome_for(status.PHASE1_PASSED, msg, follow_up)
        if budget.exhausted:
            stop["reason"] = "budget_exhausted"
            return outcome_for(status.UNAFFORDABLE, msg)
        return outcome_for(status.FAILED, msg or "Your SQL is not correct.")

    task = interactive.InteractiveTask(
        task_id=req.task_id,
        db_name=sess.db_name,
        question=question,
        connectors=list(sess.query_connectors),
        knowledge=sess.knowledge,
        max_tool_calls=MAX_AGENT_STEPS,
    )

    def can_ask() -> bool:
        return not sess.clarify_blocked and budget.can_afford("ask_user", keep=ASK_KEEP)

    def first_submit_held() -> bool:
        """Whether this phase's first submission still waits for a question."""
        submitted = any(
            t["tool"] == "submit_sql" and t["phase"] == sess.phase
            for t in sess.tool_trajectory
        )
        return not submitted and can_ask()

    hooks = interactive.InteractiveHooks(
        ask_user=ask_user,
        submit_sql=submit_sql,
        cost_status=lambda: budget.status_line(sess.phase, first_submit_held()),
        can_ask=can_ask,
        can_run_queries=lambda: budget.can_afford(
            "execute_sql", keep=TOOL_COSTS["submit_sql"]
        ),
        submit_refusal=lambda: (
            budget.first_submit_refusal() if first_submit_held() else None
        ),
    )
    logger.info(
        "[unified] %s | budget %.1f | %s", req.task_id, budget.remaining, question
    )
    result = await asyncio.to_thread(interactive.run_interactive_task, task, hooks)
    if stop["error"]:
        raise HTTPException(status_code=502, detail=stop["error"])
    if sess.phase not in phase_secs:
        end_phase()
    stop_reason = stop["reason"] or (
        "budget_exhausted" if budget.exhausted else f"agent_{result.reason}"
    )
    sess.agent_stats = {
        "agent_end_reason": result.reason,
        "agent_tool_calls": result.tool_calls,
        "agent_asks": result.asks,
        "agent_lookups": result.lookups,
        "agent_lookups_before_first_ask": result.lookups_before_first_ask,
        "agent_submitted": result.submitted,
        "agent_trajectory": result.trajectory,
    }
    return _ainteract_response(sess, req, stop_reason, phase_secs, t_start)


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "system_agent", "adk_available": True}


def _initial_tools(agent: str) -> tuple[str, ...]:
    if agent == "schema_only":
        return ("get_schema",)
    return ("get_schema", "get_all_column_meanings", "get_all_knowledge_definitions")


@app.post("/init_session")
async def init_session(req: InitSessionRequest):
    if req.mode != _MODE:
        raise HTTPException(
            status_code=400,
            detail=f"mode={req.mode!r}; this adapter only runs {_MODE!r}.",
        )
    db_name = req.state.get("db_name", "")
    control = os.getenv("BIRD_SCHEMA_ONLY") == "1"
    agent = "schema_only" if control else "unified"
    # Buy the resources each arm starts with. Auto Ontology's catalog already
    # contains the column meanings.
    budget = Budget.start(float(req.state.get("initial_budget", 0.0)))
    for tool in _initial_tools(agent):
        budget.charge(tool)
    try:
        if control:
            db_schema = await bird_http.get_schema(req.task_id)
        else:
            raw_kb = await bird_http.get_all_knowledge(req.task_id)
    except Exception as e:
        raise HTTPException(
            status_code=502, detail=f"db_env error: {type(e).__name__}: {e}"
        )
    session_id = uuid.uuid4().hex

    sess = AdapterSession(
        task_id=req.task_id,
        mode=req.mode,
        session_id=session_id,
        bird_state=req.state,
        budget=budget,
        agent=agent,
        db_name=db_name,
    )
    response = {
        "task_id": req.task_id,
        "mode": req.mode,
        "session_id": session_id,
        "adk_available": True,
    }
    if control:
        if not db_schema.strip():
            raise HTTPException(status_code=502, detail="Missing BIRD schema")
        sess.schema_only = schema_only.SchemaOnly(
            db_schema, req.state.get("user_query", "")
        )
        put_session(sess)
        return response

    external_kb, external_kb_children_map = _format_external_kb(raw_kb, db_name)
    connectors = _CONNECTORS.get(db_name, [])
    if not connectors:
        logger.warning("[session] no connector for db=%r", db_name)
    sess.query_connectors = [
        MeteredConnector(c, budget, partial(_record_query, sess)) for c in connectors
    ]

    # Its prompt says retrieve is free; the row counts beside similar tables
    # would be charged as queries.
    os.environ.setdefault("TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS", "0")
    # A clipped column meaning (e.g. a JSONB field list) can leave the model
    # asking the user, at 2 coins, what the catalog already says.
    os.environ["TEXT_TO_SQL_REACT_CLIP_CATALOG"] = "false"
    sess.knowledge = interactive.SessionKnowledge.from_formatted(
        external_kb, external_kb_children_map
    )
    put_session(sess)
    logger.info(
        "[session] %s | init unified db=%s budget=%.1f/%.1f",
        req.task_id,
        db_name,
        budget.remaining,
        budget.initial,
    )
    return response


@app.post("/run_session")
async def run_session(req: RunSessionRequest):
    try:
        sess = get_session(req.task_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"No session for task_id={req.task_id!r}. Call /init_session first.",
        )
    if sess.schema_only is not None:
        return await _run_schema_only_session(sess, req)
    return await _run_unified_session(sess, req)
