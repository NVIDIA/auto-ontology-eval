"""FastAPI service on port 6000 — Bird system agent interface for c-Interact and a-Interact."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load Auto Ontology's .env before importing any auto_ontology.* module — several
# (e.g. auto_ontology.retrieval.interactive.entity_resolution) read feature-flag env
# vars (INTERACTIVE, DB_PROBE_*, BIRD_INTERACT, ...) at import time via
# module-level constants, so this must run first or those flags silently
# fall back to defaults. Every other Auto Ontology entrypoint
# (auto_ontology/server/__main__.py,
# ingestion_service, semantic, alembic) already does this; this adapter is
# the one process that runs auto_ontology.retrieval code without it, so Auto Ontology/.env was
# previously never read here.
#
# BIRD_INTERACT itself is this repo's own master flag (auto_ontology_eval.env),
# not Auto Ontology's — Auto Ontology just provides the flags it cascades onto.
from auto_ontology_eval.env import load_env

load_env()

from auto_ontology.retrieval.interactive import (  # noqa: E402
    AskUserAction,
    SubmitSQLAction,
    TurnType,
    create_session as auto_ontology_create_session,
    step as auto_ontology_step,
    apply_user_answer as auto_ontology_apply_user_answer,
    apply_submit_result as auto_ontology_apply_submit_result,
)
from . import bird_interact_http as bird_http  # noqa: E402
from .budget import (  # noqa: E402
    MAX_AGENT_STEPS,
    PHASE1_QUERY_FLOOR,
    Budget,
    MeteredConnector,
    install_budget_refusal_submits_current_sql,
)
from .known_issues import is_p1snap_collision  # noqa: E402
from .schema import install_compact_schema_parser  # noqa: E402
from .session import AdapterSession, get_session, put_session  # noqa: E402

# A refused phase-1 query has to escape SQL execution, or the generator
# rewrites it until the call times out.
install_budget_refusal_submits_current_sql()
# Some official Full schema files quote SQL keywords (for example
# ``"CREATE" TABLE``), which Auto Ontology's default compactor does not parse.
install_compact_schema_parser()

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
logging.getLogger("auto_ontology.retrieval.interactive.clarify").setLevel(logging.DEBUG)
logging.getLogger("auto_ontology.retrieval.interactive.kb_coverage").setLevel(
    logging.DEBUG
)
logging.getLogger("auto_ontology.retrieval.interactive.entity_resolution").setLevel(
    logging.DEBUG
)
logging.getLogger("auto_ontology.retrieval.interactive.completeness").setLevel(
    logging.DEBUG
)
logging.getLogger("auto_ontology.retrieval.interactive.coordinator").setLevel(
    logging.INFO
)
logging.getLogger("auto_ontology.retrieval.data_access").setLevel(logging.INFO)
logging.getLogger("auto_ontology.retrieval.text_to_sql").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
# ─────────────────────────────────────────────────────────────────────────────

_DATA_RETRIEVER = None
_SEMANTIC_RETRIEVER = None
_CONNECTORS: dict[str, list] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _DATA_RETRIEVER, _SEMANTIC_RETRIEVER, _CONNECTORS
    from auto_ontology.utils import (
        get_data_objects_retriever,
        get_semantic_objects_retriever,
    )
    from auto_ontology_eval.ingestion.ingest import database_name_for, create_connector

    logger.info("[startup] loading retrievers...")
    _DATA_RETRIEVER = get_data_objects_retriever()
    _SEMANTIC_RETRIEVER = get_semantic_objects_retriever()

    # CONNECTION_STRINGS is the eval .env (BIRD Dev sqlite). BIRD-Interact
    # Postgres URLs are passed separately so that overlay does not drop them.
    connection_strings = [
        cs.strip()
        for key in ("CONNECTION_STRINGS", "BIRD_INTERACT_CONNECTION_STRINGS")
        for cs in os.environ.get(key, "").split(",")
        if cs.strip()
    ]
    for cs in connection_strings:
        db_name = database_name_for(cs)
        try:
            _CONNECTORS[db_name] = [create_connector(cs)]
        except Exception as e:
            logger.warning("[startup] failed connector for %s: %s", cs, e)

    logger.info("[startup] ready — %d connectors loaded", len(_CONNECTORS))
    yield


app = FastAPI(title="BIRD-Interact Auto Ontology Adapter", lifespan=lifespan)


# ── c-interact message-text extraction ──────────────────────────────────────
# These parse the two pieces of question text the c-interact orchestrator
# only ever sends embedded in free text (orchestrator/cinteract.py in the
# reference ADK: line 136 for the initial "User Query:" message, line ~157
# for the Phase 2 follow-up message) — there is no structured field for
# either at the point they're needed, so this is the earliest point in the
# adapter (not Auto Ontology) they can be pulled out once and threaded through.


def _extract_initial_question(message: str) -> str:
    """Extract the user question from the Phase 1 orchestrator message."""
    match = re.search(r"User Query:\s*\n(.*?)(?:\n\n|$)", message, re.DOTALL)
    return match.group(1).strip() if match else ""


def _extract_followup_question(message: str) -> str:
    """Extract the follow-up question from the Phase 2 orchestrator message."""
    match = re.search(
        r"follow-up question:\s*\n\n(.*?)(?:\n\nGenerate|$)", message, re.DOTALL
    )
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

# Slack allowed on top of a task's max_turn before /run_session stops looping.
# Wide enough that only a genuinely stuck coordinator trips it.
_TURN_CAP_MARGIN = 5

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


def _semantic_probe_options() -> dict[str, bool]:
    """Opt-in clarify reads of the semantic layer, which cost no coins.

    SEMANTIC_PROBE shows the clarify decision what Auto Ontology
    defines for the question's terms and how their tables join. Nothing is
    passed while it is off, so an Auto Ontology pin without the option still runs.
    """
    flag = os.environ.get("SEMANTIC_PROBE", "").strip().lower()
    if flag not in ("1", "true", "yes"):
        return {}
    return {"semantic_probe": True}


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
    if not _SAFE_DB_NAME.match(db_name):
        # Empty is routine (a task whose state carries no db_name); anything
        # else non-conforming is worth surfacing.
        if db_name:
            logger.warning("[kb] refusing to load kb for unsafe db_name %r", db_name)
        return {}
    if db_name in _kb_children_cache:
        return _kb_children_cache[db_name]
    result: dict[int, list[int]] = {}
    for dataset in ("bird-interact-lite", "bird-interact-full"):
        kb_path = _ADK_DIR / dataset / db_name / f"{db_name}_kb.jsonl"
        if not kb_path.exists():
            continue
        try:
            with open(kb_path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    children = entry.get("children_knowledge")
                    if entry.get("id") is not None and isinstance(children, list):
                        result[entry["id"]] = children
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("[kb] failed to read %s: %s", kb_path, e)
        break
    _kb_children_cache[db_name] = result
    return result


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
    mode: str = "c-interact"
    state: Dict[str, Any] = {}
    reset: bool = True


class RunSessionRequest(BaseModel):
    task_id: str
    mode: str = "c-interact"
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


def _entity_fields(sess: AdapterSession) -> dict[str, list]:
    auto_ontology = sess.auto_ontology_session
    return {
        "unresolved_entities_end": list(
            getattr(auto_ontology, "persistent_unresolved", [])
        ),
        "resolved_entities": list(getattr(auto_ontology, "resolved_persistent", set())),
        "initial_extracted_entities": list(
            getattr(auto_ontology, "initial_extracted_entities", [])
        ),
        "extracted_entities": list(
            getattr(auto_ontology, "path_state", {}).get("entities") or []
        ),
    }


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


async def _run_ainteract_session(sess: AdapterSession, req: RunSessionRequest) -> dict:
    """Run a whole a-Interact task in one call, as the reference orchestrator expects.

    The orchestrator sends one message and reads back the final state, so the
    phase sequencing c-Interact's orchestrator does over several calls happens
    here instead: Phase 1, its debug retries, the user simulator's phase
    transition, then the follow-up and its retries. The bird-coin budget, not a
    fixed retry count, decides how many submissions each phase gets. Phase 1
    queries and asks leave 4 coins in the same wallet. A submission can spend
    those coins, and phase 2 has no floor. A submission that spends the wallet
    to zero still ends the task.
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
    auto_ontology = sess.auto_ontology_session

    turn_type = TurnType.INITIAL
    initial_question = sess.bird_state.get("user_query") or _extract_initial_question(
        req.message
    )
    debug_error: str | None = None
    follow_up_question: str | None = None
    sess.phase = 1
    submitted_this_phase: set[str] = set()
    phase_secs: dict[int, float] = {}
    t_phase = t_start = time.time()
    stop_reason = "max_agent_steps"

    for turn in range(1, MAX_AGENT_STEPS + 1):
        if sess.phase == 1:
            # Auto Ontology asks while its history is under max_clarify_turns.
            # The count is what the reference budget can still pay: each ask
            # must leave one submission. A failed user simulator stops that,
            # because every further ask would be the same empty fallback.
            asks_left = (
                0
                if sess.clarify_blocked
                else budget.affordable_asks(PHASE1_QUERY_FLOOR)
            )
            auto_ontology.max_clarify_turns = (
                len(auto_ontology.clarify_history) + asks_left
            )
        t0 = time.time()
        action = await asyncio.to_thread(
            auto_ontology_step,
            auto_ontology,
            turn_type=turn_type,
            debug_error=debug_error,
            initial_question=initial_question,
            follow_up_question=follow_up_question,
        )
        elapsed = time.time() - t0
        if isinstance(action, AskUserAction) and sess.clarify_blocked:
            logger.warning(
                "[turn %d] ask suppressed after the user simulator failed", turn
            )
            auto_ontology.max_clarify_turns = len(auto_ontology.clarify_history)
            action = await asyncio.to_thread(
                auto_ontology_step,
                auto_ontology,
                turn_type=turn_type,
                debug_error=debug_error,
                initial_question=initial_question,
                follow_up_question=follow_up_question,
            )
            if isinstance(action, AskUserAction):
                stop_reason = "user_sim_failed"
                logger.error(
                    "[turn %d] user simulator failed and the agent is still asking",
                    turn,
                )
                break

        if isinstance(action, AskUserAction):
            ask_reserve = PHASE1_QUERY_FLOOR if sess.phase == 1 else 0.0
            if not budget.charge("ask_user", reserve=ask_reserve):
                # Only Auto Ontology's opening output-type question ignores
                # max_clarify_turns, and the opening budget always covers it.
                stop_reason = "ask_unaffordable"
                logger.error("[turn %d] ask_user unaffordable — ending task", turn)
                break
            logger.info(
                "[turn %d | %.1fs | P%d | budget %.1f] ASK: %s",
                turn,
                elapsed,
                sess.phase,
                budget.remaining,
                action.question,
            )
            try:
                answer = await bird_http.ask_user(req.task_id, action.question)
            except Exception as e:
                logger.error("[turn %d] ask_user failed: %r", turn, e)
                raise HTTPException(
                    status_code=502, detail=f"ask_user error: {type(e).__name__}: {e}"
                )
            logger.info("  └─ user answer: %s", answer)
            # user_simulator/server.py returns this exact string when the
            # response generator has nothing to parse, including a failed call.
            if answer.strip() == "I'm not sure I understand your question.":
                sess.clarify_blocked = True
                logger.warning(
                    "[turn %d] user simulator returned its failure fallback; "
                    "no further asks",
                    turn,
                )
            sess.dialogue_history.append({"role": "agent", "content": action.question})
            sess.dialogue_history.append({"role": "user", "content": answer})
            sess.tool_trajectory.append(
                {
                    "tool": "ask_user",
                    "phase": sess.phase,
                    "input": {"question": action.question},
                    "output": {"answer": answer},
                    "budget_after": budget.remaining,
                }
            )
            await asyncio.to_thread(
                auto_ontology_apply_user_answer, auto_ontology, answer
            )
            continue

        if not isinstance(action, SubmitSQLAction):
            stop_reason = f"unexpected_action:{type(action).__name__}"
            logger.warning("[turn %d] unexpected action %s — aborting", turn, action)
            break

        if not action.sql.strip():
            recovered_sql = str(
                getattr(auto_ontology, "path_state", {}).get("sql_code") or ""
            ).strip()
            if not recovered_sql:
                stop_reason = "empty_sql"
                logger.error(
                    "[turn %d] P%d generated no SQL; refusing an empty paid submit",
                    turn,
                    sess.phase,
                )
                break
            logger.warning(
                "[turn %d] P%d action SQL was empty; using the last generated SQL",
                turn,
                sess.phase,
            )
            action = SubmitSQLAction(recovered_sql)

        if action.sql in submitted_this_phase:
            # The grader is deterministic, so a resubmission can only fail again.
            stop_reason = "repeated_sql"
            logger.info(
                "[turn %d] P%d debug produced an already-failed SQL", turn, sess.phase
            )
            break
        submitted_this_phase.add(action.sql)
        budget.charge("submit_sql")
        logger.info(
            "[turn %d | %.1fs | P%d | budget %.1f] SUBMIT:\n%s",
            turn,
            elapsed,
            sess.phase,
            budget.remaining,
            action.sql,
        )
        try:
            result = await bird_http.submit_sql(req.task_id, action.sql)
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
                "input": {"sql": action.sql},
                "output": result,
                "budget_after": budget.remaining,
            }
        )
        auto_ontology_apply_submit_result(auto_ontology, result)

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
            for conn in sess.query_connectors:
                conn.reserve = 0.0
            sess.phase = 2
            submitted_this_phase = set()
            turn_type = TurnType.FOLLOW_UP
            follow_up_question = _with_follow_up_guidance(
                result.get("follow_up_query", "")
            )
            debug_error = None
        elif phase_completed == 2:
            sess.phase2_completed = True
            sess.task_done = True
            stop_reason = "done"
            break
        else:
            turn_type = TurnType.DEBUG
            debug_error = _exec_error(msg)
            # Phase 2 pays nothing unless phase 1 passes, so a failed phase-1
            # submission frees the held coins for the retry.
            for conn in sess.query_connectors:
                conn.reserve = 0.0

        if budget.exhausted:
            stop_reason = "budget_exhausted"
            break

    if sess.phase not in phase_secs:
        phase_secs[sess.phase] = time.time() - t_phase
    logger.info(
        "[done] %s | P1=%s P2=%s reward=%.2f budget=%.1f/%.1f stop=%s (%.1fs)",
        req.task_id,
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
        **_entity_fields(sess),
    }
    return {
        "task_id": req.task_id,
        "mode": req.mode,
        "session_id": sess.session_id,
        "state": out_state,
        "response": f"Task ended: {stop_reason}",
        "adk_available": True,
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "system_agent", "adk_available": True}


@app.post("/init_session")
async def init_session(req: InitSessionRequest):
    db_name = req.state.get("db_name", "")
    budget: Budget | None = None
    if req.mode == "a-interact":
        # a-Interact hands the agent no schema or KB — only a bird-coin
        # budget. Buy both up front, at the reference tool prices, so Auto
        # Ontology starts from the same context c-Interact gives it for free.
        # The column meanings are paid for too but not fetched: the catalog
        # Auto Ontology retrieves from was seeded with them.
        budget = Budget.start(float(req.state.get("initial_budget", 0.0)))
        budget.charge("get_schema")
        budget.charge("get_all_column_meanings")
        budget.charge("get_all_knowledge_definitions")
        try:
            db_schema = await bird_http.get_schema(req.task_id)
            raw_kb = await bird_http.get_all_knowledge(req.task_id)
        except Exception as e:
            raise HTTPException(
                status_code=502, detail=f"db_env error: {type(e).__name__}: {e}"
            )
        max_turn = budget.affordable_asks(PHASE1_QUERY_FLOOR)
    else:
        db_schema = req.state.get("db_schema", "")
        raw_kb = req.state.get("external_kb", "[]")
        max_turn = int(req.state.get("max_turn", 5))
    external_kb, external_kb_children_map = _format_external_kb(raw_kb, db_name)
    session_id = uuid.uuid4().hex

    connectors = _CONNECTORS.get(db_name, [])
    if not connectors:
        logger.warning("[session] no connector for db=%r", db_name)

    sess = AdapterSession(
        task_id=req.task_id,
        mode=req.mode,
        session_id=session_id,
        bird_state=req.state,
        max_turn=max_turn,
        budget=budget,
    )
    if budget is not None:
        connectors = [
            MeteredConnector(
                c,
                budget,
                partial(_record_query, sess),
                reserve=PHASE1_QUERY_FLOOR,
                phase=lambda: sess.phase,
            )
            for c in connectors
        ]
        sess.query_connectors = connectors

    sess.auto_ontology_session = auto_ontology_create_session(
        session_id=session_id,
        task_id=req.task_id,
        db_name=db_name,
        db_schema=db_schema,
        external_kb=external_kb,
        question="",
        data_retriever=_DATA_RETRIEVER,
        semantic_retriever=_SEMANTIC_RETRIEVER,
        connectors=connectors,
        max_clarify_turns=max_turn,
        external_kb_children_map=external_kb_children_map,
        skip_evidence_refinement=True,
        # BIRD-Interact answers are graded by a result checker, so enable cast
        # rewriting / numeric type flip on the debug attempt.
        numeric_type_alignment=True,
        **_semantic_probe_options(),
    )
    put_session(sess)
    if budget is not None:
        logger.info(
            "[session] %s | init db=%s budget=%.1f/%.1f",
            req.task_id,
            db_name,
            budget.remaining,
            budget.initial,
        )
    else:
        logger.info(
            "[session] %s | init db=%s max_turn=%d", req.task_id, db_name, max_turn
        )

    return {
        "task_id": req.task_id,
        "mode": req.mode,
        "session_id": session_id,
        "adk_available": True,
    }


@app.post("/run_session")
async def run_session(req: RunSessionRequest):
    try:
        sess = get_session(req.task_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"No session for task_id={req.task_id!r}. Call /init_session first.",
        )

    if sess.budget is not None:
        return await _run_ainteract_session(sess, req)

    sess._submitted_this_phase = False

    # Classify this request's message once, up front, and reuse the result for
    # every auto_ontology_step call in this request's loop (mirrors how req.message
    # itself is reused unchanged across ask_user round-trips within the
    # loop). The classification itself comes from state the adapter already
    # holds — never by asking Auto Ontology to pattern-match req.message:
    #   - first-ever call for this session → INITIAL, with the question text
    #     extracted from req.message here (the c-interact orchestrator has no
    #     structured field for it — see _extract_initial_question).
    #   - otherwise, whatever the *previous* submit_sql response already told
    #     us about the next turn (see the submit branch below) — DEBUG (with
    #     its pre-extracted error text) or FOLLOW_UP (with its question text
    #     extracted from req.message here, same reasoning as INITIAL).
    debug_error_hint: str | None = None
    initial_question_hint: str | None = None
    follow_up_question_hint: str | None = None
    if not sess._seen_first_run_session:
        turn_type_hint = TurnType.INITIAL
        initial_question_hint = _extract_initial_question(req.message)
    elif sess._next_turn_type == "debug":
        turn_type_hint = TurnType.DEBUG
        debug_error_hint = sess._next_debug_error
    elif sess._next_turn_type == "follow_up":
        turn_type_hint = TurnType.FOLLOW_UP
        follow_up_question_hint = _extract_followup_question(req.message)
    else:
        # No pending turn to classify — either the task already finished
        # (phase_completed reached 2) or this session was never submitted
        # to. Either way this is an unexpected extra call; fail loudly
        # instead of guessing a turn_type for Auto Ontology.
        raise HTTPException(
            status_code=400,
            detail=(
                f"run_session called for task_id={req.task_id!r} with no "
                "pending turn — the task is already complete or no "
                "submit_sql call has been made yet for this session."
            ),
        )

    turn = 0
    t_start = time.time()

    # Timing and entity tracking for structured logging
    t_loop_start = time.time()
    t_last_ask_user: float | None = None
    t_submit: float | None = None
    unresolved_start = list(
        getattr(sess.auto_ontology_session, "persistent_unresolved", [])
    )

    # Backstop only: Auto Ontology stops asking once clarify_history reaches
    # max_clarify_turns, and that history spans the whole session rather than
    # this one call, so a healthy run never comes near this. Without it, an
    # Auto Ontology build that keeps returning AskUserAction would issue unbounded
    # LLM-backed
    # ask_user calls (120s timeout each) and hold this request open forever.
    turn_cap = sess.max_turn + _TURN_CAP_MARGIN

    while turn < turn_cap:
        turn += 1
        t0 = time.time()
        action = await asyncio.to_thread(
            auto_ontology_step,
            sess.auto_ontology_session,
            turn_type=turn_type_hint,
            debug_error=debug_error_hint,
            initial_question=initial_question_hint,
            follow_up_question=follow_up_question_hint,
        )
        elapsed = time.time() - t0

        if isinstance(action, AskUserAction):
            logger.info(
                "[turn %d | %.1fs] DECISION: ASK\n"
                "  ┌─ \033[1;35mquestion:\033[0m \033[35m%s\033[0m",
                turn,
                elapsed,
                action.question,
            )
            try:
                answer = await bird_http.ask_user(req.task_id, action.question)
                logger.info(
                    "  └─ \033[1;35muser answer:\033[0m \033[35m%s\033[0m", answer
                )
            except Exception as e:
                logger.error("[turn %d] ask_user failed: %r", turn, e)
                raise HTTPException(
                    status_code=502, detail=f"ask_user error: {type(e).__name__}: {e}"
                )

            t_last_ask_user = time.time()
            sess.dialogue_history.append({"role": "agent", "content": action.question})
            sess.dialogue_history.append({"role": "user", "content": answer})
            sess.tool_trajectory.append(
                {
                    "tool": "ask_user",
                    "input": {"question": action.question},
                    "output": {"answer": answer},
                }
            )
            await asyncio.to_thread(
                auto_ontology_apply_user_answer, sess.auto_ontology_session, answer
            )
            continue

        if isinstance(action, SubmitSQLAction):
            _auto_ontology = sess.auto_ontology_session
            _hist_len = len(getattr(_auto_ontology, "clarify_history", []))
            _max_turns = getattr(_auto_ontology, "max_clarify_turns", "?")
            logger.info(
                "[turn %d | %.1fs] DECISION: SUBMIT SQL  (history len=%s/%s)\n"
                "  ┌─ \033[1msql:\033[0m \033[1;35m%s\033[0m",
                turn,
                elapsed,
                _hist_len,
                _max_turns,
                action.sql,
            )
            try:
                result = await bird_http.submit_sql(req.task_id, action.sql)
                reward = float(result.get("reward") or 0.0)
                phase = result.get("phase_completed")
                msg = result.get("message", "")
                logger.info(
                    "  └─ result: reward=%.2f  phase_completed=%s  msg=%s",
                    reward,
                    phase,
                    msg,
                )
            except Exception as e:
                logger.error("[turn %d] submit_sql failed: %s", turn, e)
                raise HTTPException(status_code=502, detail=f"submit_sql error: {e}")

            _raise_on_p1snap_collision(turn, msg)

            t_submit = time.time()
            sess._last_submit_raw = result.get("message", "")
            sess.total_reward += reward
            sess.tool_trajectory.append(
                {
                    "tool": "submit_sql",
                    "input": {"sql": action.sql},
                    "output": result,
                }
            )

            phase_completed = result.get("phase_completed")
            if phase_completed == 1:
                sess.phase1_completed = True
            if phase_completed == 2:
                sess.phase2_completed = True
                sess.task_done = True

            # Classify what the *next* run_session's message will be from this
            # submit response itself, instead of leaving it to be re-derived
            # later by pattern-matching the orchestrator's own next message
            # (see the turn_type_hint/debug_error_hint block above the loop).
            if phase_completed == 1:
                sess._next_turn_type = "follow_up"
                sess._next_debug_error = None
            elif phase_completed == 2:
                # Task is done — no further run_session is expected for this
                # task, but reset defensively in case one arrives anyway.
                sess._next_turn_type = None
                sess._next_debug_error = None
            else:
                sess._next_turn_type = "debug"
                sess._next_debug_error = _exec_error(result.get("message", ""))

            auto_ontology_apply_submit_result(sess.auto_ontology_session, result)
            sess._submitted_this_phase = True
            break

        logger.warning(
            "[turn %d] unexpected action type %s — aborting", turn, type(action)
        )
        break

    if turn >= turn_cap and not sess._submitted_this_phase:
        logger.error(
            "[turn %d] hit the %d-turn cap without a SUBMIT — "
            "Auto Ontology kept asking "
            "past max_clarify_turns=%d; returning this turn unsubmitted",
            turn,
            turn_cap,
            sess.max_turn,
        )

    # Only once the turn has actually run to completion. Setting it before the
    # loop would make a transient failure (the 502s above) unrecoverable: on
    # the first call _next_turn_type is still unset, so the orchestrator's
    # retry of the same turn would fall through to the "no pending turn" 400
    # instead of being re-classified as INITIAL.
    sess._seen_first_run_session = True

    logger.info(
        "[done] %d turns in %.1fs | reward=%.2f",
        turn,
        time.time() - t_start,
        sess.total_reward,
    )

    # Compute timing breakdown: clarification = time until last ask_user answer;
    # sql_gen = time from last ask_user (or loop start) until submit_sql.
    t_clarify_end = t_last_ask_user or t_loop_start
    timing_clarification_secs = t_clarify_end - t_loop_start
    timing_sql_gen_secs = (t_submit - t_clarify_end) if t_submit is not None else None

    out_state = {
        **sess.bird_state,
        "phase1_completed": sess.phase1_completed,
        "phase2_completed": sess.phase2_completed,
        "total_reward": sess.total_reward,
        "dialogue_history": sess.dialogue_history,
        "tool_trajectory": sess.tool_trajectory,
        "_last_submit_raw": sess._last_submit_raw,
        "_submitted_this_phase": sess._submitted_this_phase,
        "task_done": sess.task_done,
        "adk_events": [],
        # Structured logging fields for the overnight runner
        "timing_clarification_secs": timing_clarification_secs,
        "timing_sql_gen_secs": timing_sql_gen_secs,
        "unresolved_entities_start": unresolved_start,
        **_entity_fields(sess),
    }
    return {
        "task_id": req.task_id,
        "mode": req.mode,
        "session_id": sess.session_id,
        "state": out_state,
        "adk_available": True,
    }
