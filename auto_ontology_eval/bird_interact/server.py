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
from collections.abc import Iterable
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
    ASK_KEEP,
    MAX_AGENT_STEPS,
    PHASE1_QUERY_FLOOR,
    TOOL_COSTS,
    Budget,
    MeteredConnector,
    install_budget_refusal_submits_current_sql,
)
from .known_issues import is_p1snap_collision  # noqa: E402
from .schema import install_compact_schema_parser  # noqa: E402
from . import schema_only  # noqa: E402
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
    if os.getenv("BIRD_SCHEMA_ONLY") == "1":
        async with schema_only.client() as client:
            app.state.schema_model = client
            yield
        return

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

# Which agent answers an a-Interact task: the step-by-step coordinator, or one
# budget-aware Auto Ontology episode for the whole task. c-Interact always runs
# the coordinator.
_BIRD_AGENTS = ("coordinator", "unified")

# The user simulator's reply when it has nothing to parse, a failed call included.
_USER_SIM_FALLBACK = "I'm not sure I understand your question."


def _bird_agent() -> str:
    agent = os.environ.get("AO_BIRD_AGENT", "").strip().lower() or "coordinator"
    if agent not in _BIRD_AGENTS:
        raise ValueError(
            f"AO_BIRD_AGENT={agent!r}; expected one of {', '.join(_BIRD_AGENTS)}"
        )
    return agent


def _unified_agent() -> Any:
    """Auto Ontology's interactive package, for the names the unified agent needs.

    Imported on first use so the coordinator keeps running against an Auto
    Ontology pin that predates ``run_interactive_task``.
    """
    import auto_ontology.retrieval.interactive as interactive

    return interactive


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


async def _next_action(
    sess: AdapterSession,
    *,
    turn_type: TurnType,
    debug_error: str | None,
    initial_question: str | None,
    follow_up_question: str | None,
) -> AskUserAction | SubmitSQLAction:
    """Both arms use the same turn limits, grader, simulator and budget ledger."""
    policy = sess.schema_only
    if policy is None:
        return await asyncio.to_thread(
            auto_ontology_step,
            sess.auto_ontology_session,
            turn_type=turn_type,
            debug_error=debug_error,
            initial_question=initial_question,
            follow_up_question=follow_up_question,
        )

    if follow_up_question:
        policy.follow_up = follow_up_question
    if not policy.question:
        policy.question = initial_question or ""
    asks_left = 0
    if (
        not sess.phase1_completed
        and not sess.clarify_blocked
        and (sess.budget is not None or turn_type == TurnType.INITIAL)
    ):
        asks_left = (
            sess.budget.affordable_asks(PHASE1_QUERY_FLOOR)
            if sess.budget
            else max(0, sess.max_turn - len(sess.dialogue_history) // 2)
        )
    tool, text = await policy.decide(
        app.state.schema_model, sess, asks_left, debug_error
    )
    return AskUserAction(text) if tool == "ask_user" else SubmitSQLAction(text)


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
        if sess.phase == 1 and sess.schema_only is None:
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
        action = await _next_action(
            sess,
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
            if answer.strip() == _USER_SIM_FALLBACK:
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
            if sess.schema_only is None:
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
        if sess.schema_only is None:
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
            follow_up_question = result.get("follow_up_query", "")
            if sess.schema_only is None:
                follow_up_question = _with_follow_up_guidance(follow_up_question)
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
    interactive = _unified_agent()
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
    db_name = req.state.get("db_name", "")
    budget: Budget | None = None
    control = os.getenv("BIRD_SCHEMA_ONLY") == "1"
    agent = "schema_only" if control else "coordinator"
    if req.mode == "a-interact":
        if not control:
            try:
                agent = _bird_agent()
            except ValueError as e:
                raise HTTPException(status_code=500, detail=str(e))
        # Buy the resources each arm receives for free in c-Interact.
        # Auto Ontology's catalog already contains the column meanings.
        budget = Budget.start(float(req.state.get("initial_budget", 0.0)))
        for tool in _initial_tools(agent):
            budget.charge(tool)
        try:
            db_schema = await bird_http.get_schema(req.task_id)
            raw_kb = "[]" if control else await bird_http.get_all_knowledge(req.task_id)
        except Exception as e:
            raise HTTPException(
                status_code=502, detail=f"db_env error: {type(e).__name__}: {e}"
            )
        max_turn = budget.affordable_asks(PHASE1_QUERY_FLOOR)
    else:
        db_schema = req.state.get("db_schema", "")
        raw_kb = req.state.get("external_kb", "[]")
        max_turn = int(req.state.get("max_turn", 5))
    session_id = uuid.uuid4().hex

    sess = AdapterSession(
        task_id=req.task_id,
        mode=req.mode,
        session_id=session_id,
        bird_state=req.state,
        max_turn=max_turn,
        budget=budget,
        agent=agent,
        db_name=db_name,
    )
    if control:
        if not db_schema.strip():
            raise HTTPException(status_code=502, detail="Missing BIRD schema")
        sess.schema_only = schema_only.SchemaOnly(
            db_schema, req.state.get("user_query", "")
        )
        put_session(sess)
        return {
            "task_id": req.task_id,
            "mode": req.mode,
            "session_id": session_id,
            "adk_available": True,
        }

    external_kb, external_kb_children_map = _format_external_kb(raw_kb, db_name)
    connectors = _CONNECTORS.get(db_name, [])
    if not connectors:
        logger.warning("[session] no connector for db=%r", db_name)

    if budget is not None:
        connectors = [
            MeteredConnector(
                c,
                budget,
                partial(_record_query, sess),
                # The unified agent budgets its own queries from the status
                # line, so it gets no phase-1 floor.
                reserve=0.0 if agent == "unified" else PHASE1_QUERY_FLOOR,
                phase=lambda: sess.phase,
            )
            for c in connectors
        ]
        sess.query_connectors = connectors

    if agent == "unified":
        # Its prompt says retrieve is free; the row counts beside similar
        # tables would be charged as queries.
        os.environ.setdefault("TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS", "0")
        # A clipped column meaning (e.g. a JSONB field list) can leave the
        # model asking the user, at 2 coins, what the catalog already says.
        os.environ["TEXT_TO_SQL_REACT_CLIP_CATALOG"] = "false"
        sess.knowledge = _unified_agent().SessionKnowledge.from_formatted(
            external_kb, external_kb_children_map
        )
        put_session(sess)
        logger.info(
            "[session] %s | init unified db=%s budget=%.1f/%.1f",
            req.task_id,
            db_name,
            budget.remaining if budget else 0.0,
            budget.initial if budget else 0.0,
        )
        return {
            "task_id": req.task_id,
            "mode": req.mode,
            "session_id": session_id,
            "adk_available": True,
        }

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
        # The checker compares result columns, so extra or reordered columns fail.
        shorten_answer=True,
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

    if sess.budget is not None and sess.agent == "unified":
        return await _run_unified_session(sess, req)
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
        action = await _next_action(
            sess,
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
            if sess.schema_only is None:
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
            if sess.schema_only and not action.sql:
                # No submission means no grader-backed debug turn.
                sess._last_submit_raw = ""
                sess._next_turn_type = None
                break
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

            if sess.schema_only is None:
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
