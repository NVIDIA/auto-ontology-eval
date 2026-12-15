#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Overnight multi-task BIRD-Interact evaluator for query-category tasks.

Runs all (or a filtered subset of) query-category tasks sequentially through the
full c-Interact pipeline: init → phase1 [→ phase1 debug] → phase2 [→ phase2 debug].
With --mode a-interact it runs the a-Interact protocol instead: one
run_session call per task, in which the adapter spends a bird-coin budget on
asks and submissions across both phases.

Mirrors eval_bird_interact.py's per-task flow exactly, but:
  - Loops over multiple tasks automatically
  - Starts the Auto Ontology adapter ONCE and reuses it across all tasks
  - Writes rich per-task JSONL (run-time data only; join dataset fields by instance_id)
  - Writes a lightweight CSV incrementally (safe on crash)
  - Catches timeouts and errors per task and continues to the next
  - Exposes per-phase timing and entity resolution data (requires server.py additions)

Prerequisites — the Bird services must already be running:
  :6001  user_simulator
  :6002  db_environment
Start them with scripts/bird_interact/start_bird_services.sh (not ADK's own
scripts/start_services.sh directly) — it applies our required ADK patches
first (see known_issues.py).

Usage:
    caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py
    caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py --output overnight_run_1
    caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py --limit 10 --shuffle
    caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py --difficulty challenging
    caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py --phase-timeout 1200
    caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py --mode a-interact
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import httpx

from auto_ontology_eval.bird_interact.harness import (
    build_debug_message,
    check_health,
    post,
    start_auto_ontology_adapter,
)

ONTOLOGY_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA = (
    ONTOLOGY_DIR / "datasets" / "bird_interact" / "bird_interact_data_with_gt.jsonl"
)
RESULTS_DIR = ONTOLOGY_DIR / "results"

USER_SIM_URL = "http://127.0.0.1:6001"
DB_ENV_URL = "http://127.0.0.1:6002"

PATIENCE = 3

AINTERACT_CSV_COLUMNS = [
    "instance_id",
    "dataset",
    "database",
    "initial_budget",
    "budget_used",
    "turns_used",
    "queries",
    "queries_refused",
    "phase1_passed",
    "phase1_submits",
    "phase2_passed",
    "phase2_submits",
    "total_reward",
    "exec_error_p1",
    "exec_error_p2",
    "stop_reason",
    "bird_agent",
    "asks",
    "lookups_before_first_ask",
    "error",
]

CSV_COLUMNS = [
    "instance_id",
    "dataset",
    "database",
    "max_turn",
    "turns_used",
    "phase1_passed",
    "phase1_debug_ran",
    "phase2_passed",
    "phase2_debug_ran",
    "total_reward",
    "exec_error_p1",
    "exec_error_p2",
    "error",
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _infer_dataset_label(data_path: Path) -> str:
    """Infer 'lite' vs 'full' from the dataset path (e.g. .../bird_interact_full/...)."""
    return "full" if "full" in str(data_path).lower() else "lite"


def _extract_sql(trajectory: list[dict]) -> str | None:
    """Return the SQL from the last submit_sql call in a tool trajectory."""
    calls = [t for t in trajectory if t.get("tool") == "submit_sql"]
    return calls[-1]["input"]["sql"] if calls else None


def _exec_error(raw: str | None) -> str | None:
    """Return the exec error text if [exec_err_flg] is present, else None."""
    if raw and "[exec_err_flg]" in raw:
        return raw.split("[exec_err_flg]", 1)[1].strip()
    return None


def _load_tasks(
    data_path: Path,
    difficulty_filter: str | None,
    limit: int | None,
    shuffle: bool,
    include_ids: set[str] | None = None,
    exclude_ids: set[str] | None = None,
    force_include_ids: set[str] | None = None,
) -> list[dict]:
    if not data_path.exists():
        print(f"Data file not found: {data_path}", file=sys.stderr)
        sys.exit(1)
    tasks = [json.loads(line) for line in data_path.open() if line.strip()]
    # Hardcoded: query category only (management contradicts product goals)
    tasks = [t for t in tasks if (t.get("category") or "").lower() == "query"]
    if difficulty_filter:
        tasks = [
            t
            for t in tasks
            if (t.get("difficulty_tier") or "").lower() == difficulty_filter.lower()
        ]
    if include_ids:
        tasks = [t for t in tasks if t["instance_id"] in include_ids]
    if exclude_ids:
        tasks = [t for t in tasks if t["instance_id"] not in exclude_ids]

    if force_include_ids:
        # Guarantee these instance_ids are in the final set, then fill the
        # rest of --limit (shuffled if requested) from the remaining pool.
        forced = [t for t in tasks if t["instance_id"] in force_include_ids]
        found_ids = {t["instance_id"] for t in forced}
        missing = force_include_ids - found_ids
        if missing:
            print(
                f"WARNING: --force-include ids not found in filtered pool: {sorted(missing)}",
                file=sys.stderr,
            )
        rest = [t for t in tasks if t["instance_id"] not in found_ids]
        if shuffle:
            random.shuffle(rest)
        if limit:
            fill_n = max(limit - len(forced), 0)
            rest = rest[:fill_n]
        tasks = forced + rest
        if shuffle:
            random.shuffle(tasks)
        return tasks

    if shuffle:
        random.shuffle(tasks)
    if limit:
        tasks = tasks[:limit]
    return tasks


def _append_jsonl(record: dict, path: Path) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _append_csv(
    record: dict, path: Path, write_header: bool, columns: list[str] = CSV_COLUMNS
) -> None:
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(record)


# ── Per-task runner ───────────────────────────────────────────────────────────


def run_task(
    task: dict,
    agent_url: str,
    phase_timeout: float,
    dataset_label: str,
    _current_phase: list | None = None,
    *,
    schema_only: bool = False,
) -> dict[str, Any]:
    """_current_phase is a single-element list the caller can read to find which
    phase was active when a TimeoutException fires."""
    """Run one task through the full c-Interact pipeline and return a result record."""
    task_id = task["instance_id"]
    db_name = task["selected_database"]
    amb_query = task.get("amb_user_query") or task.get("query", "")
    follow_up = task.get("follow_up") or {}
    has_follow_up = bool(follow_up.get("sol_sql"))

    n_critical = len(task.get("user_query_ambiguity", {}).get("critical_ambiguity", []))
    n_knowledge = len(task.get("knowledge_ambiguity", []))
    max_turn = n_critical + n_knowledge + PATIENCE

    # Base record — filled in as we go; nulls indicate not-reached
    record: dict[str, Any] = {
        "instance_id": task_id,
        "dataset": dataset_label,
        "database": db_name,
        "task_start_timestamp": time.time(),
        "max_turn": max_turn,
        "turns_used": None,
        "phase1_passed": False,
        "phase1_debug_ran": False,
        "phase2_passed": None,
        "phase2_debug_ran": False,
        "total_reward": 0.0,
        "p1_sql": None,
        "p1_debug_sql": None,
        "p2_sql": None,
        "p2_debug_sql": None,
        "exec_error_p1": None,
        "exec_error_p2": None,
        "dialogue_history": [],
        "initial_extracted_entities": [],
        "extracted_entities": [],
        "unresolved_entities_start": [],
        "unresolved_entities_end": [],
        "resolved_entities": [],
        "timing": {
            "phase1_clarification_secs": None,
            "phase1_sql_gen_secs": None,
            "phase1_debug_total_secs": None,
            "phase2_sql_gen_secs": None,
            "phase2_debug_total_secs": None,
        },
        "error": None,
    }

    # ── init_task on :6001 and :6002 ─────────────────────────────────────────
    payload = {
        "task_id": task_id,
        "task_data": {**task, "_interact_mode": "c-interact"},
    }
    post(f"{DB_ENV_URL}/init_task", payload)
    post(f"{USER_SIM_URL}/init_task", payload)

    # ── fetch schema + knowledge from :6002 ──────────────────────────────────
    db_schema = post(f"{DB_ENV_URL}/schema", {"task_id": task_id}).get("schema", "")
    external_kb = "[]"
    if not schema_only:
        external_kb = post(f"{DB_ENV_URL}/knowledge", {"task_id": task_id}).get(
            "knowledge", "[]"
        )

    # ── init_session on Auto Ontology adapter ────────────────────────────────
    post(
        f"{agent_url}/init_session",
        {
            "task_id": task_id,
            "mode": "c-interact",
            "state": {
                "task_id": task_id,
                "mode": "c-interact",
                "db_name": db_name,
                "db_schema": db_schema,
                "user_query": amb_query,
                "external_kb": external_kb,
                "max_turn": max_turn,
                "phase_max_turns": max_turn * 3,
                "model_turns": 0,
                "tool_trajectory": [],
                "dialogue_history": [],
            },
            "reset": True,
        },
    )

    # ── Phase 1 ──────────────────────────────────────────────────────────────
    if _current_phase is not None:
        _current_phase[0] = "phase1"
    phase1_msg = (
        f"User Query:\n{amb_query}\n\n"
        f"You have {max_turn} clarification turns. "
        f"Ask questions with ask_user to resolve ambiguities, "
        f"then call submit_sql with your final PostgreSQL query."
    )
    t0 = time.time()
    resp = post(
        f"{agent_url}/run_session",
        {"task_id": task_id, "mode": "c-interact", "message": phase1_msg},
        timeout=phase_timeout,
    )
    state = resp.get("state", {})

    def submitted_sql(state: dict) -> str | None:
        # The trajectory spans phases. A missing prediction must never
        # inherit the previous turn's SQL or earn an extra debug attempt.
        if schema_only and not state.get("_submitted_this_phase"):
            return None
        return _extract_sql(state.get("tool_trajectory", []))

    p1_pass = state.get("phase1_completed", False)
    record["phase1_passed"] = p1_pass
    record["total_reward"] = state.get("total_reward", 0.0)
    record["dialogue_history"] = state.get("dialogue_history", [])
    record["initial_extracted_entities"] = state.get("initial_extracted_entities", [])
    record["extracted_entities"] = state.get("extracted_entities", [])
    record["unresolved_entities_start"] = state.get("unresolved_entities_start", [])
    record["unresolved_entities_end"] = state.get("unresolved_entities_end", [])
    record["resolved_entities"] = state.get("resolved_entities", [])
    record["p1_sql"] = submitted_sql(state)
    record["exec_error_p1"] = _exec_error(state.get("_last_submit_raw"))
    record["turns_used"] = len(state.get("dialogue_history", [])) // 2
    record["timing"]["phase1_clarification_secs"] = state.get(
        "timing_clarification_secs"
    )
    record["timing"]["phase1_sql_gen_secs"] = state.get("timing_sql_gen_secs")

    # ── Phase 1 Debug ─────────────────────────────────────────────────────────
    if _current_phase is not None:
        _current_phase[0] = "phase1_debug"
    if not p1_pass and (not schema_only or record["p1_sql"]):
        debug_msg = build_debug_message(state.get("_last_submit_raw", ""))
        t0 = time.time()
        resp = post(
            f"{agent_url}/run_session",
            {"task_id": task_id, "mode": "c-interact", "message": debug_msg},
            timeout=phase_timeout,
        )
        state = resp.get("state", {})
        p1_pass = state.get("phase1_completed", False)
        record["phase1_passed"] = p1_pass
        record["phase1_debug_ran"] = True
        record["total_reward"] = state.get("total_reward", 0.0)
        record["p1_debug_sql"] = submitted_sql(state)
        record["exec_error_p1"] = record["exec_error_p1"] or _exec_error(
            state.get("_last_submit_raw")
        )
        record["timing"]["phase1_debug_total_secs"] = time.time() - t0

    # ── Phase 2 ──────────────────────────────────────────────────────────────
    if _current_phase is not None:
        _current_phase[0] = "phase2"
    if p1_pass and has_follow_up:
        follow_up_query = follow_up.get("query", "")
        post(f"{USER_SIM_URL}/phase_transition", {"task_id": task_id}, timeout=30.0)

        fu_msg = (
            f"Phase 1 is complete. Here is a follow-up question:\n\n{follow_up_query}\n\n"
            f"Generate the PostgreSQL query and call submit_sql."
        )
        t0 = time.time()
        resp = post(
            f"{agent_url}/run_session",
            {"task_id": task_id, "mode": "c-interact", "message": fu_msg},
            timeout=phase_timeout,
        )
        state = resp.get("state", {})
        p2_pass = state.get("phase2_completed", False)
        record["phase2_passed"] = p2_pass
        record["total_reward"] = state.get("total_reward", 0.0)
        record["p2_sql"] = submitted_sql(state)
        record["exec_error_p2"] = _exec_error(state.get("_last_submit_raw"))
        record["timing"]["phase2_sql_gen_secs"] = state.get("timing_sql_gen_secs")

        # ── Phase 2 Debug ─────────────────────────────────────────────────────
        if _current_phase is not None:
            _current_phase[0] = "phase2_debug"
        if not p2_pass and (not schema_only or record["p2_sql"]):
            debug_msg = build_debug_message(state.get("_last_submit_raw", ""))
            t0 = time.time()
            resp = post(
                f"{agent_url}/run_session",
                {"task_id": task_id, "mode": "c-interact", "message": debug_msg},
                timeout=phase_timeout,
            )
            state = resp.get("state", {})
            p2_pass = state.get("phase2_completed", False)
            record["phase2_passed"] = p2_pass
            record["phase2_debug_ran"] = True
            record["total_reward"] = state.get("total_reward", 0.0)
            record["p2_debug_sql"] = submitted_sql(state)
            record["exec_error_p2"] = record["exec_error_p2"] or _exec_error(
                state.get("_last_submit_raw")
            )
            record["timing"]["phase2_debug_total_secs"] = time.time() - t0

    elif p1_pass and not has_follow_up:
        record["phase2_passed"] = None  # N/A

    # ── Cleanup ──────────────────────────────────────────────────────────────
    try:
        post(f"{DB_ENV_URL}/cleanup_task", {"task_id": task_id}, timeout=30.0)
    except Exception:
        pass

    return record


def ainteract_budget(task: dict) -> float:
    """The reference a-interact budget: 6 + 2 * ambiguities + 2 * patience.

    Same formula as calculate_initial_budget() in the reference ADK's
    orchestrator/ainteract.py.
    """
    n_critical = len(task.get("user_query_ambiguity", {}).get("critical_ambiguity", []))
    n_knowledge = len(task.get("knowledge_ambiguity", []))
    return 6.0 + 2.0 * (n_critical + n_knowledge) + 2.0 * PATIENCE


def _ainteract_record(task: dict, dataset_label: str) -> dict[str, Any]:
    """An a-Interact result record with nothing reached yet."""
    return {
        "instance_id": task["instance_id"],
        "dataset": dataset_label,
        "database": task["selected_database"],
        "task_start_timestamp": time.time(),
        "initial_budget": ainteract_budget(task),
        "budget_used": None,
        "turns_used": None,
        "queries": 0,
        "queries_refused": 0,
        "phase1_passed": False,
        "phase1_submits": 0,
        "phase2_passed": None,
        "phase2_submits": 0,
        "total_reward": 0.0,
        "p1_sql": None,
        "p2_sql": None,
        "exec_error_p1": None,
        "exec_error_p2": None,
        "stop_reason": None,
        "bird_agent": None,
        "asks": 0,
        "coins_by_tool": {},
        "lookups": {},
        "lookups_before_first_ask": None,
        "agent_trajectory": [],
        "dialogue_history": [],
        "tool_trajectory": [],
        "initial_extracted_entities": [],
        "extracted_entities": [],
        "unresolved_entities_start": [],
        "unresolved_entities_end": [],
        "resolved_entities": [],
        "timing": {"phase1_secs": None, "phase2_secs": None},
        "error": None,
    }


def run_task_ainteract(
    task: dict,
    agent_url: str,
    phase_timeout: float,
    dataset_label: str,
) -> dict[str, Any]:
    """Run one task through the a-Interact protocol and return a result record.

    Mirrors run_single_task() in the reference ADK's orchestrator/ainteract.py:
    the services and the agent session are initialized, the agent gets the
    query once, and everything after that happens inside one run_session call.
    """
    task_id = task["instance_id"]
    db_name = task["selected_database"]
    has_follow_up = bool((task.get("follow_up") or {}).get("sol_sql"))
    record = _ainteract_record(task, dataset_label)
    budget = record["initial_budget"]

    payload = {
        "task_id": task_id,
        "task_data": {**task, "_interact_mode": "a-interact"},
    }
    post(f"{DB_ENV_URL}/init_task", payload)
    post(f"{USER_SIM_URL}/init_task", payload)
    try:
        post(
            f"{agent_url}/init_session",
            {
                "task_id": task_id,
                "mode": "a-interact",
                "state": {
                    "task_id": task_id,
                    "db_name": db_name,
                    "user_query": task.get("amb_user_query", ""),
                    "current_phase": 1,
                    "budget_remaining": budget,
                    "initial_budget": budget,
                    "total_reward": 0.0,
                    "dialogue_history": [],
                    "tool_trajectory": [],
                    "adk_events": [],
                    "phase1_completed": False,
                    "phase2_completed": False,
                    "task_done": False,
                },
                "reset": True,
            },
            timeout=60.0,
        )
        message = (
            f"Database: {db_name}\n"
            f"Task ID: {task_id}\n\n"
            f"User Query:\n{task.get('amb_user_query', '')}\n\n"
            f"You have a budget of {budget:.1f} bird-coins. "
            f"Use your tools to explore the database, clarify ambiguities with the user, "
            f"and submit your final SQL efficiently."
        )
        state = post(
            f"{agent_url}/run_session",
            {"task_id": task_id, "mode": "a-interact", "message": message},
            timeout=phase_timeout,
        ).get("state", {})
    finally:
        try:
            post(f"{DB_ENV_URL}/cleanup_task", {"task_id": task_id}, timeout=30.0)
        except Exception:
            pass

    trajectory = state.get("tool_trajectory", [])
    submits = {
        phase: [
            t for t in trajectory if t["tool"] == "submit_sql" and t["phase"] == phase
        ]
        for phase in (1, 2)
    }
    queries = [t for t in trajectory if t["tool"] == "execute_sql"]
    p1_pass = state.get("phase1_completed", False)
    remaining = state.get("budget_remaining", budget)
    record.update(
        {
            "budget_used": budget - max(0.0, remaining),
            "turns_used": len(state.get("dialogue_history", [])) // 2,
            "queries": sum(t["charged"] for t in queries),
            "queries_refused": sum(not t["charged"] for t in queries),
            "phase1_passed": p1_pass,
            "phase1_submits": len(submits[1]),
            "phase2_passed": (
                state.get("phase2_completed", False)
                if p1_pass and has_follow_up
                else None
            ),
            "phase2_submits": len(submits[2]),
            "total_reward": state.get("total_reward", 0.0),
            "stop_reason": state.get("stop_reason"),
            "bird_agent": state.get("bird_agent", "coordinator"),
            "asks": sum(t["tool"] == "ask_user" for t in trajectory),
            "coins_by_tool": state.get("coins_by_tool", {}),
            "lookups": state.get("agent_lookups", {}),
            "lookups_before_first_ask": state.get("agent_lookups_before_first_ask"),
            "agent_trajectory": state.get("agent_trajectory", []),
            "dialogue_history": state.get("dialogue_history", []),
            "tool_trajectory": trajectory,
            "initial_extracted_entities": state.get("initial_extracted_entities", []),
            "extracted_entities": state.get("extracted_entities", []),
            "unresolved_entities_start": state.get("unresolved_entities_start", []),
            "unresolved_entities_end": state.get("unresolved_entities_end", []),
            "resolved_entities": state.get("resolved_entities", []),
            "timing": {
                "phase1_secs": state.get("timing_phase1_secs"),
                "phase2_secs": state.get("timing_phase2_secs"),
            },
        }
    )
    for phase in (1, 2):
        if submits[phase]:
            last = submits[phase][-1]
            record[f"p{phase}_sql"] = last["input"]["sql"]
            record[f"exec_error_p{phase}"] = next(
                (
                    _exec_error(t["output"].get("message"))
                    for t in submits[phase]
                    if _exec_error(t["output"].get("message"))
                ),
                None,
            )
    return record


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overnight multi-task BIRD-Interact evaluator (query category only)"
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA),
        help="Path to bird_interact_data_with_gt.jsonl",
    )
    parser.add_argument(
        "--mode",
        choices=["c-interact", "a-interact"],
        default="c-interact",
        help="Interaction protocol (default: c-interact)",
    )
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--schema-only",
        action="store_true",
        help="Use GYM_MODEL with the raw schema and conversation, without Auto Ontology.",
    )
    policy.add_argument(
        "--agent",
        choices=["coordinator", "unified"],
        default=None,
        help="a-Interact agent: the step-by-step coordinator, or one budget-aware "
        "Auto Ontology episode per task (sets AO_BIRD_AGENT; default: "
        "AO_BIRD_AGENT, else coordinator)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file stem (results/<stem>.jsonl + .csv; default: "
        "cinteract_query_all or ainteract_query_all, per --mode)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Max number of tasks to run"
    )
    parser.add_argument(
        "--difficulty",
        default=None,
        choices=["simple", "moderate", "challenging"],
        type=str.lower,
        help="Restrict to this difficulty tier",
    )
    parser.add_argument("--shuffle", action="store_true", help="Randomize task order")
    parser.add_argument(
        "--agent-port",
        type=int,
        default=6003,
        help="Port to start the Auto Ontology adapter on (default: 6003)",
    )
    parser.add_argument(
        "--phase-timeout",
        type=float,
        default=None,
        help="Seconds per run_session HTTP call (default: 1800 for a-interact, "
        "600 for c-interact)",
    )
    parser.add_argument(
        "--health-timeout",
        type=int,
        default=10,
        help="Health-check timeout per Bird service (default: 10s)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of tasks to run concurrently (default: 1). "
        "At most one task per database runs at a time, because each task "
        "database is cloned from that database's template.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of failing",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output stem, skipping the tasks it already has",
    )
    parser.add_argument(
        "--include",
        nargs="+",
        metavar="TASK_ID",
        default=None,
        help="Run only these instance_ids (space-separated)",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        metavar="TASK_ID",
        default=None,
        help="Skip these instance_ids (space-separated)",
    )
    parser.add_argument(
        "--force-include",
        nargs="+",
        metavar="TASK_ID",
        default=None,
        help="Always include these instance_ids, then fill the rest of "
        "--limit randomly from the remaining pool (space-separated)",
    )
    args = parser.parse_args()
    ainteract = args.mode == "a-interact"
    if args.phase_timeout is None:
        # Official orchestrators: cinteract.py uses 600s, ainteract.py uses 1800s.
        args.phase_timeout = 1800.0 if ainteract else 600.0
    if args.output is None:
        args.output = "ainteract_query_all" if ainteract else "cinteract_query_all"
        if args.schema_only:
            args.output += "_schema_only"
    csv_columns = AINTERACT_CSV_COLUMNS if ainteract else CSV_COLUMNS

    agent_url = f"http://127.0.0.1:{args.agent_port}"
    run_dir = RESULTS_DIR / args.output
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / f"{args.output}.jsonl"
    csv_path = run_dir / f"{args.output}.csv"

    if jsonl_path.exists() and not args.overwrite and not args.resume:
        print(
            f"ERROR: {jsonl_path} already exists. Use --overwrite to replace it "
            "or --resume to append.",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.overwrite:
        jsonl_path.unlink(missing_ok=True)
        csv_path.unlink(missing_ok=True)

    csv_is_new = not (args.resume and csv_path.exists() and csv_path.stat().st_size > 0)

    # ── Load tasks ────────────────────────────────────────────────────────────
    include_ids = set(args.include) if args.include else None
    exclude_ids = set(args.exclude) if args.exclude else None
    resumed_ids: set[str] = set()
    if args.resume and jsonl_path.exists():
        with jsonl_path.open() as f:
            for line in f:
                if line.strip():
                    previous = json.loads(line)
                    if (
                        previous.get("bird_agent") == "schema_only"
                    ) != args.schema_only:
                        parser.error(
                            "Cannot resume with a different schema-only setting"
                        )
                    resumed_ids.add(previous["instance_id"])
        exclude_ids = (exclude_ids or set()) | resumed_ids
    force_include_ids = set(args.force_include) if args.force_include else None
    dataset_label = _infer_dataset_label(Path(args.data))
    tasks = _load_tasks(
        Path(args.data),
        args.difficulty,
        args.limit,
        args.shuffle,
        include_ids=include_ids,
        exclude_ids=exclude_ids,
        force_include_ids=force_include_ids,
    )
    if not tasks:
        print("No tasks matched the given filters.", file=sys.stderr)
        sys.exit(1)
    print(
        f"\nLoaded {len(tasks)} query-category tasks  "
        f"(dataset: {dataset_label}, mode: {args.mode})"
    )
    if args.difficulty:
        print(f"  difficulty filter: {args.difficulty}")
    if include_ids:
        print(f"  include filter:    {sorted(include_ids)}")
    if resumed_ids:
        print(
            f"  resuming: skipping {len(resumed_ids)} tasks already in {jsonl_path.name}"
        )
    if exclude_ids and exclude_ids != resumed_ids:
        print(f"  exclude filter:    {sorted(exclude_ids - resumed_ids)}")
    if force_include_ids:
        print(f"  force-include:     {sorted(force_include_ids)}")
    print(f"  output dir: {run_dir}")
    print()

    # ── Check Bird services ───────────────────────────────────────────────────
    print("Checking Bird services...")
    ok = all(
        [
            check_health(USER_SIM_URL, "user_sim :6001", args.health_timeout),
            check_health(DB_ENV_URL, "db_env   :6002", args.health_timeout),
        ]
    )
    if not ok:
        sys.exit(1)

    # ── Start Auto Ontology adapter (once for all tasks) ─────────────────────
    # Always log the first 5 tasks for diagnostics; silent after that.
    adapter_log = run_dir / f"{args.output}_adapter.log"
    adapter = "schema-only" if args.schema_only else "Auto Ontology"
    print(f"\nStarting {adapter} adapter on :{args.agent_port} ...")
    print(f"  (adapter logs → {adapter_log})")
    # a-Interact charges 2 coins per ask; the output-type question answers
    # none of the task's ambiguities, so it is off unless .env turns it on.
    overrides = {"BIRD_SCHEMA_ONLY": "1" if args.schema_only else "0"}
    if args.agent:
        overrides["AO_BIRD_AGENT"] = args.agent
    adapter_proc = start_auto_ontology_adapter(
        args.agent_port,
        log_path=adapter_log,
        env_defaults={"ASK_OUTPUT_TYPE": "false"} if ainteract else None,
        env_overrides=overrides,
    )

    t_run_start = time.time()
    n_pass = n_fail = n_error = 0
    sum_reward = 0.0

    try:
        if not check_health(
            agent_url, f"{adapter} adapter :{args.agent_port}", timeout=60
        ):
            sys.exit(1)
        workers = max(1, args.workers)
        print(
            f"\nRunning {len(tasks)} tasks with {workers} worker(s) "
            f"(phase-timeout={args.phase_timeout}s)\n"
        )

        def execute_task(
            indexed_task: tuple[int, dict],
        ) -> tuple[int, dict, int, dict[str, Any]]:
            i, task = indexed_task
            task_id = task["instance_id"]
            db_name = task["selected_database"]
            n_critical = len(
                task.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
            )
            n_knowledge = len(task.get("knowledge_ambiguity", []))
            max_turn = n_critical + n_knowledge + PATIENCE

            if ainteract:
                print(
                    f"[{i}/{len(tasks)}] {task_id}  db={db_name}  "
                    f"budget={ainteract_budget(task):.1f}"
                )
                try:
                    record = run_task_ainteract(
                        task, agent_url, args.phase_timeout, dataset_label
                    )
                except Exception as exc:
                    record = _ainteract_record(task, dataset_label)
                    if isinstance(exc, httpx.TimeoutException):
                        record["error"] = (
                            f"timeout — timed out after {args.phase_timeout:.0f}s"
                        )
                    else:
                        record["error"] = repr(exc)
                    print(f"  ERROR: {record['error']}")
                return i, task, max_turn, record

            print(f"[{i}/{len(tasks)}] {task_id}  db={db_name}  max_turn={max_turn}")

            record: dict[str, Any] | None = None
            _current_phase: list = ["phase1"]
            try:
                record = run_task(
                    task,
                    agent_url,
                    args.phase_timeout,
                    dataset_label,
                    _current_phase,
                    schema_only=args.schema_only,
                )
            except httpx.TimeoutException:
                phase_hint = _current_phase[0]
                err_msg = (
                    f"timeout:{phase_hint} — timed out after {args.phase_timeout:.0f}s"
                )
                print(f"  ERROR: {err_msg}")
                record = {
                    "instance_id": task_id,
                    "dataset": dataset_label,
                    "database": db_name,
                    "task_start_timestamp": time.time(),
                    "max_turn": max_turn,
                    "turns_used": None,
                    "phase1_passed": False,
                    "phase1_debug_ran": False,
                    "phase2_passed": None,
                    "phase2_debug_ran": False,
                    "total_reward": 0.0,
                    "p1_sql": None,
                    "p1_debug_sql": None,
                    "p2_sql": None,
                    "p2_debug_sql": None,
                    "exec_error_p1": None,
                    "exec_error_p2": None,
                    "dialogue_history": [],
                    "initial_extracted_entities": [],
                    "extracted_entities": [],
                    "unresolved_entities_start": [],
                    "unresolved_entities_end": [],
                    "resolved_entities": [],
                    "timing": {
                        "phase1_clarification_secs": None,
                        "phase1_sql_gen_secs": None,
                        "phase1_debug_total_secs": None,
                        "phase2_sql_gen_secs": None,
                        "phase2_debug_total_secs": None,
                    },
                    "error": err_msg,
                }
                # Best-effort cleanup
                try:
                    post(
                        f"{DB_ENV_URL}/cleanup_task", {"task_id": task_id}, timeout=10.0
                    )
                except Exception:
                    pass
            except Exception as exc:
                err_msg = repr(exc)
                print(f"  ERROR: {err_msg}")
                record = {
                    "instance_id": task_id,
                    "dataset": dataset_label,
                    "database": db_name,
                    "task_start_timestamp": time.time(),
                    "max_turn": max_turn,
                    "turns_used": None,
                    "phase1_passed": False,
                    "phase1_debug_ran": False,
                    "phase2_passed": None,
                    "phase2_debug_ran": False,
                    "total_reward": 0.0,
                    "p1_sql": None,
                    "p1_debug_sql": None,
                    "p2_sql": None,
                    "p2_debug_sql": None,
                    "exec_error_p1": None,
                    "exec_error_p2": None,
                    "dialogue_history": [],
                    "initial_extracted_entities": [],
                    "extracted_entities": [],
                    "unresolved_entities_start": [],
                    "unresolved_entities_end": [],
                    "resolved_entities": [],
                    "timing": {
                        "phase1_clarification_secs": None,
                        "phase1_sql_gen_secs": None,
                        "phase1_debug_total_secs": None,
                        "phase2_sql_gen_secs": None,
                        "phase2_debug_total_secs": None,
                    },
                    "error": err_msg,
                }
                try:
                    post(
                        f"{DB_ENV_URL}/cleanup_task", {"task_id": task_id}, timeout=10.0
                    )
                except Exception:
                    pass

            return i, task, max_turn, record

        def emit_result(result: tuple[int, dict, int, dict[str, Any]]) -> None:
            nonlocal csv_is_new, n_pass, n_fail, n_error, sum_reward
            _i, _task, max_turn, record = result

            if args.schema_only:
                record["bird_agent"] = "schema_only"

            # Write results immediately (safe on crash)
            _append_jsonl(record, jsonl_path)
            _append_csv(record, csv_path, write_header=csv_is_new, columns=csv_columns)
            csv_is_new = False

            # Terminal summary
            if record["error"]:
                n_error += 1
                print(f"  ERROR: {record['error']}  (skipped)")
            elif ainteract:
                p1 = "PASS" if record["phase1_passed"] else "FAIL"
                print(
                    f"  Phase 1: {p1}  submits={record['phase1_submits']}  "
                    f"asks={record['turns_used']}  queries={record['queries']}"
                )
                if record["phase2_passed"] is not None:
                    p2 = "PASS" if record["phase2_passed"] else "FAIL"
                    print(f"  Phase 2: {p2}  submits={record['phase2_submits']}")
                print(
                    f"  reward={record['total_reward']:.2f}  "
                    f"budget={record['budget_used']:.1f}/{record['initial_budget']:.1f}  "
                    f"stop={record['stop_reason']}"
                )
                sum_reward += record["total_reward"]
                if record["phase1_passed"] and record["phase2_passed"] is not False:
                    n_pass += 1
                else:
                    n_fail += 1
            else:
                p1 = "PASS" if record["phase1_passed"] else "FAIL"
                debug_tag = (
                    " (via debug)"
                    if record["phase1_debug_ran"] and record["phase1_passed"]
                    else ""
                )
                clarify_t = record["timing"]["phase1_clarification_secs"]
                sql_t = record["timing"]["phase1_sql_gen_secs"]
                timing_str = ""
                if clarify_t is not None and sql_t is not None:
                    timing_str = f"  clarify={clarify_t:.1f}s  sql={sql_t:.1f}s"
                elif sql_t is not None:
                    timing_str = f"  sql={sql_t:.1f}s"
                turns = record["turns_used"]
                print(
                    f"  Phase 1: {p1}{debug_tag}  turns={turns}/{max_turn}{timing_str}"
                )

                if record["phase2_passed"] is not None:
                    p2 = "PASS" if record["phase2_passed"] else "FAIL"
                    p2_debug = (
                        " (via debug)"
                        if record["phase2_debug_ran"] and record["phase2_passed"]
                        else ""
                    )
                    p2_sql_t = record["timing"]["phase2_sql_gen_secs"]
                    p2_t_str = f"  sql={p2_sql_t:.1f}s" if p2_sql_t is not None else ""
                    print(f"  Phase 2: {p2}{p2_debug}{p2_t_str}")
                elif record["phase1_passed"]:
                    print("  Phase 2: N/A (no follow-up)")
                else:
                    print("  Phase 2: skipped (phase 1 failed)")

                print(f"  reward={record['total_reward']:.2f}")
                sum_reward += record["total_reward"]

                if record["phase1_passed"] and (
                    record["phase2_passed"] is None or record["phase2_passed"]
                ):
                    n_pass += 1
                else:
                    n_fail += 1

            print()

        indexed_tasks = list(enumerate(tasks, 1))
        if workers == 1:
            for indexed_task in indexed_tasks:
                emit_result(execute_task(indexed_task))
        else:
            # createdb --template allows one session per template, and each
            # database has a single shared connector, so a database already
            # in flight stays queued until its running task finishes.
            by_db: dict[str, deque] = {}
            for indexed_task in indexed_tasks:
                by_db.setdefault(indexed_task[1]["selected_database"], deque()).append(
                    indexed_task
                )
            idle: deque[str] = deque(by_db)
            in_flight: dict[Any, str] = {}
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="bird-interact"
            ) as pool:

                def start_available() -> None:
                    while len(in_flight) < workers and idle:
                        db_name = idle.popleft()
                        fut = pool.submit(execute_task, by_db[db_name].popleft())
                        in_flight[fut] = db_name

                start_available()
                while in_flight:
                    done, _ = wait(set(in_flight), return_when=FIRST_COMPLETED)
                    for fut in done:
                        db_name = in_flight.pop(fut)
                        emit_result(fut.result())
                        if by_db[db_name]:
                            idle.append(db_name)
                    start_available()

    finally:
        print(f"\nStopping {adapter} adapter...")
        adapter_proc.terminate()
        try:
            adapter_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            adapter_proc.kill()

    # ── Final summary ─────────────────────────────────────────────────────────
    total_t = time.time() - t_run_start
    total_tasks = n_pass + n_fail + n_error
    print("=" * 60)
    print("Run complete")
    print("=" * 60)
    print(
        f"Tasks:   {total_tasks}  |  Pass: {n_pass}  Fail: {n_fail}  Error: {n_error}"
    )
    if total_tasks > 0:
        print(
            f"Score: {sum_reward / total_tasks * 100:.1f}%  (sum of rewards / tasks run)"
        )
    print(f"Wall time: {total_t / 3600:.2f}h  ({total_t:.0f}s)")
    print(f"Output:    {jsonl_path}")
    print(f"           {csv_path}")


if __name__ == "__main__":
    main()
