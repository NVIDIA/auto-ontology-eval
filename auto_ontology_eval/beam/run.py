# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ingest BEAM conversations and run its questions against them.

Three steps, each writing a file the next one reads:

``ingest_scale``
    One memory per conversation. Each gets its own ``database_name`` scope
    (``beam_100K_7``), which is how a question about conversation 7 is kept from
    retrieving conversation 3 -- the benchmark exists to catch exactly that kind
    of pooling, so the isolation is structural rather than a filter someone has
    to remember to pass.

``answer_questions``
    Runs one selected arm. Writes ``<tag>_answers.jsonl``: the
    question, the answer, and the trajectory that produced it. No scoring.

``judge_answers``
    Scores that file. Writes ``<tag>.jsonl`` and ``<tag>_summary.json``.

Answering and judging are separate because they fail and change for unrelated
reasons, and each is expensive enough that redoing both to fix one is the main
cost of an experiment. A judge fix should not cost 400 agent runs, and a
retrieval change should not cost 1,051 judge calls. It also means an answers
file is reviewable on its own: when a score looks wrong the question is almost
always whether the agent found the turn, and the trajectory in
``<tag>_answers.jsonl`` answers that without rerunning anything.

Upstream splits them the same way, into ``answer_generation.py`` and
``run_evaluation.py``.

Ingest upserts, so re-running it converges rather than duplicating. The other
two are not resumable: each writes rows as they finish, so a killed run leaves
its completed work on disk to read, but a re-run starts its file over.
"""

from __future__ import annotations

import csv
import html
import json
import logging
import re
import statistics
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

from auto_ontology_eval.ingestion.conversation_ingest import EVAL_USER

from .arms import (
    AO_HYBRID,
    BEAM_ARMS,
    DIRECT_SEARCH,
    FULL_CONTEXT,
    TURNS_ONLY,
    require_turns_only,
)
from .prompts import full_context_messages, transcript_text
from .gym_score import (
    DEFAULT_JUDGE_MODEL,
    ability_means,
    mean,
    overall,
    score_answers,
)
from .reference import best, column

logger = logging.getLogger(__name__)

#: The corpus name, which is also the ``datasets/`` directory and the prefix
#: on every scope. Read by ``CORPORA`` to pick the source that parses it.
CORPUS = "beam"

#: Where ``scripts/seed/seed_beam.py`` puts things.
DATA_DIR = Path(__file__).resolve().parents[2] / "datasets" / CORPUS

#: Where runs land. Git-ignored; a results file committed by hand is a result
#: nobody can reproduce.
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "beam"

#: Which instrument scored a row, recorded on every row and in every summary.
#: There is only one, which is exactly why it is still written down: a result
#: file that does not say how it was judged cannot be read years later, and
#: this repository has already scored BEAM two different ways.
JUDGE_PROMPT = "gym:beam_upstream"


def scope_for(scale: str, conversation_id: str) -> str:
    """The memory scope one conversation is ingested under.

    Spelled by the shared ingest, so a scope written by one entry point is
    read by the other. Every arm resolves a scope through here rather than
    formatting its own: a reader looking in a scope the ingest did not write
    retrieves nothing and reports it as a bad answer.
    """
    from auto_ontology_eval.ingestion.conversation_ingest import scope_for as shared

    return shared(CORPUS, scale, conversation_id)


def conversation_ids(scale: str) -> list[str]:
    """Every conversation id on disk for *scale*, in numeric order.

    Listed by the source rather than globbed here, so where the files sit is
    known in one place -- the reader's -- and not restated by every caller
    that wants to know what was seeded.

    Re-sorted numerically, which the source cannot do for us: its ids are
    opaque strings and ``ct_lss_qa`` has no number in it, so it sorts them as
    text and BEAM's would come back ``1, 10, 11, ... 2, 20``.
    """
    from auto_ontology.conversations.sources import create_source
    from auto_ontology_eval.ingestion.conversation_ingest import CORPORA

    ids = create_source(CORPORA[CORPUS], DATA_DIR / scale).get_conversations()
    if not ids:
        raise SystemExit(
            f"No BEAM data at {DATA_DIR / scale}. Fetch it with:\n\n"
            f"    uv run python scripts/seed/seed_beam.py --scale {scale}"
        )
    return sorted(ids, key=int)


def dataset_source(scale: str) -> dict[str, Any] | None:
    """The repo and commit *scale* was downloaded from, if recorded.

    ``None`` for data fetched before the revision was pinned; re-download it
    with ``--force`` to get a run whose questions can be traced.
    """
    path = DATA_DIR / scale / "source.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_questions(
    scale: str, ids: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """BEAM's questions for *scale*, rubrics already parsed.

    Returned in file order, which is conversation then ability then index, so a
    truncated run covers whole conversations rather than a slice of every one.
    """
    path = DATA_DIR / scale / "questions.csv"
    if not path.is_file():
        raise SystemExit(
            f"No questions at {path}; run scripts/seed/seed_beam.py --scale {scale}"
        )

    wanted = set(ids) if ids is not None else None
    with path.open(encoding="utf-8") as handle:
        rows = [
            {**row, "rubric": json.loads(row["rubric"])}
            for row in csv.DictReader(handle)
            if wanted is None or row["conversation_id"] in wanted
        ]
    return rows


def ingest_scale(
    scale: str, *, ids: Sequence[str] | None = None, reset: bool = True
) -> int:
    """Build one memory per conversation. Returns the turns written.

    *reset* clears a scope's vectors before reloading it, which is what makes a
    re-ingest after an ingest-side change honest -- without it, turns that no
    longer exist keep answering searches.
    """
    from auto_ontology_eval.ingestion.conversation_ingest import ingest_corpus

    # The ids come from the scale's index rather than the source listing, so a
    # conversation the question set never asks about is not embedded just
    # because its file is on disk.
    return ingest_corpus(
        CORPUS,
        scale,
        ids=list(ids) if ids is not None else conversation_ids(scale),
        reset=reset,
    )


def token_counts(usage: dict[str, Any]) -> dict[str, Any]:
    """Flatten a usage callback's per-model totals into row fields.

    Summed across models rather than kept per model: a question may touch more
    than one endpoint, and what is being compared is the cost of answering it,
    not of any one call. The model names are kept alongside so a total can be
    read back to the endpoints that produced it, since a cached-heavy total
    from one provider is not comparable with an uncached total from another.

    ``cached_input_tokens`` is reported separately because it is already part
    of ``input_tokens`` -- the providers count it that way, and adding it again
    would roughly double a loop that re-sends its whole history every step.
    """

    def across(field: str, details: str | None = None) -> int:
        if details is None:
            return sum(int(m.get(field) or 0) for m in usage.values())
        return sum(int((m.get(details) or {}).get(field) or 0) for m in usage.values())

    return {
        "input_tokens": across("input_tokens"),
        "cached_input_tokens": across("cache_read", "input_token_details"),
        "output_tokens": across("output_tokens"),
        "total_tokens": across("total_tokens"),
        "token_models": sorted(usage),
    }


def agent_limits() -> dict[str, int | str]:
    """The agent's budget and reader, read from the library that enforces them.

    Recorded per row because it is not ours to set. The ReAct loop takes these
    from the environment at call time, so they are neither in the benchmark
    spec nor in the payload, and a score saved without them cannot be
    reproduced or compared: raising the observation cap from its default moved
    this arm by more than the gap between the two arms being compared, and
    nothing in the output said which cap had been used.

    Empty for the arms that never reach the agent, so a vector run is not
    annotated with budgets that did not apply to it.
    """
    from auto_ontology.retrieval.text_to_sql.react import config
    from auto_ontology.utils.model_config import resolve

    return {
        # The conversation ceiling is the one this arm answers under; the
        # general one is recorded beside it because it is what the arm would
        # fall back to, and the two differing is the normal case.
        "react_max_conversation_observation_chars": (
            config.max_conversation_observation_chars()
        ),
        "react_max_observation_chars": config.max_observation_chars(),
        "react_max_tool_calls": config.max_tool_calls(),
        # Which model wrote the answers, read the same way and for the same
        # reason. The paper's table is four columns of one method because the
        # reader is worth as much as the method -- one unchanged RAG setup
        # spans 0.269 to 0.323 on reader alone -- so a score of ours filed
        # without naming its reader is as unreadable as one of theirs would be.
        # Both are recorded: the agent reasons on the first and falls back to
        # the second for calls marked non-reasoning.
        "reader_model": resolve("REASONING", "MODEL"),
        "reader_model_non_reasoning": resolve("NON_REASONING", "MODEL"),
    }


def plan_path(scale: str, tag: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Where the intended size of a run is written before it starts."""
    return results_dir / scale / f"{tag}_plan.json"


def _write_plan(
    scale: str, tag: str, results_dir: Path, rows: Sequence[dict[str, Any]]
) -> Path:
    """Record how many questions this run means to answer, before answering any.

    The streamed output cannot say how far along it is: a reader counting
    finished rows knows the numerator and has to infer the denominator, and
    every inference is wrong early on -- conversations arrive one at a time,
    so a guess from the conversations seen so far reads 16/20 at the point a
    400-question run is 4% done. Written first so it is there for the whole
    run, which is the only time anyone wants it.
    """
    out = plan_path(scale, tag, results_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "questions": len(rows),
                "conversations": sorted({str(r["conversation_id"]) for r in rows}),
                "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def answers_path(scale: str, tag: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Where ``answer_questions`` writes and ``judge_answers`` reads."""
    return results_dir / scale / f"{tag}_answers.jsonl"


def agent_answer(question: str, scope: str) -> tuple[str, list[dict[str, Any]]]:
    """Answer *question* about the *scope* transcript through the ReAct agent.

    Conversation search is on and nothing else: the agent chooses what to
    search for, reads what comes back, and may search again before it answers.
    That loop is the whole point -- the paper's RAG baseline retrieves once,
    and two of the losses that survived every prompt change need a second look
    at the transcript, which no amount of tuning a single retrieval can give.

    A conversation memory is a ``catalog_database`` carrying transcripts and no
    tables, so ``calculation`` is off: there is no warehouse to connect to and
    no query to write. ``information`` is off too, because the catalog of a
    database with no tables describes nothing.

    Returns ``(response, trajectory)``. The trajectory is the agent's whole
    path -- every tool call with its arguments and every observation that came
    back -- which is the only record of what it chose to do, since nothing
    here decided the retrieval in advance. It is also why no context string is
    returned: the agent assembles its own and does not report it.

    Nothing here shapes the prompt. Whether the agent is briefed on the
    transcript before it searches is the library's
    ``conversation_briefing_enabled`` flag, and belongs there: a prompt that
    improved a score from inside the harness would be tuning for the
    benchmark, and the system it described would not be the shipped one.
    """
    from auto_ontology.retrieval.text_to_sql.main import (
        get_agent_response_with_state,
    )
    from auto_ontology.retrieval.text_to_sql.state import AgentRequest

    answer = get_agent_response_with_state(
        AgentRequest(
            question=question,
            calculation=False,
            information=False,
            conversation=True,
            # Only a top-level target marks this database as explicitly chosen.
            # A target in path_state alone leaves all of EVAL_USER's uploads searchable.
            target_db=scope,
            user_id=EVAL_USER,
            connectors=[],
            prediction=False,
        )
    )
    path_state = answer.get("path_state") or {}
    # AO can return a normal-looking answer after a failed model call,
    # wrapped node failure, or interrupted pipeline. Keep genuine agent
    # outcomes (including no_submission) but fail the run on these errors.
    if (
        path_state.get("react_end_reason") == "model_error"
        or path_state.get("error")
        or (
            "final_response" not in path_state
            and str(answer.get("response")).startswith("Agent failed: ")
        )
    ):
        raise RuntimeError("BEAM agent execution failed")
    return (answer.get("response") or "").strip(), path_state.get(
        "react_trajectory"
    ) or []


#: The transcript a retrieved turn came from, as the agent's search tool
#: labels it in every observation.
_TURN_CONVERSATION = re.compile(r'<turn\b[^>]*\bconversation="([^"]*)"')


def require_own_conversation(
    trajectory: Sequence[dict[str, Any]],
    conversation_id: str,
    *,
    scope: str | None = None,
) -> None:
    """Fail if the agent saw a turn from any transcript but *conversation_id*.

    Isolation rests on the library scoping each search to ``target_db``, and
    nothing else would notice if it stopped: a question answered from another
    conversation's turns scores as if it had been answered from its own, which
    is the pooling the benchmark exists to catch.
    """
    seen = {
        html.unescape(found)
        for step in trajectory
        if step.get("role") == "tool"
        for found in _TURN_CONVERSATION.findall(str(step.get("content") or ""))
    }
    # AO can qualify a transcript with its memory scope. Only accept the exact
    # scope searched: a suffix match would let a different upload pass.
    allowed = {conversation_id}
    if scope:
        allowed.add(f"{scope}/{conversation_id}")
    foreign = sorted(seen - allowed)
    if foreign:
        raise RuntimeError(
            f"the agent answering a question about conversation "
            f"{conversation_id} retrieved turns from {foreign}"
        )


def _run_concurrently(
    rows: Sequence[dict[str, Any]],
    work: Any,
    *,
    out: Path,
    workers: int,
    verb: str,
) -> tuple[list[dict[str, Any]], int, float]:
    """Apply *work* to every row, streaming results to *out*.

    Shared by both steps because the only thing that differs between answering
    and judging is the function in the middle. Rows are written as they finish,
    so a run killed partway leaves its completed work on disk. A row that
    raises is logged with the question it came from and the others carry on,
    but the run then fails: a mean over the questions that survived is higher
    than the score, and nothing downstream could tell it from a complete one.

    Returns ``(results, seconds)``.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures = 0
    write_lock = Lock()
    started = time.monotonic()

    with out.open("w", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, row): row for row in rows}
            for done, future in enumerate(as_completed(futures), start=1):
                row = futures[future]
                try:
                    payload = future.result()
                except Exception:
                    failures += 1
                    logger.exception(
                        "conversation %s / %s failed",
                        row.get("conversation_id"),
                        row.get("ability"),
                    )
                    continue
                results.append(payload)
                with write_lock:
                    handle.write(json.dumps(payload) + "\n")
                    handle.flush()
                if done % 20 == 0 or done == len(rows):
                    logger.info(
                        "  %d/%d %s (%.0fs elapsed)",
                        done,
                        len(rows),
                        verb,
                        time.monotonic() - started,
                    )

    if failures:
        raise RuntimeError(
            f"{failures} of {len(rows)} question(s) failed while {verb}; "
            f"the other {len(results)} are in {out}. A score over the rest "
            "would leave the failures out instead of counting them."
        )
    return results, time.monotonic() - started


_DIRECT_OUTPUT_TOKENS = 8192


def _direct_reader(model: str):
    from auto_ontology.utils.model_config import resolve
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    return ChatOpenAI(
        model=model,
        base_url=resolve("REASONING", "ENDPOINT"),
        api_key=SecretStr(resolve("REASONING", "API_KEY")),
        max_tokens=_DIRECT_OUTPUT_TOKENS,
        max_retries=0,
    )


def _require_transcript(scope: str, cid: str) -> None:
    from auto_ontology.conversations.store import owned_transcripts, turn_count

    if owned_transcripts(EVAL_USER, scope) != {(scope, cid)} or not turn_count(
        scope, owner=EVAL_USER
    ):
        raise RuntimeError(
            f"Expected exactly one nonempty eval transcript in {scope}; re-ingest"
        )


def answer_questions(
    *,
    scale: str,
    beam_arm: str = AO_HYBRID,
    ids: Sequence[str] | None = None,
    workers: int = 4,
    tag: str = "agent",
    limit: int | None = None,
    results_dir: Path = RESULTS_DIR,
    abilities: Sequence[str] | None = None,
) -> int:
    """Answer every question with one arm, without scoring.

    Returns the answers written. The rubric is carried into the output so the
    judging step needs nothing but this file -- a scored result should be
    reproducible from one artifact, not from one artifact plus whatever
    ``questions.csv`` happens to say later.
    """
    if beam_arm not in BEAM_ARMS:
        raise ValueError(f"Unknown beam_arm: {beam_arm}")
    rows = load_questions(scale, ids)
    if abilities is not None:
        wanted = set(abilities)
        rows = [row for row in rows if row["ability"] in wanted]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise SystemExit(f"No questions selected for scale {scale}")

    applied: dict[str, Any] = {"beam_arm": beam_arm}
    reader = None
    cids = {row["conversation_id"] for row in rows}
    if beam_arm == FULL_CONTEXT:
        from auto_ontology.utils.model_config import resolve

        applied["reader_model"] = resolve("REASONING", "MODEL")
        applied["max_output_tokens"] = _DIRECT_OUTPUT_TOKENS
        reader = _direct_reader(applied["reader_model"])
    else:
        if beam_arm == TURNS_ONLY:
            require_turns_only()
            applied.update(DIRECT_SEARCH)
        for cid in cids:
            _require_transcript(scope_for(scale, cid), cid)
        applied.update(agent_limits())
    _write_plan(scale, tag, results_dir, rows)
    logger.info(
        "Answering %d question(s) over %d conversation(s): workers=%d %s",
        len(rows),
        len(cids),
        workers,
        " ".join(f"{k}={v}" for k, v in applied.items()),
    )

    def work(row: dict[str, Any]) -> dict[str, Any]:
        cid = row["conversation_id"]
        started = time.monotonic()
        # Entered inside the worker, because the handler travels on a
        # contextvar and a ThreadPoolExecutor thread does not inherit one
        # entered outside. Verified to capture the agent's whole loop,
        # several frames down in the library.
        direct_usage = None
        with get_usage_metadata_callback() as usage:
            if reader is not None:
                if not cid.isdecimal():
                    raise ValueError("Expected numeric BEAM transcript id")
                path = DATA_DIR / scale / "conversations" / f"{cid}.json"
                messages = full_context_messages(
                    transcript_text(path, cid), row["question"]
                )
                reply = reader.invoke(messages)
                if reply.response_metadata.get("finish_reason") != "stop":
                    raise RuntimeError("Incomplete full-context response")
                direct_usage = reply.usage_metadata
                response = reply.text.strip()
                trajectory = []
            else:
                scope = scope_for(scale, cid)
                response, trajectory = agent_answer(row["question"], scope)
                require_own_conversation(trajectory, cid, scope=scope)
                if beam_arm == TURNS_ONLY and any(
                    "<conversation_note>" in str(step.get("content"))
                    for step in trajectory
                    if step.get("role") == "tool"
                ):
                    raise RuntimeError("Semantic note in turns-only retrieval")
        totals = usage.usage_metadata
        if direct_usage and not totals:
            # Some compatible endpoints supply counts but omit the model name
            # required by LangChain's callback to attribute them.
            totals = {applied["reader_model"]: direct_usage}
        return {
            "conversation_id": row["conversation_id"],
            "ability": row["ability"],
            "question_index": row["question_index"],
            "question": row["question"],
            "difficulty": row["difficulty"],
            "rubric": row["rubric"],
            "response": response,
            **applied,
            "seconds": round(time.monotonic() - started, 1),
            # What the answer cost, summed over every model call the question
            # caused. The agent spends one per step, so a higher score bought
            # with four times the tokens is visible here as a different trade
            # from the same score bought with one call -- which the score
            # alone cannot tell apart.
            **token_counts(totals),
            # The only record of what was looked at. The agent decides its own
            # searches, so unlike a fixed retrieval there is nothing settled
            # before the question is seen that could be written down instead.
            **({"trajectory": trajectory} if trajectory else {}),
        }

    out = answers_path(scale, tag, results_dir)
    results, seconds = _run_concurrently(
        rows, work, out=out, workers=workers, verb="answered"
    )

    if beam_arm == TURNS_ONLY:
        require_turns_only()  # Also fail if a concurrent build populated the catalog.
    blank = sum(1 for r in results if not r["response"].strip())
    logger.info("Wrote %d answer(s) in %.0fs -> %s", len(results), seconds, out)
    if blank:
        logger.warning(
            "%d answer(s) came back empty -- a reasoning reader out of token "
            "budget, or an agent that gave up. They score 0 on every nugget.",
            blank,
        )
    return len(results)


def load_answers(
    scale: str, tag: str, results_dir: Path = RESULTS_DIR
) -> list[dict[str, Any]]:
    """Read back what ``answer_questions`` wrote."""
    path = answers_path(scale, tag, results_dir)
    if not path.is_file():
        raise SystemExit(
            f"No answers at {path}. Produce them first with:\n\n"
            f"    uv run python main.py --database-name beam --scale {scale} "
            "--skip-ingest --skip-semantic"
        )
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    _answer_settings(rows)
    return rows


def question_key(row: dict[str, Any]) -> str:
    """One question's identity across files: conversation, ability, index."""
    return f"{row['conversation_id']}/{row['ability']}/{row['question_index']}"


def _require_one_question_set(
    per_round: Sequence[dict[str, Any]], expected: Sequence[str]
) -> None:
    """Refuse to pool rounds unless every one scored exactly *expected*.

    A round that lost a question has an ``overall`` over the questions that
    survived, which is higher than the score. Pooling it with a complete round
    also compares two question sets and reports the difference as run-to-run
    noise -- which is how an endpoint outage became a 0.520 round that looked
    like a real regression. Counts alone are not enough: two rounds that each
    lost a different question have the same count.

    Raising rather than warning. A warning in a log that is already thousands
    of lines of httpx chatter is not a result anybody sees.
    """
    want = sorted(expected)
    short = [
        f"r{i} (missing {len(set(want) - set(s.get('question_keys') or []))}, "
        f"extra {len(set(s.get('question_keys') or []) - set(want))})"
        for i, s in enumerate(per_round, 1)
        if sorted(s.get("question_keys") or []) != want
    ]
    if short:
        raise RuntimeError(
            f"rounds did not all score the {len(want)} expected questions: "
            f"{', '.join(short)}. Their means are over different question sets "
            "and must not be pooled; the per-round files are on disk -- re-run "
            "those rounds."
        )


def _answer_settings(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Never label legacy or mixed rows with the first answer's identity."""
    if not rows:
        raise ValueError("Empty BEAM answer set")
    for row in rows:
        if row.get("beam_arm") not in BEAM_ARMS:
            raise ValueError("Missing or invalid beam_arm in BEAM answers")
        model = row.get("reader_model")
        if not isinstance(model, str) or not model.strip() or model == "unrecorded":
            raise ValueError("Missing or invalid reader_model in BEAM answers")
    settings = {key: rows[0][key] for key in _ANSWER_FIELDS if key in rows[0]}
    for key in _ANSWER_FIELDS:
        if any(row.get(key) != settings.get(key) for row in rows):
            raise ValueError(f"Mixed {key} in BEAM answers")
    return settings


def judge_answers(
    *,
    scale: str,
    tag: str = "agent",
    judge_model: str | None = None,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Score an answers file with NeMo Gym's BEAM judge. Returns the summary.

    The judging is Gym's (:mod:`.gym_score`); this adds what a result file needs
    beyond a score -- which questions, which graphs, which answer settings.

    ``overall`` is BEAM's published metric: the mean of the ten ability means,
    with event ordering scored by ``tau_norm`` and the other nine by the mean of
    their rubric items. ``overall_nugget_mean`` scores event ordering by its
    rubric items too, which is how earlier runs of this repository reported it.

    The summary lands only at the end, unlike the per-question rows. A partial
    summary read as a score is worse than no summary: the headline number gives
    each of the ten abilities a tenth of the weight regardless of how many of
    its questions actually ran.
    """
    rows = load_answers(scale, tag, results_dir)
    settings = _answer_settings(rows)
    model = judge_model or DEFAULT_JUDGE_MODEL
    logger.info("Judging %d answer(s) with NeMo Gym's BEAM judge, %s", len(rows), model)

    started = time.monotonic()
    results = score_answers(scale, tag, results_dir, judge_model=model)
    seconds = time.monotonic() - started

    by_key = {
        (str(r["conversation_id"]), r["ability"], int(r["question_index"])): r
        for r in rows
    }
    out_dir = results_dir / scale
    with (out_dir / f"{tag}.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            answer = by_key[
                (result["conversation_id"], result["ability"], result["question_index"])
            ]
            handle.write(
                json.dumps(
                    {
                        **result,
                        "beam_arm": settings["beam_arm"],
                        "reader_model": settings["reader_model"],
                        "question": answer["question"],
                        "response": answer["response"],
                        "difficulty": answer["difficulty"],
                        "judge_prompt": JUDGE_PROMPT,
                        "judge_model": model,
                    }
                )
                + "\n"
            )

    scored = [(r["conversation_id"], r["ability"], r["score"]) for r in results]
    nuggets = [(r["conversation_id"], r["ability"], r["nugget_mean"]) for r in results]
    taus = [r["ordering"]["tau_norm"] for r in results if r.get("ordering")]
    summary = {
        "scale": scale,
        "tag": tag,
        "answers_read": len(rows),
        "questions_scored": len(results),
        "questions_failed": 0,
        # Which questions, not just how many: two rounds that each lost a
        # different question have equal counts and different question sets.
        "question_keys": sorted(question_key(r) for r in results),
        "conversations": sorted({r["conversation_id"] for r in results}, key=int),
        "dataset": dataset_source(scale),
        # Read off the answers rather than taken as an argument: judging does
        # not choose the budget the answers were produced under, and a summary
        # naming one they were not produced by is worse than naming none.
        **settings,
        "judge_model": model,
        "judge_prompt": JUDGE_PROMPT,
        # A reply Gym could not read as a score counts as 0 for that rubric
        # item; a failed call masks the question and fails the run instead.
        "judge_errors": sum(r["n_judge_parse_failed"] for r in results),
        # How each scored conversation's graph was built. On the summary and
        # not in a note somewhere, because the settings change what the agent
        # can retrieve, and two runs built differently are not two runs.
        "graphs": (
            _graph_provenance(
                sorted({r["conversation_id"] for r in results}, key=int), scale
            )
            if settings["beam_arm"] == AO_HYBRID
            else {}
        ),
        "ability_means": ability_means(scored),
        "overall": overall(scored),
        "overall_nugget_mean": overall(nuggets),
        **({"event_ordering_tau_norm": mean(taus)} if taus else {}),
        "seconds": round(seconds, 1),
    }
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))

    _report(summary)
    return summary


def _graph_provenance(conversation_ids: Sequence[str], scale: str) -> dict[str, Any]:
    """The build settings behind each conversation's graph.

    Only the settings, not the counts: a summary says what a run measured, and
    repeating how many nodes each graph had would make it the place people
    read that from, which is the provenance file's job.

    A conversation whose graph predates the recording gets ``None``. Left
    visible rather than dropped -- a run over twenty conversations where one
    of them has no record is a run whose number cannot be reproduced, and the
    summary should say so rather than look complete.
    """
    from auto_ontology_eval.ingestion.conversation_semantic import read_provenance

    settings = ("verify", "subject_agent", "relate", "window_chars", "built_at")
    out: dict[str, Any] = {}
    for conversation_id in conversation_ids:
        record = read_provenance(scope_for(scale, conversation_id))
        out[conversation_id] = (
            None if record is None else {k: record.get(k) for k in settings}
        )
    return out


def _warn_on_mixed_graphs(summary: dict[str, Any]) -> None:
    """Say so when the graphs behind one number were not built the same way.

    The failure this exists for: conversation 2 was built months before the
    other nineteen, with flags nobody wrote down, and the resulting average
    looked like one measurement.
    """
    graphs: dict[str, Any] = summary.get("graphs") or {}
    unrecorded = sorted(k for k, v in graphs.items() if v is None)
    if unrecorded:
        logger.warning(
            "No build record for conversation(s) %s -- rebuild them, or this "
            "number cannot be reproduced.",
            ", ".join(unrecorded),
        )

    names = ("verify", "subject_agent", "window_chars")
    built: dict[tuple[Any, ...], list[str]] = {}
    for conversation_id, record in graphs.items():
        if record is not None:
            built.setdefault(tuple(record[n] for n in names), []).append(
                conversation_id
            )
    if len(built) > 1:
        logger.warning("The graphs behind this number were not built alike:")
        for settings, ids in sorted(built.items(), key=lambda kv: len(kv[1])):
            described = ", ".join(f"{n}={v}" for n, v in zip(names, settings))
            logger.warning("  %-46s conversation(s) %s", described, ", ".join(ids))


def _report(summary: dict[str, Any]) -> None:
    """Print the summary next to the numbers it has to be compared against.

    The paper's columns are printed inline rather than left to a separate
    script, because the question a finished run raises is always which
    abilities it lost on, and reading that off two files is how a 0.19 metric
    mismatch went unnoticed for a week.

    Their LIGHT column is the comparison that matters: beating the RAG
    baseline only says we beat naive retrieval. The reader differs -- they ran
    four models and we answer with the agent -- so this is a comparison of
    systems on one instrument, not a controlled swap of one part.

    """
    means: dict[str, float] = summary["ability_means"]
    reader, _ = best("light")
    theirs = column(reader, "light")

    logger.info("%s", "=" * 58)
    logger.info("BEAM %s / %s", summary["scale"], summary["tag"])
    logger.info("%s", "=" * 58)
    logger.info("  %-26s %6s %8s %8s", "", "ours", "LIGHT", "gap")
    for ability in sorted(means):
        if ability in theirs:
            logger.info(
                "  %-26s %6.3f %8.3f %+8.3f",
                ability,
                means[ability],
                theirs[ability],
                means[ability] - theirs[ability],
            )
        else:
            logger.info("  %-26s %6.3f", ability, means[ability])

    logger.info("%s", "-" * 58)
    # ``overall`` is the paper's own metric -- event ordering by tau -- so it is
    # the figure that can be read against LIGHT's 0.358.
    ours = summary["overall"]
    for method, label in (("rag", "BEAM RAG baseline"), ("light", "BEAM LIGHT")):
        who, score = best(method)
        logger.info(
            "  %-26s %6.3f %+8.3f  (%s)",
            label,
            score,
            ours - score,
            who,
        )
    logger.info("  %-26s %6.3f", "OVERALL", summary["overall"])
    if "overall_nugget_mean" in summary:
        logger.info(
            "  %-26s %6.3f   (event ordering by its nuggets, not tau %.3f)",
            "OVERALL (nugget mean)",
            summary["overall_nugget_mean"],
            summary.get("event_ordering_tau_norm", float("nan")),
        )
    if len(means) < 10:
        logger.warning(
            "Only %d of 10 abilities have questions -- this number is not "
            "comparable to the published one.",
            len(means),
        )
    _warn_on_mixed_graphs(summary)
    published = sorted(str(c) for c in summary.get("conversations") or [])
    if len(published) < 20:
        logger.warning(
            "%d of 20 conversations -- the paper's table averages all twenty, "
            "so this number is not on it.",
            len(published),
        )


def run_rounds(
    *,
    scale: str,
    rounds: int,
    tag: str,
    beam_arm: str = AO_HYBRID,
    ids: Sequence[str] | None = None,
    judge_model: str | None = None,
    workers: int = 4,
    limit: int | None = None,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Answer and judge *rounds* times, then average, writing a pooled summary.

    Each round re-answers as well as re-judges. Re-judging fixed answers would
    measure only judge variance and would understate the spread a reader
    contributes at the same temperature, which is the larger of the two.

    Rounds land under ``<tag>_r<N>`` so each is readable on its own, and the
    pooled file is ``<tag>_rounds.json``. The round standard deviation it
    reports is run-to-run noise on a fixed question set; it is not a confidence
    interval over questions, and on a single conversation it will look far
    smaller than the between-conversation spread that actually limits the
    comparison. Reported because the number it is being compared against is of
    the same kind.
    """
    per_round: list[dict[str, Any]] = []
    for index in range(1, rounds + 1):
        round_tag = f"{tag}_r{index}"
        logger.info("%s", "=" * 62)
        logger.info("Round %d of %d (%s)", index, rounds, round_tag)
        logger.info("%s", "=" * 62)
        answered = answer_questions(
            beam_arm=beam_arm,
            scale=scale,
            ids=ids,
            workers=workers,
            tag=round_tag,
            limit=limit,
            results_dir=results_dir,
        )
        per_round.append(
            judge_answers(
                scale=scale,
                tag=round_tag,
                judge_model=judge_model,
                results_dir=results_dir,
            )
        )
        per_round[-1]["answered"] = answered

    settings = _answer_settings(per_round)
    if settings["beam_arm"] != beam_arm:
        raise ValueError("Scored beam_arm differs from requested arm")
    expected = load_questions(scale, ids)
    if limit is not None:
        expected = expected[:limit]
    _require_one_question_set(per_round, [question_key(q) for q in expected])

    overalls = [s["overall"] for s in per_round]
    abilities = sorted({a for s in per_round for a in s["ability_means"]})
    pooled = {
        "scale": scale,
        "tag": tag,
        "rounds": rounds,
        "round_tags": [f"{tag}_r{i}" for i in range(1, rounds + 1)],
        "round_overalls": [round(v, 4) for v in overalls],
        "questions_failed": sum(s["questions_failed"] for s in per_round),
        **settings,
        "conversations": per_round[0]["conversations"],
        "graphs": per_round[0]["graphs"],
        "judge_model": per_round[0]["judge_model"],
        "judge_prompt": per_round[0]["judge_prompt"],
        "judge_errors": sum(s["judge_errors"] for s in per_round),
        "overall_nugget_mean": mean([s["overall_nugget_mean"] for s in per_round]),
        "ability_means": {
            a: mean(
                [s["ability_means"][a] for s in per_round if a in s["ability_means"]]
            )
            for a in abilities
        },
        "overall": mean(overalls),
        "overall_sd": statistics.stdev(overalls) if len(overalls) > 1 else 0.0,
        "overall_min": min(overalls),
        "overall_max": max(overalls),
        # Pooled the same way, kept in its own keys for the same reason the
        # per-round summaries keep it in its own keys.
    }
    (results_dir / scale / f"{tag}_rounds.json").write_text(
        json.dumps(pooled, indent=2)
    )

    _report(pooled)
    logger.info(
        "  %-26s %.3f +/- %.3f  (%d rounds, %.3f to %.3f)",
        "pooled",
        pooled["overall"],
        pooled["overall_sd"],
        rounds,
        pooled["overall_min"],
        pooled["overall_max"],
    )
    return pooled


#: Settings carried from a round's summary into the pooled one unchanged.
_ANSWER_FIELDS = (
    "beam_arm",
    "top_k",
    "widen",
    "max_output_tokens",
    "react_max_conversation_observation_chars",
    "react_max_observation_chars",
    "react_max_tool_calls",
    "reader_model",
    "reader_model_non_reasoning",
)
