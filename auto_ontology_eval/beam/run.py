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
    Hands each question to the agent. Writes ``<tag>_answers.jsonl``: the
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
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

from .endpoint import make_ask, resolve_judge_model
from . import judge as instrument
from .reference import best, column
from .scoring import ORDERING_ABILITY, ability_means, mean, overall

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
JUDGE_PROMPT = "beam"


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


def agent_answer(
    question: str, scope: str
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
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

    Returns ``(response, trajectory, citations)``. The trajectory is the agent's whole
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

    from auto_ontology_eval.ingestion.conversation_ingest import EVAL_USER

    answer = get_agent_response_with_state(
        AgentRequest(
            # Memory is read only for the asking user; the ingest wrote every
            # transcript as this one's.
            user_id=EVAL_USER,
            question=question,
            calculation=False,
            information=False,
            conversation=True,
            # The memory the conversation search is scoped to. The library
            # takes it from ``target_db``; an older one read only path_state.
            target_db=scope,
            path_state={"target_db": scope},
            connectors=[],
            prediction=False,
        )
    )
    path_state = answer.get("path_state") or {}
    cited = dict(path_state.get("react_citations") or {})
    if refused := path_state.get("react_unread_refused"):
        cited["refused"] = refused
    return (
        (answer.get("response") or "").strip(),
        path_state.get("react_trajectory") or [],
        cited,
    )


#: The transcript a retrieved turn came from, as the agent's search tool
#: labels it in every observation.
_TURN_CONVERSATION = re.compile(r'<turn\b[^>]*\bconversation="([^"]*)"')


def require_own_conversation(
    trajectory: Sequence[dict[str, Any]], conversation_id: str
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
    foreign = sorted(seen - {conversation_id})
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
    # The traceback scrolls off a terminal long before anyone looks at a run
    # that failed overnight; this keeps which question failed and why.
    failed_path = out.with_name(f"{out.stem}_failed.jsonl")
    failed_path.unlink(missing_ok=True)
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
                except Exception as exc:
                    failures += 1
                    logger.exception(
                        "conversation %s / %s failed",
                        row.get("conversation_id"),
                        row.get("ability"),
                    )
                    with failed_path.open("a", encoding="utf-8") as failed:
                        failed.write(
                            json.dumps(
                                {
                                    "conversation_id": row.get("conversation_id"),
                                    "ability": row.get("ability"),
                                    "question_index": row.get("question_index"),
                                    "question": row.get("question"),
                                    "step": verb,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc(),
                                }
                            )
                            + "\n"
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


def answer_questions(
    *,
    scale: str,
    ids: Sequence[str] | None = None,
    workers: int = 4,
    tag: str = "agent",
    limit: int | None = None,
    results_dir: Path = RESULTS_DIR,
    abilities: Sequence[str] | None = None,
) -> int:
    """Answer every question with the agent, without scoring.

    Returns the answers written. The rubric is carried into the output so the
    judging step needs nothing but this file -- a scored result should be
    reproducible from one artifact, not from one artifact plus whatever
    ``questions.csv`` happens to say later.

    One arm, deliberately. A one-shot similarity search read by a single
    reader is precisely BEAM's RAG baseline, and they published it for four
    readers; re-running a weaker version of a number they already measured
    would only invite quoting ours in its place. So the baseline column stays
    theirs, and this answers with the system under test.
    """
    rows = load_questions(scale, ids)
    if abilities is not None:
        wanted = set(abilities)
        rows = [row for row in rows if row["ability"] in wanted]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise SystemExit(f"No questions selected for scale {scale}")

    # What actually governed this run. The agent is its own reader and does
    # its own searching, so its budget is the only thing here worth recording
    # -- and it comes from the environment the whole library shares rather
    # than from an argument, which is why it is read rather than passed.
    applied: dict[str, Any] = agent_limits()
    _write_plan(scale, tag, results_dir, rows)
    logger.info(
        "Answering %d question(s) over %d conversation(s): workers=%d %s",
        len(rows),
        len({r["conversation_id"] for r in rows}),
        workers,
        " ".join(f"{k}={v}" for k, v in applied.items()),
    )

    def work(row: dict[str, Any]) -> dict[str, Any]:
        scope = scope_for(scale, row["conversation_id"])
        started = time.monotonic()
        # Entered inside the worker, because the handler travels on a
        # contextvar and a ThreadPoolExecutor thread does not inherit one
        # entered outside. Verified to capture the agent's whole loop,
        # several frames down in the library.
        with get_usage_metadata_callback() as usage:
            response, trajectory, cited = agent_answer(row["question"], scope)
            require_own_conversation(trajectory, row["conversation_id"])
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
            **token_counts(usage.usage_metadata),
            # The only record of what was looked at. The agent decides its own
            # searches, so unlike a fixed retrieval there is nothing settled
            # before the question is seen that could be written down instead.
            **({"trajectory": trajectory} if trajectory else {}),
            # What the answer said it rests on, against what the agent was
            # actually shown. Empty unless the run asked for it. ``refused``
            # is what an earlier submission cited without having read, when
            # the run sent it back to read before answering.
            **({"citations": cited} if cited else {}),
        }

    out = answers_path(scale, tag, results_dir)
    results, seconds = _run_concurrently(
        rows, work, out=out, workers=workers, verb="answered"
    )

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
        return [json.loads(line) for line in handle if line.strip()]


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
    """What the agent answered under, for the summary.

    A list rather than a value per key, because a mixed answers file is a real
    possibility -- appending a re-run of a few questions under a larger tool
    budget is the obvious way to patch a partial run, and a summary claiming
    the whole file used one setting would hide that. Older files predate these
    keys and report ``unrecorded``.
    """
    settings: dict[str, Any] = {}
    for key in (
        "react_max_conversation_observation_chars",
        "react_max_observation_chars",
        "react_max_tool_calls",
        "reader_model",
        "reader_model_non_reasoning",
    ):
        seen = sorted({str(r.get(key, "unrecorded")) for r in rows})
        settings[key] = seen[0] if len(seen) == 1 else seen
    return settings


def _ordering_metric(
    results: Sequence[dict[str, Any]],
    scored: Sequence[tuple[str, str, float]],
) -> dict[str, Any]:
    """Event ordering by the paper's metric, and the overall it would produce.

    Upstream computes both numbers for this ability and publishes the tau; we
    score the nuggets and publish that. Rather than argue which is right, both
    are reported, and a reader comparing against a given table can pick the one
    that table was built with.

    Returns nothing at all when the run had no event-ordering question, so a
    partial run cannot show a paper-metric overall that no tau went into.
    """
    taus = [
        r["ordering"]["tau_norm"]
        for r in results
        if r.get("ordering") and "tau_norm" in r["ordering"]
    ]
    if not taus:
        return {}

    tau_mean = mean(taus)
    swapped = [
        (conversation_id, ability, tau_mean if ability == ORDERING_ABILITY else score)
        for conversation_id, ability, score in scored
    ]
    return {
        "event_ordering_tau_norm": tau_mean,
        "overall_paper_metric": overall(swapped),
    }


def judge_answers(
    *,
    scale: str,
    tag: str = "agent",
    judge_model: str | None = None,
    workers: int = 4,
    limit: int | None = None,
    results_dir: Path = RESULTS_DIR,
    verdicts_name: str | None = None,
) -> dict[str, Any]:
    """Score an answers file. Returns the summary.

    The summary lands only at the end, unlike the per-question rows. A partial
    summary read as a score is worse than no summary: the headline number gives
    each of the ten abilities a tenth of the weight regardless of how many of
    its questions actually ran.

    The verdicts and summary are named *verdicts_name*, *tag* by default; a
    repeat judging of the same answers is written under its own name so the
    first is kept.
    """
    name = verdicts_name or tag
    rows = load_answers(scale, tag, results_dir)
    if limit is not None:
        rows = rows[:limit]

    model = resolve_judge_model(judge_model, instrument.DEFAULT_JUDGE_MODEL)
    ask = make_ask(model=model)
    logger.info(
        "Judging %d answer(s) with %s, workers=%d",
        len(rows),
        model,
        workers,
    )

    def work(row: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        result = instrument.score_question(
            conversation_id=row["conversation_id"],
            ability=row["ability"],
            question=row["question"],
            response=row["response"],
            rubric=row["rubric"],
            ask=ask,
        )
        return {
            **{k: v for k, v in asdict(result).items() if k != "verdicts"},
            "question_index": row["question_index"],
            "difficulty": row["difficulty"],
            "verdicts": [asdict(v) for v in result.verdicts],
            # On every row, so a verdict read back later can be checked against
            # the judge it is being compared as.
            "judge_prompt": JUDGE_PROMPT,
            "judge_model": model,
            "seconds": round(time.monotonic() - started, 1),
        }

    out_dir = results_dir / scale
    results, seconds = _run_concurrently(
        rows, work, out=out_dir / f"{name}.jsonl", workers=workers, verb="judged"
    )

    scored = [(r["conversation_id"], r["ability"], r["score"]) for r in results]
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
        **_answer_settings(rows),
        "judge_model": model,
        "judge_prompt": JUDGE_PROMPT,
        "judge_errors": sum(
            1
            for r in results
            for v in r["verdicts"]
            if str(v["reason"]).startswith("ERROR:")
        ),
        # How each scored conversation's graph was built. On the summary and
        # not in a note somewhere, because the settings change what the agent
        # can retrieve, and two runs built differently are not two runs.
        "graphs": _graph_provenance(
            sorted({r["conversation_id"] for r in results}, key=int), scale
        ),
        "ability_means": ability_means(scored),
        "overall": overall(scored),
        # Event ordering twice over, because the field disagrees about how to
        # score it and the two answers are 40-odd points apart. ``overall``
        # above scores it by nuggets, like the other nine abilities and like
        # every published vendor result. These two carry the paper's own
        # choice, ``tau_norm``, which is what its printed averages contain --
        # so ``overall_paper_metric`` is the only figure here that can be read
        # against LIGHT's 0.358, and the only one that should be.
        **_ordering_metric(results, scored),
        "seconds": round(seconds, 1),
    }
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))

    _report(summary)
    return summary


def judge_pass_name(tag: str, judging: int) -> str:
    """The verdicts name of the *judging*-th judging of *tag*'s answers, from 1."""
    return tag if judging == 1 else f"{tag}_judge{judging}"


def rejudge_answers(
    *,
    scale: str,
    tag: str,
    judgings: int,
    judge_model: str | None = None,
    workers: int = 4,
    results_dir: Path = RESULTS_DIR,
) -> list[dict[str, Any]]:
    """Judge *tag*'s answers until there are *judgings* judgings of them.

    The judge is a model and grades the same answer differently from one call
    to the next, by about as much as two runs of the agent differ. Repeat
    judgings of one set of answers measure that part alone, and their average
    is what a comparison between runs should be made on. Judgings already on
    disk are kept, so asking for three after two runs only the third.
    """
    summaries = []
    for judging in range(2, judgings + 1):
        name = judge_pass_name(tag, judging)
        if (results_dir / scale / f"{name}_summary.json").exists():
            continue
        summaries.append(
            judge_answers(
                scale=scale,
                tag=tag,
                judge_model=judge_model,
                workers=workers,
                results_dir=results_dir,
                verdicts_name=name,
            )
        )
    return summaries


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
    # Gapped against the paper-metric overall, not the headline. The paper's
    # columns score event ordering by tau, so the headline -- which scores it
    # by nuggets, for parity with the vendors -- is some 4 points higher for
    # reasons that have nothing to do with the run. Subtracting it from 0.358
    # would be the very comparison this module warns about everywhere else.
    ours = summary.get("overall_paper_metric", summary["overall"])
    for method, label in (("rag", "BEAM RAG baseline"), ("light", "BEAM LIGHT")):
        who, score = best(method)
        logger.info(
            "  %-26s %6.3f %+8.3f  (%s)",
            label,
            score,
            ours - score,
            who,
        )
    logger.info("  %-26s %6.3f", "OVERALL (nuggets)", summary["overall"])
    if "overall_paper_metric" in summary:
        logger.info(
            "  %-26s %6.3f   (event ordering by tau %.3f)",
            "OVERALL (paper metric)",
            summary["overall_paper_metric"],
            summary["event_ordering_tau_norm"],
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
    ids: Sequence[str] | None = None,
    judge_model: str | None = None,
    workers: int = 4,
    limit: int | None = None,
    results_dir: Path = RESULTS_DIR,
    abilities: Sequence[str] | None = None,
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
            scale=scale,
            ids=ids,
            workers=workers,
            tag=round_tag,
            limit=limit,
            results_dir=results_dir,
            abilities=abilities,
        )
        per_round.append(
            judge_answers(
                scale=scale,
                tag=round_tag,
                judge_model=judge_model,
                workers=workers,
                results_dir=results_dir,
            )
        )
        per_round[-1]["answered"] = answered

    expected = load_questions(scale, ids)
    if abilities is not None:
        expected = [q for q in expected if q["ability"] in set(abilities)]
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
        **{k: v for k, v in per_round[0].items() if k in _PINNED},
        "judge_model": per_round[0]["judge_model"],
        "judge_prompt": per_round[0]["judge_prompt"],
        "judge_errors": sum(s["judge_errors"] for s in per_round),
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
_PINNED = (
    "react_max_conversation_observation_chars",
    "react_max_observation_chars",
    "react_max_tool_calls",
    "reader_model",
    "reader_model_non_reasoning",
    "conversations",
    # Every round reads the same graphs -- a rebuild between rounds would
    # already have failed the question-set check -- so the first round's
    # record describes the pooled number too.
    "graphs",
)
