#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A self-refreshing page showing a BEAM run beside the paper's published table.

Reads what is already on disk -- the graph provenance records, the answers and
verdicts a run appends, and the summaries it writes -- and renders one page.
Nothing here computes a score: every number shown is read from an artifact the
harness wrote, so the page cannot disagree with the run.

Written as a file rather than served, and refreshed by a ``<meta>`` tag rather
than by fetch: a ``file://`` page cannot fetch a sibling JSON, and a run being
watched should not need a web server beside it.

Usage::

    uv run python tools/beam_monitor.py                 # once, then exit
    uv run python tools/beam_monitor.py --watch         # rewrite every 10s
    uv run python tools/beam_monitor.py --tag smoke --watch

Then open ``results/monitor.html``.
"""

from __future__ import annotations

import argparse
import html
import csv
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
import json
import math
from statistics import stdev
import os
import re
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auto_ontology_eval.beam.judge import DEFAULT_JUDGE_MODEL  # noqa: E402
from auto_ontology_eval.beam.reference import (  # noqa: E402
    METHOD_NOTES,
    METHODS,
    PAPER_100K,
    best,
)
from auto_ontology_eval.beam.scoring import (  # noqa: E402
    ORDERING_ABILITY,
    ability_means,
    mean,
    overall,
)
from auto_ontology_eval.ingestion.conversation_semantic import (  # noqa: E402
    GRAPHS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("beam_monitor")

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "beam"
DATASETS = REPO / "datasets" / "beam"
LOGS = REPO / "logs" / "graphs"
OUT = REPO / "results" / "monitor.html"
ANSWERS = REPO / "results" / "answers.html"

#: How often the page asks the browser to reload, in seconds.
REFRESH = 10

#: Each arm's figures under Mastra's judge, by its label, then conversation.
MASTRA: dict[str, dict[str, dict[str, object]]] = {}
#: The same under Mastra's judge without the questions whose labels are wrong.
ADJUSTED: dict[str, dict[str, dict[str, object]]] = {}
#: The same under BEAM's judge without the questions whose labels are wrong.
BEAM_ADJUSTED: dict[str, dict[str, dict[str, object]]] = {}
#: Arms measured only by Mastra's judge: their BEAM-judge columns are blanked.
MASTRA_ONLY: set[str] = set()
#: Column titles, set from the command line so a page can say which
#: configuration each judge's column was measured on.
TITLES = {
    "mastra": "mastra",
    "nuggets": "nuggets",
    "adjusted": "mastra adjusted",
    "beam_adjusted": "beam adjusted",
}

#: The paper's ability order, which is also the order its table prints.
ABILITIES = tuple(PAPER_100K)


def turn_counts(scale: str) -> dict[str, int]:
    """Turns per conversation, read off the seeded transcripts.

    A turn is a user message and the assistant's reply, which is the unit the
    ingest writes and therefore the unit a nodes-per-turn figure has to use.
    """
    counts: dict[str, int] = {}
    for path in (DATASETS / scale / "conversations").glob("*.json"):
        chat = json.loads(path.read_text())["chat"]
        counts[path.stem] = sum(len(session) for session in chat) // 2
    return counts


def graph_rows(scale: str) -> list[dict[str, object]]:
    """One row per built graph, newest build settings included."""
    turns = turn_counts(scale)
    rows = []
    for path in GRAPHS_DIR.glob(f"beam_{scale}_*.json"):
        record = json.loads(path.read_text())
        conversation_id = str(record["conversation_id"])
        count = turns.get(conversation_id, 0)
        rows.append(
            {
                **record,
                "turns": count,
                "per_turn": record["nodes"] / count if count else 0.0,
            }
        )
    return sorted(rows, key=lambda r: int(r["conversation_id"]))


#: Shared by the live page and the answers page, so the two cannot drift.
_STYLE = """
  :root { color-scheme: light dark; }
  body { font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
         margin: 24px; max-width: 1500px; }
  h1 { font-size: 17px; margin: 0 0 2px; }
  h2 { font-size: 14px; margin: 26px 0 8px; text-transform: uppercase;
        letter-spacing: .08em; opacity: .75; }
  .sub { opacity: .6; margin-bottom: 4px; }
  table { border-collapse: collapse; }
  th, td { padding: 3px 7px; border-bottom: 1px solid rgba(128,128,128,.25);
            text-align: left; white-space: nowrap; }
  thead th { border-bottom: 1px solid rgba(128,128,128,.6); font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .method { text-align: center; border-left: 1px solid rgba(128,128,128,.45); }
  .reader { font-size: 11px; opacity: .8; text-align: right; }
  .note { font-size: 10px; opacity: .6; font-weight: 400; }
  .avg th, .avg td { border-top: 2px solid rgba(128,128,128,.7); font-weight: 700;
                     font-size: 17px; padding-top: 8px; padding-bottom: 8px; }
  .mine { background: rgba(120,170,255,.13); }
  .first-mine { border-left: 3px solid rgba(120,170,255,.85); }
  .sparse td, .sparse th { background: rgba(255,170,60,.16); }
  .ts { opacity: .55; font-size: 11px; }
  .ok { color: #2e7d32; } .warn { color: #c2410c; font-weight: 600; }
  .none { opacity: .6; }
  .models { margin: 10px 0 2px; }
  .models b { font-weight: 600; }
  .qa { border-bottom: 1px solid rgba(128,128,128,.25); padding: 4px 0; }
  .qa summary { cursor: pointer; white-space: normal; }
  .qa summary .num { display: inline-block; min-width: 34px; font-weight: 600; }
  .tag { font-size: 11px; opacity: .65; padding-right: 4px; }
  .bad { color: #c2410c; }
  .pending { opacity: .45; }
  h3 { font-size: 12px; margin: 16px 0 6px; opacity: .7; }
  .abilities { margin: 4px 0 10px 16px; }
  .abilities th { font-weight: 400; }
  .path { margin: 4px 0 8px 34px; }
  .path summary { cursor: pointer; font-size: 11px; opacity: .7; }
  .step { margin: 6px 0 2px; white-space: normal; max-width: 100ch; }
  .step .q { color: #1565c0; }
  .obs { margin: 2px 0 8px; padding: 6px 10px; max-height: 320px; overflow: auto;
          white-space: pre-wrap; font-size: 11px; max-width: 100ch;
          border-left: 2px solid rgba(128,128,128,.3); opacity: .85; }
  .answer { white-space: pre-wrap; margin: 6px 0 6px 34px; padding: 6px 10px;
             border-left: 2px solid rgba(128,128,128,.4); max-width: 100ch; }
  .qa .sub { margin-left: 34px; font-size: 11px; }
  .nuggets { margin: 0 0 8px 34px; }
  .nuggets td { white-space: normal; vertical-align: top; }
  .nuggets td:nth-child(2) { max-width: 46ch; }
  .why { opacity: .7; font-size: 11px; max-width: 70ch; }
  .bar { height: 7px; background: rgba(128,128,128,.22); border-radius: 4px;
          overflow: hidden; width: 320px; margin: 5px 0; }
  .bar > span { display: block; height: 100%; background: rgba(120,170,255,.95); }
  footer { margin-top: 28px; opacity: .55; font-size: 11px; }
"""


def build_warnings() -> dict[str, int]:
    """Soft failures across the build logs, by kind.

    Retries that exhausted their attempts are the ones worth surfacing: the
    library returns ``None`` and the caller skips the item, so the build
    succeeds and something is quietly missing from the graph.
    """
    counts = {"retried": 0, "gave_up": 0}
    for path in sorted(LOGS.glob("*.log")):
        for line in path.read_text(errors="replace").splitlines():
            if "— retrying." not in line:
                continue
            counts["gave_up" if "attempt 3/3" in line else "retried"] += 1
    return counts


def run_state(scale: str, tag: str, results: Path = RESULTS) -> dict[str, object]:
    """Where a run has got to, from the files it appends as it goes."""
    directory = results / scale
    rounds_path = directory / f"{tag}_rounds.json"
    tag = _round_in_flight(directory, tag)
    answers = directory / f"{tag}_answers.jsonl"
    verdicts = directory / f"{tag}.jsonl"
    summary_path = directory / f"{tag}_summary.json"

    summary: dict[str, object] | None = None
    source = ""
    for candidate in (rounds_path, summary_path):
        if candidate.exists():
            summary = json.loads(candidate.read_text())
            source = candidate.name
            break
    # Nothing final yet, so the table is built from the verdicts judged so
    # far. Without this the page sits on twelve of the paper's columns and two
    # empty ones of ours for the whole run, since the summary is written once
    # at the end -- which is the moment the page stops being needed.
    if summary is None and verdicts.exists():
        summary = _partial(verdicts)
        source = f"{verdicts.name} (judging, means over what is scored so far)"
    # The reader is recorded on the answer rows, not the verdict rows, so a
    # part-way summary has to be told which model produced the answers it is
    # scoring.
    if summary is not None and not summary.get("reader_model"):
        summary["reader_model"] = _first_value(answers, "reader_model")

    return {
        "answered": _line_count(answers),
        "judged": _line_count(verdicts),
        "summary": summary,
        "source": source or summary_path.name,
        "rows": _with_trajectories(_rows(verdicts), _rows(answers)),
        "planned": _planned(
            directory / f"{tag}_plan.json",
            scale,
            # A run that has written its final summary asked exactly the
            # questions it scored, so a finished one needs no fallback and
            # must not get the whole set: the smoke run over two
            # conversations is complete at 40, not 10% of the way to 400.
            finished=(
                0
                if summary is None or summary.get("partial")
                else _line_count(verdicts)
            ),
        ),
    }


def _planned(plan: Path, scale: str, *, finished: int = 0) -> int:
    """How many questions the run means to answer.

    From the plan the run writes before it starts, because nothing else on
    disk knows: the answers file is appended to as questions finish, so
    counting the conversations that appear in it measures how far along the
    run is, not how big it is. Runs that predate the plan file fall back to
    what they finished, or to the whole question set for the scale, which is
    what a run answers unless it was given ``--conversations``.
    """
    if plan.exists():
        return int(json.loads(plan.read_text()).get("questions") or 0)
    if finished:
        return finished
    questions = DATASETS / scale / "questions.csv"
    if not questions.exists():
        return 0
    with questions.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _round_in_flight(directory: Path, tag: str) -> str:
    """``tag`` itself, or its highest-numbered round if that is what exists.

    A run writes ``agent_r1``, ``agent_r2`` and so on, and only pools them into
    plain ``agent`` files at the very end. Watching the bare tag therefore
    shows an empty page for the entire run, which is the one time the page is
    worth looking at. The highest round is the one being written now; earlier
    ones are finished and have their own summaries.
    """
    if (directory / f"{tag}_answers.jsonl").exists():
        return tag
    rounds = sorted(
        (
            int(match.group(1))
            for path in directory.glob(f"{tag}_r*_answers.jsonl")
            if (match := re.fullmatch(rf"{re.escape(tag)}_r(\d+)_answers", path.stem))
        ),
    )
    return f"{tag}_r{rounds[-1]}" if rounds else tag


def _key(row: dict[str, object]) -> tuple[str, str, str]:
    return (
        str(row.get("conversation_id")),
        str(row.get("ability")),
        str(row.get("question_index")),
    )


def _with_trajectories(
    verdicts: list[dict[str, object]], answers: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Verdict rows with the agent's path joined back on, or the answers alone.

    The judge is given the answer text and nothing else, so what it writes
    carries no trace of how the answer was found. The path is on the answer
    row, and the two are matched on conversation, ability and question index
    -- the triple a question is identified by everywhere else here. Without
    the join the paths would be visible for the first half of a run and
    disappear the moment judging replaced the rows.
    """
    if not verdicts:
        return answers
    paths = {_key(row): row.get("trajectory") for row in answers}
    return [row | {"trajectory": paths.get(_key(row))} for row in verdicts]


def _judgings(path: Path) -> list[Path]:
    """*path*'s verdict file and every repeat judging of the same answers."""
    repeats = sorted(
        found
        for found in path.parent.glob(f"{path.stem}_judge*.jsonl")
        if re.fullmatch(rf"{re.escape(path.stem)}_judge\d+", found.stem)
    )
    return [path, *repeats]


def _judged_rows(path: Path) -> list[dict[str, object]]:
    return [row for found in _judgings(path) for row in _rows(found)]


def _question_id(row: dict[str, object]) -> tuple[str, str, str]:
    return (
        str(row.get("conversation_id")),
        str(row.get("ability")),
        str(row.get("question_index")),
    )


def _judging_count(verdicts: Sequence[dict[str, object]]) -> int:
    """How many times the questions in *verdicts* were judged, at most."""
    counts = Counter(_question_id(row) for row in verdicts)
    return max(counts.values(), default=0)


def _rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(errors="replace") if line.strip()]


def _partial(verdicts: Path) -> dict[str, object] | None:
    """Ability means over the rows judged so far, shaped like a summary.

    Deliberately the same shape the finished summary has, so the table does
    not need to know which of the two it was handed. Partial means move as
    questions land and are not the run's result -- the page says so where it
    names its source.
    """
    rows = _rows(verdicts)
    if not rows:
        return None

    def means(key: str) -> dict[str, float]:
        by_ability: dict[str, list[float]] = {}
        for row in rows:
            if isinstance(row.get(key), int | float):
                by_ability.setdefault(row["ability"], []).append(float(row[key]))
        return {k: sum(v) / len(v) for k, v in by_ability.items()}

    ability = means("score")
    return {
        "ability_means": ability,
        # Averaged over abilities, not over questions, because the paper's
        # Average column is a mean of the ten ability scores and an uneven
        # number judged per ability would otherwise weight them differently.
        "overall": sum(ability.values()) / len(ability) if ability else None,
        "questions": len(rows),
        "judge_model": rows[0].get("judge_model"),
        "reader_model": rows[0].get("reader_model"),
        "partial": True,
    }


def conversation_tags(directory: Path, base: str) -> list[tuple[str, str]]:
    """``(conversation_id, tag)`` for a run that writes one tag per conversation.

    A run that answers all four hundred questions under one tag has nothing to
    show for hours: the rows it appends are unjudged, and the summary that
    turns them into a number is written once, at the end. A run that finishes
    and judges one conversation at a time writes twenty of everything instead,
    which is what this finds.
    """
    found = []
    for path in directory.glob(f"{base}_c*_answers.jsonl"):
        if match := re.fullmatch(rf"{re.escape(base)}_c(\d+)_answers", path.stem):
            found.append((match.group(1), f"{base}_c{match.group(1)}"))
    return sorted(found, key=lambda pair: int(pair[0]))


def _taus(verdicts: Sequence[dict[str, object]]) -> list[float]:
    """The normalised Kendall tau of every event-ordering question scored."""
    found = []
    for row in verdicts:
        ordering = row.get("ordering")
        if isinstance(ordering, dict) and isinstance(
            ordering.get("tau_norm"), int | float
        ):
            found.append(float(ordering["tau_norm"]))
    return found


def _metrics(verdicts: Sequence[dict[str, object]]) -> dict[str, object]:
    """Both headline numbers over *verdicts*, and the tau behind the second.

    ``nuggets`` scores all ten abilities by their rubric items, which is what
    every published vendor result is. ``paper`` substitutes the tau for event
    ordering, which is what BEAM's own averages contain and therefore the only
    one of the two that can be read against their 0.358.

    ``paper`` is absent until an event-ordering question has been scored.
    Substituting a tau no question produced would be a third number.
    """
    scored = [
        (str(row["conversation_id"]), str(row["ability"]), float(row["score"]))
        for row in verdicts
        if isinstance(row.get("score"), int | float)
    ]
    if not scored:
        return {"nuggets": None, "paper": None, "tau": None, "means": {}, "judges": 0}

    taus = _taus(verdicts)
    tau = mean(taus) if taus else None
    paper = (
        overall(
            [
                (
                    conversation_id,
                    ability,
                    tau if ability == ORDERING_ABILITY else score,
                )
                for conversation_id, ability, score in scored
            ]
        )
        if tau is not None
        else None
    )
    return {
        "nuggets": None if _tau_stored_as_score(verdicts) else overall(scored),
        "paper": paper,
        "tau": tau,
        "means": ability_means(scored),
        # Every judging is a row, so the means above already average a
        # question over its judgings; this says how many there were.
        "judges": _judging_count(verdicts),
    }


def _tau_stored_as_score(verdicts: Sequence[dict[str, object]]) -> bool:
    """Whether this arm kept the tau in ``score`` for its ordering questions.

    Runs before the dual metric existed scored event ordering by the tau and
    wrote it to the one score field, so their nugget average is the paper
    metric wearing the other name. The two are indistinguishable by the file
    they are in -- both are verdict rows, both have both fields -- so it is
    asked of the rows: if every ordering question's score is exactly its tau,
    nothing nugget-shaped was ever recorded for them and the nugget average
    is not this arm's to report.
    """
    ordering = [row for row in verdicts if str(row.get("ability")) == ORDERING_ABILITY]
    if not ordering:
        return False
    return all(
        isinstance(row.get("ordering"), dict)
        and row["ordering"].get("tau_norm") == row.get("score")  # type: ignore[union-attr]
        for row in ordering
    )


def run_metrics(path: Path) -> dict[str, dict[str, object]]:
    """One run's figures, by conversation, from its verdict rows.

    Per conversation rather than as one number, because that is the comparison
    a run in flight can actually make: twenty questions of conversation 7
    against the same twenty, not against a mean over twenty transcripts that
    this run has not finished.

    Read from the verdicts rather than the summary, which holds only the
    pooled figure. A directory is read as every verdict file in it, since an
    arm run one conversation at a time is twenty files and an arm run in one
    go is one; the rows say which conversation they came from either way.
    Returns nothing when the path is absent -- an arm with nothing to compare
    against is a normal thing to watch.
    """
    if path.is_dir():
        files = [
            found
            for found in sorted(path.glob("*.jsonl"))
            if not found.name.endswith("_answers.jsonl")
        ]
    elif path.is_file():
        files = _judgings(path)
    else:
        return {}
    by_conversation: dict[str, list[dict[str, object]]] = {}
    for found in files:
        for row in _rows(found):
            by_conversation.setdefault(str(row.get("conversation_id")), []).append(row)
    return {
        conversation_id: _metrics(rows)
        for conversation_id, rows in by_conversation.items()
    }


def arm_runs(paths: Sequence[Path]) -> dict[str, dict[str, object]]:
    """An arm's runs averaged, by conversation, with how many there were.

    One run of four hundred questions moves by about as much between repeats
    of itself as the arms differ from each other, so an arm is a set of runs
    and a single one of them is a sample. Averaged per conversation and per
    ability rather than pooled, so that a run which has reached conversation 7
    contributes its first seven and not a number the others would have to wait
    for.

    Runs that have not reached a conversation are simply absent from its
    average; the count travels with the figure so the page can say how much
    is behind it.
    """
    per_run = [run_metrics(path) for path in paths]
    questions = arm_questions(paths)
    tokens = arm_tokens(paths)
    run_tokens = [arm_tokens([path]) for path in paths]
    averaged: dict[str, dict[str, object]] = {}
    # Tokens are known as soon as a conversation is answered, judged or not.
    for conversation_id in {key for run in per_run for key in run} | set(tokens):
        found = [run[conversation_id] for run in per_run if conversation_id in run]
        fresh = [
            cost[conversation_id]["fresh"]
            for run, cost in zip(per_run, run_tokens)
            if conversation_id in run and conversation_id in cost
        ]
        averaged[conversation_id] = {
            **tokens.get(conversation_id, {}),
            **{key: _average(found, key) for key in ("nuggets", "paper", "tau")},
            # Each run's own figure, in the order the runs were given, so the
            # spread between repeats can be shown beside their average.
            "by_run": {
                **{
                    key: [
                        float(run[key])
                        for run in found
                        if isinstance(run.get(key), int | float)
                    ]
                    for key in ("nuggets", "paper", "tau")
                },
                "fresh": fresh,
            },
            "means": {
                ability: value
                for ability in ABILITIES
                if (value := _average_means(found, ability)) is not None
            },
            "runs": len(found),
            "judges": max((int(run.get("judges") or 0) for run in found), default=0),
            "questions": questions.get(conversation_id, {}),
        }
    return averaged


def arm_questions(paths: Sequence[Path]) -> dict[str, dict[str, float]]:
    """Every question's paper-metric score for an arm, by conversation.

    Kept beside the averages because a mean cannot say how far it would move
    if the run were repeated, and a difference of means cannot either. That
    needs the questions themselves: the same question under two arms, so the
    difference between them is the code and not which question it was.
    """
    scores: dict[str, dict[str, list[float]]] = {}
    for path in paths:
        for row in _verdict_rows(path):
            value = _paper_score(row)
            if value is None:
                continue
            conversation = scores.setdefault(str(row.get("conversation_id")), {})
            conversation.setdefault(str(row.get("question")), []).append(value)
    return {
        conversation_id: {
            question: mean(values) for question, values in questions.items()
        }
        for conversation_id, questions in scores.items()
    }


def arm_tokens(paths: Sequence[Path]) -> dict[str, dict[str, float]]:
    """What a question cost this arm, by conversation.

    Two figures, because the raw count misleads: a ReAct loop re-sends the
    whole conversation on every lap, so a tool call that returns two hundred
    tokens adds a few thousand to the total and the provider serves almost all
    of them from its cache. *fresh* is the input the model had not been sent
    before, plus what it wrote, and is the figure that tracks what the work
    actually costs.
    """
    totals: dict[str, list[tuple[float, float]]] = {}
    for path in paths:
        for row in _answer_rows(path):
            total = row.get("total_tokens")
            inputs = row.get("input_tokens")
            cached = row.get("cached_input_tokens") or 0
            output = row.get("output_tokens") or 0
            if not isinstance(total, int | float) or not isinstance(
                inputs, int | float
            ):
                continue
            fresh = float(inputs) - float(cached) + float(output)  # type: ignore[arg-type]
            totals.setdefault(str(row.get("conversation_id")), []).append(
                (float(total), fresh)
            )
    return {
        conversation_id: {
            "tokens": mean([total for total, _ in pairs]),
            "fresh": mean([fresh for _, fresh in pairs]),
        }
        for conversation_id, pairs in totals.items()
        if pairs
    }


def _answer_rows(path: Path) -> list[dict[str, object]]:
    """Every answer under *path*, found beside the verdicts it was scored into.

    A run is named by its verdicts, and its answers sit next to them: one
    ``*_answers.jsonl`` per conversation in a directory, or one file named for
    the verdict file when the run wrote a single pair.
    """
    if path.is_dir():
        return [
            row
            for found in sorted(path.glob("*_answers.jsonl"))
            for row in _rows(found)
        ]
    beside = path.with_name(f"{path.stem}_answers.jsonl")
    return _rows(beside) if beside.is_file() else []


def _paper_score(row: dict[str, object]) -> float | None:
    """One question's score on the paper metric.

    The tau for an ordering question and the nugget score for every other, so
    that a difference taken over these is a difference in the figure BEAM's
    own averages contain.
    """
    score = row.get("score")
    if str(row.get("ability")) == ORDERING_ABILITY:
        ordering = row.get("ordering")
        if isinstance(ordering, dict) and isinstance(
            ordering.get("tau_norm"), int | float
        ):
            return float(ordering["tau_norm"])  # type: ignore[arg-type]
    return float(score) if isinstance(score, int | float) else None


def _verdict_rows(path: Path) -> list[dict[str, object]]:
    """Every verdict under *path*, whether it is one file or a run of them."""
    if path.is_dir():
        return [
            row
            for found in sorted(path.glob("*.jsonl"))
            if not found.name.endswith("_answers.jsonl")
            for row in _rows(found)
        ]
    return _judged_rows(path) if path.is_file() else []


def _average(found: Sequence[dict[str, object]], key: str) -> float | None:
    """One figure across the runs that have it, or nothing if none do."""
    values = [float(run[key]) for run in found if isinstance(run.get(key), int | float)]
    return mean(values) if values else None


def _average_means(found: Sequence[dict[str, object]], ability: str) -> float | None:
    """One ability's mean across the runs that scored it."""
    values = [
        float(value)
        for run in found
        if isinstance((means := run.get("means")), dict)
        and isinstance((value := means.get(ability)), int | float)
    ]
    return mean(values) if values else None


def conversation_runs(
    scale: str,
    base: str,
    results: Path,
    against: Sequence[tuple[str, Sequence[Path]]] = (),
    live_label: str | None = None,
) -> list[dict[str, object]]:
    """One row per conversation any arm has scored, in transcript order.

    With *live_label*, the run being watched is also the last arm, so its
    figures sit in their own columns beside the arms it is compared with.

    Every arm is measured against the first one given, which is the baseline:
    the question is what each change did to the code as it stands, and that is
    one fixed reference rather than a different one per column. The baseline
    carries no delta of its own, being the thing the others are subtracted
    from.

    A row exists for every conversation *any* arm has a figure for, not only
    the ones the live run has reached. Keyed to the live run alone, pointing
    the page at a fresh run emptied a table of finished work and refilled it
    over the next two hours; the earlier arms are finished measurements and
    have no reason to disappear while something new is being measured beside
    them.
    """
    directory = results / scale
    earlier = [(label, arm_runs(paths)) for label, paths in against]
    if live_label:
        earlier.append(
            (live_label, arm_runs([directory]) if directory.is_dir() else {})
        )
    live = dict(conversation_tags(directory, base))
    # A run that answers all twenty under one tag has no per-conversation
    # files; its answers file still says how far each conversation got.
    answered_by: Counter[str] = (
        Counter(str(row.get("conversation_id")) for row in _answer_rows(directory))
        if not live and directory.is_dir()
        else Counter()
    )
    # Its verdicts are likewise one file, written once the whole run is
    # answered, so each conversation's are picked out of it.
    single = _round_in_flight(directory, base) if not live else ""
    judged_by: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in _judged_rows(directory / f"{single}.jsonl") if single else []:
        judged_by[str(row.get("conversation_id"))].append(row)
    single_done = bool(single) and (directory / f"{single}_summary.json").exists()
    failed_by: Counter[str] = Counter(
        str(row.get("conversation_id"))
        for path in (
            sorted(directory.glob("*_failed.jsonl")) if directory.is_dir() else []
        )
        for row in _rows(path)
    )
    known = set(live) | set(answered_by) | {key for _, runs in earlier for key in runs}
    reference = earlier[0][1] if earlier else {}
    rows: list[dict[str, object]] = []
    for conversation_id in sorted(known, key=_as_number):
        tag = live.get(conversation_id)
        verdicts = (
            _judged_rows(directory / f"{tag}.jsonl")
            if tag
            else judged_by[conversation_id]
        )
        metrics = _metrics(verdicts)
        against_this = reference.get(conversation_id, {})
        rows.append(
            {
                "conversation_id": conversation_id,
                "answered": (
                    _line_count(directory / f"{tag}_answers.jsonl")
                    if tag
                    else answered_by[conversation_id]
                ),
                "judged": len({_question_id(row) for row in verdicts}),
                "failed": failed_by[conversation_id],
                "abilities": len({str(r.get("ability")) for r in verdicts}),
                "done": (
                    (directory / f"{tag}_summary.json").exists()
                    if tag
                    else single_done and bool(verdicts)
                ),
                **_versus(metrics, against_this),
                "against": [
                    {
                        "label": label,
                        "mastra": MASTRA.get(label, {})
                        .get(conversation_id, {})
                        .get("nuggets"),
                        "adjusted": ADJUSTED.get(label, {})
                        .get(conversation_id, {})
                        .get("nuggets"),
                        "beam_adjusted": BEAM_ADJUSTED.get(label, {})
                        .get(conversation_id, {})
                        .get("nuggets"),
                        "runs": runs.get(conversation_id, {}).get("runs") or 0,
                        "judges": runs.get(conversation_id, {}).get("judges") or 0,
                        "by_run": runs.get(conversation_id, {}).get("by_run") or {},
                        "reference": position == 0,
                        **_versus(runs.get(conversation_id, {}), against_this),
                    }
                    for position, (label, runs) in enumerate(earlier)
                ],
            }
        )
    return rows


def _as_number(conversation_id: str) -> tuple[int, str]:
    """Transcript order, which is numeric where the ids are.

    ``10`` sorts after ``9`` here and before it as text, and the table is read
    down the column rather than looked up by id.
    """
    return (
        (int(conversation_id), "")
        if conversation_id.isdigit()
        else (1 << 30, conversation_id)
    )


def _versus(
    metrics: dict[str, object], baseline: dict[str, object]
) -> dict[str, object]:
    """One arm's figures for a conversation, and its distance from baseline.

    One delta per figure, each against its own counterpart. The nugget delta
    is empty when the baseline stored the tau in ``score`` for event ordering:
    that arm has no nugget figure of its own, and differencing an arm's
    nuggets against the baseline's paper metric would compare two different
    quantities and print the answer to three decimals.
    """

    def moved(key: str) -> float | None:
        mine, theirs = metrics.get(key), baseline.get(key)
        if isinstance(mine, float) and isinstance(theirs, float):
            return mine - theirs
        return None

    return {
        "nuggets": metrics.get("nuggets"),
        "paper": metrics.get("paper"),
        "tau": metrics.get("tau"),
        "delta": moved("paper"),
        "delta_tau": moved("tau"),
        "delta_nuggets": moved("nuggets"),
        "delta_fresh": moved("fresh"),
        "means": metrics.get("means") or {},
        "questions": metrics.get("questions") or {},
        "tokens": metrics.get("tokens"),
        "fresh": metrics.get("fresh"),
        **paired(
            metrics.get("questions") or {},  # type: ignore[arg-type]
            baseline.get("questions") or {},  # type: ignore[arg-type]
        ),
    }


def paired(mine: dict[str, float], theirs: dict[str, float]) -> dict[str, object]:
    """How far an arm is from the baseline, and how far it would move anyway.

    The same question under both arms, differenced, which removes the thing
    that varies most -- how hard the question is -- and leaves the code. Over
    those differences::

        delta = mean(d)
        band  = 1.96 * stdev(d) / sqrt(n)

    *band* is the width within which a difference of zero would still look
    like *delta*, so a delta inside it is this arm scoring differently from
    itself and a delta outside it is the first thing here worth calling a
    change. Both are reported, because a delta without its band is a number
    that cannot be read.
    """
    shared = sorted(set(mine) & set(theirs))
    differences = [mine[question] - theirs[question] for question in shared]
    if len(differences) < 2:
        return {"paired": len(differences), "band": None, "real": None}
    delta = mean(differences)
    band = 1.96 * stdev(differences) / math.sqrt(len(differences))
    return {
        "paired": len(differences),
        "paired_delta": delta,
        "band": band,
        "real": abs(delta) > band,
    }


def pooled_state(scale: str, base: str, results: Path) -> dict[str, object]:
    """Every per-conversation file read as one run.

    Shaped like the summary a single-tag run writes, so the paper table does
    not need to know which kind of run it is looking at. Marked ``partial``
    whenever a conversation is still unjudged -- the headline weights the ten
    abilities equally, and a run two conversations in has scored them from two
    transcripts.
    """
    directory = results / scale
    tags = conversation_tags(directory, base)
    if not tags:
        return run_state(scale, base, results)
    verdicts: list[dict[str, object]] = []
    answers: list[dict[str, object]] = []
    answered = 0
    for _, tag in tags:
        verdicts += _rows(directory / f"{tag}.jsonl")
        answered += _line_count(directory / f"{tag}_answers.jsonl")
        if not answers:
            answers = _rows(directory / f"{tag}_answers.jsonl")

    metrics = _metrics(verdicts)
    summary: dict[str, object] | None = None
    if metrics["means"]:
        summary = {
            "ability_means": metrics["means"],
            "overall": metrics["nuggets"],
            "questions": len(verdicts),
            "judge_model": verdicts[0].get("judge_model"),
            "reader_model": (answers[0].get("reader_model") if answers else None),
            "partial": any(
                not row["done"] for row in conversation_runs(scale, base, results)
            ),
        }
        if metrics["paper"] is not None:
            summary["overall_paper_metric"] = metrics["paper"]
            summary["event_ordering_tau_norm"] = metrics["tau"]

    return {
        "answered": answered,
        "judged": len(verdicts),
        "summary": summary,
        "source": f"{len(tags)} per-conversation file(s)",
        "rows": _with_trajectories(
            verdicts,
            [
                row
                for _, tag in tags
                for row in _rows(directory / f"{tag}_answers.jsonl")
            ],
        ),
        "planned": _planned(directory / f"{base}_c1_plan.json", scale) * len(tags)
        or 20 * len(tags),
    }


def ability_tables(rows: list[dict[str, object]], live: str = "this run") -> str:
    """Each conversation's ten abilities, against the same arms as its row.

    The conversation table says a transcript moved; this says what moved in
    it. Two questions per ability, so a cell is one question answered and one
    not -- far too coarse to read alone, and the reason these are folded shut
    rather than printed down the page. What they are for is the pattern across
    conversations: an ability that falls in one is a question, an ability that
    falls in fifteen is the thing to go and look at.
    """
    scored = [
        row
        for row in rows
        if row["means"] or any(arm["means"] for arm in row["against"])  # type: ignore[index,union-attr]
    ]
    if not scored:
        return ""

    sections = []
    for row in scored:
        arms = row["against"]  # type: ignore[union-attr]
        reference = arms[0]["means"] if arms else {}  # type: ignore[index]
        heads = "".join(
            f"<th>{html.escape(str(arm['label']))}"
            f"<span class='note'> &times;{arm['runs']}</span></th>"
            + ("" if arm["reference"] else "<th>&Delta;</th>")
            for arm in arms
        )
        body = []
        for ability in ABILITIES:
            was = reference.get(ability)  # type: ignore[union-attr]

            def against(value: object) -> str:
                """One arm's figure and how far it is from the baseline's."""
                return _cell(value) + _moved(  # type: ignore[arg-type]
                    value - was
                    if isinstance(value, float) and isinstance(was, float)
                    else None
                )

            cells = "".join(
                _cell(arm["means"].get(ability))  # type: ignore[union-attr,arg-type]
                if arm["reference"]
                else against(arm["means"].get(ability))  # type: ignore[union-attr]
                for arm in arms
            )
            body.append(f"<tr><th>{ability.replace('_', ' ')}</th>{cells}</tr>")
        sections.append(
            f"<details><summary>Conversation {row['conversation_id']}"
            f"</summary><table class='abilities'><thead><tr><th>ability</th>"
            f"{heads}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></details>"
        )

    return (
        "<h3>By ability, per conversation</h3>"
        + "".join(sections)
        + "<div class='sub'>Every &Delta; here is that arm minus the first one, "
        "the same reference the table above uses. Nugget means throughout, "
        "event ordering included, "
        "so these columns are the nugget metric and not the paper one. An arm "
        "that scored event ordering by the tau shows that row against this "
        "run&rsquo;s nuggets, which is the one cell here not comparing like "
        "with like.</div>"
    )


def _thousands(value: object) -> str:
    """A token count, in thousands, because the units never matter here."""
    if not isinstance(value, int | float):
        return '<td class="num none">&mdash;</td>'
    return f'<td class="num none">{float(value) / 1000:.1f}k</td>'


def _band(band: object) -> str:
    """How far this arm would move from itself, as a plus-or-minus."""
    if not isinstance(band, float):
        return '<td class="num none">&mdash;</td>'
    return f'<td class="num none">&plusmn;{band:.3f}</td>'


def _verdict(real: object) -> str:
    """Whether the movement cleared the band, said in a word.

    Deliberately a word and not a star: the question a reader has in front of
    a delta is "does this mean anything", and a symbol makes them go looking
    for a legend to answer it.
    """
    if real is None:
        return '<td class="none">&mdash;</td>'
    return '<td class="warn">change</td>' if real else '<td class="none">noise</td>'


def _arm_at(position: int, row: dict[str, object]) -> dict[str, object]:
    """One arm's entry in a conversation's row, by the order it was given."""
    return row["against"][position]  # type: ignore[index,return-value]


def _spread(values: object) -> float | None:
    """How far repeats of one arm sit from their average: half their range.

    ``None`` below two runs, where there is nothing to disagree with.
    """
    if not isinstance(values, list) or len(values) < 2:
        return None
    return (max(values) - min(values)) / 2


def _with_spread(cell: str, spread: float | None, thousands: bool = False) -> str:
    """*cell* with its run-to-run spread written after the figure."""
    if spread is None or "&mdash;" in cell:
        return cell
    # Tokens in units, not thousands: the spread is often under a hundred,
    # and "0.0k" would read as no spread at all.
    text = f"&plusmn;{spread:,.0f}" if thousands else f"&plusmn;{spread:.3f}"
    return cell.replace("</td>", f" <span class='note'>{text}</span></td>")


def _arm_cells(arm: dict[str, object]) -> str:
    """One arm's columns of a row, whether that row is a conversation or all of them."""
    if arm.get("label") in MASTRA_ONLY:
        arm = {
            **arm,
            "by_run": {},
            **dict.fromkeys(
                (
                    "nuggets", "beam_adjusted", "paper", "tau",
                    "delta_nuggets", "delta", "delta_tau", "band", "real",
                )
            ),
        }
    by_run = arm.get("by_run") or {}
    spread = {
        key: _spread(by_run.get(key)) for key in ("nuggets", "paper", "tau", "fresh")
    }  # type: ignore[union-attr]
    cells = (
        f"<td class='num'>{arm['runs'] or '&mdash;'}</td>"
        f"<td class='num'>{arm.get('judges') or '&mdash;'}</td>"
        f"{_cell(arm.get('mastra'))}"
        f"{_with_spread(_cell(arm['nuggets']), spread['nuggets'])}"  # type: ignore[arg-type]
        f"{_cell(arm.get('adjusted'))}"
        f"{_cell(arm.get('beam_adjusted'))}"
        f"{_with_spread(_cell(arm['paper']), spread['paper'])}"  # type: ignore[arg-type]
        f"{_with_spread(_cell(arm['tau']), spread['tau'])}"  # type: ignore[arg-type]
        f"{_with_spread(_thousands(arm['fresh']), spread['fresh'], thousands=True)}"
    )
    # The baseline is what the deltas are from, so it has none and is given
    # no columns for them either.
    if arm["reference"]:
        return cells
    return (
        cells
        + f"{_moved(arm['delta_nuggets'])}"  # type: ignore[arg-type]
        + f"{_moved(arm['delta'])}"  # type: ignore[arg-type]
        + f"{_moved(arm['delta_tau'])}"  # type: ignore[arg-type]
        + f"{_moved_tokens(arm['delta_fresh'])}"
        + f"{_band(arm['band'])}{_verdict(arm['real'])}"
    )


def _overall(rows: list[dict[str, object]], position: int) -> dict[str, object]:
    """One arm across every conversation in the table.

    The figures are averaged over conversations, which weights the twenty
    transcripts equally and is how every row above is read. The band is not:
    it is recomputed over all the questions at once, because a band is how
    far a number would move on its own and that narrows with the questions
    behind it. Averaging twenty per-row bands would report the width of a
    twenty-question measurement for a four-hundred-question one.
    """
    arms = [_arm_at(position, row) for row in rows]
    keys = (
        "mastra",
        "adjusted",
        "beam_adjusted",
        "nuggets",
        "paper",
        "tau",
        "fresh",
        "delta_nuggets",
        "delta",
        "delta_tau",
        "delta_fresh",
    )
    figures: dict[str, object] = {
        key: mean(values)
        for key in keys
        if (
            values := [
                float(arm[key]) for arm in arms if isinstance(arm.get(key), float)
            ]
        )
    }

    def questions(which: list[dict[str, object]]) -> dict[str, float]:
        return {
            question: score
            for arm in which
            for question, score in (arm.get("questions") or {}).items()  # type: ignore[union-attr]
        }

    pooled = paired(questions(arms), questions([_arm_at(0, row) for row in rows]))
    # The paper delta shown here is the paired one, not the average of the
    # rows' deltas: the band beside it is paired, and a delta measured one way
    # against a band measured the other can say "noise" of a number outside it.
    if isinstance(pooled.get("paired_delta"), float):
        figures["delta"] = pooled["paired_delta"]

    # Each run's own figure over every conversation, then their spread: the
    # rows' spreads averaged would measure twenty questions' noise, not four
    # hundred's. Only when every conversation has every run, or the runs'
    # figures would be over different conversations.
    runs = max((int(arm["runs"] or 0) for arm in arms), default=0)
    by_run: dict[str, list[float]] = {}
    for key in ("nuggets", "paper", "tau", "fresh"):
        columns = [(arm.get("by_run") or {}).get(key) or [] for arm in arms]  # type: ignore[union-attr]
        if runs >= 2 and columns and all(len(column) == runs for column in columns):
            by_run[key] = [mean(column[i] for column in columns) for i in range(runs)]

    return {
        "label": arms[0]["label"] if arms else "",
        "reference": bool(arms and arms[0]["reference"]),
        "runs": runs,
        "judges": max((int(arm.get("judges") or 0) for arm in arms), default=0),
        "by_run": by_run,
        **{
            key: None
            for key in (
                "mastra",
                "adjusted",
                "beam_adjusted",
                "nuggets",
                "paper",
                "tau",
                "fresh",
                "delta_nuggets",
                "delta",
                "delta_tau",
                "delta_fresh",
            )
        },
        **figures,
        **pooled,
    }


def _moved(delta: object) -> str:
    """One movement, coloured by direction only.

    Not by size: at twenty questions a conversation nothing here is large, and
    a threshold would dress one question up as a finding.
    """
    if not isinstance(delta, float):
        return '<td class="num none">&mdash;</td>'
    return f'<td class="num {"ok" if delta >= 0 else "warn"}">{delta:+.3f}</td>'


def _moved_tokens(delta: object) -> str:
    """A movement in tokens, in the thousands the column beside it uses.

    Coloured the other way round from a score: an arm that answers the same
    questions for fewer tokens is the one to prefer, so cheaper is the good
    direction here.
    """
    if not isinstance(delta, int | float):
        return '<td class="num none">&mdash;</td>'
    tone = "ok" if delta <= 0 else "warn"
    return f'<td class="num {tone}">{float(delta) / 1000:+.1f}k</td>'


def _failed_cell(count: object) -> str:
    count = int(count or 0)  # type: ignore[call-overload]
    return f"<td class='num{' warn' if count else ''}'>{count}</td>"


def conversation_table(rows: list[dict[str, object]], live: str = "this run") -> str:
    """Per conversation: how far it got and what it scored, both ways.

    The point of running one at a time is that a conversation is finished and
    scored while the next is still being answered, so this is the part of the
    page that moves. Both headline numbers per row, because twenty of one and
    twenty of the other is the only place a disagreement between them shows as
    something other than a single number at the end.
    """
    if not rows:
        return "<p class='none'>No conversation has been answered yet.</p>"

    labels = [str(arm["label"]) for arm in rows[0]["against"]]  # type: ignore[index]

    body = []
    for row in rows:
        pending = not row["done"]
        compared = "".join(_arm_cells(arm) for arm in row["against"])  # type: ignore[union-attr]
        body.append(
            f"<tr{' class="pending"' if pending else ''}>"
            f"<th>{row['conversation_id']}</th>"
            f"<td class='num'>{row['answered']}</td>"
            f"<td class='num'>{row['judged']}</td>"
            f"{_failed_cell(row.get('failed'))}"
            f"<td class='num'>{row['abilities']}</td>"
            f"{compared}"
            # Three states, not two: a row the live run has not started is
            # here for the arms beside it, and calling that "running" would
            # have the page claim work nothing is doing.
            f"<td>{'scored' if row['done'] else 'running' if row['answered'] else '&mdash;'}</td>"
            "</tr>"
        )

    # The row the rest of the table exists to support. Every row above is
    # twenty questions, where nothing clears its own noise band; this is all
    # of them, which is the only place an arm's difference can be read.
    body.append(
        f'<tr class="avg"><th>all {len(rows)}</th>'
        f"<td class='num'>{sum(int(row['answered']) for row in rows)}</td>"
        f"<td class='num'>{sum(int(row['judged']) for row in rows)}</td>"
        f"{_failed_cell(sum(int(row.get('failed') or 0) for row in rows))}"
        f"<td class='num'>{max((int(row['abilities']) for row in rows), default=0)}</td>"
        + "".join(
            _arm_cells(_overall(rows, position)) for position, _ in enumerate(labels)
        )
        + f"<td>{sum(1 for row in rows if row['done'])}/{len(rows)}</td></tr>"
    )

    reference = labels[0] if labels else "baseline"
    totals = []
    for name, getter in [
        (label, partial(_arm_at, position))
        for position, label in enumerate(labels)
        if position
    ]:
        said = []
        for key, figure in (
            ("delta_nuggets", "nuggets"),
            ("delta", "paper"),
            ("delta_tau", "tau"),
        ):
            moves = [
                float(getter(row)[key])
                for row in rows
                if isinstance(getter(row)[key], float)
            ]
            if moves:
                said.append(
                    f"<b>{figure} {mean(moves):+.3f}</b> "
                    f"({sum(1 for move in moves if move > 0)} up, "
                    f"{sum(1 for move in moves if move < 0)} down)"
                )
        if said:
            # Pooled over the questions rather than over the rows: the band
            # narrows with the questions behind it, and twenty rows of twenty
            # questions resolve what one row of twenty cannot.
            pooled = paired(
                {
                    question: score
                    for row in rows
                    for question, score in getter(row)["questions"].items()  # type: ignore[union-attr]
                },
                {
                    question: score
                    for row in rows
                    for question, score in _arm_at(0, row)["questions"].items()  # type: ignore[union-attr]
                },
            )
            verdict = (
                f" Over all {pooled['paired']} questions both answered, paper "
                f"moves <b>{pooled['paired_delta']:+.3f}</b> against a noise "
                f"band of &plusmn;{pooled['band']:.3f} &mdash; "
                f"<b>{'a change' if pooled['real'] else 'noise'}</b>."
                if pooled.get("band") is not None
                else ""
            )
            totals.append(
                f'<div class="sub"><b>{html.escape(name)}</b> &minus; '
                f"<b>{html.escape(reference)}</b>, averaged over the "
                f"conversations both have scored: {', '.join(said)}.{verdict}</div>"
            )

    heads = "".join(
        f'<th class="method{" mine" if position else ""}" '
        f'colspan="{9 if position == 0 else 15}">{html.escape(label)}'
        + (
            "<span class='note'> &mdash; the reference</span>"
            if position == 0
            else f"<span class='note'> &mdash; &Delta; vs "
            f"{html.escape(reference)}</span>"
        )
        + "</th>"
        for position, label in enumerate(labels)
    )
    subheads = "".join(
        '<th class="reader"># runs</th>'
        '<th class="reader"># judge runs</th>'
        f'<th class="reader">{html.escape(TITLES["mastra"])}</th>'
        f'<th class="reader">{html.escape(TITLES["nuggets"])}</th>'
        f'<th class="reader">{html.escape(TITLES["adjusted"])}</th>'
        f'<th class="reader">{html.escape(TITLES["beam_adjusted"])}</th>'
        '<th class="reader">paper</th>'
        '<th class="reader">tau</th>'
        '<th class="reader">tokens</th>'
        + (
            ""
            if position == 0
            else '<th class="reader">&Delta; nuggets</th>'
            '<th class="reader">&Delta; paper</th>'
            '<th class="reader">&Delta; tau</th>'
            '<th class="reader">&Delta; tokens</th>'
            '<th class="reader">noise</th><th class="reader">verdict</th>'
        )
        for position, _ in enumerate(labels)
    )

    return f"""
<table class="conversations">
  <thead><tr>
    <th rowspan="2">conv</th><th rowspan="2">ans.</th><th rowspan="2">judged</th>
    <th rowspan="2">failed</th><th rowspan="2">abil.</th>
    {heads}
    <th rowspan="2">state</th>
  </tr><tr>
    {subheads}
  </tr></thead>
  <tbody>{"".join(body)}</tbody>
</table>
<div class="sub"><b>nuggets</b> scores all ten abilities by their rubric items.
<b>paper</b> swaps event ordering for its Kendall <b>tau</b>, which is what
BEAM&rsquo;s own averages contain &mdash; so only that column compares with
their 0.358. Twenty questions a row, two per ability: one question moves a row
by 0.05, so these are for watching, not for quoting. With two or more runs of
an arm, <b>&plusmn;</b> after a figure is half the gap between its runs: how far
each run sits from the average shown.</div>
<div class="sub">Every &Delta; is that arm minus <b>{html.escape(reference)}</b>,
on the figure it names, so positive is ahead of the baseline. The baseline has
no &Delta; of its own, being what the others are measured from &mdash; and when
the live run is itself a repeat of the baseline, its &Delta; is how far
unchanged code moves between two runs of itself, which is the size below which
nothing else here means anything.
<b>tokens</b> is what a question actually cost: input the model had not been
sent before, plus what it wrote. Cache hits are left out. The loop re-sends the
whole conversation every lap, so counting them would have an extra tool call
read as thousands of tokens of work when the work was hundreds. Its &Delta; is
coloured the other way round from the scores: an arm that answers the same
questions for fewer tokens is the one to prefer, so cheaper reads as good.
<b>noise</b> is &plusmn;1.96&nbsp;&times;&nbsp;sd/&radic;n over the per-question
differences against the baseline: how far this arm's &Delta; paper would land
from zero if nothing had changed. <b>verdict</b> reads <i>noise</i> when the
&Delta; is inside that band and <i>change</i> when it is outside. At twenty
questions a row the band is about &plusmn;0.11, so almost every row says noise;
the line under the table pools all of them, where it can resolve far less.
<b># runs</b> is how many repeats of that arm the figures beside it average,
counted per conversation: a repeat that has not reached a conversation is
absent from its row rather than holding it back. <b># judge runs</b> is how
many times the same answers were judged; every figure averages each question
over its judgings, which takes out the judge&rsquo;s own variation, about as
large as the difference between two runs. An arm that scored event
ordering by the tau alone has no nugget figure of its own, so &Delta; nuggets
against it stays empty rather than differencing two different
quantities.</div>
<div class="sub">The last row is every conversation at once: the figures are
averaged over the rows above, weighting the transcripts equally, but its
&Delta; paper, noise band and verdict are computed over all the questions
together &mdash; a band narrows with the questions behind it, and this is the
only row with enough of them to resolve anything.</div>
{"".join(totals)}"""


def headline(summary: dict[str, object] | None) -> str:
    """Both overall numbers, side by side, with the bar between them.

    Separate from the paper table because that table is nuggets throughout and
    has to stay internally consistent: an average computed one way over cells
    computed the other describes nothing that was run.
    """
    if not summary:
        return ""
    nuggets = summary.get("overall")
    paper = summary.get("overall_paper_metric")
    tau = summary.get("event_ordering_tau_norm")
    if not isinstance(nuggets, int | float):
        return ""

    lines = [f"<div>OVERALL (nuggets, all ten by rubric) <b>{nuggets:.3f}</b></div>"]
    if isinstance(paper, int | float) and isinstance(tau, int | float):
        bar = max(average for _, average in (best(m) for m in METHODS))
        lines.append(
            f"<div>OVERALL (paper metric, event ordering by tau "
            f"{tau:.3f}) <b>{paper:.3f}</b>"
            f" <span class='sub'>&mdash; against LIGHT&rsquo;s {bar:.3f},"
            f" {paper - bar:+.3f}</span></div>"
        )
    else:
        lines.append(
            "<div class='none'>No event-ordering question scored yet, so there"
            " is no paper metric to compare with 0.358.</div>"
        )
    return f'<div class="models">{"".join(lines)}</div>'


def _first_value(path: Path, key: str) -> object | None:
    """``key`` off the first row of a JSONL file, for fields every row repeats."""
    if not path.exists():
        return None
    with path.open(errors="replace") as handle:
        for line in handle:
            if line.strip():
                return json.loads(line).get(key)
    return None


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(errors="replace") as handle:
        return sum(1 for line in handle if line.strip())


def _cell(value: float | None, *, bold: bool = False, klass: str = "") -> str:
    if value is None:
        return f'<td class="num {klass}">&mdash;</td>'
    text = f"{value:.3f}"
    if bold:
        text = f"<b>{text}</b>"
    return f'<td class="num {klass}">{text}</td>'


def _short(model: str) -> str:
    """A model name sized for a table header.

    The library's names are routing paths -- ``aws/anthropic/bedrock-claude-
    opus-5-5`` -- and only the last segment identifies the model, which is the
    part that sits beside the paper's bare reader names. The full path stays
    in the header above the table, where width is not a constraint.
    """
    return model.rsplit("/", 1)[-1].removeprefix("bedrock-") if model else "\u2014"


def paper_table(summary: dict[str, object] | None, model: str = "") -> str:
    """The paper's 100K table reduced to its best column per method, plus ours.

    One reader per method, the one with the highest average, because that is
    the only column worth being compared against: beating their weakest reader
    is not beating their method. The winning reader is named in the header,
    since which model it is varies by method and the choice is not ours.

    The per-ability cells are that one reader's. A row assembled from
    whichever reader happened to win each ability separately would describe a
    system nobody ran.

    Ours sit on the right behind a divider, because only one of our two
    columns is measured with their judge and neither was produced by a reader
    they ran. A number of ours inside their grid would read as a fourth
    column of the same experiment.
    """
    ours: dict[str, float] = (summary or {}).get("ability_means") or {}  # type: ignore[assignment]

    winners = {method: best(method) for method in METHODS}
    # The single number a run is quoted against: the best column of their own
    # system. Bolded where it appears, so the bar is visible rather than
    # inferred by scanning the row.
    bar = max(average for _, average in winners.values())

    head_methods = "".join(
        f'<th class="method">{method}<br>'
        f'<span class="note">{METHOD_NOTES[method]}</span></th>'
        for method in METHODS
    )
    head_readers = "".join(
        f'<th class="reader">{winners[method][0].replace("-", "&#8209;")}</th>'
        for method in METHODS
    )

    body = []
    for ability in ABILITIES:
        cells = "".join(
            _cell(PAPER_100K[ability][winners[method][0]][method]) for method in METHODS
        )
        body.append(
            f"<tr><th>{ability}</th>{cells}"
            f"{_cell(ours.get(ability), klass='mine first-mine')}</tr>"
        )

    average_cells = "".join(
        _cell(average, bold=average == bar) for _, average in winners.values()
    )
    body.append(
        f'<tr class="avg"><th>Average</th>{average_cells}'
        f"{_cell((summary or {}).get('overall'), klass='mine first-mine')}</tr>"  # type: ignore[arg-type]
    )

    return f"""
<table class="paper">
  <thead>
    <tr>
      <th rowspan="2">ability</th>{head_methods}
      <th class="method mine first-mine">ours (agent)</th>
    </tr>
    <tr>{head_readers}
      <th class="reader mine first-mine">{html.escape(_short(model))}</th>
    </tr>
  </thead>
  <tbody>{"".join(body)}</tbody>
</table>
<div class="sub">Each method shows only its best-scoring reader, named above and
chosen by that method&rsquo;s average over all ten abilities. The bar is
<b>{bar:.3f}</b>.</div>
"""


def _nuggets(verdicts: object) -> str:
    """One row per rubric item: what was required, the mark, and the reason.

    The reason is the only place the score can be argued with. A mean over
    nuggets tells you a question went badly; the reason tells you whether the
    answer was wrong or the rubric item was unanswerable from the graph, and
    those call for opposite fixes.
    """
    if not isinstance(verdicts, list) or not verdicts:
        return '<div class="none">no nuggets &mdash; scored by event ordering</div>'
    body = "".join(
        f'<tr><td class="num {"bad" if float(v.get("score", 0)) < 0.5 else ""}">'
        f"{float(v.get('score', 0)):.2f}</td>"
        f"<td>{html.escape(str(v.get('nugget', '')))}</td>"
        f'<td class="why">{html.escape(str(v.get("reason", "")))}</td></tr>'
        for v in verdicts
        if isinstance(v, dict)
    )
    return f'<table class="nuggets"><tbody>{body}</tbody></table>'


def _ordering_note(ordering: object) -> str:
    """Says so when the score above did not come from the nuggets below.

    Event ordering is scored by Kendall tau over the events, and the nuggets
    are still judged and recorded but not used. Without this the marks look
    like they add up to a headline number they had no part in.
    """
    if not isinstance(ordering, dict):
        return ""
    tau = ordering.get("tau_norm")
    shown = f"{float(tau):.3f}" if isinstance(tau, int | float) else "&mdash;"
    return (
        f'<div class="sub">Scored <b>{shown}</b> by Kendall tau over the events,'
        " not by the rubric items below. They are judged and kept for reading,"
        "</div>"
    )


def _trajectory(trajectory: object) -> str:
    """The agent's ReAct path: what it searched for, and what came back.

    The system prompt and the question are dropped -- the first is the same
    on every question and the second is already the summary line. What is
    left is the part that differs between a good answer and a bad one: the
    search text the agent chose, and whether the graph gave it anything.

    Observations are shown whole. Truncating them hides exactly the case
    worth finding, where the retrieval did return the fact and the answer
    still missed it.
    """
    if not isinstance(trajectory, list) or not trajectory:
        return ""

    steps, searches = [], 0
    for step in trajectory:
        if not isinstance(step, dict) or step.get("role") in {"system", "human"}:
            continue
        for call in step.get("tool_calls") or ():
            args = call.get("args") or {}
            if call.get("name") == "submit":
                if note := args.get("assumptions"):
                    steps.append(
                        f'<div class="step"><b>submit</b> &mdash; assumed: '
                        f"{html.escape(str(note))}</div>"
                    )
                else:
                    steps.append('<div class="step"><b>submit</b></div>')
                continue
            searches += 1
            purpose = args.get("purpose")
            steps.append(
                f'<div class="step"><b>{html.escape(str(call.get("name")))}</b> '
                f'<span class="q">{html.escape(str(args.get("query", "")))}</span>'
                + (
                    f' <span class="tag">{html.escape(str(purpose))}</span>'
                    if purpose
                    else ""
                )
                + "</div>"
            )
        if step.get("role") == "tool" and step.get("name") != "submit":
            steps.append(
                f'<pre class="obs">{html.escape(str(step.get("content", "")))}</pre>'
            )

    return f"""<details class="path">
<summary>ReAct path &middot; {searches} search{"es" if searches != 1 else ""}</summary>
{"".join(steps)}
</details>"""


def _unscored(row: dict[str, object]) -> str:
    """An answer that has not been judged yet, with what it will be judged on.

    The rubric travels on the answer row, so the items are known long before
    the marks are. Reading the answer against them is the same check the
    judge is about to make, and it is available now.
    """
    rubric = row.get("rubric")
    items = (
        "".join(
            f"<tr><td>{html.escape(str(item))}</td></tr>"
            for item in rubric
            if isinstance(item, str)
        )
        if isinstance(rubric, list) and rubric
        else "<tr><td class='none'>no rubric &mdash; scored by event ordering</td></tr>"
    )
    return f"""<details class="qa">
<summary><span class="num pending">&middot;&middot;</span>
 <span class="tag">conv {html.escape(str(row.get("conversation_id", "?")))}</span>
 <span class="tag">{html.escape(str(row.get("ability", "?")))}</span>
 {html.escape(str(row.get("question", "")))}</summary>
<div class="answer">{html.escape(str(row.get("response", "")))}</div>
{_trajectory(row.get("trajectory"))}
<div class="sub">not judged yet &mdash; will be marked against these</div>
<table class="nuggets"><tbody>{items}</tbody></table>
</details>"""


def answers_section(rows: list[dict[str, object]]) -> str:
    """Every question with its answer and both sets of marks, worst first.

    Worst first because the page is read to find what went wrong; a run sorted
    by conversation buries the failures among the questions that were always
    going to score 1.0.

    Collapsed by default. Four hundred answers with their judge reasoning is
    more text than the rest of the page put together, and it is reference
    material rather than something to scan.
    """
    if not rows:
        return "<p class='none'>No answers yet.</p>"

    # Judging is a second pass that starts only once all the answers are in,
    # so for most of a run the answers exist and no score does. Showing them
    # unscored beats showing nothing: the answer is the part worth reading
    # while it is still cheap to stop the run.
    if not any("score" in row for row in rows):
        return "".join(_unscored(row) for row in rows)

    items = []
    for row in sorted(rows, key=lambda r: float(r.get("score") or 0.0)):
        score = float(row.get("score") or 0.0)
        items.append(
            f"""<details class="qa">
<summary><span class="num {"bad" if score < 0.5 else ""}">{score:.2f}</span>
 <span class="tag">conv {html.escape(str(row.get("conversation_id", "?")))}</span>
 <span class="tag">{html.escape(str(row.get("ability", "?")))}</span>
 {html.escape(str(row.get("question", "")))}</summary>
<div class="answer">{html.escape(str(row.get("response", "")))}</div>
{_trajectory(row.get("trajectory"))}
{_ordering_note(row.get("ordering"))}
{_nuggets(row.get("verdicts"))}
</details>"""
        )
    return "".join(items)


def graph_table(rows: list[dict[str, object]]) -> str:
    """The twenty graphs, with the sparse ones marked.

    Nodes per turn rather than nodes: the conversations differ in length by
    more than a factor of two, so a raw count says more about the transcript
    than about the extraction.
    """
    if not rows:
        return "<p class='none'>No graphs built yet.</p>"

    dense = [float(r["per_turn"]) for r in rows]
    typical = sorted(dense)[len(dense) // 2]
    body = []
    for row in rows:
        per_turn = float(row["per_turn"])
        sparse = per_turn < typical * 0.7
        body.append(
            f"<tr{' class="sparse"' if sparse else ''}>"
            f"<th>{row['conversation_id']}</th>"
            f"<td class='num'>{row['turns']}</td>"
            f"<td class='num'>{row['nodes']}</td>"
            f"<td class='num'>{row['knowledge_edges']}</td>"
            f"<td class='num'>{row['semantic_edges']}</td>"
            f"<td class='num'>{per_turn:.1f}</td>"
            f"<td class='num'>{float(row['seconds']) / 60:.0f}</td>"
            f"<td class='ts'>{html.escape(str(row['built_at'])[:16])}</td>"
            "</tr>"
        )
    return f"""
<table class="graphs">
  <thead><tr>
    <th>conv</th><th>turns</th><th>nodes</th><th>know.</th><th>sem.</th>
    <th>n/turn</th><th>mins</th><th>built</th>
  </tr></thead>
  <tbody>{"".join(body)}</tbody>
</table>
"""


def settings_line(rows: list[dict[str, object]]) -> str:
    """One line per distinct build configuration.

    More than one line means the graphs behind a single number were not built
    the same way, which is the thing this record exists to make visible.
    """
    if not rows:
        return ""
    groups: dict[tuple, list[str]] = {}
    keys = ("verify", "subject_agent", "relate", "window_chars")
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(
            str(row["conversation_id"])
        )

    out = []
    for settings, ids in groups.items():
        described = ", ".join(f"{k}={v}" for k, v in zip(keys, settings))
        klass = "ok" if len(groups) == 1 else "warn"
        out.append(
            f"<div class='{klass}'>{html.escape(described)} "
            f"&mdash; {len(ids)} conversation(s)</div>"
        )
    return "".join(out)


def reader_model(summary: dict[str, object] | None) -> tuple[str, str]:
    """Which model answered, and where that came from.

    Preferred off the summary, because that is what the run recorded; the
    environment is only asked when there is no run yet, and is labelled as a
    guess when it is -- the variable can be changed between now and the run,
    and a page that showed the new value beside the old scores would be
    confidently wrong.
    """
    recorded = (summary or {}).get("reader_model")
    if recorded:
        value = recorded if isinstance(recorded, str) else ", ".join(map(str, recorded))
        return value, "recorded by the run"
    try:
        from auto_ontology.utils.model_config import resolve

        return str(resolve("REASONING", "MODEL")), "from the environment, not yet run"
    except Exception:
        return "unknown", "no run and no environment"


def _shown(path: Path) -> str:
    """*path* as it would be typed, when it is inside the repository."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        return str(resolved)


def render(
    scale: str,
    tag: str,
    results: Path = RESULTS,
    *,
    per_conversation: bool = False,
    against: Sequence[tuple[str, Sequence[Path]]] = (),
    label: str | None = None,
    extra: tuple[str, Path, str] | None = None,
) -> str:
    rows = graph_rows(scale)
    extra_section = ""
    if extra and per_conversation:
        extra_scale, extra_dir, extra_label = extra
        extra_runs = conversation_runs(extra_scale, tag, extra_dir, (), live_label=extra_label)
        extra_section = (
            f"<h2>Conversations, {html.escape(extra_scale)}</h2>"
            + conversation_table(extra_runs, live=extra_label)
            + ability_tables(extra_runs, live=extra_label)
            + f'<div class="sub">{html.escape(extra_label)}: '
            f"{html.escape(_shown(extra_dir / extra_scale))}</div>"
        )
    live = label or _shown(results / scale)
    runs = (
        conversation_runs(scale, tag, results, against, live_label=label)
        if per_conversation
        else []
    )
    state = (
        pooled_state(scale, tag, results)
        if per_conversation
        else run_state(scale, tag, results)
    )
    summary = state["summary"]
    warnings = build_warnings()

    summary_dict = summary if isinstance(summary, dict) else None
    qa_rows = state["rows"] if isinstance(state["rows"], list) else []
    model, model_origin = reader_model(summary_dict)
    judge_default = DEFAULT_JUDGE_MODEL
    answered = int(state["answered"])
    judged = int(state["judged"])
    expected_questions = int(state["planned"])
    partial = bool(summary_dict and summary_dict.get("partial"))
    stage = (
        "judging"
        if partial or (answered and not summary)
        else "scored"
        if summary
        else "waiting for answers"
    )

    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="{REFRESH}">
<title>BEAM {scale} / {html.escape(tag)}</title>
<style>{_STYLE}</style>
</head><body>

<h1>BEAM {scale} &middot; {html.escape(tag)}</h1>
<div class="sub">{len(rows)}/20 graphs built &middot; {stage}
 &middot; refreshed {time.strftime("%H:%M:%S")}, every {REFRESH}s</div>
<div class="models">
  <div>reader (agent) <b>{html.escape(model)}</b>
    <span class="sub">&mdash; {html.escape(model_origin)}</span></div>
  <div>judge <b>{
        html.escape(str((summary or {}).get("judge_model") or judge_default))
    }</b>
    <span class="sub">&mdash; the paper&rsquo;s, hardcoded in their src/llm.py</span></div>
</div>

<h2>Run</h2>
<div>answers {answered}/{expected_questions or "?"} &middot;
 judged {judged}/{expected_questions or "?"}</div>
<div class="bar"><span style="width:{
        min(100, 100 * judged / expected_questions) if expected_questions else 0
    }%"></span></div>
{
        f'<div class="sub">read from {html.escape(str(state["source"]))}</div>'
        if summary
        else '<div class="none">No summary yet.</div>'
    }

<h2>Paper&rsquo;s 100K table, best reader per method, ours on the right</h2>
{paper_table(summary_dict, model)}
<div class="sub">Scored with BEAM&rsquo;s own judge and prompt, so
 <b>ours</b> is on the same scale as theirs.</div>
{headline(summary_dict)}
{
        "<h2>Conversations</h2>"
        + conversation_table(runs, live=live)
        + ability_tables(runs, live=live)
        + "".join(
            f'<div class="sub">{html.escape(label)}: '
            f"{html.escape(', '.join(_shown(path) for path in paths))}</div>"
            for label, paths in against
            if any(path.exists() for path in paths)
        )
        if per_conversation
        else ""
    }
{extra_section}

<h2>Graphs</h2>
{settings_line(rows)}
<div class="sub">retries that recovered: {warnings["retried"]} &middot;
 retries that gave up (item silently skipped): {warnings["gave_up"]}</div>
{graph_table(rows)}
<div class="sub">Shaded rows are below 70% of the median nodes per turn.</div>

<h2>Questions and answers</h2>
<div class="sub"><a href="{ANSWERS.name}">{len(qa_rows)} {
        "scored, worst first" if judged else "answered, awaiting the judge"
    }</a>
 &mdash; each with the agent&rsquo;s ReAct path, what it retrieved, and the
 judge&rsquo;s reasoning on each rubric item. Kept on its own page: it is megabytes, and this one
 reloads every {REFRESH}s.</div>

<footer>Every number is read from an artifact on disk; nothing here recomputes
a score. Graph settings come from results/graphs/, scores from
{html.escape(_shown(results))}/{scale}/.</footer>
</body></html>
"""


def render_answers(
    scale: str, tag: str, results: Path = RESULTS, *, per_conversation: bool = False
) -> str:
    """The companion page: every question, answer, path and mark.

    Separate from the live page because it is two orders of magnitude larger
    and is read at a different pace -- the monitor is glanced at while a run
    goes, this is read once something on it looks wrong.
    """
    state = (
        pooled_state(scale, tag, results)
        if per_conversation
        else run_state(scale, tag, results)
    )
    qa_rows = state["rows"] if isinstance(state["rows"], list) else []
    judged = int(state["judged"])
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<title>BEAM {scale} / {html.escape(tag)} / answers</title>
<style>{_STYLE}</style>
</head><body>
<h1>Questions and answers &middot; {len(qa_rows)} {
        "scored, worst first" if judged else "answered, awaiting the judge"
    }</h1>
<div class="sub"><a href="{OUT.name}">&larr; back to the monitor</a>
 &middot; not self-refreshing; reload for more</div>
{answers_section(qa_rows)}
</body></html>
"""


def _source_stamp() -> tuple[tuple[str, float], ...]:
    """Modification times of every module of ours that is loaded.

    Not just this file: the table's labels and the paper's numbers live in
    ``auto_ontology_eval``, and a watch that only looked at itself kept
    serving an old label after that package was edited. Everything outside
    the repository is skipped, since the standard library and site-packages
    do not change under a running watch.
    """
    stamps = []
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        resolved = Path(path).resolve()
        if REPO not in resolved.parents or ".venv" in resolved.parts:
            continue
        with suppress(OSError):
            stamps.append((str(resolved), resolved.stat().st_mtime))
    return tuple(sorted(stamps))


def main() -> int:
    global REFRESH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", default="100K")
    parser.add_argument(
        "--tag", default="agent", help="Which run to watch. Default: agent."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Where the run writes, matching main.py --run-dir. Default: results/beam.",
    )
    parser.add_argument(
        "--watch", action="store_true", help="Rewrite every --every seconds."
    )
    parser.add_argument(
        "--every",
        type=int,
        default=REFRESH,
        help=f"Seconds between rewrites and page reloads. Default: {REFRESH}.",
    )
    parser.add_argument(
        "--per-conversation",
        action="store_true",
        help="Read a run that writes one tag per conversation, as "
        ".scratch/run_fix_full.py does: --tag names the base, and the page "
        "pools <base>_c1, <base>_c2 and so on.",
    )
    parser.add_argument(
        "--against",
        action="append",
        default=[],
        metavar="LABEL=VERDICTS.JSONL",
        help="An earlier arm to compare each conversation against, per "
        "conversation rather than against its pooled number. Repeatable: a new "
        "label is another arm, and a label given twice is another run of the "
        "same arm, whose runs are averaged and counted.",
    )
    parser.add_argument(
        "--mastra",
        action="append",
        default=[],
        metavar="LABEL=VERDICTS.JSONL",
        help="The same arm's answers scored by Mastra's judge, shown in a "
        "'mastra' column beside its nuggets. LABEL is the arm's --against or "
        "--label name. Repeat a label to average its runs.",
    )
    parser.add_argument(
        "--adjusted",
        action="append",
        default=[],
        metavar="LABEL=VERDICTS.JSONL",
        help="The arm's Mastra-judged verdicts without the questions whose "
        "labels are wrong, shown in a 'mastra adjusted' column after nuggets. "
        "Repeat a label to average its runs.",
    )
    parser.add_argument(
        "--beam-adjusted",
        action="append",
        default=[],
        metavar="LABEL=VERDICTS.JSONL",
        help="The arm's BEAM-judged verdicts without the questions whose labels "
        "are wrong, shown in a 'beam adjusted' column. Repeat a label to "
        "average its runs.",
    )
    parser.add_argument(
        "--title",
        action="append",
        default=[],
        metavar="COLUMN=TITLE",
        help=f"Rename a column; COLUMN is one of {', '.join(TITLES)}.",
    )
    parser.add_argument(
        "--mastra-only",
        action="append",
        default=[],
        metavar="LABEL",
        help="An arm measured only by Mastra's judge; its BEAM-judge columns are blank.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Column name for the run being watched. Default: its results path.",
    )
    parser.add_argument(
        "--extra",
        default=None,
        metavar="SCALE=RUN_DIR=LABEL",
        help="A second conversations table under the first, for another scale's run.",
    )
    args = parser.parse_args()
    REFRESH = args.every
    # Re-read on every refresh, so a run still being judged fills its column in.
    judged: list[tuple[dict[str, dict[str, dict[str, object]]], str, list[Path]]] = []
    for option, pairs, target in (
        ("--mastra", args.mastra, MASTRA),
        ("--adjusted", args.adjusted, ADJUSTED),
        ("--beam-adjusted", args.beam_adjusted, BEAM_ADJUSTED),
    ):
        grouped: dict[str, list[Path]] = {}
        for pair in pairs:
            # The last "=", since a label may contain one ("ask=on") and a path does not.
            label, _, path = pair.rpartition("=")
            if not path:
                parser.error(f"{option} wants LABEL=PATH, not {pair!r}")
            grouped.setdefault(label, []).append(Path(path))
        judged += [(target, label, paths) for label, paths in grouped.items()]
    for pair in args.title:
        column, _, title = pair.partition("=")
        if column not in TITLES or not title:
            parser.error(f"--title wants one of {', '.join(TITLES)}=TITLE")
        TITLES[column] = title
    MASTRA_ONLY.update(args.mastra_only)

    against: list[tuple[str, list[Path]]] = []
    for pair in args.against:
        label, _, path = pair.partition("=")
        if not path:
            parser.error(f"--against wants LABEL=PATH, not {pair!r}")
        for existing, paths in against:
            if existing == label:
                paths.append(Path(path))
                break
        else:
            against.append((label, [Path(path)]))

    extra = None
    if args.extra:
        extra_scale, _, rest = args.extra.partition("=")
        extra_dir, _, extra_label = rest.partition("=")
        if not extra_dir or not extra_label:
            parser.error("--extra wants SCALE=RUN_DIR=LABEL")
        extra = (extra_scale, Path(extra_dir), extra_label)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    loaded = settling = _source_stamp()
    while True:
        try:
            for target, label, paths in judged:
                target[label] = arm_runs(paths)
            run_dir = args.run_dir or RESULTS
            OUT.write_text(
                render(
                    args.scale,
                    args.tag,
                    run_dir,
                    per_conversation=args.per_conversation,
                    against=against,
                    label=args.label,
                    extra=extra,
                )
            )
            ANSWERS.write_text(
                render_answers(
                    args.scale,
                    args.tag,
                    run_dir,
                    per_conversation=args.per_conversation,
                )
            )
            logger.info("Wrote %s and %s", OUT, ANSWERS)
        except Exception:
            # A watch outlives the run it is watching and the edits made to
            # this file while it watches, so it meets half-written artifacts
            # and half-saved code. Dying on one of those leaves no page at
            # all for a run with hours left, which is worse than a stale one.
            logger.exception("Render failed; keeping the last page")
            if not args.watch:
                raise
        if not args.watch:
            return 0
        time.sleep(REFRESH)
        # A watch left running for hours holds the modules it started with,
        # so editing them changes nothing on the page while the loop keeps
        # overwriting it with output from the old code -- which looks exactly
        # like the edit not working. Restarting on changed sources makes the
        # page follow the files.
        #
        # One unchanged cycle is required first. An edit lands over several
        # saves, and restarting into the middle of one loads a file whose
        # halves disagree: twice this session that killed the watch outright
        # with a NameError, leaving no page at all.
        with suppress(Exception):
            current = _source_stamp()
            if current != loaded:
                if current == settling:
                    logger.info("Source changed; restarting")
                    os.execv(sys.executable, [sys.executable, *sys.argv])
                settling = current


if __name__ == "__main__":
    sys.exit(main())
