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
from contextlib import suppress
import json
import os
import re
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auto_ontology_eval.beam.gym_score import DEFAULT_JUDGE_MODEL  # noqa: E402
from auto_ontology_eval.beam.reference import (  # noqa: E402
    METHOD_NOTES,
    METHODS,
    PAPER_100K,
    best,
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


def render(scale: str, tag: str, results: Path = RESULTS) -> str:
    rows = graph_rows(scale)
    state = run_state(scale, tag, results)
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


def render_answers(scale: str, tag: str, results: Path = RESULTS) -> str:
    """The companion page: every question, answer, path and mark.

    Separate from the live page because it is two orders of magnitude larger
    and is read at a different pace -- the monitor is glanced at while a run
    goes, this is read once something on it looks wrong.
    """
    state = run_state(scale, tag, results)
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
        "--watch", action="store_true", help=f"Rewrite every {REFRESH}s."
    )
    args = parser.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    loaded = settling = _source_stamp()
    while True:
        try:
            run_dir = args.run_dir or RESULTS
            OUT.write_text(render(args.scale, args.tag, run_dir))
            ANSWERS.write_text(render_answers(args.scale, args.tag, run_dir))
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
