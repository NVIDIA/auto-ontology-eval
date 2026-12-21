#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live board for a Gym benchmark.

    uv run python scripts/monitor_gym.py
    uv run python scripts/monitor_gym.py --dataset beaverbench --port 8765

Watches ``runs/<arm>/<dataset>.jsonl``. The page shows execution accuracy and
the ontology delta (the same numbers as ``auto_ontology_eval.gym.compare``),
where the tokens went (``scripts/profile_gym_tokens.py``), and each question's
model-call chain (``scripts/chain_view.py``). It reloads on its own, so a run
that is still writing updates the board in place.

A partial run still shows the questions finished so far. The comparison script
refuses those numbers; this page prints them and marks them partial, because a
board that goes blank until the last question is not a monitor.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from auto_ontology_eval.gym.compare import (
    HEALTH_THRESHOLD,
    broken_rate,
    correct,
    usable,
)

import chain_view
import profile_gym_tokens

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<meta http-equiv="refresh" content="{refresh}">
<style>
body {{ font: 14px/1.45 -apple-system, BlinkMacSystemFont, sans-serif;
  background: #0f1218; color: #e6e8ee; margin: 28px; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
h2 {{ font-size: 16px; margin: 26px 0 8px; }}
a {{ color: #7fb8ff; }}
.note {{ color: #8b93a3; }}
.run {{ color: #ffb454; }}
.ok {{ color: #5ad68a; }}
.bad {{ color: #ff6b6b; }}
.banner {{ background: #2a2114; border: 1px solid #6b5424; color: #ffd59a;
  border-radius: 6px; padding: 8px 12px; margin: 12px 0; }}
.cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin-top: 12px; }}
.card {{ background: #171c25; border: 1px solid #2a3140; border-radius: 8px;
  padding: 10px 14px; min-width: 220px; }}
.card .k {{ color: #8b93a3; font-size: 12px; }}
.card .v {{ font-size: 20px; margin-top: 2px; }}
table {{ border-collapse: collapse; margin: 8px 0 4px; }}
th, td {{ padding: 4px 12px; text-align: right; border-bottom: 1px solid #2a3140;
  white-space: nowrap; }}
th:first-child, td.left {{ text-align: left; white-space: normal; }}
th {{ color: #8b93a3; font-weight: 600; }}
code {{ color: #c9d1dc; }}
.prompt {{ color: #9aa3b2; font-size: 12px; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


@dataclass
class Board:
    """Which run the page is watching."""

    root: Path
    dataset: str = "beaverbench"
    control_arm: str = "control"
    treatment_arm: str = "treatment"
    control_name: str = "schema-only"
    treatment_name: str = "auto-ontology"
    chain_limit: int = 25
    refresh_s: int = 30

    def output(self, arm: str) -> Path:
        return self.root / arm / f"{self.dataset}.jsonl"

    @property
    def arms(self) -> dict[str, str]:
        return {
            self.control_arm: self.control_name,
            self.treatment_arm: self.treatment_name,
        }


def _e(text: Any) -> str:
    return html.escape("" if text is None else str(text))


def _lines(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open() as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def load_rollouts(path: Path) -> dict[str, dict[str, Any]]:
    """Index a rollout JSONL by task id. A half-written last line is skipped."""
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[record.get("task_id") or str(record.get("id"))] = record
    return out


def _materialized(path: Path) -> Path:
    return path.with_name(path.stem + "_materialized_inputs.jsonl")


def _failures(path: Path) -> Path:
    return path.with_name(path.stem + "_failures.jsonl")


def _newest_capture(folder: Path) -> float:
    if not folder.is_dir():
        return 0.0
    latest = 0.0
    for path in folder.glob("*.capture.jsonl"):
        try:
            latest = max(latest, path.stat().st_mtime)
        except OSError:
            continue
    return latest


def _arm_since(path: Path) -> float | None:
    """Start of this arm's current run, from the file Gym writes before question 1.

    The rollout file's own mtime is the last completed question, so using it
    would hide every capture except the last one.
    """
    materialized = _materialized(path)
    if not materialized.exists():
        return None
    return materialized.stat().st_mtime - 1


def _signature(board: Board) -> tuple:
    parts: list[tuple] = []
    for arm in board.arms:
        output = board.output(arm)
        for path in (output, _materialized(output), _failures(output)):
            if path.exists():
                stat = path.stat()
                parts.append((str(path), stat.st_mtime_ns, stat.st_size))
            else:
                parts.append((str(path), 0, 0))
        parts.append((arm, _newest_capture(board.root / arm / "model_call_capture")))
    return tuple(parts)


def _rate(rows: list[dict[str, Any]]) -> tuple[str, float | None]:
    scored = [row for row in rows if usable(row)]
    if not scored:
        return "—", None
    hits = sum(1 for row in scored if correct(row))
    return f"{hits}/{len(scored)} ({hits / len(scored):.1%})", hits / len(scored)


def _buckets(
    control: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
    common: list[str],
) -> collections.OrderedDict[str, list[str]]:
    buckets: collections.OrderedDict[str, list[str]] = collections.OrderedDict()
    buckets["ALL"] = common
    golds = {
        key: {control[key].get("gold_result"), treatment[key].get("gold_result")}
        for key in common
    }
    if any(gold & {"empty_gold", "failed_gold"} for gold in golds.values()):
        buckets["nonempty gold"] = [
            key for key in common if "nonempty_gold" in golds[key]
        ]
    labels = sorted({control[key].get("difficulty") or "" for key in common})
    for label in labels:
        if label:
            buckets[label] = [
                key for key in common if control[key].get("difficulty") == label
            ]
    return buckets


def _score_table(
    board: Board,
    control: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
) -> str:
    common = sorted(set(control) & set(treatment))
    if not common:
        return '<p class="note">No question has a result on both arms yet.</p>'
    rows = [
        "<table><tr><th></th>"
        f"<th>{_e(board.control_name)}</th><th>{_e(board.treatment_name)}</th>"
        "<th>delta</th></tr>"
    ]
    for label, keys in _buckets(control, treatment, common).items():
        scored = [
            key
            for key in keys
            if usable(control[key]) and usable(treatment[key])
        ]
        if not scored:
            continue
        control_rows = [control[key] for key in scored]
        treatment_rows = [treatment[key] for key in scored]
        control_text, control_rate = _rate(control_rows)
        treatment_text, treatment_rate = _rate(treatment_rows)
        delta = (treatment_rate or 0) - (control_rate or 0)
        css = "ok" if delta > 0 else "bad" if delta < 0 else ""
        dropped = len(keys) - len(scored)
        note = f" ({dropped} unusable gold)" if dropped else ""
        rows.append(
            "<tr>"
            f"<td class='left'>{_e(label)}{_e(note)}</td>"
            f"<td>{_e(control_text)}</td><td>{_e(treatment_text)}</td>"
            f"<td class='{css}'>{delta:+.1%}</td></tr>"
        )
    rows.append("</table>")
    scorable = [
        key for key in common if usable(control[key]) and usable(treatment[key])
    ]
    gained = [
        key
        for key in scorable
        if not correct(control[key]) and correct(treatment[key])
    ]
    lost = [
        key
        for key in scorable
        if correct(control[key]) and not correct(treatment[key])
    ]
    rows.append(
        f"<p>fixed by ontology: {len(gained)} &nbsp; broken by ontology: {len(lost)}</p>"
    )
    listed = []
    for label, keys in (("FIXED", gained), ("BROKE", lost)):
        for key in keys[:40]:
            record = control[key]
            question = " ".join(str(record.get("question") or "").split())[:72]
            listed.append(
                f"<div><code>{_e(label)}</code> {_e(key)} "
                f"<span class='note'>{_e(record.get('difficulty') or '')} "
                f"{_e(question)}</span></div>"
            )
        extra = len(keys) - 40
        if extra > 0:
            listed.append(f"<div class='note'>{extra} more {label.lower()}</div>")
    rows.append("".join(listed))
    return "".join(rows)


def _failure_table(board: Board, rollouts: dict[str, dict[str, dict[str, Any]]]) -> str:
    header = "".join(f"<th>{_e(name)}</th>" for name in board.arms.values())
    counts = {
        arm: collections.Counter(
            (record.get("failure_reason") or "none")
            for record in rollouts[arm].values()
            if (record.get("failure_reason") or "none") != "none"
        )
        for arm in board.arms
    }
    labels = sorted({reason for counter in counts.values() for reason in counter})
    if not labels:
        return "<p class='note'>No failure reasons recorded.</p>"
    body = []
    for reason in labels:
        cells = "".join(
            f"<td>{counts[arm].get(reason, 0)}</td>" for arm in board.arms
        )
        body.append(f"<tr><td class='left'>{_e(reason)}</td>{cells}</tr>")
    return f"<table><tr><th></th>{header}</tr>{''.join(body)}</table>"


def _token_table(path: Path, questions: int) -> str:
    if not path.exists() or questions == 0:
        return "<p class='note'>No rollouts yet.</p>"
    groups = profile_gym_tokens.profile(path, width=72)
    if not groups:
        return "<p class='note'>No captured agent calls in that file.</p>"
    total_in = sum(group["input"] for group in groups.values())
    total_calls = sum(group["calls"] for group in groups.values())
    per_question = total_in / questions if questions else 0
    head = (
        f"<p>{total_calls:,} agent calls &nbsp; {total_in:,} input tokens"
        f" &nbsp; {per_question:,.0f} input tokens / question</p>"
    )
    rows = [
        "<table><tr><th>share</th><th>calls</th><th>input</th><th>mean</th>"
        "<th>max</th><th>out</th><th>sec</th><th></th></tr>"
    ]
    ordered = sorted(groups.items(), key=lambda item: -item[1]["input"])
    for label, group in ordered:
        source, function = profile_gym_tokens.source_of(label)
        share = group["input"] / total_in if total_in else 0
        mean = sum(group["sizes"]) / len(group["sizes"]) if group["sizes"] else 0
        where = f"{source}  {function}" if source != "?" else "prompt not in the map"
        rows.append(
            "<tr>"
            f"<td>{share:.1%}</td><td>{group['calls']}</td>"
            f"<td>{group['input']:,}</td><td>{mean:,.0f}</td>"
            f"<td>{max(group['sizes']) if group['sizes'] else 0:,}</td>"
            f"<td>{group['output']:,}</td><td>{group['ms'] / 1000:,.0f}</td>"
            f"<td class='left'><div>{_e(label)}</div>"
            f"<div class='prompt'>{_e(where)}</div></td></tr>"
        )
    rows.append("</table>")
    return head + "".join(rows)


def _cards(
    board: Board, rollouts: dict[str, dict[str, dict[str, Any]]]
) -> tuple[str, list[str]]:
    cards = []
    notes = []
    for arm, name in board.arms.items():
        output = board.output(arm)
        rows = list(rollouts[arm].values())
        done = len(rollouts[arm])
        dispatched = _lines(_materialized(output))
        failed = _lines(_failures(output))
        text, _rate_value = _rate(rows)
        if not output.exists():
            progress = "no file"
            notes.append(f"{name}: no rollouts at {output}")
        elif dispatched and done < dispatched:
            progress = f"{done} / {dispatched}"
            missing = dispatched - done
            notes.append(
                f"{name}: {missing} question(s) with no result "
                f"({failed} recorded in {_failures(output).name})"
            )
        else:
            progress = f"{done}" + (f" / {dispatched}" if dispatched else "")
        rate, breakdown = broken_rate(rows)
        if rows and rate > HEALTH_THRESHOLD:
            detail = ", ".join(f"{key}={value}" for key, value in breakdown.items())
            notes.append(
                f"{name}: broken-run failures {rate:.1%} ({detail}). "
                "That is an outage, not a score."
            )
        cards.append(
            "<div class='card'>"
            f"<div class='k'>{_e(name)}</div>"
            f"<div class='v'>{_e(text)}</div>"
            f"<div class='note'>{_e(progress)} finished"
            + (f" · {failed} failed" if failed else "")
            + "</div></div>"
        )
    return "".join(cards), notes


def _live(board: Board) -> bool:
    now = time.time()
    for arm in board.arms:
        output = board.output(arm)
        if output.exists() and now - output.stat().st_mtime < 600:
            return True
        if _newest_capture(board.root / arm / "model_call_capture") > now - 600:
            return True
    return False


def render(board: Board, rollouts: dict[str, dict[str, dict[str, Any]]] | None = None) -> str:
    """The whole page. Pass *rollouts* to skip reading the JSONL files."""
    if rollouts is None:
        rollouts = {arm: load_rollouts(board.output(arm)) for arm in board.arms}
    title = {"beaverbench": "BEAVER", "bird": "BIRD"}.get(board.dataset, board.dataset)
    live = _live(board)
    clock = time.strftime("%H:%M:%S")
    state = "<span class='run'>running</span>" if live else "<span class='note'>idle</span>"
    cards, notes = _cards(board, rollouts)
    banner = ""
    if notes:
        banner = "<div class='banner'>" + "<br>".join(_e(note) for note in notes) + "</div>"
    control = rollouts[board.control_arm]
    treatment = rollouts[board.treatment_arm]
    since_by_arm = {
        arm: stamp
        for arm in board.arms
        if (stamp := _arm_since(board.output(arm))) is not None
    }
    chain = chain_view.chain_block(
        board.root,
        board.arms,
        rollouts,
        limit=board.chain_limit,
        since_by_arm=since_by_arm or None,
        is_correct=correct,
    )
    token_sections = []
    for arm, name in board.arms.items():
        token_sections.append(f"<h2>Tokens · {_e(name)}</h2>")
        token_sections.append(_token_table(board.output(arm), len(rollouts[arm])))
    body = (
        f"<h1>{_e(title)} {state}</h1>"
        f"<p class='note'>{_e(board.dataset)} · updated {clock} · "
        f"reloads every {board.refresh_s}s · "
        f"{_e(board.root)}</p>"
        f"{banner}"
        f"<div class='cards'>{cards}</div>"
        "<h2>Accuracy</h2>"
        "<p class='note'>Scored only where both arms finished and the gold query ran. "
        f"Delta is {_e(board.treatment_name)} minus {_e(board.control_name)}.</p>"
        f"{_score_table(board, control, treatment)}"
        "<h2>Failure reasons</h2>"
        f"{_failure_table(board, rollouts)}"
        f"{''.join(token_sections)}"
        f"{chain}"
    )
    return PAGE.format(title=_e(title) + " monitor", refresh=board.refresh_s, body=body)


_PAGE_CACHE: dict[tuple, tuple[tuple, str]] = {}
_ROLLOUT_CACHE: dict[str, tuple[tuple, dict[str, dict[str, Any]]]] = {}


def render_cached(board: Board) -> str:
    """Reuse the page while the rollout files and captures are unchanged."""
    signature = _signature(board)
    cached = _PAGE_CACHE.get(id(board))
    if cached and cached[0] == signature:
        return cached[1]
    rollouts = {}
    for arm in board.arms:
        path = board.output(arm)
        if path.exists():
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
        else:
            key = (0, 0)
        hit = _ROLLOUT_CACHE.get(str(path))
        if hit and hit[0] == key:
            rollouts[arm] = hit[1]
        else:
            loaded = load_rollouts(path)
            _ROLLOUT_CACHE[str(path)] = (key, loaded)
            rollouts[arm] = loaded
    page = render(board, rollouts)
    _PAGE_CACHE[id(board)] = (signature, page)
    return page


def serve(board: Board, host: str, port: int) -> None:
    page_board = board

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] not in ("/", "/index.html"):
                self.send_error(404)
                return
            try:
                body = render_cached(page_board).encode()
            except Exception as exc:  # noqa: BLE001 — the board should show the error
                body = f"<pre>{_e(exc)}</pre>".encode()
                self.send_response(500)
            else:
                self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[monitor] {self.address_string()} {fmt % args}")

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"BEAVER monitor at {url}")
    print(f"  control   {board.output(board.control_arm)}")
    print(f"  treatment {board.output(board.treatment_arm)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="beaverbench")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs"),
        help="Directory whose children are the arm folders (default: runs).",
    )
    parser.add_argument("--control-arm", default="control")
    parser.add_argument("--treatment-arm", default="treatment")
    parser.add_argument("--control-name", default="schema-only")
    parser.add_argument("--treatment-name", default="auto-ontology")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--refresh", type=int, default=30)
    parser.add_argument("--chain-limit", type=int, default=25)
    args = parser.parse_args(argv)
    root = args.run_dir
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[1] / root
    board = Board(
        root=root,
        dataset=args.dataset,
        control_arm=args.control_arm,
        treatment_arm=args.treatment_arm,
        control_name=args.control_name,
        treatment_name=args.treatment_name,
        chain_limit=args.chain_limit,
        refresh_s=args.refresh,
    )
    serve(board, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
