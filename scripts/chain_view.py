#!/usr/bin/env python3
"""Per-question chain of model calls, for the live Gym board.

Gym captures every model call a rollout makes (the agent's own, one JSON line
per call) in ``<run>/<arm>/model_call_capture/<task>-<rollout>.capture.jsonl``.
This renders each question as an expandable chain of those calls: what the
model was shown, what it thought, what it said, which tool it called, and what
the tool returned (the tool result is the next call's last message).

Nothing here is needed for scoring; ``monitor_gym.py`` embeds ``chain_block``
into the page, and the page refreshes while a run is going, so a question that
is still working shows the calls made so far.
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any

ROLE_NAMES = {
    "auto_ontology_reasoning_model": "reasoning model",
    "auto_ontology_non_reasoning_model": "non-reasoning model",
    "policy_model": "policy (answer ignored)",
}

PROMPT_CHARS = 2500
SYSTEM_CHARS = 1200
TEXT_CHARS = 6000

CSS = """
<style>
.chain{margin:6px 0 6px 18px;border-left:3px solid #2a3140;padding-left:12px}
.chain details{margin:4px 0}
.chain summary{cursor:pointer;font-size:13px}
.chain .step>summary{padding:3px 8px;border-radius:4px;background:#1a1f28}
.chain .step>summary:hover{background:#222936}
.chain .meta{color:#8b93a3;font-size:12px}
.chain .tool{color:#7fb8ff}
.chain .say{color:#e6e8ee}
.chain pre{white-space:pre-wrap;word-break:break-word;background:#151922;border:1px solid #2a3140;
  color:#c9d1dc;border-radius:4px;padding:6px 8px;margin:4px 0;font-size:12px;max-height:420px;overflow:auto}
.chain pre.think{background:#211c12;border-color:#3d3220;color:#e3cfa2}
.chain pre.out{background:#131f19;border-color:#22392c;color:#bfe3cd}
.chain pre.result{background:#121a26;border-color:#26364d;color:#b9cdea}
.chain .label{font-weight:600;font-size:12px;margin-top:6px;color:#9aa3b2}
.chain .none{color:#8b93a3;font-size:12px;font-style:italic;margin-top:6px}
.chain .run{color:#ffb454}
.chain .arm>summary{font-weight:600}
.qchain>summary{cursor:pointer;padding:4px 0}
.qchain.ok>summary .st{color:#5ad68a}
.qchain.bad>summary .st{color:#ff6b6b}
</style>
<script>
// The page reloads every 30 s while a run is going, which would collapse every
// open chain. Remember which are open (by id) and reopen them after the reload.
(function(){
  var KEY="chain-open";
  function load(){try{return JSON.parse(sessionStorage.getItem(KEY)||"{}")}catch(e){return {}}}
  function save(s){sessionStorage.setItem(KEY,JSON.stringify(s))}
  document.addEventListener("DOMContentLoaded",function(){
    var s=load();
    document.querySelectorAll("details[data-id]").forEach(function(d){
      if(s[d.dataset.id]) d.open=true;
      d.addEventListener("toggle",function(){var t=load();
        if(d.open) t[d.dataset.id]=1; else delete t[d.dataset.id]; save(t);});
    });
  });
})();
</script>
"""


def _e(text: Any) -> str:
    return html.escape("" if text is None else str(text))


def _clip(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [{len(text) - limit:,} more characters]"


def _text(content: Any) -> str:
    """A message's content as text, whether a string or a list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("text"):
                    parts.append(str(part["text"]))
                elif part.get("type") == "tool_result":
                    parts.append(_text(part.get("content")))
                elif part.get("type") == "tool_use":
                    parts.append(f"[tool_use {part.get('name')}] {json.dumps(part.get('input'))}")
        return "\n".join(p for p in parts if p)
    return json.dumps(content, default=str)


def _pretty_args(raw: Any) -> str:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return json.dumps(raw, indent=2, ensure_ascii=False, default=str)


def read_capture(path: Path) -> list[dict[str, Any]]:
    """The calls in one capture file; a half-written last line is skipped."""
    calls: list[dict[str, Any]] = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return calls
    for line in lines:
        if not line.strip():
            continue
        try:
            calls.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    calls.sort(key=lambda c: float(c.get("started_at") or 0))
    return calls


def _chat_parts(call: dict[str, Any]) -> dict[str, Any]:
    request, response = call.get("request") or {}, call.get("response") or {}
    messages = request.get("messages") or []
    choice = ((response.get("choices") or [{}])[0]) or {}
    message = choice.get("message") or {}
    thinking: list[str] = []
    if message.get("reasoning_content"):
        thinking.append(str(message["reasoning_content"]))
    blocks = list(message.get("thinking_blocks") or [])
    blocks += list((message.get("provider_specific_fields") or {}).get("thinking_blocks") or [])
    for block in blocks:
        if isinstance(block, dict):
            value = block.get("thinking") or block.get("text") or ""
            if value:
                thinking.append(str(value))
    tool_calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tool_calls.append((fn.get("name") or "?", fn.get("arguments"), tc.get("id")))
    # Results of the previous step's tool calls arrive as tool messages here.
    tool_results = {
        m.get("tool_call_id"): _text(m.get("content"))
        for m in messages
        if m.get("role") == "tool"
    }
    usage = response.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    system = next((_text(m.get("content")) for m in messages if m.get("role") == "system"), "")
    last = messages[-1] if messages else {}
    return {
        "model": response.get("model"),
        "system": system,
        "last_role": last.get("role", ""),
        "last_text": _text(last.get("content")),
        "n_messages": len(messages),
        "thinking": thinking,
        "said": _text(message.get("content")),
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "in": usage.get("prompt_tokens"),
        "out": usage.get("completion_tokens"),
        "reasoning": details.get("reasoning_tokens"),
        "cached": cached,
        "finish": choice.get("finish_reason"),
    }


def _responses_parts(call: dict[str, Any]) -> dict[str, Any]:
    request, response = call.get("request") or {}, call.get("response") or {}
    items = request.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    items = items or []
    thinking: list[str] = []
    said: list[str] = []
    tool_calls = []
    for item in response.get("output") or []:
        kind = item.get("type")
        if kind == "reasoning":
            for key in ("summary", "content"):
                for part in item.get(key) or []:
                    value = part.get("text") if isinstance(part, dict) else part
                    if value:
                        thinking.append(str(value))
        elif kind == "message":
            said.append(_text(item.get("content")))
        elif kind == "function_call":
            tool_calls.append(
                (item.get("name") or "?", item.get("arguments"), item.get("call_id"))
            )
    tool_results = {
        i.get("call_id"): _text(i.get("output"))
        for i in items
        if isinstance(i, dict) and i.get("type") == "function_call_output"
    }
    usage = response.get("usage") or {}
    system = next(
        (_text(i.get("content")) for i in items if isinstance(i, dict) and i.get("role") in ("system", "developer")),
        "",
    )
    last = items[-1] if items else {}
    if isinstance(last, dict) and last.get("type") == "function_call_output":
        last_role, last_text = "tool", _text(last.get("output"))
    elif isinstance(last, dict):
        last_role, last_text = last.get("role", ""), _text(last.get("content"))
    else:
        last_role, last_text = "", ""
    return {
        "model": response.get("model"),
        "system": system,
        "last_role": last_role,
        "last_text": last_text,
        "n_messages": len(items),
        "thinking": thinking,
        "said": "\n".join(said),
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "in": usage.get("input_tokens"),
        "out": usage.get("output_tokens"),
        "reasoning": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
        "cached": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
        "finish": (response.get("incomplete_details") or {}).get("reason") or response.get("status"),
    }


def call_parts(call: dict[str, Any]) -> dict[str, Any]:
    parts = _responses_parts(call) if call.get("dialect") == "responses" else _chat_parts(call)
    ref = call.get("model_ref") or {}
    parts["role"] = ROLE_NAMES.get(ref.get("name"), ref.get("name") or "model")
    parts["latency"] = float(call.get("latency_ms") or 0) / 1000
    parts["error"] = call.get("error_category") if call.get("error_category") not in (None, "None") else ""
    parts["status"] = call.get("status_code")
    return parts


def _one_line(parts: dict[str, Any]) -> str:
    if parts["tool_calls"]:
        name, args = parts["tool_calls"][0][:2]
        try:
            decoded = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            decoded = args
        if isinstance(decoded, dict) and decoded:
            key = next(iter(decoded))
            value = " ".join(str(decoded[key]).split())
            return f'<span class="tool">&rarr; {_e(name)}({_e(key)}={_e(value[:90])})</span>'
        return f'<span class="tool">&rarr; {_e(name)}</span>'
    said = " ".join((parts["said"] or "").split())
    if said:
        return f'<span class="say">{_e(said[:110])}</span>'
    return '<span class="meta">(no output)</span>'


def _step(
    n: int, call: dict[str, Any], t0: float, ident: str, results: dict[str, str]
) -> str:
    """One model call. *results* maps a tool call id to what that tool returned,
    gathered from every later call's context, so a result is shown under the
    call that produced it."""
    parts = call_parts(call)
    offset = float(call.get("started_at") or t0) - t0
    tokens = []
    if parts["in"] is not None:
        cached = f" ({parts['cached']:,} cached)" if parts["cached"] else ""
        tokens.append(f"in {parts['in']:,}{cached}")
    if parts["out"] is not None:
        think = f", {parts['reasoning']:,} thinking" if parts["reasoning"] else ""
        tokens.append(f"out {parts['out']:,}{think}")
    meta = (
        f'<span class="meta">{_e(parts["role"])} · +{offset:.1f}s · {parts["latency"]:.1f}s · '
        f'{" · ".join(tokens)}{" · ERROR " + _e(parts["error"]) if parts["error"] else ""}</span>'
    )
    body = []
    if parts["system"]:
        body.append(
            '<details><summary class="meta">system prompt</summary>'
            f'<pre>{_e(_clip(parts["system"], SYSTEM_CHARS))}</pre></details>'
        )
    # When the last message is only tool results, they are shown under the calls
    # that made them (below); repeating them here would double the page.
    if parts["last_role"] != "tool":
        label = {"user": "Prompt (last message)"}.get(
            parts["last_role"], f"Last message ({parts['last_role'] or '?'})"
        )
        body.append(
            f'<div class="label">{label} · {parts["n_messages"]} messages in context</div>'
            f'<pre>{_e(_clip(parts["last_text"], PROMPT_CHARS))}</pre>'
        )
    else:
        body.append(
            f'<div class="none">{parts["n_messages"]} messages in context; the results of '
            "the earlier tool calls are shown under each call.</div>"
        )
    if parts["thinking"]:
        joined = "\n\n".join(parts["thinking"])
        body.append(
            '<div class="label">Thinking</div>'
            f'<pre class="think">{_e(_clip(joined, TEXT_CHARS))}</pre>'
        )
    elif parts["role"] != "policy (answer ignored)":
        used = f"{parts['reasoning']:,} thinking tokens used" if parts["reasoning"] else "no thinking tokens reported"
        body.append(
            f'<div class="none">Thought: not returned. {used}; the gateway sends the thinking '
            "block with its text empty (signature only), and the model wrote no message besides the tool call.</div>"
        )
    if parts["said"]:
        body.append(f'<div class="label">Said</div><pre class="out">{_e(_clip(parts["said"], TEXT_CHARS))}</pre>')
    for name, args, call_id in parts["tool_calls"]:
        body.append(
            f'<div class="label">Tool call: <span class="tool">{_e(name)}</span></div>'
            f'<pre class="out">{_e(_clip(_pretty_args(args), TEXT_CHARS))}</pre>'
        )
        if call_id in results:
            body.append(
                '<div class="label">Result</div>'
                f'<pre class="result">{_e(_clip(results[call_id], TEXT_CHARS))}</pre>'
            )
        else:
            body.append(
                '<div class="none">Result: not captured (no later call carried it, '
                "as with the last call of an episode, or it is still running).</div>"
            )
    return (
        f'<details class="step" data-id="{_e(ident)}"><summary>'
        f'<b>{n}.</b> {_one_line(parts)} &nbsp; {meta}</summary>{"".join(body)}</details>'
    )


def _arm_html(arm: str, calls: list[dict[str, Any]], ident: str, running: bool) -> str:
    if not calls:
        return ""
    t0 = float(calls[0].get("started_at") or 0)
    span = float(calls[-1].get("completed_at") or calls[-1].get("started_at") or t0) - t0
    parsed = [call_parts(c) for c in calls]
    tool_calls = sum(len(p["tool_calls"]) for p in parsed)
    results: dict[str, str] = {}
    for p in parsed:
        results.update(p["tool_results"])
    steps = "".join(
        _step(i, c, t0, f"{ident}:{i}", results) for i, c in enumerate(calls, 1)
    )
    head = f"{_e(arm)}: {len(calls)} model calls, {tool_calls} tool calls, {span:.0f}s"
    if running:
        head += ' <span class="run">· working…</span>'
    return f'<details class="arm" data-id="{_e(ident)}" open><summary>{head}</summary>{steps}</details>'


def _first_question(calls: list[dict[str, Any]]) -> str:
    """The question text, read from a call, for a rollout not yet in the JSONL."""
    for call in calls:
        parts = call_parts(call)
        text = parts["last_text"]
        if "### Question" in text:
            return " ".join(text.split("### Question", 1)[1].split("Write a single")[0].split())
    return ""


def _index(path: Path) -> int | None:
    stem = path.name.split(".capture")[0]
    try:
        return int(stem.split("-")[0])
    except ValueError:
        return None


def chain_block(
    run_dir: Path,
    arms: dict[str, str],
    rollouts: dict[str, dict[str, dict[str, Any]]],
    *,
    limit: int = 25,
    since: float | None = None,
    since_by_arm: dict[str, float] | None = None,
    is_correct=lambda rec: bool(rec.get("reward")),
) -> str:
    """The expandable chain per question.

    ``arms`` maps the arm directory ("control", "treatment") to its display
    name; ``rollouts`` maps the same keys to that arm's finished rollouts by
    task id. Newest activity first, at most ``limit`` questions.

    ``since`` drops capture files last written before that timestamp.
    ``since_by_arm`` does the same per arm directory and wins over ``since``.
    Arm directories are reused across datasets, so a beaver board passes the
    start of each arm's beaver run and leaves an older bird capture out.
    """
    by_index: dict[int, dict[str, Any]] = {}
    pending: dict[int, list[tuple[str, Path]]] = {}
    done_by_arm = {
        arm: {r.get("_ng_task_index"): r for r in (rollouts.get(arm) or {}).values()}
        for arm in arms
    }
    for arm in arms:
        folder = run_dir / arm / "model_call_capture"
        if not folder.is_dir():
            continue
        for path in folder.glob("*.capture.jsonl"):
            idx = _index(path)
            if idx is None:
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            cutoff = since
            if since_by_arm is not None and arm in since_by_arm:
                cutoff = since_by_arm[arm]
            if cutoff is not None and mtime < cutoff:
                continue
            pending.setdefault(idx, []).append((arm, path))
            entry = by_index.setdefault(idx, {"arms": {}, "latest": 0.0, "records": {}})
            entry["latest"] = max(entry["latest"], mtime)

    if not by_index:
        return ""
    now = time.time()
    ordered = sorted(by_index.items(), key=lambda kv: -kv[1]["latest"])[:limit]
    # The page only shows ``limit`` questions, so only those captures are read.
    for idx, entry in ordered:
        for arm, path in pending.get(idx, []):
            calls = read_capture(path)
            entry["arms"].setdefault(arm, []).extend(calls)
            record = done_by_arm.get(arm, {}).get(idx)
            entry["records"][arm] = record
            if record:
                entry["task"] = record.get("task_id")
                entry["question"] = record.get("question")
                entry["difficulty"] = record.get("difficulty")
            elif calls and not entry.get("question"):
                entry["question"] = _first_question(calls)
    blocks = []
    for idx, entry in ordered:
        arm_html, status = [], []
        for arm, label in arms.items():
            calls = sorted(entry["arms"].get(arm, []), key=lambda c: float(c.get("started_at") or 0))
            record = (entry.get("records") or {}).get(arm)
            running = record is None and bool(calls) and now - entry["latest"] < 600
            arm_html.append(_arm_html(label, calls, f"q{idx}:{arm}", running))
            if record is not None:
                ok = is_correct(record)
                status.append(f'{_e(label.split(" · ")[0])}: <b>{"correct" if ok else "wrong"}</b>')
            elif calls:
                status.append(f'{_e(label.split(" · ")[0])}: <b>working…</b>' if running else "")
        records = [r for r in (entry.get("records") or {}).values() if r]
        treat = (entry.get("records") or {}).get("treatment")
        css = "qchain"
        if treat is not None:
            css += " ok" if is_correct(treat) else " bad"
        title = entry.get("task") or f"task #{idx}"
        question = " ".join((entry.get("question") or "").split())
        header = f'<div class="label">Question</div><pre>{_e(entry.get("question") or question)}</pre>'
        gold = next((r.get("gt_sql") for r in records if r.get("gt_sql")), "")
        if gold:
            header += f'<details><summary class="meta">gold SQL</summary><pre>{_e(gold)}</pre></details>'
        for arm, label in arms.items():
            record = (entry.get("records") or {}).get(arm)
            if record and record.get("extracted_sql"):
                verdict = "correct" if is_correct(record) else "wrong"
                header += (
                    f'<details><summary class="meta">{_e(label)} final SQL ({verdict})</summary>'
                    f'<pre>{_e(record["extracted_sql"])}</pre></details>'
                )
        blocks.append(
            f'<details class="{css}" data-id="q{idx}"><summary><code>{_e(title)}</code> '
            f'<span class="st">{" · ".join(s for s in status if s)}</span> '
            f'<span class="meta">{_e(question[:140])}{"…" if len(question) > 140 else ""}</span></summary>'
            f'<div class="chain">{header}{"".join(arm_html)}</div></details>'
        )
    return (
        f"{CSS}<h2>Live chain</h2>"
        '<p class="note">Every model call each arm made for a question, in order: what the model '
        "was shown, what it thought, said and called, and what the tool returned next. Open a "
        f"question to read it. Newest first, up to {limit} questions.</p>" + "".join(blocks)
    )
