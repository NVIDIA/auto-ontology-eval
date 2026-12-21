#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attribute a Gym run's tokens to the prompt that spent them.

The board says a run cost 41k tokens per question; it does not say which of the
agent's calls that was. This groups every captured model call by the prompt that
issued it, so the expensive ones are named rather than inferred.

Input size is ``total_tokens - completion_tokens``, not the reported
``prompt_tokens``: the inference-api gateway double-counts cache writes on
Claude responses, which is the same correction
:func:`auto_ontology_eval.gym.model_routing._input_tokens` makes. Using the
reported figure instead inflates the total by roughly 40%.

Usage::

    scripts/profile_gym_tokens.py --rollouts runs/<dir>/treatment/bird.jsonl
    scripts/profile_gym_tokens.py --rollouts runs/<dir>/treatment/bird.jsonl --sections
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

#: Volatile preamble that would otherwise make one prompt look like N prompts.
#: The construction prompt opens with the wall clock, so every call signs
#: differently and the single biggest consumer hides as 25 rows of one call.
_VOLATILE = (
    re.compile(r"Today's date is:.*?\}\s*\.?", re.S),
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}\S*"),
    re.compile(r"\b\d{2}:\d{2}:\d{2}\b"),
)

#: Splits a prompt into the ``## Heading`` blocks the renderers emit, so a
#: section can be sized without naming it in advance.
_HEADING = re.compile(r"^#{1,4}\s+(.+?)\s*$", re.M)

#: Where each prompt is built, so a number on the board points at the code that
#: produced it. Keyed by the opening words of the prompt's longest system
#: message, which is what :func:`_label` reports. Paths are relative to the
#: Auto Ontology package; a renamed prompt shows up as ``?`` rather than a wrong
#: location, because the key stops matching.
PROMPT_SOURCES: dict[str, tuple[str, str]] = {
    "You are an expert SQL query builder": (
        "retrieval/text_to_sql/prompts.py",
        "create_sql_from_candidates_prompt()",
    ),
    "You refine evidence before SQL generation": (
        "retrieval/text_to_sql/agents/evidence_refinement.py",
        "_SYSTEM_PROMPT",
    ),
    "You prepare a question for a data agent": (
        "retrieval/text_to_sql/agents/question_intent.py",
        "create_question_intent_prompt()",
    ),
    "You are a SQL validation expert": (
        "retrieval/text_to_sql/prompts.py",
        "INTENT_VALIDATION_SYSTEM_PROMPT",
    ),
    "Ground field references before value correction": (
        "retrieval/text_to_sql/agents/evidence_refinement.py",
        "_GROUNDING_SYSTEM_PROMPT",
    ),
    "You rewrite conversational user requests": (
        "retrieval/entity_coverage/prompts.py",
        "create_question_extraction_prompt()",
    ),
    "You validate every database value": (
        "retrieval/text_to_sql/agents/sql_value_validation.py",
        "_SYSTEM_PROMPT",
    ),
    # The deep agent's tool loop. Its system messages are merged into one that
    # opens with ROLE_PROMPT, so that is the label the board sees.
    "You are writing one SQL query to answer a database question": (
        "retrieval/text_to_sql/sql_agent/deep.py",
        "run_deep_sql_agent() loop",
    ),
    "You write one SQL query answering": (
        "retrieval/text_to_sql/sql_agent/deep.py",
        "protocol_prompt()",
    ),
    "You are identifying the primary column attribute": (
        "retrieval/text_to_sql/agents/candidates_preparation.py",
        "CandidatePreparationAgent._identify_anchor()",
    ),
}


def source_of(label: str) -> tuple[str, str]:
    """The file and function that builds the prompt *label* names."""
    for prefix, where in PROMPT_SOURCES.items():
        if label.startswith(prefix):
            return where
    return ("?", "?")


def _text(message: Any) -> str:
    """One message's text, whichever shape the Responses API used for it."""
    if isinstance(message, str):
        return message
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return ""


def _messages(request: dict[str, Any]) -> list[Any]:
    value = request.get("messages") or request.get("input") or []
    return value if isinstance(value, list) else []


def _label(request: dict[str, Any], width: int) -> str:
    """A stable name for the prompt, taken from its system message.

    The system message is the only part that is the same call to call. Labelling
    by position instead buries the two biggest consumers: the construction
    prompt leads with a bare timestamp, and its user message leads with the
    question, so each of its calls would sign differently and the run's largest
    single cost would scatter into one row per question.
    """
    messages = _messages(request)
    system = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
    # Longest, not first: the construction prompt opens with a 78-character date
    # line that the volatile patterns empty out, so taking the first system
    # message files the run's largest consumer under a blank label.
    candidates = sorted(system or messages, key=lambda m: -len(_text(m)))
    text = _text(candidates[0]) if candidates else ""
    for pattern in _VOLATILE:
        text = pattern.sub(" ", text)
    return " ".join(text.split())[:width] or "(no system message)"


def _input_tokens(stats: dict[str, Any]) -> int:
    """Prompt size, corrected for the gateway's cache double-count."""
    total, completion = stats.get("total_tokens"), stats.get("completion_tokens")
    if total is not None and completion is not None:
        return int(total) - int(completion)
    return int(stats.get("prompt_tokens") or 0)


def profile(path: Path, width: int) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "input": 0, "output": 0, "sizes": [], "ms": 0.0}
    )
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            capture = {
                call["model_call_id"]: call
                for call in (record.get("ng_model_call_capture") or {}).get("calls", [])
            }
            for call in (record.get("ng_trajectory") or {}).get("model_calls", []):
                captured = capture.get(call["model_call_id"], {})
                # The policy model answers nothing in this arm -- its output is
                # discarded and its call is capped at 16 tokens -- so counting
                # it would credit the agent with a prompt it never sent.
                if (captured.get("model_ref") or {}).get("name") == "policy_model":
                    continue
                stats = call.get("token_stats") or {}
                group = groups[_label(call.get("request") or {}, width)]
                size = _input_tokens(stats)
                group["calls"] += 1
                group["input"] += size
                group["output"] += int(stats.get("completion_tokens") or 0)
                group["sizes"].append(size)
                group["ms"] += float(call.get("duration_ms") or 0)
    return groups


def _sections(
    path: Path, target: str, width: int
) -> tuple[int, dict[str, dict[str, int]]]:
    """Size every ``## Heading`` block inside one prompt, summed over its calls.

    Characters rather than tokens: the gateway bills the prompt as a whole, so
    the only honest per-section figure is its share of the text. Roughly four
    characters to the token holds well enough to rank them.
    """
    bodies: list[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            for call in (record.get("ng_trajectory") or {}).get("model_calls", []):
                request = call.get("request") or {}
                if _label(request, width) != target:
                    continue
                bodies.append("\n".join(_text(m) for m in _messages(request)))

    out: dict[str, dict[str, int]] = {}
    for body in bodies:
        marks = [(m.start(), m.group(1)) for m in _HEADING.finditer(body)]
        if not marks:
            continue
        preamble = marks[0][0]
        if preamble:
            bucket = out.setdefault(
                "(before the first heading)", {"hits": 0, "chars": 0}
            )
            bucket["hits"] += 1
            bucket["chars"] += preamble
        for index, (start, name) in enumerate(marks):
            end = marks[index + 1][0] if index + 1 < len(marks) else len(body)
            bucket = out.setdefault(name[:60], {"hits": 0, "chars": 0})
            bucket["hits"] += 1
            bucket["chars"] += end - start
    return sum(len(b) for b in bodies), out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--width", type=int, default=64, help="Label width.")
    parser.add_argument(
        "--sections",
        action="store_true",
        help="Also size the named sections inside the largest prompt.",
    )
    args = parser.parse_args()

    groups = profile(args.rollouts, args.width)
    if not groups:
        print("no captured model calls in that file")
        return 1

    total_in = sum(g["input"] for g in groups.values())
    total_calls = sum(g["calls"] for g in groups.values())

    print(f"{args.rollouts}   {total_calls} agent calls   {total_in:,} input tokens\n")
    header = (
        f"{'share':>7}{'calls':>7}{'input tokens':>14}"
        f"{'mean':>9}{'max':>9}{'out':>8}{'sec':>7}  where it is built"
    )
    print(header)
    print("-" * len(header))
    for label, group in sorted(groups.items(), key=lambda kv: -kv[1]["input"]):
        path, function = source_of(label)
        print(
            f"{group['input'] / total_in:6.1%}"
            f"{group['calls']:7d}"
            f"{group['input']:14,d}"
            f"{statistics.mean(group['sizes']):9,.0f}"
            f"{max(group['sizes']):9,d}"
            f"{group['output']:8,d}"
            f"{group['ms'] / 1000:7.0f}"
            f"  {path}  {function}"
        )

    if args.sections:
        target = max(groups.items(), key=lambda kv: kv[1]["input"])[0]
        chars, sections = _sections(args.rollouts, target, args.width)
        print(f"\nInside the biggest prompt — {target}")
        print(f"{chars:,} characters over {groups[target]['calls']} calls\n")
        print(f"{'share':>7}{'calls':>7}{'chars':>12}{'mean':>9}  section")
        for name, bucket in sorted(sections.items(), key=lambda kv: -kv[1]["chars"]):
            print(
                f"{bucket['chars'] / chars:6.1%}"
                f"{bucket['hits']:7d}"
                f"{bucket['chars']:12,d}"
                f"{bucket['chars'] // max(bucket['hits'], 1):9,d}"
                f"  {name}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
