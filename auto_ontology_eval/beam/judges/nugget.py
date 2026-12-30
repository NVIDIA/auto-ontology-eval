# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judges that score each rubric item with one call and average the items.

Mastra, Cognee, mem0 and Hindsight all judge this way and differ only in the
prompt, the model, how a reply is read and what a failed call scores. Each is
a :class:`NuggetJudge` with its upstream's choices, cited where they are made.
Every ability is the mean of its items' snapped scores, event ordering
included, as in all four harnesses.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from auto_ontology_eval.beam.endpoint import Ask, make_ask
from auto_ontology_eval.beam.run import _run_concurrently, load_answers, question_key
from auto_ontology_eval.beam.scoring import ability_means, mean, overall

from . import _cognee_prompt, _mastra_prompt, _mem0_prompt

logger = logging.getLogger(__name__)

#: Fills a prompt from ``(question, rubric item, response)``.
Fill = Callable[[str, str, str], str]

#: The fields of an answers row a verdict row repeats.
_KEPT = (
    "conversation_id",
    "ability",
    "question_index",
    "difficulty",
    "question",
    "response",
)


def snap(value: float) -> float:
    """The three levels every one of these judges uses: >=0.75 is 1, >=0.25 is 0.5."""
    if not math.isfinite(value):
        return 0.0
    if value >= 0.75:
        return 1.0
    return 0.5 if value >= 0.25 else 0.0


def _json_object(text: str) -> Any:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except ValueError:
        return None


# --- Mastra: observational-memory-beam @ 2e7b37e, src/judge/ -----------------

_JS_DOLLAR = re.compile(r"\$([$&`'])")
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)
_LOOSE_SCORE = re.compile(r'"score"\s*:\s*"?([0-9.]+)"?')


def _js_replace_first(text: str, pattern: str, replacement: str) -> str:
    """JavaScript's ``String.prototype.replace`` with a string pattern.

    First occurrence only, with ``$$``, ``$&``, ``$``` and ``$'`` in the
    replacement expanded, so an answer containing ``$`` is filled exactly as
    Mastra's judge saw it.
    """
    index = text.find(pattern)
    if index < 0:
        return text
    before, after = text[:index], text[index + len(pattern) :]
    expand = {"$": "$", "&": pattern, "`": before, "'": after}
    return before + _JS_DOLLAR.sub(lambda m: expand[m.group(1)], replacement) + after


def _mastra_fill(question: str, item: str, response: str) -> str:
    """``buildPrompt``: rubric item, then response, then question."""
    filled = _js_replace_first(_mastra_prompt.JUDGE, "<rubric_item>", item)
    filled = _js_replace_first(filled, "<llm_response>", response)
    return _js_replace_first(filled, "<question>", question)


def _js_number(raw: object) -> float:
    """JavaScript's ``Number(raw)``, for the values a judge reply holds."""
    if isinstance(raw, bool):
        return math.nan
    if isinstance(raw, (int, float)):
        return float(raw)
    stripped = ("" if raw is None else str(raw)).strip()
    if not stripped:
        return 0.0
    if "_" in stripped:
        return math.nan
    try:
        return float(stripped)
    except ValueError:
        return math.nan


def _mastra_read(text: str) -> tuple[float, str]:
    """``parseJudgeJson`` then ``toRubricScore``. An unreadable reply scores 0."""
    unfenced = _FENCE.sub("", text)
    parsed = _json_object(unfenced)
    if isinstance(parsed, dict):
        return snap(_js_number(parsed.get("score"))), str(parsed.get("reason") or "")
    loose = _LOOSE_SCORE.search(unfenced)
    return snap(_js_number(loose.group(1) if loose else 0)), text[:300]


# --- Cognee: cognee/eval_framework/beam/eval/metrics/beam_rubric.py ---------


def _cognee_fill(question: str, item: str, response: str) -> str:
    """Upstream fills ``str.format`` fields; the output block has literal braces."""
    return (
        _cognee_prompt.JUDGE.replace("<question>", question)
        .replace("<rubric_item>", item)
        .replace("<llm_response>", response)
    )


def _cognee_read(text: str) -> tuple[float, str] | None:
    parsed = _json_object(text)
    if not isinstance(parsed, dict) or "score" not in parsed:
        return None
    try:
        return snap(float(parsed["score"])), str(parsed.get("reason") or "")
    except (TypeError, ValueError):
        return None


# --- mem0: memory-benchmarks, benchmarks/beam/run.py ------------------------


def _mem0_fill(question: str, item: str, response: str) -> str:
    return (
        _mem0_prompt.JUDGE.replace("<question>", question)
        .replace("<llm_response>", response)
        .replace("<nugget>", item)
    )


def _mem0_read(text: str) -> tuple[float, str]:
    """``judge_single_nugget``: the JSON score, else "1.0" then "0.5" in the text."""
    parsed = _json_object(text)
    if isinstance(parsed, dict) and "score" in parsed:
        try:
            return snap(float(parsed["score"])), str(parsed.get("reason") or "")
        except (TypeError, ValueError):
            pass
    if "1.0" in text:
        return 1.0, text[:300]
    if "0.5" in text:
        return 0.5, text[:300]
    return 0.0, text[:300]


# --- Hindsight: agent-memory-benchmark @ f98e7c5, dataset/beam.py ------------

#: sha256 of ``src/memory_bench/dataset/beam.py`` at f98e7c5. The repository
#: carries no licence, so the file is read from a local checkout, never copied.
HINDSIGHT_SOURCE_SHA256 = (
    "de336e30fa01489b7b6c08e3b3e921cb32d9b44fc5d05344fb3dd891e1d2f3a7"
)
_HINDSIGHT_FIELDS = re.compile(r"(\{\{|\}\}|\{query\}|\{answer\}|\{rubric_item\})")


def hindsight_template(source: Path) -> str:
    """The f-string ``_rubric_item_score`` builds its prompt from, as written."""
    text = source.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != HINDSIGHT_SOURCE_SHA256:
        raise ValueError(f"{source} is not Hindsight's dataset/beam.py at f98e7c5")
    body = text[text.index("def _rubric_item_score") :]
    start = body.index('prompt = f"""') + len('prompt = f"""')
    return body[start : body.index('"""', start)]


def _hindsight_fill(template: str) -> Fill:
    def fill(question: str, item: str, response: str) -> str:
        """Render the f-string as Python would: the three fields, then ``{{ }}``."""
        values = {
            "{{": "{",
            "}}": "}",
            "{query}": question,
            "{answer}": response,
            "{rubric_item}": item,
        }
        return "".join(
            values.get(part, part) for part in _HINDSIGHT_FIELDS.split(template)
        )

    return fill


def _hindsight_read(text: str) -> tuple[float, str] | None:
    parsed = _json_object(_FENCE.sub("", text))
    if not isinstance(parsed, dict):
        return None
    try:
        return snap(float(parsed.get("score", 0))), str(parsed.get("reason") or "")
    except (TypeError, ValueError):
        return None


def _hindsight_rubric(row: dict[str, Any]) -> list[str]:
    """Event-ordering items without "should" are reframed, as ``score_result`` does."""
    rubric = [str(item) for item in row.get("rubric") or []]
    if row["ability"] != "event_ordering":
        return rubric
    return [
        item if "should" in item.lower() else f"LLM response should mention: {item}"
        for item in rubric
    ]


@dataclass(frozen=True)
class NuggetJudge:
    """One upstream's rubric-item judge, with the choices its harness makes."""

    #: Names the source and the revision a verdict came from.
    source: str
    model: str
    #: Returns ``(snapped score, reason)``, or ``None`` for a reply to ask again.
    read: Callable[[str], tuple[float, str] | None]
    #: Builds the prompt filler; given the local checkout for a judge whose
    #: prompt cannot be copied.
    fill: Callable[[Path | None], Fill]
    system: str | None = None
    temperature: float = 0.0
    max_tokens: int = 8192
    #: Tries for an unreadable reply before it scores 0.
    attempts: int = 1
    #: Whether a call that still fails after the transport retries scores 0,
    #: as in harnesses that catch it, or fails the question.
    failure_scores_zero: bool = True
    #: Judgings averaged into the score, as upstream averaged its own runs.
    rounds: int = 1
    rubric: Callable[[dict[str, Any]], list[str]] = lambda row: [
        str(item) for item in row.get("rubric") or []
    ]


def _vendored(fill: Fill) -> Callable[[Path | None], Fill]:
    return lambda _source: fill


def _from_checkout(source: Path | None) -> Fill:
    if source is None:
        raise ValueError(
            "the hindsight judge reads its prompt from a local copy of "
            "src/memory_bench/dataset/beam.py at f98e7c5; pass --source"
        )
    return _hindsight_fill(hindsight_template(source))


#: Every rubric-item judge, by the name ``--judge`` takes.
NUGGET_JUDGES: dict[str, NuggetJudge] = {
    # Model: ``google/gemini-3-flash-preview`` in Mastra's src/config.ts. A
    # failed call is not caught there, so it fails the question.
    "mastra": NuggetJudge(
        source="mastra@2e7b37e",
        model="gcp/google/gemini-3-flash-preview",
        read=_mastra_read,
        fill=_vendored(_mastra_fill),
        failure_scores_zero=False,
    ),
    # Model gpt-5; four runs averaged into the published 0.794.
    "cognee": NuggetJudge(
        source="cognee@97c4c87~1",
        model="azure/openai/gpt-5",
        read=_cognee_read,
        fill=_vendored(_cognee_fill),
        system=_cognee_prompt.SYSTEM,
        rounds=4,
    ),
    # Model gpt-5 on Azure with max_completion_tokens 4096, per mem0's
    # committed results.
    "mem0": NuggetJudge(
        source="mem0 memory-benchmarks",
        model="azure/openai/gpt-5",
        read=_mem0_read,
        fill=_vendored(_mem0_fill),
        system=_mem0_prompt.SYSTEM,
        max_tokens=4096,
    ),
    # Model: the file's default gemini-3.5-flash at temperature 0. Their
    # published records name gemini-2.5-flash-lite, which the gateway does not
    # serve. Gemini's JSON mode is not reproduced: an unreadable reply is
    # asked again, as their client retries.
    "hindsight": NuggetJudge(
        source="hindsight@f98e7c5",
        model="gcp/google/gemini-3.5-flash",
        read=_hindsight_read,
        fill=_from_checkout,
        attempts=3,
        rubric=_hindsight_rubric,
    ),
}


def _verdict(
    judge: NuggetJudge, ask: Ask, fill: Fill, row: dict[str, Any], item: str
) -> dict[str, Any]:
    prompt = fill(row["question"], item, row["response"])
    for _ in range(judge.attempts):
        try:
            reply = ask(prompt, system=judge.system)
        except Exception as exc:
            if not judge.failure_scores_zero:
                raise
            logger.warning("%s judge failed for %r: %s", judge.source, item[:60], exc)
            return {"nugget": item, "score": 0.0, "reason": f"ERROR: {exc}"}
        read = judge.read(reply)
        if read is not None:
            return {"nugget": item, "score": read[0], "reason": read[1]}
    return {"nugget": item, "score": 0.0, "reason": "ERROR: unreadable reply"}


def judge_with_nuggets(
    name: str,
    *,
    answers_dir: Path,
    out_dir: Path,
    scale: str,
    tag: str = "agent_r1",
    workers: int = 8,
    rounds: int | None = None,
    source: Path | None = None,
    rows: list[dict[str, Any]] | None = None,
    ask: Ask | None = None,
) -> dict[str, Any]:
    """Judge *tag*'s answers in *answers_dir* with the judge called *name*.

    Writes ``<out_dir>/<scale>/<tag>.jsonl`` per judging (``<tag>_j<n>.jsonl``
    when there are several) and ``<tag>_summary.json``, and returns the
    summary. *rows* and *ask* stand in for the answers file and the endpoint.
    """
    judge = NUGGET_JUDGES[name]
    fill = judge.fill(source)
    if rows is None:
        rows = load_answers(scale, tag, answers_dir)
    if ask is None:
        ask = make_ask(
            model=judge.model,
            temperature=judge.temperature,
            max_tokens=judge.max_tokens,
        )
    judged_by = {
        "judge": name,
        "judge_source": judge.source,
        "judge_model": judge.model,
    }

    def work(row: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        verdicts = [_verdict(judge, ask, fill, row, item) for item in judge.rubric(row)]
        return (
            {key: row.get(key) for key in _KEPT}
            | {
                "score": mean(v["score"] for v in verdicts) if verdicts else 0.0,
                "verdicts": verdicts,
            }
            | judged_by
            | {"seconds": round(time.monotonic() - started, 1)}
        )

    count = rounds or judge.rounds
    scale_dir = out_dir / scale
    judgings = []
    for n in range(1, count + 1):
        stem = tag if count == 1 else f"{tag}_j{n}"
        results, seconds = _run_concurrently(
            rows, work, out=scale_dir / f"{stem}.jsonl", workers=workers, verb="judged"
        )
        scored = [(r["conversation_id"], r["ability"], r["score"]) for r in results]
        judgings.append(
            {
                "overall": overall(scored),
                "overall_flat": mean(r["score"] for r in results),
                "abilities": ability_means(scored),
                "questions_scored": len(results),
                "failed_items": sum(
                    v["reason"].startswith("ERROR:")
                    for r in results
                    for v in r["verdicts"]
                ),
                "seconds": round(seconds, 1),
            }
        )
    overalls = [j["overall"] for j in judgings]
    summary = judged_by | {
        "answers": str(answers_dir / scale / f"{tag}_answers.jsonl"),
        "answers_read": len(rows),
        "question_keys": sorted(question_key(r) for r in rows),
        "rounds": count,
        "overall": mean(overalls),
        "overall_sd": statistics.stdev(overalls) if count > 1 else 0.0,
        "overall_flat": mean(j["overall_flat"] for j in judgings),
        "abilities": {
            ability: mean(j["abilities"][ability] for j in judgings)
            for ability in judgings[0]["abilities"]
        },
        "failed_items": sum(j["failed_items"] for j in judgings),
        "judgings": judgings,
    }
    scale_dir.mkdir(parents=True, exist_ok=True)
    (scale_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
