# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OmniMemEval's BEAM judge, run from a local checkout of OmniMemEval.

Scoring is their own ``process_response`` from ``scripts/beam/beam_eval.py``:
the rubric-item prompt snapped to 0 / 0.5 / 1, and for event ordering their
position prompt scored as normalized tau-b x coverage. That is code rather
than a prompt, so it is imported from the checkout instead of reproduced.

Their judge is ``gpt-4o-mini-2024-07-18``; the gateway serves only the undated
``gpt-4o-mini``. Their reader is gpt-4.1-mini, so a run judged here is only
comparable to their table when it was answered by gpt-4.1-mini too. Their
overall is the mean over questions; the mean over abilities is reported beside
it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from auto_ontology_eval.beam.run import load_answers, question_key
from auto_ontology_eval.beam.scoring import ability_means, mean, overall

logger = logging.getLogger(__name__)

#: The OmniMemEval revision these scores were checked against.
OMNIMEM_SOURCE = "omnimemeval@0b1ea8d"
OMNIMEM_JUDGE_MODEL = "azure/openai/gpt-4o-mini"


def _process_response(source: Path) -> Any:
    scripts = source / "scripts"
    if not (scripts / "beam" / "beam_eval.py").is_file():
        raise ValueError(f"{source} is not an OmniMemEval checkout")
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from beam.beam_eval import process_response

    return process_response


def _client() -> Any:
    from auto_ontology.utils.model_config import resolve
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        api_key=resolve("REASONING", "API_KEY"),
        base_url=resolve("REASONING", "ENDPOINT"),
        max_retries=6,
    )


async def _judge_all(
    rows: list[dict[str, Any]],
    *,
    scale: str,
    out: Path,
    workers: int,
    process_response: Any,
    client: Any,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(workers)
    results: list[dict[str, Any]] = []
    started = time.monotonic()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)

    async def one(row: dict[str, Any]) -> None:
        rubric = row["rubric"]
        record = {
            "question": row["question"],
            "answer": row["response"],
            "rubric": rubric if isinstance(rubric, list) else json.loads(rubric),
            "dimension": row["ability"],
            "scale": scale,
            "difficulty": row.get("difficulty", ""),
        }
        try:
            judged = await process_response(
                record, client, OMNIMEM_JUDGE_MODEL, 1, semaphore
            )
        except Exception as exc:  # noqa: BLE001 - counted, and the summary says so
            logger.warning("omnimem judge failed for %s: %s", question_key(row), exc)
            return
        result = {
            key: row.get(key)
            for key in (
                "conversation_id",
                "ability",
                "question_index",
                "difficulty",
                "question",
                "response",
            )
        } | {
            "score": judged["nugget_score"],
            "scoring_method": judged.get("scoring_method"),
            "details": judged.get("rubric_item_scores") or judged.get("run_reasons"),
            "judge": "omnimem",
            "judge_source": OMNIMEM_SOURCE,
            "judge_model": OMNIMEM_JUDGE_MODEL,
        }
        results.append(result)
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
        if len(results) % 20 == 0:
            logger.info(
                "  %d/%d judged (%.0fs elapsed)",
                len(results),
                len(rows),
                time.monotonic() - started,
            )

    await asyncio.gather(*(one(row) for row in rows))
    return results


def judge_with_omnimem(
    *,
    answers_dir: Path,
    out_dir: Path,
    scale: str,
    source: Path,
    tag: str = "agent_r1",
    workers: int = 8,
    rows: list[dict[str, Any]] | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Judge *tag*'s answers in *answers_dir* with OmniMemEval's judge.

    *source* is the OmniMemEval checkout. Writes ``<out_dir>/<scale>/<tag>.jsonl``
    and ``<tag>_summary.json``, and returns the summary. A question whose
    judging fails is left out and counted in ``questions_failed``.
    """
    process_response = _process_response(source)
    if rows is None:
        rows = load_answers(scale, tag, answers_dir)
    started = time.monotonic()
    out = out_dir / scale / f"{tag}.jsonl"
    results = asyncio.run(
        _judge_all(
            rows,
            scale=scale,
            out=out,
            workers=workers,
            process_response=process_response,
            client=client or _client(),
        )
    )
    scored = [(r["conversation_id"], r["ability"], r["score"]) for r in results]
    summary = {
        "judge": "omnimem",
        "judge_source": OMNIMEM_SOURCE,
        "judge_model": OMNIMEM_JUDGE_MODEL,
        "answers": str(answers_dir / scale / f"{tag}_answers.jsonl"),
        "answers_read": len(rows),
        "questions_scored": len(results),
        "questions_failed": len(rows) - len(results),
        "overall_question_mean": mean(score for *_, score in scored) if scored else 0.0,
        "overall": overall(scored),
        "abilities": ability_means(scored),
        "seconds": round(time.monotonic() - started, 1),
    }
    (out.parent / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
