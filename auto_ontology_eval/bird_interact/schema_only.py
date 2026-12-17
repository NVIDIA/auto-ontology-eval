# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive control. Only the ADK schema, questions and public feedback reach the model."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass

import httpx

from auto_ontology_eval.gym.exec_match import extract_sql

from .session import AdapterSession

logger = logging.getLogger(__name__)

# Attempts per model call and the first backoff (4 attempts, exponential backoff).
# Gym retries the control's calls too; without this a rate limit would fail
# schema-only tasks that the Auto Ontology arm, which retries, still runs.
ATTEMPTS = 4
_BACKOFF_SECONDS = 2.0

# "ASK: …", tolerating case and markdown emphasis ("**Ask:** …"). The question
# ends at a code block, so a reply that also drafts SQL asks only the question.
_ASK = re.compile(
    r"\A[\s*_#>]*ask\s*[*_]*\s*:\s*[*_]*\s*(.+?)\s*(?:```|\Z)", re.I | re.S
)


def _transient(exc: Exception) -> bool:
    """A failure another attempt can fix: no answer, a rate limit or a server error."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


async def _complete(model: httpx.AsyncClient, payload: dict) -> str:
    """The reply's text, retrying transient failures with exponential backoff."""
    delay = _BACKOFF_SECONDS
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = await model.post("chat/completions", json=payload)
            response.raise_for_status()
            return (response.json()["choices"][0]["message"]["content"] or "").strip()
        except httpx.HTTPError as exc:
            if not _transient(exc) or attempt == ATTEMPTS:
                raise
            logger.warning(
                "schema-only model error (attempt %d/%d), retrying in %.0fs: %s",
                attempt,
                ATTEMPTS,
                delay,
                exc,
            )
            await asyncio.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def parse_ask(text: str) -> str | None:
    """The clarifying question in a reply, or None when the reply is not one."""
    match = _ASK.match(text)
    if match is None:
        return None
    question = match.group(1).strip().strip("*_").strip()
    return question or None


def client() -> httpx.AsyncClient:
    """Use the same OpenAI-compatible endpoint and key as the Gym control."""
    if not os.environ.get("GYM_MODEL") or not os.environ.get("DEFAULT_MODELS_API_KEY"):
        raise ValueError("Schema only requires GYM_MODEL and DEFAULT_MODELS_API_KEY")
    return httpx.AsyncClient(
        base_url=os.getenv("GYM_MODEL_URL", "https://inference-api.nvidia.com/v1"),
        headers={"Authorization": f"Bearer {os.environ['DEFAULT_MODELS_API_KEY']}"},
        timeout=300,
    )


@dataclass
class SchemaOnly:
    schema: str
    question: str
    follow_up: str = ""

    async def decide(
        self,
        model: httpx.AsyncClient,
        sess: AdapterSession,
        asks_left: int,
        error: str | None,
    ) -> tuple[str, str]:
        """Return a question or a SQL prediction. The adapter owns all actions and grading."""
        instructions = (
            "Answer the question with one read-only PostgreSQL query in a ```sql block. "
            "Return exactly the requested columns. You cannot inspect data or run queries."
        )
        if sess.budget:
            instructions += (
                f" You have {sess.budget.remaining:g} bird-coins left. "
                "A clarification costs 2 and a submission costs 3."
            )
        if asks_left:
            instructions += (
                f" You may ask up to {asks_left} more clarifying questions. "
                "If needed, reply with ASK: followed by one question instead of SQL."
            )
        context = [self.schema, f"Question: {self.question}"]
        for exchange in sess.dialogue_history:
            context.append(f"{exchange['role']}: {exchange['content']}")
        # Never serialize task data or grader responses into the prompt.
        for entry in sess.tool_trajectory:
            if entry["tool"] == "submit_sql":
                status = (
                    "Accepted" if entry["output"].get("phase_completed") else "Rejected"
                )
                context.append(f"{status} SQL: {entry['input']['sql']}")
        if self.follow_up:
            context.append(f"Follow-up: {self.follow_up}")
        if error:
            context.append(f"Execution error: {error}")

        text = await _complete(
            model,
            {
                "model": os.environ["GYM_MODEL"],
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": "\n\n".join(context)},
                ],
            },
        )
        question = parse_ask(text) if asks_left else None
        if question:
            return "ask_user", question
        # As in Gym, missing SQL is a missed prediction, not a service error.
        return "submit_sql", extract_sql(text) or ""
