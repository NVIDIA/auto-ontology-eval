# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive control. Only the ADK schema, questions and public feedback reach the model."""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

from auto_ontology_eval.gym.exec_match import extract_sql

from .session import AdapterSession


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

        response = await model.post(
            "chat/completions",
            json={
                "model": os.environ["GYM_MODEL"],
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": "\n\n".join(context)},
                ],
            },
        )
        response.raise_for_status()
        text = (response.json()["choices"][0]["message"]["content"] or "").strip()
        if asks_left and text.startswith("ASK:") and text[4:].strip():
            return "ask_user", text[4:].strip()
        # As in Gym, missing SQL is a missed prediction, not a service error.
        return "submit_sql", extract_sql(text) or ""
