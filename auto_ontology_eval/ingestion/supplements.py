# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load a benchmark's evidence as Supplements before its semantic compile.

A Supplement is a free-text statement about the data that Auto Ontology's
compile digests into the semantic layer (``frontend.prompts``, written by the
frontend's Supplements page). Here the statements are the evidence items of
every question asked of the database, pooled and deduplicated, so the compile
sees all of them and each question has to find its own among the rest.

On for the datasets in :data:`EVIDENCE_SUPPLEMENT_DATASETS`; set
``SUPPLEMENTS_FROM_EVIDENCE=false`` to compile without them. An Auto Ontology
without the Supplement digest leaves the rows unread.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable

import psycopg

from auto_ontology.infra.postgres import (
    FRONTEND_SCHEMA,
    get_postgres_connection_string,
)

from auto_ontology_eval.paths import DATASETS_DIR, REPO_ROOT

logger = logging.getLogger(__name__)

#: Datasets whose evidence is loaded as Supplements. BEAVER's evidence is its
#: domain knowledge, written as statements about the warehouse.
EVIDENCE_SUPPLEMENT_DATASETS = frozenset({"beaverbench"})

SUPPLEMENTS_FROM_EVIDENCE_ENV = "SUPPLEMENTS_FROM_EVIDENCE"


def enabled() -> bool:
    value = os.environ.get(SUPPLEMENTS_FROM_EVIDENCE_ENV, "true")
    return value.strip().lower() not in ("false", "0", "no", "off")


def evidence_items(benchmark_name: str, database_name: str) -> list[str]:
    """The distinct evidence items of *benchmark_name*'s questions on *database_name*.

    A question's items are its ``domain_knowledge`` list when the seed kept
    it, otherwise the lines of its ``evidence``. Items differing only in case
    or spacing count once; the first spelling is kept.
    """
    path = REPO_ROOT / DATASETS_DIR / benchmark_name / "evaluation.json"
    if not path.exists():
        return []
    items: dict[str, str] = {}
    for question in json.loads(path.read_text()):
        if question.get("db_id") != database_name:
            continue
        listed = question.get("domain_knowledge")
        texts = (
            listed
            if isinstance(listed, list)
            else (question.get("evidence") or "").splitlines()
        )
        for text in texts:
            text = str(text).strip()
            if text:
                items.setdefault(" ".join(text.split()).lower(), text)
    return list(items.values())


def load_supplements(texts: Iterable[str]) -> int:
    """Add each of *texts* not already a Supplement; returns how many were added.

    Creates ``frontend.prompts`` as the frontend defines it when a deployment
    without the frontend has none.
    """
    texts = list(texts)
    if not texts:
        return 0
    table = f"{FRONTEND_SCHEMA}.prompts"
    with psycopg.connect(get_postgres_connection_string()) as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {FRONTEND_SCHEMA}")
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ("
            "id uuid PRIMARY KEY, "
            "content text NOT NULL DEFAULT '', "
            "digests jsonb NOT NULL DEFAULT '{}'::jsonb)"
        )
        existing = {row[0] for row in conn.execute(f"SELECT content FROM {table}")}
        added = [text for text in texts if text not in existing]
        for text in added:
            conn.execute(
                f"INSERT INTO {table} (id, content) VALUES (gen_random_uuid(), %s)",
                (text,),
            )
        conn.commit()
    return len(added)


def load_evidence_supplements(database_name: str, benchmarks: Iterable[str]) -> int:
    """Load the evidence of *benchmarks* on *database_name* as Supplements, when on."""
    chosen = sorted(set(benchmarks) & EVIDENCE_SUPPLEMENT_DATASETS)
    if not chosen or not enabled():
        return 0
    texts = [
        text
        for benchmark in chosen
        for text in evidence_items(benchmark, database_name)
    ]
    added = load_supplements(texts)
    logger.info(
        "Supplements from %s evidence on %s: %d item(s), %d added",
        ", ".join(chosen),
        database_name,
        len(texts),
        added,
    )
    return added
