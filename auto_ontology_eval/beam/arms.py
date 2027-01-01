# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BEAM answer configurations, independent of reader and judge."""

from __future__ import annotations

from inspect import signature
from typing import Any

FULL_CONTEXT = "full-context"
TURNS_ONLY = "turns-only"
AO_HYBRID = "ao-hybrid"
BEAM_ARMS = (FULL_CONTEXT, TURNS_ONLY, AO_HYBRID)
DIRECT_SEARCH = {"top_k": 5, "widen": 0}


def require_empty_graph(connection: Any) -> None:
    """Reject even unreferenced notes or stale vectors in a control catalog."""
    from sqlalchemy import inspect, select, table
    from auto_ontology.vdb import (
        CONVERSATION_SEMANTIC_VDB_COLLECTION,
        ONE_HOP_PATH_VDB_COLLECTION,
        VDB_SCHEMA,
    )

    tables = [
        table(name)
        for name in ("conversation_node", "conversation_edge", "conversation_digest")
    ]
    # pgvector collections are created lazily. Missing catalog tables, on the
    # other hand, are a migration error and must not count as empty.
    for name in (CONVERSATION_SEMANTIC_VDB_COLLECTION, ONE_HOP_PATH_VDB_COLLECTION):
        if inspect(connection).has_table(name, schema=VDB_SCHEMA):
            tables.append(table(name, schema=VDB_SCHEMA))
    for relation in tables:
        if connection.scalar(select(1).select_from(relation).limit(1)):
            raise RuntimeError(
                f"turns-only found data in {relation.name}; use a fresh, dedicated catalog"
            )


def require_turns_only() -> None:
    """Use AO's native graphless fallback, without replacing process-wide tools.

    At the pinned revision search_semantic unions the direct hits with turns
    cited by matched nodes. With no nodes, edges or digests the direct route
    is the entire result and the briefing tools have no notes to expose.
    """
    from auto_ontology.dal.session import get_engine
    from auto_ontology.retrieval.text_to_sql.react.conversation import search_semantic

    params = signature(search_semantic).parameters
    for key, expected in {**DIRECT_SEARCH, "hybrid": True}.items():
        if params[key].default != expected:
            raise RuntimeError(f"AO changed the turns-only search default for {key}")
    with get_engine().connect() as connection:
        require_empty_graph(connection)
