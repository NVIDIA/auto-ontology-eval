# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stamp table/column metadata onto the Postgres catalog.

This module reads ``<database_name>/metadata.json`` and writes descriptions and
sample values onto the ``Table`` and ``Column`` rows that the tabular ingest
pipeline created in Postgres. It is intentionally a small, dev-tools-only helper
and is meant to be invoked at the end of an ingest run.

JSON shape (per table)::

    {
        "<table_name>": {
            "description": "...",
            "columns": [
                {
                    "name": "...",
                    "description": "...",
                    "value_examples": ["...", ...] | null,
                    ...
                },
                ...
            ]
        },
        ...
    }

Both files live beside their database: ``datasets/<dataset>/dev/<database_name>/``
for a multi-database dataset such as BIRD, or ``datasets/<database_name>/`` for a
standalone one. See :func:`metadata_json_path` and
:func:`custom_analyses_json_path`.

Custom analyses (optional, ``custom_analyses.json``)::

    [
        {
            "name": "...",
            "description": "...",
            "sql": "SELECT ..."
        },
        ...
    ]

Both files above describe the *downloaded* dataset. Our own analyses and our
corrections to its annotations live in ``inputs/annotations/<dataset>/`` instead, since
``datasets/bird/`` is downloaded and replaced wholesale and cannot hold anything
that has to survive::

    inputs/annotations/<dataset>/custom_analyses/<database_name>.json
    inputs/annotations/<dataset>/metadata/<database_name>.json   # metadata.json shape
    inputs/annotations/<dataset>/semantic_descriptions.csv   # one export, every database

Nothing has to be configured to use them: all three are found by that layout and
take precedence over the dataset's own copies. Each is picked up by the stage that
can use it. The analyses go in during ingest, which is where analyses always come
from (see :func:`custom_analyses_json_path`), and so do the metadata corrections,
laid over the dataset's ``metadata.json`` (see :func:`merge_metadata`). The
descriptions have to wait for the
semantic compile, since half of them belong to ColumnAttribute nodes that do not
exist until it runs, so the compile applies them automatically::

    python -m ontology_sql_eval.ingestion.ingest --benchmark-name bird
    python -m ontology_sql_eval.ingestion.semantic --benchmark-name bird

Re-run the semantic command after editing the saved set to push the edit into
the catalog and vector store; the compile itself only revisits tables that have
no ``Term``, so a second pass is cheap. The export's header is::

    database,schema,table,column,column_description,column_attribute,
    column_attribute_description,term,term_description,term_synonyms

Only the column and attribute description fields are read; the rest identify the
row. See :func:`apply_saved_descriptions`.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ontology_sql_eval.paths import ANNOTATIONS_DIR as ANNOTATIONS_SUBDIR
from ontology_sql_eval.paths import DATASETS_DIR, REPO_ROOT

if TYPE_CHECKING:
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

DEFAULT_DIR = REPO_ROOT / DATASETS_DIR
ANNOTATIONS_DIR = REPO_ROOT / ANNOTATIONS_SUBDIR

# Rows per catalog UPDATE. Each row binds up to four parameters, and Postgres
# refuses a statement with more than 65,535; a BigQuery database such as bls
# has over 16,000 columns.
METADATA_BATCH_ROWS = 5000


def _batches(rows: list):
    size = METADATA_BATCH_ROWS
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _dataset_file_path(
    filename: str, database_name: str, benchmark_name: str | None = None
) -> Path | None:
    """Resolve a per-database data file, or ``None`` when no layout holds it.

    A standalone dataset is one database and keeps its files at the dataset root
    (``datasets/wideworldimporters/``); a multi-database dataset gives each
    database its own folder, either under a split (``datasets/bird/dev/card_games/``)
    or directly beneath the dataset (``datasets/fdabench/<database_name>/``). All
    three layouts are searched, the explicitly named benchmark first.

    When the caller does not name a benchmark, the per-database folder of every
    benchmark is searched as a last resort, so an ingest run that omits
    ``--benchmark-name`` still finds the file instead of silently skipping it.
    """
    candidates: list[Path] = []
    if benchmark_name:
        dev_root = DEFAULT_DIR / benchmark_name / "dev"
        if dev_root.is_dir():
            candidates.append(dev_root / database_name / filename)
        candidates.append(DEFAULT_DIR / benchmark_name / database_name / filename)
    candidates.append(DEFAULT_DIR / database_name / filename)
    if not benchmark_name:
        candidates.extend(sorted(DEFAULT_DIR.glob(f"*/dev/{database_name}/{filename}")))
        candidates.extend(sorted(DEFAULT_DIR.glob(f"*/{database_name}/{filename}")))

    for path in candidates:
        if path.is_file():
            return path
    return None


def metadata_json_path(
    database_name: str, benchmark_name: str | None = None
) -> Path | None:
    """Resolve ``metadata.json`` for *database_name*. See :func:`_dataset_file_path`."""
    return _dataset_file_path("metadata.json", database_name, benchmark_name)


def _repo_relative(value: str | Path) -> Path:
    """Resolve *value* against the repository root when it is not absolute.

    So one path works no matter which directory a run starts from.
    """
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def _annotations_file_path(
    relative: str, benchmark_name: str | None = None
) -> Path | None:
    """Resolve one of *our own* annotation files, or ``None`` when we have none.

    Ours live in ``inputs/annotations/<dataset>/`` rather than beside the database, because
    ``datasets/bird/`` is downloaded, gitignored and replaced wholesale, so nothing
    put inside it survives. When the caller does not name a benchmark — an ingest
    run without ``--benchmark-name`` — every annotations folder is searched, so
    the file is still found instead of being silently skipped.
    """
    if benchmark_name:
        candidates = [ANNOTATIONS_DIR / benchmark_name / relative]
    else:
        candidates = sorted(ANNOTATIONS_DIR.glob(f"*/{relative}"))

    for path in candidates:
        if path.is_file():
            return path
    return None


def custom_analyses_json_path(
    database_name: str, benchmark_name: str | None = None
) -> Path | None:
    """Resolve *database_name*'s custom analyses, or ``None`` when it has none.

    Ours win: ``inputs/annotations/<dataset>/custom_analyses/<database_name>.json``, one
    spec per database (see :func:`_annotations_file_path` for why they sit there).
    Without one, the database's own ``custom_analyses.json`` is used (see
    :func:`_dataset_file_path`), which is what a hand-maintained dataset has.
    """
    return _annotations_file_path(
        f"custom_analyses/{database_name}.json", benchmark_name
    ) or _dataset_file_path("custom_analyses.json", database_name, benchmark_name)


def metadata_overlay_json_path(
    database_name: str, benchmark_name: str | None = None
) -> Path | None:
    """Resolve our metadata corrections for *database_name*, or ``None``.

    ``inputs/annotations/<dataset>/metadata/<database_name>.json``, in the
    ``metadata.json`` shape; :func:`merge_metadata` lays it over the dataset's own.
    """
    return _annotations_file_path(f"metadata/{database_name}.json", benchmark_name)


def merge_metadata(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """*base* with *overlay*'s non-empty table and column fields laid over it.

    Columns are matched by name; a table or column only in *overlay* is added.
    """
    merged = {table: dict(meta) for table, meta in base.items()}
    for table, meta in overlay.items():
        target = merged.setdefault(table, {})
        if meta.get("description"):
            target["description"] = meta["description"]
        columns = {col["name"]: dict(col) for col in target.get("columns") or []}
        for col in meta.get("columns") or []:
            entry = columns.setdefault(col["name"], {"name": col["name"]})
            entry.update({key: value for key, value in col.items() if value})
        if columns:
            target["columns"] = list(columns.values())
    return merged


def resolve_metadata_column(
    table_name: str,
    column_name: str,
    catalog_columns: list[tuple[str, str]],
) -> tuple[str, str] | None:
    """Return the catalog's own table and column names for a metadata entry.

    The comparison is case-insensitive, because metadata names are folded to
    lowercase while a quoted Postgres identifier keeps its capitals. When the
    metadata names a table the catalog does not have, and the column name
    belongs to exactly one catalog table, that column is used. A metadata
    table that does exist is never redirected onto a different table.
    """
    return _CatalogNames(catalog_columns).column(table_name, column_name)


class _CatalogNames:
    """Case-folded lookups over one database's catalog ``(table, column)`` names.

    Built once per database: a BigQuery database can hold tens of thousands of
    columns, too many to scan the whole list for every metadata entry.
    """

    def __init__(self, catalog_columns: list[tuple[str, str]]) -> None:
        self._exact: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self._by_column: dict[str, list[tuple[str, str]]] = {}
        self._tables: dict[str, set[str]] = {}
        for table, column in catalog_columns:
            table_fold, column_fold = table.casefold(), column.casefold()
            self._exact.setdefault((table_fold, column_fold), []).append(
                (table, column)
            )
            self._by_column.setdefault(column_fold, []).append((table, column))
            self._tables.setdefault(table_fold, set()).add(table)

    def column(self, table_name: str, column_name: str) -> tuple[str, str] | None:
        """See :func:`resolve_metadata_column`."""
        table_fold = table_name.casefold()
        column_fold = column_name.casefold()
        exact = self._exact.get((table_fold, column_fold), [])
        if len(exact) == 1:
            return exact[0]
        if exact or table_fold in self._tables:
            return None
        by_column = self._by_column.get(column_fold, [])
        return by_column[0] if len(by_column) == 1 else None

    def table(self, table_name: str) -> str | None:
        matches = self._tables.get(table_name.casefold(), set())
        return next(iter(matches)) if len(matches) == 1 else None


def _catalog_columns(database_name: str) -> list[tuple[str, str]]:
    """``(table, column)`` names stored for *database_name*."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    rows = store().query_read(
        select(
            s.catalog_table.c.name.label("table_name"),
            s.catalog_column.c.name.label("column_name"),
        )
        .select_from(
            s.catalog_column.join(
                s.catalog_table,
                s.catalog_table.c.id == s.catalog_column.c.table_id,
            )
            .join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_database.c.name == database_name)
    )
    return [(row["table_name"], row["column_name"]) for row in rows]


def apply_metadata(database_name: str, benchmark_name: str | None = None) -> None:
    """Stamp table/column metadata onto the Postgres catalog.

    Reads ``datasets/<database_name>/metadata.json`` (or, for multi-DB
    benchmarks, ``datasets/<benchmark>/<database_name>/metadata.json``), keyed
    by table name, and updates:

    * ``Table.description``
    * ``Column.description``
    * ``Column.sample_values`` (from the JSON's ``value_examples`` field, when
      present and non-empty)

    Names are matched to the catalog case-insensitively. A column whose table
    name is absent from the catalog is still applied when that column name
    belongs to exactly one catalog table. Anything that still names no catalog
    column is logged and skipped. Properties for which the JSON has no value
    are left untouched.
    """
    from auto_ontology.dal.datasources import apply_metadata_batch
    from auto_ontology.utils.sample_values import dump_sample_values

    metadata_path = metadata_json_path(database_name, benchmark_name)
    overlay_path = metadata_overlay_json_path(database_name, benchmark_name)
    if metadata_path is None and overlay_path is None:
        logger.info(
            "No metadata.json for %r under %s — skipping enrichment.",
            database_name,
            DEFAULT_DIR,
        )
        return

    raw: dict[str, Any] = {}
    if metadata_path is not None:
        with metadata_path.open() as f:
            raw = json.load(f)
    if overlay_path is not None:
        with overlay_path.open() as f:
            raw = merge_metadata(raw, json.load(f))
        logger.info("Applying metadata corrections from %s", overlay_path)

    catalog = _CatalogNames(_catalog_columns(database_name))
    table_rows: list[dict[str, str]] = []
    column_rows: list[dict[str, str | None]] = []
    samples_count = 0
    skipped: list[str] = []
    for table_name, table_meta in raw.items():
        table_desc = table_meta.get("description")
        if table_desc:
            resolved_table = catalog.table(table_name)
            if resolved_table is None:
                skipped.append(table_name)
            else:
                table_rows.append(
                    {"table_name": resolved_table, "description": table_desc}
                )

        for col in table_meta.get("columns", []) or []:
            col_desc = col.get("description")
            value_examples = col.get("value_examples")
            # Values keep their JSON types (2 stays a number): readers render
            # them to text only when they build a prompt.
            sample_values: str | None = (
                dump_sample_values(value_examples)
                if isinstance(value_examples, list)
                else None
            )
            if not col_desc and sample_values is None:
                continue
            resolved = catalog.column(table_name, col["name"])
            if resolved is None:
                skipped.append(f"{table_name}.{col['name']}")
                continue
            resolved_table, resolved_column = resolved
            if sample_values is not None:
                samples_count += 1
            column_rows.append(
                {
                    "table_name": resolved_table,
                    "column_name": resolved_column,
                    "description": col_desc or None,
                    "sample_values": sample_values,
                }
            )

    for batch in _batches(table_rows):
        apply_metadata_batch(database_name, batch, [])
    for batch in _batches(column_rows):
        apply_metadata_batch(database_name, [], batch)

    logger.info(
        "Applied metadata: %d table description(s), %d column description(s), "
        "%d column sample_values from %s",
        len(table_rows),
        sum(1 for r in column_rows if r.get("description")),
        samples_count,
        metadata_path,
    )
    if skipped:
        logger.warning(
            "Skipped %d metadata name(s) with no catalog column in %s: %s",
            len(skipped),
            database_name,
            ", ".join(skipped),
        )


def add_custom_analyses(
    database_name: str,
    dialect: str,  # noqa: ARG001 — kept for call-site compatibility; Auto Ontology resolves
    # the dialect from the connector itself now.
    embed_params: "EmbedParams | None" = None,
    vdb: "PostgresVDB | None" = None,
    benchmark_name: str | None = None,
) -> None:
    """Ingest custom analyses for *database_name* into Postgres and the VDB.

    Reads the database's analyses — ours from ``inputs/annotations/<dataset>/`` when
    present, otherwise its own ``custom_analyses.json``; see
    :func:`custom_analyses_json_path`. For each
    ``{"name", "description", "sql"}`` entry it creates a ``CustomAnalysis``
    catalog row linked to its parsed ``Sql`` row via
    :func:`~auto_ontology.server.custom_analyses.service.create_custom_analysis` (the
    same write path the server's create-analysis endpoint uses).

    When *embed_params* and *vdb* are provided, the function then embeds
    each newly-ingested analysis (name + description + SQL) and **appends**
    the rows to the supplied vector store — so they live alongside the rows
    the main embed pipeline writes for ``Table`` and ``Column`` nodes. The
    append semantics mean the main pipeline must run *before* this function.

    Entries with no SQL, or whose SQL doesn't resolve to any known table, are
    skipped with a warning. An entry whose name or SQL already exists — e.g.
    re-running ingest without resetting the store first — is treated as
    already-ingested and skipped without a warning, so the script stays
    re-runnable. Must be called *after* schema ingestion so the parser can
    resolve table/column references.
    """
    from auto_ontology.dal.custom_analyses import embed_custom_analyses
    from auto_ontology.server.custom_analyses.service import (
        CustomAnalysisNameConflict,
        CustomAnalysisSqlConflict,
        CustomAnalysisSqlError,
        create_custom_analysis,
    )

    analyses_path = custom_analyses_json_path(database_name, benchmark_name)
    if analyses_path is None:
        logger.info("No custom analyses for %s; skipping", database_name)
        return

    with analyses_path.open() as f:
        analyses = json.load(f)

    if not isinstance(analyses, list) or not analyses:
        logger.info("No custom analyses to ingest from %s.", analyses_path)
        return

    before = time.time()
    logger.info(
        "Starting to ingest %d custom analyses from %s.", len(analyses), analyses_path
    )

    # Idempotency is preserved and is now the service's job: it raises on a
    # duplicate name or a statement already attached to another analysis, so a
    # re-run reports "already present" instead of duplicating rows.
    # Defer embedding when the caller supplied a VDB, then scope every write to
    # the ID returned by create_custom_analysis. Passing analysis_id=None would
    # select every CustomAnalysis in the shared catalog and incorrectly tag
    # other databases' analyses with this database_name.
    defer_embedding = embed_params is not None and vdb is not None

    ingested = skipped = 0
    created_analysis_ids: list[str] = []
    for entry in analyses:
        name = entry.get("name", "")
        description = entry.get("description", "")
        sql = (entry.get("sql") or "").strip()
        if not sql:
            logger.warning("Skipping custom analysis %r — no SQL provided.", name)
            continue
        try:
            created = create_custom_analysis(
                name=name,
                description=description,
                sql=sql,
                embed=not defer_embedding,
            )
            created_analysis_ids.append(str(created["id"]))
            ingested += 1
        except (CustomAnalysisNameConflict, CustomAnalysisSqlConflict):
            skipped += 1
        except CustomAnalysisSqlError as exc:
            logger.warning(
                "Could not resolve any tables for custom analysis %r — skipping (%s).",
                name,
                exc,
            )

    if skipped:
        logger.info(
            "%d custom analysis/analyses already present — left alone.", skipped
        )

    logger.info(
        "Ingested %d/%d custom analyses in %.2fs.",
        ingested,
        len(analyses),
        time.time() - before,
    )

    if not created_analysis_ids:
        return

    if not defer_embedding:
        # Already embedded inline above, one at a time -- the slow path, taken
        # only when no explicit embedding destination was provided.
        logger.info("Custom analyses embedded inline: embed_params/vdb not provided.")
        return

    assert embed_params is not None and vdb is not None
    for analysis_id in created_analysis_ids:
        embed_custom_analyses(
            embed_params,
            vdb,
            analysis_id=analysis_id,
            database_name=database_name,
        )


# ---------------------------------------------------------------------------
# Writing a saved description set over a freshly compiled catalog
# ---------------------------------------------------------------------------
#
# BIRD ships its own column annotations, so a catalog built from a fresh download
# carries the original text. Replacing it with ours happens after the semantic
# layer is compiled — the ColumnAttribute nodes that hold the string retrieval
# embeds do not exist before then — which is why the semantic stage, not ingest,
# calls in here. See :func:`apply_saved_descriptions`.

# One row per (column, attribute), as exported by
# ``experiments/scripts/make_baseline_image_v2.py``.
SAVED_DESCRIPTION_FIELDS = (
    "database",
    "table",
    "column",
    "column_description",
    "column_attribute",
    "column_attribute_description",
)


def saved_descriptions_csv_path(
    database_name: str,
    benchmark_name: str | None = None,
    explicit: str | Path | None = None,
) -> Path | None:
    """Resolve the saved description set for *database_name*, or ``None``.

    Three sources, in order:

    1. *explicit*, for a caller that names the file itself;
    2. ``inputs/annotations/<dataset>/semantic_descriptions.csv``. This is the one that
       matters in practice: the corrections have to outlive ``datasets/bird/``,
       which is downloaded, ignored by git and replaced wholesale, so they are kept
       outside it — one export covering every database;
    3. ``semantic_descriptions.csv`` beside the database's own ``metadata.json``,
       for a dataset whose folder is hand-maintained rather than downloaded.

    ``None`` means no set was found, and every caller reads that as "leave the
    descriptions as they were ingested" rather than as an error. A relative
    *explicit* path resolves against the repository root, not the caller's cwd.
    """
    if explicit:
        path = _repo_relative(explicit)
        if not path.is_file():
            logger.warning("Saved description set %s does not exist", path)
        return path if path.is_file() else None

    return _annotations_file_path(
        "semantic_descriptions.csv", benchmark_name
    ) or _dataset_file_path("semantic_descriptions.csv", database_name, benchmark_name)


def _squash(text: str | None) -> str:
    """Collapse whitespace, so a reflowed line does not read as a real change."""
    return " ".join((text or "").split())


def _read_saved_descriptions(
    csv_path: Path, database_name: str
) -> dict[tuple[str, str], dict[str, str]]:
    """The saved rows for one database, keyed by ``(table, column)``."""
    saved: dict[tuple[str, str], dict[str, str]] = {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [f for f in SAVED_DESCRIPTION_FIELDS if f not in fields]
        if missing:
            raise ValueError(f"{csv_path} is missing column(s): {', '.join(missing)}")
        for row in reader:
            if (row.get("database") or "").strip() != database_name:
                continue
            table = (row.get("table") or "").strip()
            column = (row.get("column") or "").strip()
            if not table or not column:
                continue
            saved[(table, column)] = {
                "column_description": row.get("column_description") or "",
                "attribute_name": (row.get("column_attribute") or "").strip(),
                "attribute_description": row.get("column_attribute_description") or "",
            }
    return saved


def apply_saved_descriptions(
    database_name: str,
    benchmark_name: str | None = None,
    csv_path: str | Path | None = None,
    *,
    dry_run: bool = False,
) -> int:
    """Overwrite descriptions with a saved set, columns and attributes alike.

    Run this after the semantic layer is compiled: the ColumnAttribute rows it
    corrects do not exist before then. Both stores are updated, since a description
    the catalog holds and the vector index does not is invisible to retrieval:

    * ``Column.description`` goes through the same call the server makes when a
      description is edited in the UI, which also deletes and re-appends the
      column's and its parent table's rows in the data-objects collection.
    * ``ColumnAttribute.description`` — the string the semantic search embeds — is
      written for the attribute hanging off each column, and its row in the
      semantic collection is deleted and re-embedded. A second ``semantic`` run
      would not revisit it: the compile only visits tables that have no ``Term``.

    The saved attribute text is written verbatim rather than recomputed from the
    column description: the file is the record of what a measured baseline read,
    and recomputing would fold in whatever the fresh profile sampled, which is the
    drift this step exists to remove.

    Columns absent from the catalog, columns whose saved attribute text is empty, and
    columns carrying more than one attribute are counted and named in the log
    rather than guessed at. Returns the number of nodes written.
    """
    from auto_ontology.dal.attributes import (
        fetch_attr_column_contexts,
        find_column_attribute_by_column_id,
        update_column_attribute,
    )
    from auto_ontology.dal.datasources import (
        fetch_schema_ids_for_database,
        fetch_tables_and_columns_by_node_ids,
        fetch_tables_for_schema,
    )
    from auto_ontology.semantic.embed import build_semantic_embedder
    from auto_ontology.server.datasources.service import update_node_properties

    resolved = saved_descriptions_csv_path(database_name, benchmark_name, csv_path)
    if resolved is None:
        logger.info(
            "No saved description set for %s (none under inputs/annotations/, none "
            "beside its metadata.json) — leaving descriptions as ingested.",
            database_name,
        )
        return 0
    csv_path = resolved

    saved = _read_saved_descriptions(csv_path, database_name)
    if not saved:
        logger.info("%s holds no rows for %s — skipping.", csv_path, database_name)
        return 0

    table_ids: list[str] = []
    for schema_id in fetch_schema_ids_for_database(database_name):
        table_ids.extend(
            str(table["id"])
            for table in fetch_tables_for_schema(schema_id, database_name=database_name)
            if table.get("id")
        )
    _tables_df, columns_df, _database_name = fetch_tables_and_columns_by_node_ids(
        table_ids
    )
    column_rows = columns_df.to_dict(orient="records")
    attr_id_by_column = {
        str(row["id"]): find_column_attribute_by_column_id(str(row["id"]))
        for row in column_rows
        if row.get("id")
    }
    attr_contexts = fetch_attr_column_contexts(
        [attr_id for attr_id in attr_id_by_column.values() if attr_id],
        database_name=database_name,
    )
    rows: list[dict] = []
    for column in column_rows:
        key = (
            str(column.get("table_name") or ""),
            str(column.get("column_name") or ""),
        )
        if key not in saved:
            continue
        attr_id = attr_id_by_column.get(str(column.get("id") or ""))
        context = attr_contexts.get(attr_id or "")
        attributes = []
        if attr_id and context:
            attributes.append(
                {
                    "id": attr_id,
                    "name": context.get("attr_name", ""),
                    "term_id": context.get("term_id"),
                    "term_name": context.get("term_name", ""),
                    "source_column": context.get("col_name", ""),
                    "description": context.get("attr_description", ""),
                }
            )
        rows.append(
            {
                "table_name": key[0],
                "column_name": key[1],
                "column_id": str(column.get("id") or ""),
                "column_description": column.get("description") or "",
                "attributes": attributes,
            }
        )
    live = {(r["table_name"], r["column_name"]): r for r in rows}

    column_writes: list[tuple[tuple[str, str], str, str]] = []
    attribute_writes: list[tuple[tuple[str, str], dict]] = []
    renamed: list[tuple[tuple[str, str], str, str]] = []
    ambiguous: list[tuple[str, str]] = []
    without_attribute: list[tuple[str, str]] = []

    for key in sorted(saved):
        record, row = saved[key], live.get(key)
        if row is None:
            continue
        wanted = record["column_description"]
        if wanted and _squash(wanted) != _squash(row["column_description"]):
            column_writes.append((key, row["column_id"], wanted))

        wanted_attribute = record["attribute_description"]
        attributes = row["attributes"] or []
        if not wanted_attribute:
            continue
        if not attributes:
            without_attribute.append(key)
            continue
        if len(attributes) > 1:
            ambiguous.append(key)
            continue
        attribute = attributes[0]
        if record["attribute_name"] and record["attribute_name"] != attribute["name"]:
            renamed.append((key, record["attribute_name"], attribute["name"]))
        if _squash(wanted_attribute) != _squash(attribute["description"]):
            attribute_writes.append(
                (key, {**attribute, "description": wanted_attribute})
            )

    logger.info(
        "Saved descriptions for %s from %s: %d saved column(s), %d matched in the "
        "catalog, %d column description(s) and %d attribute description(s) to write",
        database_name,
        csv_path,
        len(saved),
        len(live),
        len(column_writes),
        len(attribute_writes),
    )
    for key, _column_id, wanted in column_writes:
        logger.info("  column %s.%s", *key)
        logger.info("      was: %s", _squash(live[key]["column_description"])[:150])
        logger.info("      now: %s", _squash(wanted)[:150])
    for key, attribute in attribute_writes:
        logger.info("  attribute %s.%s (%s)", key[0], key[1], attribute["name"])
        logger.info("      now: %s", _squash(attribute["description"])[:150])
    for key, was, now in renamed:
        logger.info(
            "  %s.%s: attribute renamed by the rebuild, %r -> %r; matched by column",
            key[0],
            key[1],
            was,
            now,
        )
    for label, keys in (
        ("absent from the catalog", sorted(set(saved) - set(live))),
        ("no ColumnAttribute", without_attribute),
        ("several ColumnAttributes, left alone", ambiguous),
    ):
        if keys:
            logger.info(
                "  %d column(s) %s: %s",
                len(keys),
                label,
                ", ".join(f"{t}.{c}" for t, c in keys[:10]),
            )

    if dry_run:
        logger.info("dry run — nothing written")
        return 0

    for key, column_id, wanted in column_writes:
        if not update_node_properties(column_id, {"description": wanted}):
            logger.warning("  %s.%s: column patch reported no change", *key)

    if attribute_writes:
        updated_attributes: list[dict] = []
        for key, attribute in attribute_writes:
            term_id = attribute.get("term_id")
            if not term_id:
                logger.warning("  %s.%s: attribute has no owning term", *key)
                continue
            updated = update_column_attribute(
                attribute["id"],
                term_id,
                description=attribute["description"],
            )
            if updated:
                updated_attributes.append(updated)
            else:
                logger.warning("  %s.%s: attribute patch reported no change", *key)
        embedder = build_semantic_embedder(database_name, reset=False)
        if embedder is None:
            logger.warning(
                "Semantic embedding disabled — %d attribute description(s) written to "
                "Postgres but the vector index still serves the old text",
                len(updated_attributes),
            )
        else:
            for attribute in updated_attributes:
                # The embed path appends, so the superseded row has to go first.
                embedder.vdb.delete_by_id(attribute["id"])
            written = embedder.embed_column_attributes(updated_attributes)
            logger.info("re-embedded %d attribute row(s)", written)

    total = len(column_writes) + len(attribute_writes)
    logger.info("Applied saved descriptions: %d catalog row(s) written", total)
    return total
