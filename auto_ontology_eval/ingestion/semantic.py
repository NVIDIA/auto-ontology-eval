# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic-layer compilation: build the business taxonomy in Postgres.

Thin in-process wrapper around Auto Ontology's ``run_semantic_compilation`` (the same
routine as ``python -m auto_ontology.semantic``) so it can be imported, called, and
stepped through in a debugger without spawning a subprocess.

Run after :mod:`auto_ontology_eval.ingestion.ingest` has populated the schema
catalog and embeddings. Compile a single database, or omit ``--database-name``
to compile every database in ``CONNECTION_STRINGS`` (same source as ingest)::

    uv run python -m auto_ontology_eval.ingestion.semantic                            # all CONNECTION_STRINGS
    uv run python -m auto_ontology_eval.ingestion.semantic --database-name <name>     # a single database

When ``inputs/annotations/<dataset>/semantic_descriptions.csv`` exists, each database
is automatically finished with its saved column and attribute descriptions.
See :mod:`auto_ontology_eval.ingestion.enrich_graph`.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from auto_ontology_eval.env import load_env

# ruff: noqa: E402 - Auto Ontology imports must follow environment bootstrap.
# Load this repository's environment before importing Auto Ontology modules that read it,
# while retaining Auto Ontology's environment as a fallback.
load_env()

from auto_ontology.infra.postgres import (  # noqa: E402
    FRONTEND_SCHEMA,
    get_postgres_connection_string,
)
from auto_ontology.semantic.compile import run_semantic_compilation  # noqa: E402

from auto_ontology_eval.ingestion.enrich_graph import (  # noqa: E402
    apply_saved_descriptions,
)
from auto_ontology_eval.ingestion.supplements import (  # noqa: E402
    load_evidence_supplements,
)
from auto_ontology_eval.paths import DATASETS_DIR, REPO_ROOT  # noqa: E402

logger = logging.getLogger(__name__)

#: Benchmarks that charge for every source query: their compile stores
#: :data:`NO_SAMPLE_VALUE_FLAGS` rather than sample or probe source values.
NO_SAMPLE_VALUE_BENCHMARKS = frozenset({"bird_interact", "bird_interact_full"})


def benchmarks_holding(database_name: str) -> set[str]:
    """The benchmarks whose dataset folder holds a folder for *database_name*.

    Both multi-database layouts count: ``datasets/<benchmark>/<database>/`` and
    ``datasets/<benchmark>/dev/<database>/``.
    """
    root = REPO_ROOT / DATASETS_DIR
    name = glob.escape(database_name)
    found = {p.parent.name for p in root.glob(f"*/{name}") if p.is_dir()}
    found |= {p.parent.parent.name for p in root.glob(f"*/dev/{name}") if p.is_dir()}
    return found


def benchmarks_for(database_name: str, benchmark_name: str | None) -> set[str]:
    """The benchmarks *database_name* is compiled for.

    *benchmark_name* when given, otherwise the benchmarks whose dataset folder
    holds the database (:func:`benchmarks_holding`).
    """
    if benchmark_name:
        return {benchmark_name}
    return benchmarks_holding(database_name)


def samples_source_values(database_name: str, benchmark_name: str | None) -> bool:
    """Whether compiling *database_name* may sample and probe source values.

    False when any of :func:`benchmarks_for` is a BIRD-Interact benchmark, so a
    compile run without ``--benchmark-name`` still leaves its source alone.
    """
    return not benchmarks_for(database_name, benchmark_name) & (
        NO_SAMPLE_VALUE_BENCHMARKS
    )


def run_semantic(
    database_name: str,
    benchmark_name: str | None = None,
    *,
    probe_sample_values: bool | None = None,
) -> int:
    """Compile the semantic layer for ``database_name`` in-process.

    Runs the same routine as ``python -m auto_ontology.semantic`` (Term/ColumnAttribute
    taxonomy, embeddings, semantic FK edges, SqlAttribute suggestions) but
    without spawning a subprocess, so it can be stepped through in a debugger.
    Requires the schema catalog and embeddings to already exist (i.e. run
    :func:`auto_ontology_eval.ingestion.ingest.run_ingest` first).

    Saved column and attribute descriptions are written over freshly compiled
    ones when an annotation file exists — see
    :func:`auto_ontology_eval.ingestion.enrich_graph.apply_saved_descriptions`. Here
    is the earliest they can be applied: the ColumnAttribute nodes half of them
    belong to are what the compile creates. (Custom analyses need no such wait and
    are ingested during ingest.)

    When *benchmark_name* is omitted, annotation resolution searches every
    benchmark folder for a matching saved description set.

    *probe_sample_values* False compiles with :data:`NO_SAMPLE_VALUE_FLAGS`
    stored, so no source value is sampled or probed, for a benchmark that
    charges for every source query (BIRD-Interact): sample values are taken
    from the column descriptions instead. Semantic FKs are still inferred. The
    flags are put back once the compile ends. Left ``None`` it is inferred
    from the benchmark (:func:`benchmarks_for`), with a warning when nothing
    identifies one, since the compile then samples the source.

    The compile also removes the ``Possible values: …`` passages it turns into
    sample values from ``Column.description``. A saved description set applied
    afterwards writes its own text back, passages included; BIRD-Interact has
    no saved set, so its descriptions stay stripped.

    BEAVER's evidence is first loaded as Supplements for the compile to digest
    (:mod:`auto_ontology_eval.ingestion.supplements`).
    """
    logger.info("Compiling semantic layer for %s", database_name)
    load_evidence_supplements(
        database_name, benchmarks_for(database_name, benchmark_name)
    )
    if probe_sample_values is None:
        benchmarks = benchmarks_for(database_name, benchmark_name)
        skipped_for = sorted(benchmarks & NO_SAMPLE_VALUE_BENCHMARKS)
        probe_sample_values = not skipped_for
        if skipped_for:
            logger.info(
                "%s belongs to %s — compiling without sampling source values",
                database_name,
                ", ".join(skipped_for),
            )
        elif not benchmarks:
            logger.warning(
                "No benchmark given and no datasets/<benchmark>/%s folder found — "
                "compiling %s with source sampling. Pass --benchmark-name or "
                "--no-sample-values if its source charges for queries.",
                database_name,
                database_name,
            )
    if probe_sample_values:
        result = run_semantic_compilation(database_name)
    else:
        with flags_stored(NO_SAMPLE_VALUE_FLAGS):
            result = run_semantic_compilation(database_name)
    apply_saved_descriptions(database_name, benchmark_name)
    return result


#: Auto Ontology configuration flags whose compile steps query source values.
#: All must be off for the compile to send the source nothing.
SAMPLE_VALUE_FLAGS = (
    "columns_sample_values_enabled",
    "distinct_value_probing_enabled",
    "data_profiling_enabled",
    "date_time_format_detection_enabled",
    "semantic_fk_validation_enabled",
)

#: What a compile that sends the source nothing stores: every
#: :data:`SAMPLE_VALUE_FLAGS` off, and sample values taken from the values the
#: column descriptions list (``Possible values: …``) instead.
NO_SAMPLE_VALUE_FLAGS: dict[str, bool] = {
    **dict.fromkeys(SAMPLE_VALUE_FLAGS, False),
    "description_sample_values_enabled": True,
}


@contextmanager
def flags_stored(flags: dict[str, bool]) -> Iterator[None]:
    """Turn each of *flags* on or off in Auto Ontology for the duration of the block.

    Each key's env var (its upper-cased name) is set to ``"true"``/``"false"``,
    which decides the flag when Postgres holds no row — including deployments
    without the frontend, where the ``configurations`` table does not exist.
    Where the table exists the value is stored too, since a stored value wins
    over the environment, as the Settings page's toggles do. On exit each env
    var and row gets back the value it had, or is removed if it had none.
    """
    values = {key: "true" if on else "false" for key, on in flags.items()}
    previous_env = {key: os.environ.get(key.upper()) for key in values}
    os.environ.update({key.upper(): value for key, value in values.items()})
    try:
        with _rows_stored(values):
            logger.info(
                "Set for this compile: %s",
                ", ".join(f"{key}={value}" for key, value in values.items()),
            )
            yield
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key.upper(), None)
            else:
                os.environ[key.upper()] = value


@contextmanager
def _rows_stored(values: dict[str, str]) -> Iterator[None]:
    """Store each of *values* in ``configurations``, if it exists."""
    table = f"{FRONTEND_SCHEMA}.configurations"
    keys = list(values)
    with psycopg.connect(get_postgres_connection_string()) as conn:
        (exists,) = conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL", (table,)
        ).fetchone()
        if not exists:
            yield
            return
        rows = conn.execute(
            f"SELECT key, value FROM {table} WHERE key = ANY(%s)", (keys,)
        ).fetchall()
        previous = dict(rows)
        for key, value in values.items():
            conn.execute(
                f"INSERT INTO {table} (key, value, updated_at) "
                "VALUES (%s, %s, now()) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, "
                "updated_at = now()",
                (key, value),
            )
        conn.commit()
        logger.info("Stored for this compile: %s", ", ".join(keys))
        try:
            yield
        finally:
            for key in keys:
                if key in previous:
                    conn.execute(
                        f"UPDATE {table} SET value = %s, updated_at = now() "
                        "WHERE key = %s",
                        (previous[key], key),
                    )
                else:
                    conn.execute(f"DELETE FROM {table} WHERE key = %s", (key,))
            conn.commit()


def database_names_from_env() -> list[str]:
    """Resolve database names from ``CONNECTION_STRINGS`` (same source as ingest)."""
    from auto_ontology_eval.ingestion.ingest import database_name_for

    connection_strings = [
        s.strip()
        for s in os.environ.get("CONNECTION_STRINGS", "").split(",")
        if s.strip()
    ]
    return [database_name_for(cs) for cs in connection_strings]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="auto-ontology-eval-semantic",
        description="Compile the semantic layer for a database (Term/ColumnAttribute "
        "taxonomy, embeddings, semantic FK edges, SqlAttribute suggestions).",
    )
    parser.add_argument(
        "--database-name",
        default=None,
        help="Database name — must match the SQL connector and tabular ingest. "
        "When omitted, every database in CONNECTION_STRINGS is compiled in turn.",
    )
    parser.add_argument(
        "--benchmark-name",
        "--dataset-name",
        dest="benchmark_name",
        default=None,
        help="e.g. bird — same value as ingest. Used to locate saved artifacts "
        "under inputs/annotations/<benchmark>/ and beside the database. "
        "--dataset-name is a compatibility alias.",
    )
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--no-sample-values",
        dest="probe_sample_values",
        action="store_const",
        const=False,
        default=None,
        help="Compile without sampling or probing source values, taking sample "
        "values from column descriptions instead. The default for a "
        "BIRD-Interact database, which is recognised by --benchmark-name or by "
        "its folder under datasets/.",
    )
    sampling.add_argument(
        "--sample-values",
        dest="probe_sample_values",
        action="store_const",
        const=True,
        help="Sample and probe source values even for a database recognised as "
        "BIRD-Interact.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args()
    try:
        if args.database_name:
            run_semantic(
                args.database_name,
                args.benchmark_name,
                probe_sample_values=args.probe_sample_values,
            )
        else:
            database_names = database_names_from_env()
            if not database_names:
                raise EnvironmentError(
                    "No --database-name given and CONNECTION_STRINGS is not set. "
                    "Pass --database-name, or add CONNECTION_STRINGS to your .env."
                )
            for i, database_name in enumerate(database_names, start=1):
                logger.info(
                    "Compiling semantic layer %d/%d: %s",
                    i,
                    len(database_names),
                    database_name,
                )
                run_semantic(
                    database_name,
                    args.benchmark_name,
                    probe_sample_values=args.probe_sample_values,
                )
    except KeyboardInterrupt:
        logger.info("semantic: shutting down")
        raise SystemExit(0)
