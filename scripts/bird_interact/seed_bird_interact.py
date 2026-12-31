# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seed BIRD-Interact (lite or full) from the official sources.

Sparse-clones https://github.com/bird-bench/BIRD-Interact (ADK code + Docker
env only — the upstream repo no longer ships task data as git paths) into
third_party/BIRD-Interact/, downloads the requested variant's task data from
its HuggingFace dataset repo (birdsql/bird-interact-<variant>), and prepares
datasets/bird_interact[_full]/ for use with the Auto Ontology adapter and
run_all_bird_interact.py.

Layout after running this script (example: --dataset lite)::

    third_party/BIRD-Interact/
        BIRD-Interact-ADK/      ← orchestrator, user_simulator, db_environment
            bird-interact-lite  → ../bird-interact-lite (where the ADK and the
                                  adapter read the dataset)
        env/                    ← Docker Compose for PostgreSQL task DBs
        bird-interact-lite/     ← HF dataset snapshot (task JSONL, per-DB KB)

    datasets/bird_interact/
        bird_interact_data.jsonl            ← public tasks (no GT)
        bird_interact_data_with_gt.jsonl    ← combined file used by the runner
                                              (= GT copy if GT present, else public)
        manifest.json
        gt/
            README.md           ← instructions for obtaining GT files
            bird_interact_data_with_gt.jsonl  ← place emailed GT file here

--dataset full uses the same layout under bird-interact-full/ and
datasets/bird_interact_full/.

Usage::

    uv run python scripts/bird_interact/seed_bird_interact.py --dataset lite
    uv run python scripts/bird_interact/seed_bird_interact.py --dataset full
    uv run python scripts/bird_interact/seed_bird_interact.py --dataset lite --force

--dataset is required — there is no default variant.

GT SQLs and test cases are NOT in the public repo/dataset. After running this
script, follow the instructions in datasets/bird_interact[_full]/gt/README.md
(or the output printed here) to obtain them by email and re-run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)

UPSTREAM_REPO = "https://github.com/bird-bench/BIRD-Interact.git"
DEFAULT_UPSTREAM_REF = "main"

# Task data (JSONL + per-DB knowledge base) now lives in separate HuggingFace
# dataset repos per variant, not as git paths in the upstream repo.
HF_DATASET_REPO_TEMPLATE = "birdsql/bird-interact-{variant}"
DATASET_VARIANTS = ("lite", "full")

# Cone-mode sparse-checkout paths: ADK code + Docker env only.
# Database files live in PostgreSQL Docker containers (see env/), not in git.
_SPARSE_PATHS = (
    "BIRD-Interact-ADK",
    "env",
)

# Public JSONL names tried in order; first match wins.
_PUBLIC_JSONL_CANDIDATES = (
    "bird_interact_data.jsonl",
    "bird_interact_data_with_gt.jsonl",
)

# Filename the emailed GT package is expected to provide (placed in gt/).
GT_JSONL_NAME = "bird_interact_data_with_gt.jsonl"


def _gt_readme(variant: str) -> str:
    return f"""\
# BIRD-Interact GT & Test Cases

Ground-truth SQLs and test cases are NOT included in the public repository
or dataset.

## How to obtain them

Send an email to:

    bird.bench25@gmail.com

Subject tag (copy exactly):

    [bird-interact-{variant} GT&Test Cases]

The files will be sent automatically within 30 minutes.

Alternatively, get the file from the shared Google Drive.

## Where to place them

Drop the received file directly into THIS directory
(datasets/bird_interact{"_full" if variant == "full" else ""}/gt/).  The seeder expects:

    datasets/bird_interact{"_full" if variant == "full" else ""}/gt/bird_interact_data_with_gt.jsonl

Once the file is present, re-run the seeder to regenerate the combined data
file and manifest:

    uv run python scripts/bird_interact/seed_bird_interact.py --dataset {variant}

The seeder copies it to:

    datasets/bird_interact{"_full" if variant == "full" else ""}/bird_interact_data_with_gt.jsonl

That path is what scripts/bird_interact/run_all_bird_interact.py reads by default.

## Without GT

Until GT files arrive the seeder copies the public JSONL in their place so
the adapter and orchestrator can be exercised end-to-end — scoring will be
incomplete but the plumbing can be verified.
"""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _datasets_dir(variant: str) -> Path:
    suffix = "_full" if variant == "full" else ""
    return _repo_root() / "datasets" / f"bird_interact{suffix}"


def _gt_dir(variant: str) -> Path:
    return _datasets_dir(variant) / "gt"


def _upstream_root() -> Path:
    return _repo_root() / "third_party" / "BIRD-Interact"


def _data_root(variant: str) -> Path:
    return _upstream_root() / f"bird-interact-{variant}"


def _adk_root() -> Path:
    return _upstream_root() / "BIRD-Interact-ADK"


def _env_root() -> Path:
    return _upstream_root() / "env"


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def _current_ref(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _bootstrap_upstream(ref: str = DEFAULT_UPSTREAM_REF) -> str:
    """Clone or update the upstream BIRD-Interact repo (sparse checkout: ADK + env only)."""
    upstream = _upstream_root()
    upstream.parent.mkdir(parents=True, exist_ok=True)

    if upstream.exists():
        if not (upstream / ".git").exists():
            # A directory here that isn't a git checkout (e.g. manually copied
            # in) is unsafe to touch: git would walk up to the nearest parent
            # .git (this repo's own) and run sparse-checkout/fetch/pull
            # against THAT instead, silently corrupting its state.
            raise SystemExit(
                f"{upstream} exists but is not a git checkout (no .git/ found). "
                "Remove or rename it, then re-run this script to get a fresh "
                "sparse clone."
            )
        logger.info("Updating existing checkout at %s", upstream)
        _run(["git", "sparse-checkout", "add", *_SPARSE_PATHS], cwd=upstream)
        _run(["git", "fetch", "--depth", "1", "origin", ref], cwd=upstream)
        _run(["git", "checkout", ref], cwd=upstream)
        _run(["git", "pull", "--ff-only", "origin", ref], cwd=upstream)
    else:
        logger.info("Cloning %s (sparse) into %s", UPSTREAM_REPO, upstream)
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "--branch",
                ref,
                UPSTREAM_REPO,
                str(upstream),
            ]
        )
        _run(["git", "sparse-checkout", "set", *_SPARSE_PATHS], cwd=upstream)

    commit = _current_ref(upstream)
    logger.info("Upstream BIRD-Interact at commit %s", commit)

    missing = [p for p in (_adk_root(), _env_root()) if not p.exists()]
    if missing:
        paths = "\n".join(f"  - {p}" for p in missing)
        raise SystemExit(f"Upstream checkout is missing required paths:\n{paths}")

    return commit


def _bootstrap_dataset(variant: str, *, force: bool = False) -> None:
    """Download the variant's task data from its HuggingFace dataset repo."""
    repo_id = HF_DATASET_REPO_TEMPLATE.format(variant=variant)
    dest = _data_root(variant)
    dest.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s (HF dataset) into %s", repo_id, dest)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=dest,
        force_download=force,
    )

    if not any(dest.glob("*")):
        raise SystemExit(f"HF dataset download produced no files at {dest}")


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except (OSError, RuntimeError):  # a symlink loop, for example
        return False


def _link_dataset_into_adk(variant: str) -> None:
    """Make the dataset visible inside the ADK checkout.

    The ADK's db_environment (``data_dir`` in its shared/config.py) and the
    adapter's KB loader (``_load_kb_children`` in
    auto_ontology_eval/bird_interact/server.py) both read
    ``BIRD-Interact-ADK/bird-interact-<variant>/``, but the snapshot is
    downloaded next to the ADK, not inside it. A relative symlink lets them
    read the same copy. Anything already at that path is left alone.

    Only this script's own checkout is linked. If BIRD_INTERACT_ADK_DIR points
    at another ADK checkout, the dataset must be placed there by hand.
    """
    override = os.environ.get("BIRD_INTERACT_ADK_DIR")
    if override and not _same_path(Path(override), _adk_root()):
        logger.warning(
            "BIRD_INTERACT_ADK_DIR is %s, but this seed links the dataset into %s "
            "only. The ADK services and the adapter read "
            "<their ADK dir>/bird-interact-%s/.",
            override,
            _adk_root(),
            variant,
        )
    link = _adk_root() / f"bird-interact-{variant}"
    if link.is_symlink() or link.exists():
        if not _same_path(link, _data_root(variant)):
            logger.warning(
                "%s already exists and is not a link to %s; leaving it. The ADK "
                "services and the adapter read %s.",
                link,
                _data_root(variant),
                link,
            )
        return
    try:
        link.symlink_to(Path("..") / _data_root(variant).name, target_is_directory=True)
    except OSError as e:
        logger.warning(
            "Could not link %s to %s (%s). Link or copy it by hand: the ADK "
            "services and the adapter read %s.",
            link,
            _data_root(variant),
            e,
            link,
        )
        return
    logger.info("Linked %s -> %s", link, _data_root(variant))


def _ensure_gt_readme(variant: str) -> None:
    gt = _gt_dir(variant)
    gt.mkdir(parents=True, exist_ok=True)
    readme = gt / "README.md"
    readme.write_text(_gt_readme(variant), encoding="utf-8")
    logger.info("Wrote GT placeholder: %s", readme)


def _find_public_jsonl(variant: str) -> Path | None:
    root = _data_root(variant)
    for name in _PUBLIC_JSONL_CANDIDATES:
        candidate = root / name
        if candidate.exists():
            return candidate
    return None


def _detect_gt(variant: str) -> Path | None:
    candidate = _gt_dir(variant) / GT_JSONL_NAME
    return candidate if candidate.exists() else None


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}") from exc
    return rows


def _combine_public_with_gt(public_path: Path, gt_path: Path, output_path: Path) -> int:
    """Merge public task data with GT fields, keyed by instance_id.

    Ported verbatim (field list and all) from BIRD-Interact's own
    ``combine_public_with_gt.py`` (see the upstream repo's "Combine the
    Public Data with the Ground Truth and Test Cases" instructions) rather
    than reimplemented, so this matches upstream's official merge exactly:
    only sol_sql/external_knowledge/test_cases (and their follow_up
    equivalents) come from GT -- everything else (question text, db name,
    ambiguity structure, conditions, ...) is expected to already be present
    on the public row. Returns the number of instances actually merged.
    """
    gt_data: dict[str, dict] = {}
    for row in _load_jsonl(gt_path):
        instance_id = row.get("instance_id")
        if instance_id:
            gt_data[instance_id] = row

    combined = 0
    missing: list[str] = []
    with output_path.open("w", encoding="utf-8") as f_out:
        for public_entry in _load_jsonl(public_path):
            instance_id = public_entry.get("instance_id")
            if not instance_id:
                continue
            gt_entry = gt_data.get(instance_id)
            if gt_entry is not None:
                public_entry["sol_sql"] = gt_entry.get("sol_sql", [])
                public_entry["external_knowledge"] = gt_entry.get(
                    "external_knowledge", []
                )
                public_entry["test_cases"] = gt_entry.get("test_cases", [])
                if isinstance(gt_entry.get("follow_up"), dict):
                    follow_up = public_entry.setdefault("follow_up", {})
                    follow_up["sol_sql"] = gt_entry["follow_up"].get("sol_sql", [])
                    follow_up["external_knowledge"] = gt_entry["follow_up"].get(
                        "external_knowledge", []
                    )
                    follow_up["test_cases"] = gt_entry["follow_up"].get(
                        "test_cases", []
                    )
                combined += 1
            else:
                missing.append(instance_id)
            f_out.write(json.dumps(public_entry) + "\n")

    if missing:
        logger.warning(
            "%d instance(s) had no matching GT entry (first few: %s)",
            len(missing),
            missing[:5],
        )
    return combined


_SAMPLE_ROWS_MARKERS = ("First 3 rows:", '"First" 3 rows:')
_TABLE_NAME = re.compile(r'TABLE\s+"?([^"\s(]+)"?\s*\(')
_LITERAL_TOKEN = re.compile(
    r"""\s*(?:
        (?P<punct>[{}\[\]:,])
      | (?P<str>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
      | (?P<atom>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|None|True|False)
    )""",
    re.VERBOSE,
)


def _sample_rows(schema_text: str) -> dict[str, dict[str, list[str]]]:
    """The "First 3 rows" cells of each table in an upstream ``<db>_schema.txt``.

    Each block is a fixed-width table: a header, a dashed rule whose runs mark
    the column spans, then the rows. Cells keep their raw text. The upstream
    file cuts long rows at a fixed width, so a JSONB cell is often a truncated
    Python repr of the object. Keys are lower-cased table and column names.
    """
    rows_by_table: dict[str, dict[str, list[str]]] = {}
    table: str | None = None
    lines = schema_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if match := _TABLE_NAME.search(line):
            table = match.group(1).lower()
        if line.strip() in _SAMPLE_ROWS_MARKERS and table and i + 2 < len(lines):
            header, rule = lines[i + 1], lines[i + 2]
            spans = [m.span() for m in re.finditer(r"-+", rule)]
            names = [header[a:b].strip().lower() for a, b in spans]
            cells: dict[str, list[str]] = {name: [] for name in names}
            i += 3
            while i < len(lines) and lines[i].strip() not in ("", "..."):
                row = lines[i]
                for n, (name, (start, end)) in enumerate(zip(names, spans)):
                    stop = None if n == len(spans) - 1 else end
                    cell = row[start:stop].strip()
                    if cell:
                        cells[name].append(cell)
                i += 1
            rows_by_table[table] = cells
            continue
        i += 1
    return rows_by_table


def _json_leaf_values(cell: str) -> dict[str, str]:
    """``path -> value`` for each complete scalar leaf of a (possibly truncated) repr.

    The cell is a Python repr of a JSON object (``None``, single quotes), cut
    off at an arbitrary character. Leaves read before the cut are returned with
    dotted paths; a leaf the cut splits is dropped. Lists are skipped rather
    than guessed at. Values keep their literal form, so a quoted ``'100.50%'``
    shows that the field holds text.
    """
    leaves: dict[str, str] = {}
    path: list[str | None] = []
    key: str | None = None
    expect_key = False
    depth_in_list = 0
    pos = 0
    while pos < len(cell):
        match = _LITERAL_TOKEN.match(cell, pos)
        if not match:
            break
        pos = match.end()
        punct, text, atom = match.group("punct", "str", "atom")
        if depth_in_list:
            if punct == "[":
                depth_in_list += 1
            elif punct == "]":
                depth_in_list -= 1
            continue
        if punct == "{":
            path.append(key)
            key, expect_key = None, True
        elif punct == "}":
            if path:
                path.pop()
            key, expect_key = None, False
        elif punct == "[":
            depth_in_list = 1
        elif punct == ",":
            expect_key = True
        elif punct == ":":
            expect_key = False
        elif expect_key and text is not None:
            key = text[1:-1]
        elif key is not None and (text is not None or atom is not None):
            if pos < len(cell):
                parts = [p for p in path if p is not None] + [key]
                leaves[".".join(parts)] = text if text is not None else atom
            key = None
    return leaves


def _field_samples(cells: list[str]) -> dict[str, list[str]]:
    """Distinct non-null sample values per JSONB field path, in row order."""
    samples: dict[str, list[str]] = {}
    for cell in cells:
        for leaf, value in _json_leaf_values(cell).items():
            seen = samples.setdefault(leaf, [])
            if value != "None" and value not in seen:
                seen.append(value)
    return samples


def _column_meaning_text(
    meaning: object, field_samples: dict[str, list[str]] | None = None
) -> str:
    """Flatten one column-meaning entry into a single description.

    Most entries are plain text. A JSONB column's entry is a dict holding the
    column's own meaning plus a (possibly nested) meaning per field; those are
    kept as ``path: meaning`` lines so the field semantics survive. Values a
    field holds in the upstream sample rows follow its meaning, because the
    documented example can differ in form from what is stored (``1.005``
    documented, ``'100.50%'`` stored).
    """
    if not isinstance(meaning, dict):
        return str(meaning)
    lines = [str(meaning.get("column_meaning", "")).strip()]
    field_samples = field_samples or {}

    def walk(fields: dict, prefix: str) -> None:
        for name, value in fields.items():
            if isinstance(value, dict):
                walk(value, f"{prefix}{name}.")
                continue
            line = f"{prefix}{name}: {value}"
            if seen := field_samples.get(f"{prefix}{name}"):
                line += f" Stored values in sample rows: {', '.join(seen)}."
            lines.append(line)

    walk(meaning.get("fields_meaning") or {}, "")
    return "\n".join(line for line in lines if line)


def _write_column_metadata(variant: str, db_names: list[str], dest: Path) -> int:
    """Write each database's ``<db>/metadata.json`` from its column meanings.

    The upstream ``<db>_column_meaning_base.json`` (keys ``db|table|column``)
    becomes the metadata.json that ingestion's apply_metadata stamps onto the
    catalog, so the ontology carries the dataset's own column documentation.
    Table and column names keep the case of the meaning file; ingest matches
    them to the catalog without regard to case. Returns the number of
    databases written.

    JSONB field values from ``<db>_schema.txt``'s sample rows go into the
    description, not ``value_examples``: ingest's profiled ``sample_values``
    for a JSONB column list its key paths, which SQL generation needs, and a
    ``value_examples`` entry would replace them.
    """
    written = 0
    for db_name in db_names:
        src = _data_root(variant) / db_name / f"{db_name}_column_meaning_base.json"
        if not src.is_file():
            logger.warning("No column meanings for %s at %s", db_name, src)
            continue
        schema_file = src.with_name(f"{db_name}_schema.txt")
        sample_rows = (
            _sample_rows(schema_file.read_text()) if schema_file.is_file() else {}
        )
        tables: dict[str, list[dict[str, str]]] = {}
        for key, meaning in json.loads(src.read_text()).items():
            parts = key.split("|")
            if len(parts) != 3:
                logger.warning("Skipping column-meaning key %r", key)
                continue
            _db, table, column = parts
            cells = sample_rows.get(table.lower(), {}).get(column.lower(), [])
            field_samples = _field_samples(cells) if isinstance(meaning, dict) else None
            tables.setdefault(table, []).append(
                {
                    "name": column,
                    "description": _column_meaning_text(meaning, field_samples),
                }
            )
        out = dest / db_name / "metadata.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {table: {"columns": cols} for table, cols in tables.items()},
                indent=2,
            )
            + "\n"
        )
        written += 1
    return written


def _build_datasets(
    variant: str, *, upstream_commit: str | None = None, force: bool = False
) -> dict:
    dest = _datasets_dir(variant)
    dest.mkdir(parents=True, exist_ok=True)
    _ensure_gt_readme(variant)

    # --- public JSONL ---
    public_src = _find_public_jsonl(variant)
    if public_src is None:
        raise SystemExit(
            f"No public JSONL found under {_data_root(variant)}. "
            "Expected one of: " + ", ".join(_PUBLIC_JSONL_CANDIDATES)
        )

    public_dest = dest / "bird_interact_data.jsonl"
    if not public_dest.exists() or force:
        shutil.copy2(public_src, public_dest)
        logger.info("Copied public JSONL: %s -> %s", public_src.name, public_dest)
    else:
        logger.info("Using existing public JSONL: %s", public_dest)

    rows = _load_jsonl(public_dest)
    task_count = len(rows)
    # selected_database is what BIRD-Interact actually ships (and what every
    # runner reads); the rest are tolerated aliases from sibling BIRD datasets.
    _DB_KEYS = ("selected_database", "db_name", "db_id", "database")
    db_names: list[str] = sorted(
        {
            name
            for row in rows
            if (name := next((str(row[k]) for k in _DB_KEYS if row.get(k)), ""))
        }
    )
    if rows and not db_names:
        logger.warning(
            "No database name found on any of the %d rows (looked for: %s) — "
            "the manifest's databases list will be empty.",
            len(rows),
            ", ".join(_DB_KEYS),
        )

    # --- combined JSONL (public + GT merged if available, else public as development fallback) ---
    gt_src = _detect_gt(variant)
    gt_available = gt_src is not None
    combined_dest = dest / GT_JSONL_NAME

    if gt_available:
        n_combined = _combine_public_with_gt(public_dest, gt_src, combined_dest)
        logger.info(
            "GT detected — merged %d/%d instances into %s",
            n_combined,
            task_count,
            combined_dest,
        )
    else:
        shutil.copy2(public_dest, combined_dest)
        logger.warning(
            "GT file not found at %s. "
            "Copied public JSONL as development fallback; scoring will be incomplete. "
            "See %s/gt/README.md to obtain GT files.",
            _gt_dir(variant) / GT_JSONL_NAME,
            dest.relative_to(_repo_root()),
        )

    # --- per-database column meanings, as ingestion metadata ---
    n_metadata = _write_column_metadata(variant, db_names, dest)
    logger.info(
        "Wrote column-meaning metadata.json for %d/%d databases under %s",
        n_metadata,
        len(db_names),
        dest.relative_to(_repo_root()),
    )

    # --- manifest ---
    manifest: dict = {
        "source": {
            "repository": UPSTREAM_REPO,
            "ref": DEFAULT_UPSTREAM_REF,
            "upstream_root": str(_upstream_root()),
            "upstream_commit": upstream_commit,
            "dataset_repo": HF_DATASET_REPO_TEMPLATE.format(variant=variant),
        },
        "variant": variant,
        "scope": f"bird-interact-{variant}",
        "task_count": task_count,
        "database_count": len(db_names),
        "databases": db_names,
        "gt_available": gt_available,
        "paths": {
            "public_jsonl": str(public_dest.relative_to(_repo_root())),
            "combined_jsonl": str(combined_dest.relative_to(_repo_root())),
            "gt_dir": str(_gt_dir(variant).relative_to(_repo_root())),
            "adk_dir": str(_adk_root().relative_to(_repo_root())),
            "env_dir": str(_env_root().relative_to(_repo_root())),
        },
    }
    manifest_path = dest / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Manifest: %s (%d tasks, %d databases, gt_available=%s)",
        manifest_path,
        task_count,
        len(db_names),
        gt_available,
    )
    return manifest


def _print_summary(variant: str, manifest: dict) -> None:
    combined = _repo_root() / manifest["paths"]["combined_jsonl"]
    env_dir = _repo_root() / manifest["paths"]["env_dir"]
    docker_service = (
        "bird_interact_postgresql_full"
        if variant == "full"
        else "bird_interact_postgresql"
    )

    logger.info("=" * 60)
    logger.info("BIRD-Interact %s seed complete.", variant)
    logger.info("  Tasks      : %d", manifest["task_count"])
    logger.info("  Databases  : %d", manifest["database_count"])
    for db in manifest["databases"]:
        logger.info("    - %s", db)
    logger.info("  GT present : %s", manifest["gt_available"])
    logger.info("=" * 60)

    print()
    if not manifest["gt_available"]:
        print("=" * 60)
        print("ACTION REQUIRED: GT files not found. Scoring will be incomplete.")
        print()
        print("  1. Email bird.bench25@gmail.com")
        print(f"     Subject: [bird-interact-{variant} GT&Test Cases]")
        print("     Or download the files from the shared drive")
        print()
        print("  2. Place the received file at:")
        print(f"       {_gt_dir(variant) / GT_JSONL_NAME}")
        print()
        print(
            f"  3. Re-run: uv run python scripts/bird_interact/seed_bird_interact.py --dataset {variant}"
        )
        print("=" * 60)
        print()

    print("Start the BIRD-Interact PostgreSQL task databases (Docker, one-time):")
    print()
    print(f"  cd {env_dir}")
    print(f"  docker compose up -d {docker_service}")
    print()
    print("Start pg_wrappers shims (needed for :6002 db_environment scoring):")
    print()
    print("  uv run python scripts/bird_interact/setup_pg_wrappers.py")
    print()
    print("Start the ADK services, then run the a-Interact evaluation:")
    print()
    print("  scripts/bird_interact/start_bird_services.sh")
    print(
        f"  uv run python scripts/bird_interact/run_all_bird_interact.py --data {combined}"
    )
    print()


def seed_bird_interact(
    *,
    dataset: str,
    ref: str = DEFAULT_UPSTREAM_REF,
    force: bool = False,
    skip_build: bool = False,
) -> dict:
    """Clone BIRD-Interact ADK + fetch the requested dataset variant. Returns the manifest."""
    if dataset not in DATASET_VARIANTS:
        raise ValueError(f"dataset must be one of {DATASET_VARIANTS}, got {dataset!r}")

    logger.info("=" * 60)
    logger.info("Seeding BIRD-Interact %s", dataset)
    logger.info("=" * 60)

    commit = _bootstrap_upstream(ref=ref)
    logger.info("Upstream BIRD-Interact commit: %s", commit)

    _bootstrap_dataset(dataset, force=force)
    _link_dataset_into_adk(dataset)

    if skip_build:
        logger.info("Skipping dataset build (--skip-build).")
        return {}

    manifest = _build_datasets(dataset, upstream_commit=commit, force=force)
    _print_summary(dataset, manifest)
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clone BIRD-Interact ADK code and fetch the requested dataset variant "
            "(from its HuggingFace dataset repo) into datasets/bird_interact[_full]/ "
            "with the public task JSONL, GT placeholder, and manifest."
        ),
        epilog=(
            "GT SQLs and test cases require emailing bird.bench25@gmail.com "
            "with subject [bird-interact-<variant> GT&Test Cases], or downloading "
            "them from the shared drive. "
            "Place received files in datasets/bird_interact[_full]/gt/ and re-run."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASET_VARIANTS,
        help="Which BIRD-Interact variant to seed. Required — there is no default.",
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_UPSTREAM_REF,
        help="Upstream git ref to check out (default: main)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download/re-copy files even if already present",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Only update the git clone and HF dataset download; skip JSONL copy and manifest generation",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    seed_bird_interact(
        dataset=args.dataset,
        ref=args.ref,
        force=args.force,
        skip_build=args.skip_build,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
