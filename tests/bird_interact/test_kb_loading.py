# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the adapter finds each database's ``<db>_kb.jsonl``, and what it does
when the file isn't there."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Importing test_server installs the Auto Ontology stubs before server.py loads.
from tests.bird_interact.test_server import server_mod

_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "bird_interact"
    / "seed_bird_interact.py"
)
_spec = importlib.util.spec_from_file_location("seed_bird_interact", _SCRIPT)
seed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed)

KB_ROWS = [
    {"id": 0, "knowledge": "parent", "children_knowledge": [1, 2]},
    {"id": 1, "knowledge": "child a"},
    {"id": 2, "knowledge": "child b", "children_knowledge": -1},
]


def _write_kb(dataset_dir: Path, db_name: str, rows: list[dict]) -> None:
    db_dir = dataset_dir / db_name
    db_dir.mkdir(parents=True, exist_ok=True)
    with open(db_dir / f"{db_name}_kb.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@pytest.fixture(autouse=True)
def _fresh_kb_cache(monkeypatch):
    monkeypatch.setattr(server_mod, "_kb_children_cache", {})
    monkeypatch.setattr(server_mod, "_kb_warned", {}, raising=False)
    monkeypatch.setattr(server_mod, "_kb_both_warned", set(), raising=False)
    monkeypatch.delenv("BIRD_INTERACT_REQUIRE_KB_CHILDREN", raising=False)


@pytest.fixture
def seeded_repo(tmp_path, monkeypatch):
    """Run the seeder's clone and download steps against a scratch repo root,
    with git and HuggingFace stubbed out. Returns the ADK directory."""
    adk = tmp_path / "third_party" / "BIRD-Interact" / "BIRD-Interact-ADK"

    def fake_bootstrap_upstream(ref: str = seed.DEFAULT_UPSTREAM_REF) -> str:
        adk.mkdir(parents=True, exist_ok=True)
        (adk.parent / "env").mkdir(exist_ok=True)
        return "0" * 40

    def fake_snapshot_download(*, repo_id, repo_type, local_dir, force_download):
        _write_kb(Path(local_dir), "toy_db", KB_ROWS)

    monkeypatch.setattr(seed, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(seed, "_bootstrap_upstream", fake_bootstrap_upstream)
    monkeypatch.setattr(seed, "snapshot_download", fake_snapshot_download)
    monkeypatch.delenv("BIRD_INTERACT_ADK_DIR", raising=False)
    return adk


def test_seeded_dataset_is_where_the_adapter_reads_it(seeded_repo, monkeypatch):
    seed.seed_bird_interact(dataset="lite", skip_build=True)
    monkeypatch.setattr(server_mod, "_ADK_DIR", seeded_repo)

    assert server_mod._load_kb_children("toy_db") == {0: [1, 2]}


def test_reseeding_keeps_the_link_and_leaves_a_real_directory_alone(
    seeded_repo, monkeypatch
):
    seed.seed_bird_interact(dataset="lite", skip_build=True)
    seed.seed_bird_interact(dataset="lite", skip_build=True)
    link = seeded_repo / "bird-interact-lite"
    assert link.is_symlink()
    assert link.resolve() == (seeded_repo.parent / "bird-interact-lite").resolve()

    # A copy placed inside the ADK by hand (the ADK README's own layout) is
    # what the ADK services read, so the seeder must not replace it.
    own_copy = seeded_repo / "bird-interact-full"
    _write_kb(own_copy, "other_db", KB_ROWS)
    own_kb = own_copy / "other_db" / "other_db_kb.jsonl"
    before = own_kb.read_bytes()
    seed.seed_bird_interact(dataset="full", skip_build=True)
    assert not own_copy.is_symlink()
    assert sorted(p.name for p in own_copy.iterdir()) == ["other_db"]
    assert own_kb.read_bytes() == before


@pytest.mark.parametrize("target", ["elsewhere", "missing", "loop"])
def test_an_existing_link_elsewhere_is_kept_with_a_warning(
    seeded_repo, tmp_path, caplog, target
):
    """A link to another copy, a dangling one or a loop is left as it is and named."""
    seeded_repo.mkdir(parents=True)
    link = seeded_repo / "bird-interact-lite"
    other = link if target == "loop" else tmp_path / target
    if target == "elsewhere":
        other.mkdir()
    link.symlink_to(other, target_is_directory=True)
    caplog.set_level("WARNING", logger=seed.logger.name)

    seed.seed_bird_interact(dataset="lite", skip_build=True)

    assert link.is_symlink() and link.readlink() == other
    assert any(str(link) in r.getMessage() for r in caplog.records)


def test_a_link_that_cannot_be_made_is_a_warning(seeded_repo, monkeypatch, caplog):
    def refuse(self, target, target_is_directory=False):
        raise OSError("symlinks not permitted")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    caplog.set_level("WARNING", logger=seed.logger.name)

    seed.seed_bird_interact(dataset="lite", skip_build=True)

    assert not (seeded_repo / "bird-interact-lite").exists()
    assert any("symlinks not permitted" in r.getMessage() for r in caplog.records)


def test_seeding_warns_when_the_adk_dir_is_overridden(
    seeded_repo, tmp_path, monkeypatch, caplog
):
    """The seeder links only its own checkout; an override elsewhere is named."""
    elsewhere = tmp_path / "other-adk"
    monkeypatch.setenv("BIRD_INTERACT_ADK_DIR", str(elsewhere))
    caplog.set_level("WARNING", logger=seed.logger.name)

    seed.seed_bird_interact(dataset="lite", skip_build=True)

    assert (seeded_repo / "bird-interact-lite").is_symlink()
    assert any(
        str(elsewhere) in r.getMessage() and r.levelname == "WARNING"
        for r in caplog.records
    )


@pytest.fixture
def adk_dir(tmp_path, monkeypatch):
    """An ADK directory holding a lite dataset with two databases: toy_db
    (one parent, two links) and flat_db (a KB file with no links)."""
    adk = tmp_path / "BIRD-Interact-ADK"
    _write_kb(adk / "bird-interact-lite", "toy_db", KB_ROWS)
    _write_kb(adk / "bird-interact-lite", "flat_db", [{"id": 0, "knowledge": "x"}])
    monkeypatch.setattr(server_mod, "_ADK_DIR", adk)
    return adk


def test_kb_file_added_later_is_picked_up(adk_dir):
    assert server_mod._load_kb_children("late_db") == {}

    _write_kb(adk_dir / "bird-interact-lite", "late_db", KB_ROWS)

    assert server_mod._load_kb_children("late_db") == {0: [1, 2]}


def test_unreadable_kb_file_is_read_again_once_fixed(adk_dir):
    kb_path = adk_dir / "bird-interact-lite" / "toy_db" / "toy_db_kb.jsonl"
    kb_path.write_text("{not json\n")
    assert server_mod._load_kb_children("toy_db") == {}

    _write_kb(adk_dir / "bird-interact-lite", "toy_db", KB_ROWS)

    assert server_mod._load_kb_children("toy_db") == {0: [1, 2]}


def test_a_kb_file_read_in_full_is_still_cached(adk_dir):
    """Unchanged behaviour, kept as a guard: a complete read is reused."""
    assert server_mod._load_kb_children("toy_db") == {0: [1, 2]}

    _write_kb(adk_dir / "bird-interact-lite", "toy_db", [{"id": 9}])

    assert server_mod._load_kb_children("toy_db") == {0: [1, 2]}
    assert "toy_db" in server_mod._kb_children_cache


def _kb_warnings(caplog, db_name: str) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and db_name in r.getMessage()
    ]


def _write_lines(adk: Path, db_name: str, text: str) -> None:
    db_dir = adk / "bird-interact-lite" / db_name
    db_dir.mkdir(parents=True, exist_ok=True)
    (db_dir / f"{db_name}_kb.jsonl").write_text(text)


def test_missing_kb_file_is_logged_once(adk_dir, caplog):
    caplog.set_level("WARNING", logger=server_mod.logger.name)

    assert server_mod._load_kb_children("absent_db") == {}
    assert server_mod._load_kb_children("absent_db") == {}

    warnings = _kb_warnings(caplog, "absent_db")
    assert len(warnings) == 1
    assert str(adk_dir) in warnings[0]


def test_unreadable_kb_file_is_logged_once_and_gives_no_partial_map(adk_dir, caplog):
    caplog.set_level("WARNING", logger=server_mod.logger.name)
    _write_lines(adk_dir, "half_db", json.dumps(KB_ROWS[0]) + "\n{not json\n")

    assert server_mod._load_kb_children("half_db") == {}
    assert server_mod._load_kb_children("half_db") == {}

    assert len(_kb_warnings(caplog, "half_db")) == 1


def test_a_row_that_is_not_an_object_is_a_failed_read(adk_dir):
    _write_lines(adk_dir, "null_db", "null\n")

    assert server_mod._load_kb_children("null_db") == {}


@pytest.mark.parametrize(
    "line",
    [
        '{"id": [1], "children_knowledge": [2]}',  # an unhashable id
        '{"id": 1, "children_knowledge": [[2]]}',  # an unhashable child id
        "[" * 100_000 + "]" * 100_000,  # nesting deep enough for RecursionError
    ],
    ids=["unhashable-id", "unhashable-child", "deep-nesting"],
)
def test_a_malformed_row_is_a_failed_read(adk_dir, line):
    _write_lines(adk_dir, "odd_db", line + "\n")

    assert server_mod._read_kb_children("odd_db") == ("unreadable", {})


def test_a_database_in_both_variants_is_named_once(adk_dir, caplog):
    caplog.set_level("WARNING", logger=server_mod.logger.name)
    _write_kb(adk_dir / "bird-interact-full", "toy_db", [{"id": 5}])

    assert server_mod._load_kb_children("toy_db") == {0: [1, 2]}
    server_mod._kb_children_cache.clear()
    assert server_mod._load_kb_children("toy_db") == {0: [1, 2]}

    both = [w for w in _kb_warnings(caplog, "toy_db") if "in both" in w]
    assert len(both) == 1
    assert "bird-interact-lite and bird-interact-full" in both[0]


def test_startup_summary_says_what_loaded(adk_dir, caplog):
    caplog.set_level("INFO", logger=server_mod.logger.name)
    _write_lines(adk_dir, "bad_db", "{not json\n")
    # A directory with the KB file's name is not a KB file.
    (adk_dir / "bird-interact-lite" / "dir_db" / "dir_db_kb.jsonl").mkdir(parents=True)

    links = server_mod._check_kb_children(
        ["toy_db", "flat_db", "absent_db", "bad_db", "dir_db", "bad.name"]
    )

    assert links == 2
    summary = [
        r.getMessage() for r in caplog.records if "[kb] startup" in r.getMessage()
    ]
    assert summary == [
        f"[kb] startup: 6 databases under {adk_dir}: 2 read, 1 with "
        "children_knowledge links (1 parents, 2 links); no KB file: absent_db, "
        "dir_db; unreadable: bad_db; rejected names: bad.name"
    ]


def test_empty_map_starts_by_default_and_refuses_when_required(adk_dir, monkeypatch):
    _write_lines(adk_dir, "half_db", json.dumps(KB_ROWS[0]) + "\n{not json\n")
    assert server_mod._check_kb_children(["absent_db", "half_db"]) == 0

    monkeypatch.setenv("BIRD_INTERACT_REQUIRE_KB_CHILDREN", "1")
    with pytest.raises(RuntimeError, match="children_knowledge"):
        server_mod._check_kb_children(["absent_db", "half_db"])
    assert server_mod._check_kb_children(["toy_db"]) == 2


def test_adapter_startup_runs_the_check(adk_dir, monkeypatch, caplog):
    """The lifespan checks its BIRD-Interact databases (not other connectors),
    and a broken KB file doesn't stop it unless links are required."""
    import auto_ontology.utils as ao_utils

    caplog.set_level("INFO", logger=server_mod.logger.name)
    _write_lines(adk_dir, "null_db", "null\n")
    monkeypatch.setattr(ao_utils, "get_data_objects_retriever", lambda: object())
    monkeypatch.setattr(ao_utils, "get_semantic_objects_retriever", lambda: object())
    ingest = types.ModuleType("auto_ontology_eval.ingestion.ingest")
    ingest.database_name_for = lambda cs: cs.rsplit("/", 1)[1]
    ingest.create_connector = lambda cs: object()
    monkeypatch.setitem(sys.modules, "auto_ontology_eval.ingestion.ingest", ingest)
    monkeypatch.setattr(server_mod, "_DATA_RETRIEVER", None)
    monkeypatch.setattr(server_mod, "_SEMANTIC_RETRIEVER", None)
    monkeypatch.setattr(server_mod, "_CONNECTORS", {})
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite:///dev/other_db")
    monkeypatch.setenv(
        "BIRD_INTERACT_CONNECTION_STRINGS",
        "postgresql://db/toy_db,postgresql://db/absent_db,postgresql://db/null_db",
    )

    with TestClient(server_mod.app):
        pass
    assert "other_db" in server_mod._CONNECTORS
    assert any("[kb] startup: 3 databases" in r.getMessage() for r in caplog.records)
    assert not any("other_db" in r.getMessage() for r in caplog.records)

    monkeypatch.setattr(server_mod, "_CONNECTORS", {})
    monkeypatch.setenv("BIRD_INTERACT_CONNECTION_STRINGS", "postgresql://db/absent_db")
    monkeypatch.setenv("BIRD_INTERACT_REQUIRE_KB_CHILDREN", "1")
    with pytest.raises(RuntimeError, match="children_knowledge"):
        with TestClient(server_mod.app):
            pass
