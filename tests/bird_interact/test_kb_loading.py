# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the adapter finds each database's ``<db>_kb.jsonl``, and what it does
when the file isn't there."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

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
