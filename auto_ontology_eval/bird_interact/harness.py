# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client-side helpers for ``scripts/bird_interact/run_all_bird_interact.py``.

Reading ``.env``, waiting for a service's ``/health``, posting JSON, and
starting the Auto Ontology adapter.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from auto_ontology_eval.paths import REPO_ROOT


def load_env(dotenv_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not dotenv_path.exists():
        return env
    for line in dotenv_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip()
    return env


def check_health(url: str, label: str, timeout: int) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=3.0)
            if r.status_code == 200:
                print(f"  [OK] {label}")
                return True
        except Exception:
            pass
        time.sleep(1)
    print(f"  [FAIL] {label} not healthy after {timeout}s", file=sys.stderr)
    return False


def post(url: str, payload: dict, timeout: float = 120.0) -> dict:
    r = httpx.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def start_auto_ontology_adapter(
    port: int,
    log_path: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.Popen:
    """Serve ``auto_ontology_eval.bird_interact.server`` on *port* with the repo's ``.env``.

    Output goes to *log_path* when given, otherwise to this process's terminal.
    ``.env`` wins over the environment; *env_overrides* win over both.
    """
    dotenv_vars = load_env(REPO_ROOT / ".env")
    env = {
        **os.environ,
        **dotenv_vars,
        **(env_overrides or {}),
    }
    log_file = open(log_path, "w") if log_path else None
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "auto_ontology_eval.bird_interact.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "info",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_file,
        stderr=log_file,
    )
    return proc
