import sys

import pytest

from scripts.bird_interact import run_all_bird_interact as runner


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--mode", "a-interact", "--agent", "unified"],
        ["--mode", "a-interact", "--schema-only"],
    ],
)
def test_dashboard_arguments_reach_task_selection(tmp_path, monkeypatch, capsys, flags):
    data = tmp_path / "tasks.jsonl"
    data.write_text("")
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--data",
            str(data),
            "--output",
            "test",
            "--workers",
            "8",
            "--overwrite",
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 1
    assert "No tasks matched" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [["--mode", "c-interact"], ["--agent", "legacy"], ["--agent-port", "unified"]],
)
def test_invalid_runner_options_are_rejected(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["runner", *flags])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
