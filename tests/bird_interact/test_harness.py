from unittest.mock import patch

from auto_ontology_eval.bird_interact import harness


def _adapter_env(dotenv: dict, environ: dict, env_overrides: dict | None) -> dict:
    with (
        patch.object(harness, "load_env", return_value=dotenv),
        patch.dict(harness.os.environ, environ, clear=True),
        patch.object(harness.subprocess, "Popen") as popen,
    ):
        harness.start_auto_ontology_adapter(6003, env_overrides=env_overrides)
    return popen.call_args.kwargs["env"]


def test_dotenv_overrides_the_process_environment():
    env = _adapter_env({"BIRD_SCHEMA_ONLY": "1"}, {"BIRD_SCHEMA_ONLY": "0"}, None)

    assert env["BIRD_SCHEMA_ONLY"] == "1"


def test_env_overrides_win_over_dotenv_and_environment():
    env = _adapter_env(
        {"BIRD_SCHEMA_ONLY": "1"}, {"BIRD_SCHEMA_ONLY": "1"}, {"BIRD_SCHEMA_ONLY": "0"}
    )

    assert env["BIRD_SCHEMA_ONLY"] == "0"
