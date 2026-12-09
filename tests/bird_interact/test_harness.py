from unittest.mock import patch

from auto_ontology_eval.bird_interact import harness


def _adapter_env(dotenv: dict, environ: dict, env_defaults: dict | None) -> dict:
    with (
        patch.object(harness, "load_env", return_value=dotenv),
        patch.dict(harness.os.environ, environ, clear=True),
        patch.object(harness.subprocess, "Popen") as popen,
    ):
        harness.start_auto_ontology_adapter(6003, env_defaults=env_defaults)
    return popen.call_args.kwargs["env"]


def test_env_default_applies_when_nothing_sets_it():
    env = _adapter_env({}, {}, {"ASK_OUTPUT_TYPE": "false"})

    assert env["ASK_OUTPUT_TYPE"] == "false"


def test_dotenv_overrides_an_env_default():
    env = _adapter_env({"ASK_OUTPUT_TYPE": "true"}, {}, {"ASK_OUTPUT_TYPE": "false"})

    assert env["ASK_OUTPUT_TYPE"] == "true"


def test_process_environment_overrides_an_env_default():
    env = _adapter_env({}, {"ASK_OUTPUT_TYPE": "true"}, {"ASK_OUTPUT_TYPE": "false"})

    assert env["ASK_OUTPUT_TYPE"] == "true"


def test_no_env_defaults_adds_nothing():
    env = _adapter_env({}, {}, None)

    assert "ASK_OUTPUT_TYPE" not in env
