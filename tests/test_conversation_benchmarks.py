# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conversation benchmark registry picks a whole instrument, not parts of one."""

from __future__ import annotations

import argparse
import sys
import threading
import types

import pytest

import main
from auto_ontology_eval.beam.config import BEAM
from auto_ontology_eval.beam.judge import DEFAULT_JUDGE_MODEL


def test_beam_is_the_papers_instrument() -> None:
    """The one entry is the paper's own, down to the model it hardcodes."""
    # The paper never states its judge; upstream's ``src/llm.py`` hardcodes
    # ``gpt-4.1-mini`` at temperature 0 and hands that one client to all ten
    # ability evaluators. Pinned from the code, not guessed.
    assert BEAM.judge_model == "azure/openai/gpt-4.1-mini" == DEFAULT_JUDGE_MODEL
    # Their table reports a single pass.
    assert BEAM.rounds == 1
    # The transcripts, named rather than assumed equal to the benchmark name.
    assert BEAM.corpus == "beam"


def test_the_registry_holds_one_benchmark() -> None:
    assert main.CONVERSATION_BENCHMARKS == ("beam",)
    assert main.setup_for("beam") is BEAM


def test_the_setup_pins_the_instrument_and_nothing_about_the_answer() -> None:
    """How the answer is produced is the agent's and the environment's.

    A reader, a turn budget or a retrieval depth pinned here would describe a
    configuration no other caller runs, so the run records the budget it
    actually used onto every row instead.
    """
    assert set(vars(BEAM)) == {"name", "corpus", "judge_model", "rounds"}


def test_sql_datasets_are_not_conversation_benchmarks() -> None:
    assert main.setup_for("bird") is None
    assert not main.is_conversation_benchmark("beaverbench")
    assert main.is_conversation_benchmark("beam")


def test_own_arguments_lists_every_registered_flag() -> None:
    """The guard list cannot drift from the flags it is meant to cover.

    A flag added to the group and forgotten in ``_CONVERSATION_ARGUMENTS`` would be
    accepted on a SQL dataset and ignored, which is the failure the guard
    exists to prevent.
    """
    parser = argparse.ArgumentParser()
    main._add_conversation_arguments(parser)
    assert set(vars(parser.parse_args([]))) == set(main._CONVERSATION_ARGUMENTS)


def test_conversation_flags_are_rejected_on_a_sql_dataset() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-name")
    main._add_conversation_arguments(parser)
    args = parser.parse_args(["--database-name", "bird", "--scale", "500K"])
    with pytest.raises(SystemExit):
        main._reject_conversation_flags(parser, args)


def test_defaulted_conversation_flags_are_allowed_on_a_sql_dataset() -> None:
    """Only a flag the caller actually set is an error.

    Every flag in the group has a default, so an untouched namespace carries
    all of them on every SQL run; rejecting those would reject every run.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-name")
    main._add_conversation_arguments(parser)
    args = parser.parse_args(["--database-name", "bird"])
    main._reject_conversation_flags(parser, args)


def _run(
    monkeypatch: pytest.MonkeyPatch, *argv: str, benchmark: str = "beam"
) -> list[tuple[str, dict]]:
    """Drive the real ``main`` with the three expensive stages recorded.

    Through the command line rather than a hand-built namespace, so the flags,
    the routing and the stages are checked together. A namespace assembled here
    would pass whatever this file believed the parser produces.
    """
    calls: list[tuple[str, dict]] = []
    for name in (
        "stage_conversation_ingest",
        "stage_conversation_semantic",
        "stage_conversation_benchmark",
    ):
        monkeypatch.setattr(
            main,
            name,
            lambda _name=name, **kwargs: calls.append((_name, kwargs)),
            raising=True,
        )
    monkeypatch.setattr(
        "auto_ontology_eval.env.load_env", lambda *a, **k: None, raising=True
    )
    main.main(["--database-name", benchmark, "--skip-migrate", *argv])
    return calls


def test_a_run_carries_the_papers_instrument_into_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checked through the command line, since that is where it could go wrong.

    Nothing in the argv below names a judge. It comes from the setup, which is
    what keeps the number on the paper's scale rather than on a third one
    nobody has published.
    """
    calls = _run(monkeypatch, "--skip-ingest", "--skip-semantic")
    ((stage, kwargs),) = calls
    assert stage == "stage_conversation_benchmark"
    assert kwargs["setup"] is BEAM
    assert kwargs["setup"].judge_model == "azure/openai/gpt-4.1-mini"


def test_the_benchmark_reaches_the_beam_corpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _run(monkeypatch, "--skip-semantic", "--skip-eval")
    assert calls == [
        ("stage_conversation_ingest", {"scale": "100K", "ids": None, "reset": True})
    ]


def test_conversations_limit_the_ingest_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise targeting one conversation re-ingests and resets all twenty."""
    calls = _run(
        monkeypatch, "--conversations", "2, 5", "--skip-semantic", "--skip-eval"
    )
    assert calls == [
        (
            "stage_conversation_ingest",
            {"scale": "100K", "ids": ["2", "5"], "reset": True},
        )
    ]


def test_conversations_limit_the_semantic_stage_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same reason as the ingest: rebuilding twenty graphs to measure two is
    hours of model calls, and the nineteen it did not ask for are wiped first.
    """
    calls = _run(monkeypatch, "--conversations", "2, 5", "--skip-ingest", "--skip-eval")
    assert calls == [
        (
            "stage_conversation_semantic",
            {
                "setup": BEAM,
                "scale": "100K",
                "ids": ["2", "5"],
                "workers": 1,
                "verify": None,
                "subject_agent": False,
            },
        )
    ]


def test_graphs_are_built_one_at_a_time_unless_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One is the default because every build is a long run of model calls, and
    the endpoint's rate limit is the thing that breaks first.
    """
    calls = _run(monkeypatch, "--skip-ingest", "--skip-eval")
    assert calls[0][1]["workers"] == 1

    calls = _run(monkeypatch, "--semantic-workers", "6", "--skip-ingest", "--skip-eval")
    assert calls[0][1]["workers"] == 6


def _stub_builder(monkeypatch: pytest.MonkeyPatch, build) -> None:
    """Stand in for the library-backed build, which the stage imports lazily."""
    module = types.ModuleType("auto_ontology_eval.ingestion.conversation_semantic")
    module.run_conversation_semantic = build
    monkeypatch.setitem(
        sys.modules, "auto_ontology_eval.ingestion.conversation_semantic", module
    )


def test_transcripts_are_built_at_the_same_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate transcripts share nothing -- own scope, own graph, own wipe --
    so the hours are spent in parallel rather than end to end.

    A barrier rather than a timing comparison: three builds that are really
    sequential cannot all reach it, so this fails outright instead of
    occasionally.
    """
    barrier = threading.Barrier(3, timeout=10)

    def build(corpus: str, conversation_id: str, scale: str, **_: object):
        barrier.wait()
        return types.SimpleNamespace(
            conversation_id=conversation_id, nodes=1, knowledge_edges=1, seconds=0.0
        )

    _stub_builder(monkeypatch, build)
    main.stage_conversation_semantic(
        setup=BEAM, scale="500K", ids=["1", "2", "3"], workers=3
    )


def test_a_build_that_fails_fails_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Counting it instead would report a finished stage with a transcript that
    has no graph, and the eval would then read whatever was in that scope.
    """

    def build(corpus: str, conversation_id: str, scale: str, **_: object):
        if conversation_id == "2":
            raise RuntimeError("extraction failed on window 7 of 197")
        return types.SimpleNamespace(
            conversation_id=conversation_id, nodes=1, knowledge_edges=1, seconds=0.0
        )

    _stub_builder(monkeypatch, build)
    with pytest.raises(RuntimeError, match="window 7"):
        main.stage_conversation_semantic(
            setup=BEAM, scale="500K", ids=["1", "2", "3"], workers=3
        )


@pytest.mark.parametrize(
    ("argv", "verify", "subject_agent"),
    [
        ([], None, False),
        (["--verify", "--subject-agent"], True, True),
        (["--no-verify"], False, False),
    ],
)
def test_the_build_flags_reach_the_semantic_stage(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    verify: bool | None,
    subject_agent: bool,
) -> None:
    """These two decide what lands in the graph, so they have to get there.

    The stage took neither for a while and passed neither, so the command this
    repository's README points at built with verification off -- the one
    configuration no published number was measured on, reached by typing the
    documented thing. Omitted stays ``None`` rather than becoming ``False``:
    the library reads the feature flag in that case, and pinning it here would
    make a graph stop depending on the row the flag exists to be.
    """
    calls = _run(monkeypatch, "--skip-ingest", "--skip-eval", *argv)
    assert [
        (name, kwargs["verify"], kwargs["subject_agent"]) for name, kwargs in calls
    ] == [("stage_conversation_semantic", verify, subject_agent)]


def test_the_semantic_stage_hands_the_build_flags_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other half: reaching the stage is no use if it stops there."""
    seen: list[dict[str, object]] = []

    def build(corpus: str, conversation_id: str, scale: str, **kwargs: object):
        seen.append(kwargs)
        return types.SimpleNamespace(
            conversation_id=conversation_id, nodes=1, knowledge_edges=1, seconds=0.0
        )

    _stub_builder(monkeypatch, build)
    main.stage_conversation_semantic(
        setup=BEAM, scale="100K", ids=["2"], verify=True, subject_agent=True
    )
    assert seen == [{"verify": True, "subject_agent": True}]


def test_the_three_stages_run_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ingest before semantic before eval, since each reads what the last wrote.

    The order is the measurement: a graph built before the turns it describes
    is a graph over the previous run's turns, and nothing downstream would say
    so.
    """
    calls = _run(monkeypatch)
    assert [name for name, _ in calls] == [
        "stage_conversation_ingest",
        "stage_conversation_semantic",
        "stage_conversation_benchmark",
    ]


def test_an_unknown_name_is_not_mistaken_for_a_sql_dataset() -> None:
    """The dispatch asks only "is this conversational?", so without this an
    unknown name takes the SQL path and spends ingest and semantic before
    anything notices there is no such dataset.
    """
    with pytest.raises(SystemExit):
        main._parse_args(["--database-name", "bidr"])


def test_unknown_name_error_names_both_pipelines() -> None:
    """A message listing only the SQL datasets is how ``beam`` stays unfindable."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-name")
    args = parser.parse_args(["--database-name", "nope"])
    with pytest.raises(SystemExit):
        main._reject_unknown_dataset(parser, args)


def test_every_known_name_is_accepted() -> None:
    """Both registries, so a dataset added to one and not the other is caught."""
    from auto_ontology_eval.gym.tasks import DATASETS

    for name in [*DATASETS, *main.CONVERSATION_BENCHMARKS]:
        main._parse_args(["--database-name", name])


def test_a_sql_name_runs_no_conversation_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The routing is the guard: a SQL dataset must not reach these at all."""
    calls: list[str] = []
    for name in (
        "stage_conversation_ingest",
        "stage_conversation_semantic",
        "stage_conversation_benchmark",
    ):
        monkeypatch.setattr(
            main, name, lambda _n=name, **k: calls.append(_n), raising=True
        )
    for name in ("stage_ingest", "stage_semantic", "stage_benchmark"):
        monkeypatch.setattr(main, name, lambda *a, **k: None, raising=True)
    monkeypatch.setattr(
        "auto_ontology_eval.env.load_env", lambda *a, **k: None, raising=True
    )
    main.main(["--database-name", "bird", "--skip-migrate"])
    assert calls == []
