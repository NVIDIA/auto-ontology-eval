# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The harness around the judge: pooling rounds, failing loudly, staying in scope.

None of this scores anything. It is the machinery that decides whether a set
of scores may be averaged at all, which is the part that can turn a partial
run into a number nobody notices is wrong.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


class TestOrderingMetric:
    """Both event-ordering numbers reach the summary, and neither contaminates
    the other.

    The headline scores event ordering by nuggets, for parity with the vendors.
    The paper scores it by tau. A run reports both because a reader comparing
    against a published table has to know which table it was built with.
    """

    @staticmethod
    def _rows(tau: float) -> tuple[list[dict], list[tuple[str, str, float]]]:
        """One ability scored 1.0, event ordering scored 0.6 by its nuggets."""
        results = [
            {"ability": "abstention", "score": 1.0},
            {"ability": "event_ordering", "score": 0.6, "ordering": {"tau_norm": tau}},
        ]
        scored = [("1", r["ability"], r["score"]) for r in results]
        return results, scored

    def test_the_paper_metric_overall_swaps_only_event_ordering(self) -> None:
        from auto_ontology_eval.beam.run import _ordering_metric

        results, scored = self._rows(0.2)
        got = _ordering_metric(results, scored)

        assert got["event_ordering_tau_norm"] == pytest.approx(0.2)
        # Abstention keeps its nugget score; only event ordering is replaced.
        assert got["overall_paper_metric"] == pytest.approx((1.0 + 0.2) / 2)

    def test_a_run_without_event_ordering_reports_no_paper_metric(self) -> None:
        """Not zero, and not the headline wearing another name.

        A partial run that never asked an ordering question has no tau to
        report, and a ``overall_paper_metric`` equal to the headline would read
        as though the paper's metric had agreed with it.
        """
        from auto_ontology_eval.beam.run import _ordering_metric

        assert _ordering_metric([{"ability": "abstention", "score": 1.0}], []) == {}


def test_rounds_must_all_score_the_expected_questions() -> None:
    """Pooling them would compare two question sets and call it noise."""
    from auto_ontology_eval.beam.run import _require_one_question_set

    expected = ["2/abstention/0", "2/abstention/1", "2/summarization/0"]
    _require_one_question_set(
        [{"question_keys": expected}, {"question_keys": expected}], expected
    )
    # Equal counts, different questions.
    with pytest.raises(RuntimeError, match=r"r2 \(missing 1, extra 1\)"):
        _require_one_question_set(
            [
                {"question_keys": expected[:2]},
                {"question_keys": [expected[0], expected[2]]},
            ],
            expected[:2],
        )
    # The same question lost in every round still leaves the score too high.
    with pytest.raises(RuntimeError, match="missing 1"):
        _require_one_question_set(
            [{"question_keys": expected[:2]}, {"question_keys": expected[:2]}],
            expected,
        )


def test_a_failed_question_fails_the_run_after_writing_the_rest(
    tmp_path: Path,
) -> None:
    """Leaving it out would score the run over the questions that survived."""
    from auto_ontology_eval.beam.run import _run_concurrently

    def work(row: dict[str, str]) -> dict[str, str]:
        if row["id"] == "bad":
            raise ValueError("boom")
        return row

    out = tmp_path / "rows.jsonl"
    rows = [{"id": "a"}, {"id": "bad"}, {"id": "b"}]
    with pytest.raises(RuntimeError, match="1 of 3"):
        _run_concurrently(rows, work, out=out, workers=2, verb="judged")
    assert sorted(json.loads(line)["id"] for line in out.read_text().splitlines()) == [
        "a",
        "b",
    ]


@pytest.mark.parametrize("limit", [None, 1])
def test_judge_refuses_incomplete_answers_before_calling_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | None
) -> None:
    from auto_ontology_eval.beam import run

    planned = [{"conversation_id": "1"}, {"conversation_id": "2"}]
    run._write_plan("100K", "audit", tmp_path, planned)
    run.answers_path("100K", "audit", tmp_path).write_text(
        json.dumps(planned[0]) + "\n", encoding="utf-8"
    )

    def unexpected_judge(**kwargs):
        pytest.fail(
            "an incomplete answers file must be rejected before starting the judge"
        )

    monkeypatch.setattr(run, "make_ask", unexpected_judge)
    with pytest.raises(RuntimeError, match=r"1 answer\(s\).*2 question\(s\)"):
        run.judge_answers(
            scale="100K",
            tag="audit",
            judge_model="offline",
            limit=limit,
            results_dir=tmp_path,
        )
    assert not (tmp_path / "100K" / "audit_summary.json").exists()


@pytest.mark.parametrize(
    ("write_plan", "limit", "expected"), [(True, 1, 1), (False, None, 2)]
)
def test_judge_scores_deliberate_subsets_and_legacy_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_plan: bool,
    limit: int | None,
    expected: int,
) -> None:
    from auto_ontology_eval.beam import run

    rows = [
        {
            "conversation_id": "1",
            "ability": "abstention",
            "question_index": index,
            "question": "What was said?",
            "difficulty": "easy",
            "response": "The rubric answer",
            "rubric": ["The rubric answer"],
        }
        for index in range(2)
    ]
    if write_plan:
        run._write_plan("100K", "audit", tmp_path, rows)
    answers = run.answers_path("100K", "audit", tmp_path)
    answers.parent.mkdir(parents=True, exist_ok=True)
    answers.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    monkeypatch.setattr(
        run,
        "make_ask",
        lambda **kwargs: lambda *a, **k: '{"score": 1, "reason": "match"}',
    )
    monkeypatch.setattr(run, "_graph_provenance", lambda ids, scale: {})

    summary = run.judge_answers(
        scale="100K",
        tag="audit",
        judge_model="offline",
        limit=limit,
        results_dir=tmp_path,
    )

    assert summary["questions_scored"] == expected
    assert summary["overall"] == 1.0


def _retrieve(content: str) -> dict[str, str]:
    return {"role": "tool", "name": "retrieve", "content": content}


def test_the_agent_must_only_see_its_own_conversation() -> None:
    from auto_ontology_eval.beam.run import require_own_conversation

    own = _retrieve('<turn n="3" conversation="2" session="1">hi</turn>')
    require_own_conversation([own, _retrieve("no turns here")], "2")

    leaked = _retrieve('<turn n="9" conversation="7">elsewhere</turn>')
    with pytest.raises(RuntimeError, match=r"\['7'\]"):
        require_own_conversation([own, leaked], "2")


def test_a_turn_quoted_in_the_agent_answer_is_not_a_retrieval() -> None:
    """Only tool observations are what the search returned."""
    from auto_ontology_eval.beam.run import require_own_conversation

    said = {"role": "ai", "content": '<turn conversation="7">'}
    require_own_conversation([said], "2")


class TestGraphProvenance:
    """How a graph was built, recorded at build time and read back at score time.

    This exists because of a specific failure: conversation 2's graph was built
    with flags nobody wrote down, and months later the only way to find out
    what they were was to read old chat logs -- which gave the wrong answer
    twice before the right one.
    """

    def test_a_build_records_the_settings_that_ran(self, tmp_path: Path) -> None:
        from auto_ontology_eval.ingestion.conversation_semantic import (
            _record_provenance,
            read_provenance,
        )

        class Result:
            conversation_id = "2"
            nodes = 416
            knowledge_edges = 179
            semantic_edges = 61
            seconds = 1234.56

        _record_provenance(
            database_name="beam_100K_2",
            corpus="beam",
            revision="100K",
            conversation_id="2",
            relate=True,
            verify=True,
            subject_agent=True,
            window_chars=12000,
            result=Result(),  # type: ignore[arg-type]
            graphs_dir=tmp_path,
        )

        record = read_provenance("beam_100K_2", tmp_path)
        assert record is not None
        assert record["verify"] is True
        assert record["subject_agent"] is True
        assert record["window_chars"] == 12000
        assert record["nodes"] == 416
        # The distribution is auto-ontology-server; asking for any other name
        # is swallowed and leaves every record unable to say what built it.
        assert record["library"] is not None

    def test_an_unbuilt_scope_reads_as_unknown_not_as_all_off(
        self, tmp_path: Path
    ) -> None:
        """The distinction the whole record exists to make."""
        from auto_ontology_eval.ingestion.conversation_semantic import read_provenance

        assert read_provenance("beam_100K_7", tmp_path) is None

    def test_graphs_built_differently_are_reported(self, caplog) -> None:
        from auto_ontology_eval.beam.run import _warn_on_mixed_graphs

        settings = {"verify": True, "subject_agent": True, "window_chars": 12000}
        with caplog.at_level("WARNING"):
            _warn_on_mixed_graphs(
                {
                    "graphs": {
                        "1": settings,
                        "2": {**settings, "verify": False},
                        "3": None,
                    }
                }
            )
        text = caplog.text
        assert "No build record" in text and "3" in text
        assert "not built alike" in text
        assert "verify=False" in text

    def test_one_way_of_building_warns_about_nothing(self, caplog) -> None:
        from auto_ontology_eval.beam.run import _warn_on_mixed_graphs

        settings = {"verify": True, "subject_agent": True, "window_chars": 12000}
        with caplog.at_level("WARNING"):
            _warn_on_mixed_graphs({"graphs": {"1": settings, "2": dict(settings)}})
        assert caplog.text == ""
