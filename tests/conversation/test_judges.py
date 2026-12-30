# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Other systems' BEAM judges: their prompts stay theirs, and they score as they do."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from auto_ontology_eval.beam import rejudge
from auto_ontology_eval.beam.judges import (
    _cognee_prompt,
    _mastra_prompt,
    _mem0_prompt,
    nugget,
)

#: Of the string values, so reformatting the files around them is free.
SHA256 = {
    "mastra": "d349c9a8559bed9c14bfe2e624212225b09218ff864258a739229c15f4c8e869",
    "cognee": "f9028c0b2ea9064b786a2c62120b90f91f5cb2b4c5715975546c019134eb0eca",
    "cognee_system": "1274f82d48341fdee973d47bf327c3e2efb07f01727e1136175c32e65390de74",
    "mem0": "0f98ca4ba6e4329445b5b9769f23a132a4c5633bc44d521b7e8efbb278368ba4",
    "mem0_system": "88af8076015217ee2f4bb2b114d17d284d6d546e73fbb71949935fa8c3065f24",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("mastra", _mastra_prompt.JUDGE),
        ("cognee", _cognee_prompt.JUDGE),
        ("cognee_system", _cognee_prompt.SYSTEM),
        ("mem0", _mem0_prompt.JUDGE),
        ("mem0_system", _mem0_prompt.SYSTEM),
    ],
)
def test_the_vendored_prompts_are_the_upstream_text(name: str, text: str) -> None:
    assert _sha(text) == SHA256[name]


def test_mastra_fills_the_way_javascript_replace_does() -> None:
    filled = nugget._mastra_fill("Q?", "item", "costs $& and $$5")
    assert "costs <llm_response> and $5" in filled
    assert "Q?" in filled
    assert "<question>" not in filled


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        ('{"score": 0.8, "reason": "ok"}', 1.0),
        ('```json\n{"score": "0.5"}\n```', 0.5),
        ('{"score": 0.2}', 0.0),
        ('not json but "score": 0.9', 1.0),
        ("nothing", 0.0),
        ('{"score": "1_0"}', 0.0),
    ],
)
def test_mastra_reads_a_reply_as_its_harness_does(reply: str, score: float) -> None:
    assert nugget._mastra_read(reply)[0] == score


@pytest.mark.parametrize(
    ("reply", "score"),
    [('{"score": 0.9}', 1.0), ("I give it 0.5", 0.5), ("1.0 overall", 1.0), ("x", 0.0)],
)
def test_mem0_falls_back_to_the_numbers_in_the_text(reply: str, score: float) -> None:
    assert nugget._mem0_read(reply)[0] == score


def _rows() -> list[dict]:
    return [
        {
            "conversation_id": "1",
            "ability": "summarization",
            "question_index": 0,
            "difficulty": "easy",
            "question": "Summarize?",
            "response": "An answer.",
            "rubric": ["first", "second"],
        },
        {
            "conversation_id": "1",
            "ability": "event_ordering",
            "question_index": 0,
            "difficulty": "easy",
            "question": "In what order?",
            "response": "A then B.",
            "rubric": ["A comes first", "The response should put B second"],
        },
    ]


def _scripted(replies: dict[str, str]):
    asked: list[tuple[str, str | None]] = []

    def ask(prompt: str, *, system: str | None = None) -> str:
        asked.append((prompt, system))
        for marker, reply in replies.items():
            if marker in prompt:
                return reply
        return '{"score": 0.0}'

    return ask, asked


def test_a_nugget_judge_averages_its_items_and_names_itself(tmp_path: Path) -> None:
    ask, asked = _scripted({"first": '{"score": 1}', "second": '{"score": 0.5}'})

    summary = nugget.judge_with_nuggets(
        "mem0",
        answers_dir=tmp_path / "answers",
        out_dir=tmp_path / "out",
        scale="100K",
        rows=_rows()[:1],
        ask=ask,
    )

    assert summary["judge"] == "mem0"
    assert summary["judge_model"] == "azure/openai/gpt-5"
    assert summary["overall"] == pytest.approx(0.75)
    assert all(system == _mem0_prompt.SYSTEM for _, system in asked)
    verdicts = [
        json.loads(line)
        for line in (tmp_path / "out" / "100K" / "agent_r1.jsonl")
        .read_text()
        .splitlines()
    ]
    assert verdicts[0]["judge_source"] == "mem0 memory-benchmarks"
    assert (tmp_path / "out" / "100K" / "agent_r1_summary.json").is_file()


def test_cognee_averages_its_rounds(tmp_path: Path) -> None:
    ask, _ = _scripted({"first": '{"score": 1}', "second": '{"score": 1}'})

    summary = nugget.judge_with_nuggets(
        "cognee",
        answers_dir=tmp_path,
        out_dir=tmp_path / "out",
        scale="100K",
        rows=_rows()[:1],
        ask=ask,
    )

    assert summary["rounds"] == 4
    assert summary["overall"] == 1.0
    assert (tmp_path / "out" / "100K" / "agent_r1_j4.jsonl").is_file()


def test_a_failed_call_scores_zero_where_the_harness_catches_it(tmp_path: Path) -> None:
    def broken(prompt: str, *, system: str | None = None) -> str:
        raise RuntimeError("down")

    summary = nugget.judge_with_nuggets(
        "mem0",
        answers_dir=tmp_path,
        out_dir=tmp_path / "out",
        scale="100K",
        rows=_rows()[:1],
        ask=broken,
    )

    assert summary["overall"] == 0.0
    assert summary["failed_items"] == 2


def test_a_failed_call_fails_the_question_under_mastra(tmp_path: Path) -> None:
    def broken(prompt: str, *, system: str | None = None) -> str:
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        nugget.judge_with_nuggets(
            "mastra",
            answers_dir=tmp_path,
            out_dir=tmp_path / "out",
            scale="100K",
            rows=_rows()[:1],
            ask=broken,
        )


def test_hindsight_reframes_event_ordering_items() -> None:
    rubric = nugget._hindsight_rubric(_rows()[1])
    assert rubric == [
        "LLM response should mention: A comes first",
        "The response should put B second",
    ]


def test_hindsight_needs_its_own_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--source"):
        nugget._from_checkout(None)
    other = tmp_path / "beam.py"
    other.write_text("def _rubric_item_score(): pass\n")
    with pytest.raises(ValueError, match="f98e7c5"):
        nugget.hindsight_template(other)


def test_hindsight_fills_its_f_string_as_python_would() -> None:
    fill = nugget._hindsight_fill('Q: {query} A: {answer} R: {rubric_item} {{"score"}}')
    assert fill("q", "r", "a") == 'Q: q A: a R: r {"score"}'


def test_another_judge_needs_its_own_output_directory(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rejudge.main([str(tmp_path), "--judge", "mastra"])
    with pytest.raises(SystemExit):
        rejudge.main([str(tmp_path), "--judge", "omnimem", "--out", str(tmp_path)])


def test_a_judge_sets_what_the_agent_answers_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology_eval.beam import judges

    monkeypatch.setenv("CONVERSATION_CONTRADICTION_ASK_ENABLED", "false")
    judges.apply_answer_settings("mastra")
    assert judges.os.environ["CONVERSATION_CONTRADICTION_ASK_ENABLED"] == "true"
    assert judges.apply_answer_settings("beam") == {}


def test_a_rejudging_finds_answers_made_without_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology_eval.beam import judges

    assert judges.missing_answer_settings(tmp_path, "mastra") is None

    monkeypatch.delenv("CONVERSATION_CONTRADICTION_ASK_ENABLED", raising=False)
    judges.record_answer_settings(tmp_path, "beam")
    assert judges.missing_answer_settings(tmp_path, "mastra") == {
        "CONVERSATION_CONTRADICTION_ASK_ENABLED": "true"
    }
    assert judges.missing_answer_settings(tmp_path, "mem0") == {}

    monkeypatch.setenv("CONVERSATION_CONTRADICTION_ASK_ENABLED", "true")
    judges.record_answer_settings(tmp_path, "mastra")
    assert judges.missing_answer_settings(tmp_path, "mastra") == {}
