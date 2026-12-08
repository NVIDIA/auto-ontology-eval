from __future__ import annotations

from scripts.bird_interact.analyze_bird_interact import coin_usage_lines


def _record(agent: str | None, **fields) -> dict:
    return {
        "initial_budget": 14.0,
        "budget_used": 11.0,
        "phase1_passed": True,
        "phase1_submits": 1,
        "phase2_submits": 1,
        "total_reward": 1.0,
        "queries": 2,
        "asks": 1,
        "bird_agent": agent,
        "coins_by_tool": {"ask_user": 2.0, "submit_sql": 6.0},
        **fields,
    }


def test_coin_usage_is_split_by_agent_with_lookups_for_the_unified_one() -> None:
    records = [
        _record(None),
        _record(
            "unified",
            lookups={"knowledge": 3, "information": 1},
            lookups_before_first_ask=4,
        ),
    ]

    text = "\n".join(coin_usage_lines(records))

    assert "coordinator  n=  1" in text
    assert "unified      n=  1" in text
    assert "coins by tool: ask_user=2.00  submit_sql=6.00" in text
    assert "lookups: 4.00/task, 4.00 before the first ask" in text
    assert "lookups: -" in text


def test_c_interact_records_have_no_coin_usage() -> None:
    assert coin_usage_lines([{"max_turn": 5, "phase1_passed": True}]) == []
