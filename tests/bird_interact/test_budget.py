from auto_ontology_eval.bird_interact.budget import (
    PHASE1_QUERY_FLOOR,
    Budget,
    MeteredConnector,
    ask_keep,
)


class _Base:
    def execute(self, sql):
        return [(1,)]


def _connector(
    left: float, phase: int = 1, reserve: float = 0.0
) -> tuple[MeteredConnector, Budget]:
    budget = Budget.start(left)
    return MeteredConnector(
        _Base(),
        budget,
        lambda sql, charged: None,
        reserve=reserve,
        phase=lambda: phase,
    ), budget


def test_phase1_status_shows_the_balance_and_asks_to_keep_a_phase2_reserve():
    connector, _ = _connector(12.0, reserve=PHASE1_QUERY_FLOOR)

    status = connector.cost_status()

    assert status.startswith("BUDGET: 12 coins left.")
    assert "run_sql costs 1 coin" in status
    assert "at least 6 coins unspent" in status


def test_phase1_status_stops_asking_for_a_reserve_once_the_floor_is_lifted():
    connector, _ = _connector(4.0, reserve=PHASE1_QUERY_FLOOR)
    assert not connector.can_run_queries()

    connector.reserve = 0.0

    status = connector.cost_status()
    assert connector.can_run_queries()
    assert status.startswith("BUDGET: 4 coins left.")
    assert "follow-up" not in status
    assert "unspent" not in status


def test_status_follows_the_balance_as_queries_are_charged():
    connector, _ = _connector(12.0)

    connector.execute("SELECT 1")

    assert connector.cost_status().startswith("BUDGET: 11 coins left.")


def test_phase2_status_has_no_reserve():
    connector, _ = _connector(5.0, phase=2)

    status = connector.cost_status()

    assert status.startswith("BUDGET: 5 coins left for this follow-up.")
    assert "unspent" not in status


def test_status_says_to_submit_when_no_query_is_affordable():
    connector, _ = _connector(0.5)

    assert "Submit your best query now" in connector.cost_status()


def test_queries_stop_being_runnable_when_the_last_coin_is_spent():
    connector, _ = _connector(1.0)

    assert connector.can_run_queries()
    connector.execute("SELECT 1")
    assert not connector.can_run_queries()


def test_an_ask_is_affordable_only_while_it_leaves_a_submission():
    budget = Budget.start(5.0)

    assert budget.can_afford("ask_user", keep=3.0)
    budget.charge("ask_user")
    assert not budget.can_afford("ask_user", keep=3.0)
    assert budget.can_afford("submit_sql")


def test_status_line_names_every_price_and_the_phase2_reserve():
    status = Budget.start(11.0).status_line(phase=1)

    assert status.startswith("BUDGET: 11 coins left.")
    assert "ask_user 2 coins, submit 3" in status
    assert "retrieve is free" in status
    # One reserve, explained once: the retry and the follow-up share it.
    assert "ask while one still leaves 6 coins: one submit to fix this answer" in status
    assert "one for the follow-up question" in status
    assert "keep" not in status


def test_status_line_frees_the_follow_up_coins_after_a_phase1_miss():
    status = Budget.start(7.0).status_line(phase=1, phase1_missed=True)

    assert "ask while one still leaves 3 coins, enough for one more submit" in status
    assert "the coins kept for it are free" in status
    assert ask_keep(1, phase1_missed=True) == 3.0
    assert ask_keep(1, phase1_missed=False) == 6.0
    # Phase 2 has its own retry to keep, whatever Phase 1 did.
    assert ask_keep(2, phase1_missed=True) == 6.0


def test_status_line_in_phase2_drops_the_reserve():
    status = Budget.start(4.0).status_line(phase=2)

    assert status.startswith("BUDGET: 4 coins left for this follow-up.")
    assert status.endswith(
        "ask while one still leaves 6 coins, enough for two submits."
    )
    assert "follow-up question" not in status


def test_status_line_once_spent():
    budget = Budget.start(3.0)
    budget.charge("submit_sql")

    assert budget.status_line().startswith("BUDGET: spent.")
