from auto_ontology_eval.bird_interact.budget import Budget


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
    assert "ask while one still leaves 6 coins, enough for two submits" in status
    assert "keep 6 for it" in status


def test_status_line_in_phase2_drops_the_reserve():
    status = Budget.start(4.0).status_line(phase=2)

    assert status.startswith("BUDGET: 4 coins left for this follow-up.")
    assert "keep" not in status


def test_status_line_once_spent():
    budget = Budget.start(3.0)
    budget.charge("submit_sql")

    assert budget.status_line().startswith("BUDGET: spent.")
