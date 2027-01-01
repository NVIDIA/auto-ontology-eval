# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Development cases for follow-ups, not a change to any benchmark's scorer."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest

DATA = Path(__file__).parents[1] / "fixtures" / "invoice_followup"
EXPECTED = json.loads((DATA / "expected.json").read_text())


def snapshot(name):
    db = sqlite3.connect(":memory:")
    db.executescript((DATA / "base.sql").read_text())
    if name == "changed":
        db.executescript((DATA / "change.sql").read_text())
    db.execute("PRAGMA query_only = ON")
    return db


def rows(db, query):
    return Counter(db.execute(query))


def expected(name, task):
    return Counter(map(tuple, EXPECTED[name][task]))


# Two different correct formulations. One counts lines by invoice first;
# the other counts them in a correlated subquery.
GROUPED = """
    SELECT {role}, SUM(amount_cents), SUM(COALESCE(n, 0))
    FROM invoices LEFT JOIN (
        SELECT company, number, COUNT(*) AS n
        FROM lines GROUP BY company, number
    ) USING (company, number) GROUP BY {role}
"""
CORRELATED = """
    SELECT {role}, SUM(amount_cents), SUM((
        SELECT COUNT(*) FROM lines l
        WHERE l.company = i.company AND l.number = i.number
    )) FROM invoices i GROUP BY {role}
"""
DETAIL = """
    SELECT billed, amount_cents FROM invoices JOIN lines USING (company, number)
"""


@pytest.mark.parametrize("name", ["base", "changed"])
def test_followup_retains_totals(name):
    questions = json.loads((DATA / "questions.json").read_text())
    assert list(questions) == ["billed", "followup", "delivery", "detail"]
    assert EXPECTED[name].keys() == questions.keys()
    with closing(snapshot(name)) as db:
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        billed = rows(
            db, "SELECT billed, SUM(amount_cents) FROM invoices GROUP BY billed"
        )
        assert billed == expected(name, "billed")
        assert rows(db, DETAIL) == expected(name, "detail")
        for query in (GROUPED, CORRELATED):
            answer = rows(db, query.format(role="billed"))
            assert answer == expected(name, "followup")
            assert Counter(r[:2] for r in answer.elements()) == billed
            assert rows(db, query.format(role="delivered")) == expected(
                name, "delivery"
            )


@pytest.mark.parametrize(
    "task, query",
    [
        (
            "followup",
            """SELECT billed, SUM(amount_cents), COUNT(line_id)
          FROM invoices LEFT JOIN lines USING (company, number) GROUP BY billed""",
        ),
        (
            "followup",
            GROUPED.replace("SUM(amount_cents)", "SUM(DISTINCT amount_cents)").format(
                role="billed"
            ),
        ),
        ("followup", GROUPED.replace("LEFT JOIN", "JOIN").format(role="billed")),
        (
            "followup",
            CORRELATED.replace("l.company = i.company AND ", "").format(role="billed"),
        ),
        ("delivery", GROUPED.format(role="billed")),
        ("detail", DETAIL.replace("SELECT", "SELECT DISTINCT")),
    ],
    ids=[
        "repeated-sum",
        "distinct-amount",
        "lost-invoice",
        "partial-key",
        "stale-role",
        "lost-lines",
    ],
)
def test_changed_data_separates_wrong_answers(task, query):
    with closing(snapshot("base")) as base, closing(snapshot("changed")) as changed:
        assert rows(base, query) == expected("base", task)
        result = rows(changed, query)
        assert result and result != expected("changed", task)
        if task == "detail":
            # A set comparison cannot catch this loss of legitimate repeated facts.
            assert set(result) == set(expected("changed", task))
