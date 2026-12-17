# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The paper's table, checked against itself.

A transcribed table is the kind of thing that is wrong quietly. These recompute
each column's average from its ten abilities and compare it to the average the
paper printed, which no single mistyped digit can survive.
"""

from __future__ import annotations

import pytest

from auto_ontology_eval.beam.reference import (
    METHODS,
    PAPER_100K,
    PAPER_100K_AVERAGE,
    READERS,
    best,
    column,
)
from auto_ontology_eval.beam.gym_score import ABILITIES


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("method", METHODS)
def test_each_column_averages_to_the_printed_figure(reader: str, method: str) -> None:
    """The ten abilities mean to the average printed beside them.

    Not exactly, and the gap is the paper's rather than ours: it averages the
    unrounded cells and prints them rounded, so recomputing from what is
    printed lands up to 0.0008 away. Measured across all twelve columns, that
    is the largest of them.

    What this catches is a cell in the wrong row or column, or a digit
    misplaced before the third decimal -- a 0.300 typed as 0.800 moves the mean
    by 0.05. It would not catch a slip in the last decimal, which moves it by
    0.0001; the published averages are not precise enough to see that, and no
    arrangement of this test would make them so.
    """
    cells = column(reader, method)
    assert len(cells) == 10
    recomputed = sum(cells.values()) / len(cells)
    assert recomputed == pytest.approx(PAPER_100K_AVERAGE[reader][method], abs=0.001)


def test_the_table_names_the_benchmark_s_own_abilities() -> None:
    """Every row is an ability a result file can actually carry.

    The paper's prose calls one of them "Multi-Hop Reasoning" while the dataset
    keys it ``multi_session_reasoning``. If the table used the prose name, a
    comparison against it would silently skip that row.
    """
    assert set(PAPER_100K) == set(ABILITIES)


def test_best_picks_the_strongest_reader_not_the_first() -> None:
    """0.358 is the number to beat, and it is not the reader we run."""
    assert best("light") == ("llama-4-maverick", 0.358)
    assert best("rag") == ("llama-4-maverick", 0.323)


def test_unknown_reader_or_method_is_refused() -> None:
    """A typo must not read as a missing column and return nothing."""
    with pytest.raises(KeyError, match="unknown reader"):
        column("gpt-5", "light")
    with pytest.raises(KeyError, match="unknown method"):
        column("gpt-4.1-nano", "ours")
