# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""beaver-table sample values line up with column names, not a name-keyed map."""

from __future__ import annotations

from scripts.seed.seed_beaverbench import _value_examples_by_column


def test_example_columns_follow_column_name_order() -> None:
    names = ["FCLT_ORGANIZATION_KEY", "DLC_KEY"]
    raw = '[[101, 102, 103], ["D_RESDEV", "D_MECHE", "D_UNDEF"]]'

    assert _value_examples_by_column(names, raw) == [
        ["101", "102", "103"],
        ["D_RESDEV", "D_MECHE", "D_UNDEF"],
    ]


def test_empty_and_missing_samples_stay_unset() -> None:
    names = ["A", "B", "C"]

    assert _value_examples_by_column(names, [[], None, ["x"]]) == [
        None,
        None,
        ["x"],
    ]


def test_name_keyed_examples_still_match() -> None:
    assert _value_examples_by_column(
        ["CODE"], {"CODE": ["18", "20", "18", "20", "18", "99"]}
    ) == [["18", "20", "18", "20", "18"]]
