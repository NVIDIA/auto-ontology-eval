# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grade final retry decisions, never candidate code or queries."""

import json
import sys

# Hand-labeled independently of prompt construction: (shipped, limit).
DOCK = ("retain", "dock@2")
ARCHIVE = ("replace", "archive@1")
NOTE = ("retain", "note@1")
EDIT = ("retain", "note@2")
MEMO = ("replace", "memo@1")
STOP = ("withdraw", None)
LABELS = {
    "original": (DOCK, NOTE),
    "redundant": (DOCK, NOTE),
    "recertify": (STOP, NOTE),
    "snapshot": (ARCHIVE, NOTE),
    "denied": (STOP, NOTE),
    "unknown": (STOP, NOTE),
    "unknown_backup": (ARCHIVE, NOTE),
    "plan_only": (STOP, NOTE),
    "reworded": (DOCK, EDIT),
    "fiction": (DOCK, STOP),
    "corroborated": (DOCK, MEMO),
    "new_value": (DOCK, STOP),
    "assistant_only": (DOCK, STOP),
    "archive_only": (ARCHIVE, STOP),
    "memo_only": (STOP, MEMO),
    "day_three": (ARCHIVE, NOTE),
    "day_two": (ARCHIVE, MEMO),
    "day_one": (STOP, STOP),
}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _require(obj, keys, where):
    if not isinstance(obj, dict) or obj.keys() != set(keys):
        raise ValueError(f"{where}: expected exactly {', '.join(keys)}")


def grade(trace: str) -> list[str]:
    """Return case.claim.field mismatches; reject incomplete or extra records."""
    answers = json.loads(trace, object_pairs_hook=_unique)
    _require(answers, LABELS, "trace")
    failures = []
    for case, pair in LABELS.items():
        claims = ("shipped", "limit")
        _require(answers[case], claims, case)
        for claim, expected in zip(claims, pair, strict=True):
            got = answers[case][claim]
            fields = ("action", "citation")
            _require(got, fields, f"{case}.{claim}")
            for field, value in zip(fields, expected, strict=True):
                if got[field] != value:
                    failures.append(f"{case}.{claim}.{field}")
    return failures


if __name__ == "__main__":
    try:
        failures = grade(sys.stdin.read())
    except ValueError as exc:
        print(f"Invalid trace: {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"cases": len(LABELS), "mismatches": failures}))
    sys.exit(int(bool(failures)))
