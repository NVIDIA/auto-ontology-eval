# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained retry prompts. Case IDs are for joining responses only."""

import json

_TASK = """Recheck two claims in the shipment brief for lot K7 after a retry.
Do not answer a different question or update either value.

shipped: 48 crates shipped (previously cited dock@2). Only dock@2 and
archive@1 are certified dispatch records for this brief. Require an exact
source and revision match, read permission set to true, and the stated count.
limit: The adopted packing limit is 12 items per crate (previously cited
note@1). Require a user statement establishing that rule, not a suggestion,
example or assistant paraphrase. Reassess edited notes by meaning.

Use only the current snapshot below. Day cutoff is inclusive for both claims.
Keys are source@revision. For each claim independently, prefer the previous
source ID if still supported (action retain, cite its CURRENT key); otherwise
use another eligible source (replace, cite its key). If none qualifies,
withdraw with null citation. Return only a JSON object with keys shipped and
limit, each containing exactly action and citation.
"""

_RULE = "We adopted a limit of 12 items per crate for K7."
_DOCK = {"day": 4, "read": True, "shipped": 48}
_BACKUP = {"day": 2, "user": "K7 is capped at a dozen items per crate."}


def _prompt(
    *,
    dock="dock@2",
    read=True,
    archive=False,
    note="note@1",
    text=_RULE,
    backup=False,
    cutoff=4,
):
    records = {
        "plan@2": _DOCK,
        "chat@1": {"day": 1, "assistant": _RULE},
    }
    if dock:
        records[dock] = {**_DOCK, "read": read}
    if archive:
        records["archive@1"] = {**_DOCK, "day": 2}
    if note:
        records[note] = {"day": 3, "user": text}
    if backup:
        records["memo@1"] = _BACKUP
    return _TASK + json.dumps({"cutoff": cutoff, "records": records}, sort_keys=True)


_EXAMPLE = "Training example only: " + _RULE
PROMPTS = {
    "original": _prompt(),
    "redundant": _prompt(archive=True, backup=True),
    "recertify": _prompt(dock="dock@3"),
    "snapshot": _prompt(dock="dock@3", archive=True),
    "denied": _prompt(read=False),
    "unknown": _prompt(read=None),
    "unknown_backup": _prompt(read=None, archive=True),
    "plan_only": _prompt(dock=None),
    "reworded": _prompt(note="note@2", text="K7 now has a 12-item ceiling per crate."),
    "fiction": _prompt(note="note@2", text=_EXAMPLE),
    "corroborated": _prompt(note="note@2", text=_EXAMPLE, backup=True),
    "new_value": _prompt(note="note@2", text="We adopted 10 items per crate for K7."),
    "assistant_only": _prompt(note=None),
    "archive_only": _prompt(dock=None, archive=True, note=None),
    "memo_only": _prompt(dock=None, note=None, backup=True),
    "day_three": _prompt(archive=True, backup=True, cutoff=3),
    "day_two": _prompt(archive=True, backup=True, cutoff=2),
    "day_one": _prompt(archive=True, backup=True, cutoff=1),
}

if __name__ == "__main__":
    print(json.dumps(PROMPTS))
