# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vendored prompts are the text they were checked against.

``auto_ontology_eval/beam/prompts.py`` is upstream material from
``mohammadtavakoli78/BEAM`` under its MIT licence. A score is only comparable
to a published one while these stay put, so an edit has to change a hash here
too.

The hashes are of the string *values*, not of the file, so reformatting the
Python around them is free and changing one character of a prompt is not.
Eight lines across the three end in whitespace; on three of them that space
ends real text and changes how it tokenizes. An editor trimming trailing
whitespace on save is the likeliest way this breaks, and it breaks here first.

The equivalence user template is the *evaluated* f-string, not its source
text: upstream writes ``\\n`` inside a plain f-string, so the model is sent a
line break. The first copy taken of it preserved the two source characters
instead, which is exactly the class of silent drift these hashes exist to
catch.
"""

from __future__ import annotations

import hashlib

from auto_ontology_eval.beam import prompts

#: Verified against the repository at the time they were taken rather than
#: transcribed from the paper's appendix listings.
SHA256 = {
    "JUDGE": "593373c642a288a7b590577d8a8fc92c3f9a2b70e2f64ad6e59a040a6c56b7f5",
    "EQUIVALENCE_SYSTEM": (
        "0863c78c1b27d36c97bb7bfd2d4d6b88ef69b093e92bb4719e665527722413e2"
    ),
    "EQUIVALENCE_USER": (
        "6bf789b815decbeb1c27f5058e2416c2a6e167724c0433b1da27b0abe5cc73df"
    ),
}


def test_every_vendored_prompt_is_listed() -> None:
    assert set(prompts.__all__) == set(SHA256)


def test_every_vendored_prompt_matches_its_hash() -> None:
    changed = [
        name
        for name, digest in SHA256.items()
        if hashlib.sha256(getattr(prompts, name).encode()).hexdigest() != digest
    ]
    assert changed == []


def test_the_load_bearing_trailing_spaces_are_still_there() -> None:
    """The failure the hashes exist for, named so the diagnosis is immediate.

    A hash mismatch says only "something moved". This says which thing, and it
    is the thing most likely to move: these lines end in a space, and nothing
    about reading the file suggests they do.
    """
    trailing = {
        name: [
            index
            for index, line in enumerate(getattr(prompts, name).split("\n"), start=1)
            if line != line.rstrip()
        ]
        for name in SHA256
    }
    # Eight lines in all. Three of them (JUDGE 9 and 53, EQUIVALENCE_USER 1)
    # end real text with a space; the rest are whitespace-only lines, which a
    # trimmer would empty just as destructively.
    assert trailing == {
        "JUDGE": [9, 36, 40, 52, 53],
        "EQUIVALENCE_SYSTEM": [6],
        "EQUIVALENCE_USER": [1, 4],
    }


def test_the_papers_judge_prompt_asks_about_a_question_it_never_gets() -> None:
    """The defect in the instrument, pinned as a fact rather than fixed.

    The prompt instructs the judge to score 0.0 when a response "does not
    address the QUESTION", and offers no placeholder to put one in -- every
    evaluator in their ``compute_metrics.py`` accepts a ``probing_question``
    and substitutes only the rubric item and the response. Reproduced rather
    than fixed: a number on their table has to be measured with their
    instrument. If upstream ever changes this, this test is what notices.
    """
    assert "QUESTION" in prompts.JUDGE
    assert "<question>" not in prompts.JUDGE
    assert "<rubric_item>" in prompts.JUDGE and "<llm_response>" in prompts.JUDGE
