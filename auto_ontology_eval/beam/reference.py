# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The paper's published 100K table, transcribed.

Table 1 of `Beyond a Million Tokens <https://arxiv.org/abs/2510.27246>`_, the
100K block: ten abilities for each of three methods and four readers, plus the
average the paper prints. Here rather than only in the README so a finished run
can be reported next to it without anyone copying numbers by hand, which is how
a metric mismatch went unnoticed for a week.

Transcription is self-checking: ``tests/conversation/test_paper_reference.py``
recomputes each column's average from its ten abilities and compares it to the
average the paper printed. All twelve agree to the last digit, which is strong
evidence the cells are right -- a mistyped ability would have to be cancelled
out by a mistyped average to survive it.

Three things to know before reading a number here against one of ours.

* **These are averages over all twenty 100K conversations.** A run over fewer
  transcripts is not on this table, which is why ``--conversations`` defaults
  to all of them and why a short run warns.
* **The reader is a column, not a detail.** One unchanged RAG setup scores
  0.269 to 0.323 depending only on which model writes the answer -- as wide as
  the gap between their baseline and their own method.
* **``multi_session_reasoning`` is the table's "Multi-Hop Reasoning".** The
  dataset's ``question_type`` key and the paper's prose name the same ability
  differently; the key is used here, since that is what a result row carries.
"""

from __future__ import annotations

__all__ = [
    "METHOD_NOTES",
    "METHODS",
    "PAPER_100K",
    "READERS",
    "best",
    "column",
]

#: The paper's three methods, as its table columns are grouped.
#:
#: ``vanilla``
#:     Long-context. The entire conversation in the prompt, then the question.
#: ``rag``
#:     Each user-assistant turn pair is a document, embedded with
#:     ``BAAI/bge-small-en-v1.5`` into FAISS; the top five are retrieved.
#: ``light``
#:     The paper's own system, and the one worth beating: episodic memory, a
#:     working memory and a compressed scratchpad of salient facts.
METHODS = ("vanilla", "rag", "light")

#: What each method name means, short enough for a column header.
#:
#: Worth spelling out because the names do not say it: ``vanilla`` sounds
#: like a weak baseline and is in fact the strongest possible context, the
#: whole conversation in the prompt, and ``light`` sounds like a reduced
#: setting rather than the paper's own system -- the one number here that a
#: run has to beat.
METHOD_NOTES = {
    "vanilla": "full conversation",
    "rag": "top-5 turn pairs",
    "light": "BEAM algo",
}

#: The four readers, in the table's column order.
READERS = ("qwen2.5-32b", "llama-4-maverick", "gemini-2.0-flash", "gpt-4.1-nano")

#: ``ability -> reader -> method -> score``, at 100K.
PAPER_100K: dict[str, dict[str, dict[str, float]]] = {
    "abstention": {
        "qwen2.5-32b": {"vanilla": 0.300, "rag": 0.650, "light": 0.475},
        "llama-4-maverick": {"vanilla": 0.200, "rag": 0.800, "light": 0.600},
        "gemini-2.0-flash": {"vanilla": 0.800, "rag": 0.800, "light": 0.675},
        "gpt-4.1-nano": {"vanilla": 0.475, "rag": 0.800, "light": 0.575},
    },
    "contradiction_resolution": {
        "qwen2.5-32b": {"vanilla": 0.031, "rag": 0.025, "light": 0.037},
        "llama-4-maverick": {"vanilla": 0.025, "rag": 0.031, "light": 0.031},
        "gemini-2.0-flash": {"vanilla": 0.006, "rag": 0.050, "light": 0.018},
        "gpt-4.1-nano": {"vanilla": 0.012, "rag": 0.018, "light": 0.031},
    },
    "event_ordering": {
        "qwen2.5-32b": {"vanilla": 0.192, "rag": 0.201, "light": 0.205},
        "llama-4-maverick": {"vanilla": 0.190, "rag": 0.162, "light": 0.166},
        "gemini-2.0-flash": {"vanilla": 0.181, "rag": 0.191, "light": 0.166},
        "gpt-4.1-nano": {"vanilla": 0.181, "rag": 0.169, "light": 0.177},
    },
    "information_extraction": {
        "qwen2.5-32b": {"vanilla": 0.425, "rag": 0.338, "light": 0.479},
        "llama-4-maverick": {"vanilla": 0.510, "rag": 0.392, "light": 0.518},
        "gemini-2.0-flash": {"vanilla": 0.333, "rag": 0.341, "light": 0.464},
        "gpt-4.1-nano": {"vanilla": 0.273, "rag": 0.362, "light": 0.538},
    },
    "instruction_following": {
        "qwen2.5-32b": {"vanilla": 0.400, "rag": 0.375, "light": 0.362},
        "llama-4-maverick": {"vanilla": 0.412, "rag": 0.375, "light": 0.412},
        "gemini-2.0-flash": {"vanilla": 0.275, "rag": 0.287, "light": 0.362},
        "gpt-4.1-nano": {"vanilla": 0.425, "rag": 0.350, "light": 0.400},
    },
    "knowledge_update": {
        "qwen2.5-32b": {"vanilla": 0.437, "rag": 0.275, "light": 0.362},
        "llama-4-maverick": {"vanilla": 0.300, "rag": 0.350, "light": 0.450},
        "gemini-2.0-flash": {"vanilla": 0.125, "rag": 0.325, "light": 0.300},
        "gpt-4.1-nano": {"vanilla": 0.275, "rag": 0.375, "light": 0.375},
    },
    "multi_session_reasoning": {
        "qwen2.5-32b": {"vanilla": 0.222, "rag": 0.203, "light": 0.281},
        "llama-4-maverick": {"vanilla": 0.152, "rag": 0.225, "light": 0.353},
        "gemini-2.0-flash": {"vanilla": 0.200, "rag": 0.148, "light": 0.225},
        "gpt-4.1-nano": {"vanilla": 0.178, "rag": 0.263, "light": 0.365},
    },
    "preference_following": {
        "qwen2.5-32b": {"vanilla": 0.554, "rag": 0.379, "light": 0.566},
        "llama-4-maverick": {"vanilla": 0.450, "rag": 0.512, "light": 0.625},
        "gemini-2.0-flash": {"vanilla": 0.300, "rag": 0.416, "light": 0.462},
        "gpt-4.1-nano": {"vanilla": 0.437, "rag": 0.550, "light": 0.625},
    },
    "summarization": {
        "qwen2.5-32b": {"vanilla": 0.128, "rag": 0.074, "light": 0.232},
        "llama-4-maverick": {"vanilla": 0.065, "rag": 0.111, "light": 0.238},
        "gemini-2.0-flash": {"vanilla": 0.018, "rag": 0.093, "light": 0.139},
        "gpt-4.1-nano": {"vanilla": 0.028, "rag": 0.083, "light": 0.202},
    },
    "temporal_reasoning": {
        "qwen2.5-32b": {"vanilla": 0.112, "rag": 0.162, "light": 0.112},
        "llama-4-maverick": {"vanilla": 0.100, "rag": 0.275, "light": 0.187},
        "gemini-2.0-flash": {"vanilla": 0.187, "rag": 0.150, "light": 0.125},
        "gpt-4.1-nano": {"vanilla": 0.112, "rag": 0.125, "light": 0.162},
    },
}

#: The averages the paper prints, kept separately so they can check the cells
#: rather than being derived from them.
PAPER_100K_AVERAGE: dict[str, dict[str, float]] = {
    "qwen2.5-32b": {"vanilla": 0.280, "rag": 0.269, "light": 0.311},
    "llama-4-maverick": {"vanilla": 0.240, "rag": 0.323, "light": 0.358},
    "gemini-2.0-flash": {"vanilla": 0.242, "rag": 0.280, "light": 0.294},
    "gpt-4.1-nano": {"vanilla": 0.239, "rag": 0.309, "light": 0.345},
}


def column(reader: str, method: str) -> dict[str, float]:
    """One cell of the table, as ``ability -> score``."""
    if reader not in READERS:
        raise KeyError(f"unknown reader {reader!r}; known: {', '.join(READERS)}")
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; known: {', '.join(METHODS)}")
    return {ability: readers[reader][method] for ability, readers in PAPER_100K.items()}


def best(method: str) -> tuple[str, float]:
    """The reader with the highest average for *method*, and that average.

    What a run is quoted against: beating the weakest column of their own
    system is not beating their system.
    """
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; known: {', '.join(METHODS)}")
    reader = max(READERS, key=lambda r: PAPER_100K_AVERAGE[r][method])
    return reader, PAPER_100K_AVERAGE[reader][method]
