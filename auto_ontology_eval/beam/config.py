# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the BEAM paper ran BEAM, as settings rather than as prose.

Their instrument: their judge prompt, the judge model their code hardcodes,
and the single pass their table reports. We answer with the agent and score it
their way, so the numbers land on the table they published -- twenty
transcripts, four readers, three methods.

The bar is **0.358**, which is what the paper's own method, LIGHT, reached at
100K with its best reader. Their RAG baseline reached 0.323, so beating that
alone says only that we beat naive retrieval.

One metric is deliberately not theirs. A run's headline scores event ordering
by its nuggets, as every published vendor result does, where the paper's table
takes the rank correlation for that one ability. Both are computed on every
run; the figure to set beside 0.358 is ``overall_paper_metric``, which is some
four points below the headline for reasons that have nothing to do with the
run. See ``judge.score_question``.

Settings rather than flags, and that is the point of the type: while the
instrument was spelled out in arguments, the defaults quietly combined the
paper's judge with a different reader prompt and a turn budget of 10, which
reproduces no published number at all. A run that forgot one flag was not a
worse run, it was an unanswerable one.
"""

from __future__ import annotations

from dataclasses import dataclass

from .judge import DEFAULT_JUDGE_MODEL

__all__ = ["BEAM", "PublishedSetup"]


@dataclass(frozen=True)
class PublishedSetup:
    """One benchmark's published measurement setup.

    Every field is a property of the published figure we are comparing
    against, which is why none of them is a flag. The fields we do vary between
    runs -- which transcripts, how many questions, where output lands -- stay
    on the command line, in the same way the SQL side keeps ``--limit`` while
    keeping the evaluator in :mod:`auto_ontology_eval.gym.exec_match`.

    Frozen because a run that rewrote one of these mid-flight would report a
    number for a configuration it did not use.
    """

    name: str

    #: Which corpus the transcripts come from, as
    #: :mod:`auto_ontology_eval.ingestion.conversation_ingest` keys them. Named
    #: rather than assumed equal to :attr:`name`, so that a benchmark run
    #: against a corpus it was not measured on cannot pass unnoticed.
    corpus: str

    #: The judge model. Changing it means the score is not the same
    #: instrument: re-judging one byte-identical set of answers with a
    #: different judge moved it by 0.035, so the judge is worth about that
    #: much on its own. This one is not in the paper -- it comes from the
    #: ``model_name`` their ``src/llm.py`` hardcodes.
    judge_model: str

    #: How many times the whole answer-and-judge pass is repeated, the mean of
    #: which is the score. Part of the instrument rather than a convenience:
    #: the rubric judge is stochastic, run-to-run spread on this tier is about
    #: 0.035, and a single round therefore cannot separate two systems. What
    #: the repetition reports is run-to-run noise on a fixed question set, not
    #: a confidence interval over questions.
    rounds: int = 1


#: The paper's instrument, as published at the 100K tier over all twenty
#: conversations.
#:
#: Nothing here describes how the answer is produced. The agent retrieves
#: through its own tool and answers as its own reader, and its budget comes
#: from the environment the whole library shares -- see ``react/config.py``.
#: Pinning it here would make this benchmark score a configuration no other
#: caller runs, so the run records that budget onto every row instead.
BEAM = PublishedSetup(
    name="beam",
    corpus="beam",
    judge_model=DEFAULT_JUDGE_MODEL,
    # The paper reports a single pass at temperature 0.
    rounds=1,
)
