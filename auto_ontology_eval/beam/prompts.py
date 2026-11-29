# SPDX-FileCopyrightText: Copyright (c) 2025 Mohammad Tavakoli
# SPDX-License-Identifier: MIT

"""BEAM's judging prompts, verbatim. Not ours -- see ``THIRD_PARTY_NOTICES.md``.

This whole file is upstream material under BEAM's MIT licence, which is why it
carries their copyright and not NVIDIA's. Copied from
`mohammadtavakoli78/BEAM <https://github.com/mohammadtavakoli78/BEAM>`_:

- ``src/prompts.py::unified_llm_judge_base_prompt`` -> :data:`JUDGE`
- ``src/evaluation/compute_metrics.py::llm_equivalence`` -> :data:`EQUIVALENCE_SYSTEM`
  and :data:`EQUIVALENCE_USER`

Nothing here is ours to improve. The odd indentation, and the typo in
"exaplanation", are upstream's and are reproduced because a comparison to
their published 0.323 only means something if the judge is the published one.
Anything we would rather word differently belongs in a prompt of our own,
under a different name, scored separately.

:data:`EQUIVALENCE_USER` is the *evaluated* f-string rather than its source
text. Upstream writes ``\\n`` inside a plain f-string, so the model receives a
line break; a copy taken from the source would send it the two characters
instead.

**Eight lines here end in whitespace, and it is load-bearing.** On three of
them the space ends real text, and a space before a newline changes how the
text tokenizes; the other five are whitespace-only lines. An editor set to
trim trailing whitespace on save would move our scores by a hair and leave no
trace of why, so ``tests/conversation/test_vendored_prompts.py`` pins the
sha256 of each string and lists those eight lines by number. It hashes the
values rather than this file, so reformatting the Python around them is free
and changing one character of a prompt is not.
"""

from __future__ import annotations

__all__ = [
    "EQUIVALENCE_SYSTEM",
    "EQUIVALENCE_USER",
    "JUDGE",
]

#: Scores one rubric nugget against one response. Placeholders are
#: ``<rubric_item>`` and ``<llm_response>``, substituted by ``str.replace``
#: the way upstream does it -- the prompt contains literal ``{`` and ``}`` in
#: its output-format block, so ``str.format`` is not an option.
#:
#: There is no ``<question>``: the judge is shown a rubric item and a response
#: and nothing else, which is upstream's behaviour and is reproduced here
#: unchanged so that scores measured with it stay comparable to BEAM's
#: published table.
JUDGE = """
You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## EVALUATION INPUTS
- RUBRIC CRITERION (what to check): <rubric_item>
- RESPONSE TO EVALUATE: <llm_response>

## EVALUATION RUBRIC:
The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate. 

**IMPORTANT**: Pay careful attention to whether the rubric specifies:
- **Positive requirements** (things the response SHOULD include/do)
- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")

## RESPONSIVENESS REQUIREMENT
A compliant response must be **on-topic** and attempt to answer it.
- If the response does not address the QUESTION, score **0.0** and stop.
- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.

## SEMANTIC TOLERANCE RULES:
Judge by meaning, not exact wording.
- Accept **paraphrases** and **synonyms** that preserve intent.
- **Case/punctuation/whitespace** differences must be ignored.
- **Numbers/currencies/dates** may appear in equivalent forms (e.g., “$68,000”, “68k”, “68,000 USD”, or “sixty-eight thousand dollars”). Treat them as equal when numerically equivalent.
- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.

## STYLE NEUTRALITY (prevents style contamination):
Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., “itemized list”, “no citations”, “one sentence”).
- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.
- Only evaluate format when the rubric **explicitly** mandates it.

## SCORING SCALE:
- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.
  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).
  - Negative: prohibited element **absent** AND response is **responsive**.
  
- **0.5 (Partial Compliance)**: Partially complies.
  - Positive: element present but minor inaccuracies/incomplete execution.
  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.
  
- **0.0 (No Compliance)**: Fails to comply.
  - Positive: required element missing or incorrect.
  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.

## EVALUATION INSTRUCTIONS:
1. **Understand the Requirement**: Determine if the rubric is asking for something to be present (positive) or absent (negative/constraint).

2. **Parse Compound Statements**: If the rubric contains multiple elements connected by "and" or commas, evaluate whether:
   - **All elements** must be present for full compliance (1.0)
   - **Some elements** present indicates partial compliance (0.5)
   - **No elements** present indicates no compliance (0.0)
   
3. **Check Compliance**: 
   - For positive requirements: Look for the presence and quality of the required element
   - For negative constraints: Look for the absence of the prohibited element

4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.

5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.

## OUTPUT FORMAT:
Return your evaluation in JSON format with two fields:

{
   "score": [your score: 1.0, 0.5, or 0.0],
   "reason": "[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]"
}

NOTE: ONLY output the json object, without any explanation before or after that
"""

#: Decides whether two event descriptions name the same event. Used only by
#: event ordering, to align a response's events with the rubric's before the
#: ranks are compared.
EQUIVALENCE_SYSTEM = """
            You are a binary classifier.
            If the TWO snippets describe the SAME event/fact, reply **YES**
            Otherwise reply **NO**. No extra words.
            DO NOT provide any exaplanation.
        """

#: The user half of the same exchange. Placeholders are ``{first_paragraph}``
#: and ``{second_paragraph}``: this one *was* an f-string upstream, so the
#: braces are substitution points rather than literals.
EQUIVALENCE_USER = """First snippet: {first_paragraph} 

                       Second snippet: {second_paragraph}
                    """
