# SPDX-FileCopyrightText: Copyright 2025 Mem0.ai
# SPDX-License-Identifier: Apache-2.0

"""mem0's BEAM nugget judge prompt, verbatim. Not ours -- see ``THIRD_PARTY_NOTICES.md``.

From `mem0ai/memory-benchmarks <https://github.com/mem0ai/memory-benchmarks>`_,
``benchmarks/beam/prompts.py``: ``get_beam_nugget_judge_prompt`` rendered
with ``<question>``, ``<nugget>`` and ``<llm_response>`` in place of its
arguments, and ``BEAM_JUDGE_SYSTEM_PROMPT``. Checked equal to upstream main
on 2026-12-30. Pinned by sha256 in ``tests/conversation/test_judges.py``.
"""

JUDGE = (
    "Evaluate whether the following LLM response demonstrates compliance with the specified RUBRIC CRITERION.\n"
    "\n"
    "QUESTION:\n"
    "<question>\n"
    "\n"
    "LLM RESPONSE:\n"
    "<llm_response>\n"
    "\n"
    "RUBRIC CRITERION:\n"
    "<nugget>\n"
    "\n"
    "SCORING GUIDELINES:\n"
    "\n"
    "First, determine whether the rubric criterion is a POSITIVE requirement (the response SHOULD include something) or a NEGATIVE constraint (the response SHOULD NOT include something).\n"
    "\n"
    "**For POSITIVE requirements** (response should contain, mention, or demonstrate something):\n"
    "- **1.0 (Complete Compliance)**: The required element is present, accurate, and complete. The response fully and clearly satisfies the rubric criterion.\n"
    "- **0.5 (Partial Compliance)**: The required element is partially present, has minor inaccuracies, or is incomplete. The core intent is present but not fully realized.\n"
    "- **0.0 (No Compliance)**: The required element is missing, incorrect, or the response is entirely off-topic / non-responsive.\n"
    "\n"
    "**For NEGATIVE constraints** (response should NOT contain or should avoid something):\n"
    "- **1.0 (Complete Compliance)**: The response is responsive to the question AND the prohibited element is absent.\n"
    "- **0.5 (Partial Compliance)**: The response is responsive but contains a borderline or ambiguous reference to the prohibited element.\n"
    "- **0.0 (No Compliance)**: The prohibited element is present in the response, OR the response is non-responsive (off-topic, refusal, empty).\n"
    "\n"
    '**Compound statement handling**: If the rubric criterion contains "and" or commas connecting multiple required elements:\n'
    "- All elements present and correct = 1.0\n"
    "- Some (but not all) elements present and correct = 0.5\n"
    "- No elements present or correct = 0.0\n"
    "\n"
    "EVALUATION RULES:\n"
    "1. **Semantic tolerance**: Paraphrases and synonyms are acceptable. The response does not need to use the exact same words as the rubric.\n"
    '2. **Numeric and date equivalence**: Treat equivalent representations as identical. "$68,000" = "68k" = "sixty-eight thousand dollars". "2 years" = "24 months". Prefer normalized comparison for numbers, currencies, dates, and durations.\n'
    "3. **Case / punctuation / whitespace tolerance**: Differences in capitalization, punctuation, and whitespace must be ignored when comparing content.\n"
    '4. **Hedging tolerance**: Do not penalize hedging language ("I think", "probably", "it seems"), passive voice, or verbosity if the substantive content satisfies the rubric criterion.\n'
    "5. **Style neutrality**: Do not penalize for tone, formatting, or length unless the rubric criterion specifically requires a particular format.\n"
    "6. **Responsiveness**: If the LLM response is completely off-topic or refuses to answer, score 0.0 for all criteria.\n"
    "7. **Independence**: Evaluate this criterion in isolation — do not consider other rubric items.\n"
    "8. **Specificity matters**: Vague or generic answers that could apply to any question score lower than specific, detailed answers.\n"
    "\n"
    "STEP-BY-STEP EVALUATION:\n"
    "Follow these steps in order:\n"
    "1. **Understand the Requirement**: Read the rubric criterion and classify it as a positive requirement or a negative constraint.\n"
    '2. **Parse Compound Statements**: If the criterion contains multiple sub-requirements joined by "and" or commas, identify each element separately.\n'
    "3. **Check Compliance**: Compare the LLM response against each element, applying the tolerance rules above (semantic, numeric, case, hedging).\n"
    "4. **Assign Score**: Use the appropriate scoring table (positive or negative) and compound-statement rule to determine the score.\n"
    "5. **Provide Reasoning**: Write a concise explanation referencing which elements were or were not satisfied.\n"
    "\n"
    "Return your evaluation as a JSON object with exactly two fields:\n"
    '{"score": <0.0 or 0.5 or 1.0>, "reason": "<one concise sentence explaining your score>"}'
)

SYSTEM = "You are an expert evaluator assessing whether an AI assistant's response satisfies specific rubric criteria. You must be objective, fair, and consistent. Return ONLY valid JSON with the exact format requested."
