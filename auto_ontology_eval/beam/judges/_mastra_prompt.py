# SPDX-FileCopyrightText: Copyright (c) 2026 Mastra, Inc.
# SPDX-License-Identifier: MIT

"""Mastra's BEAM judge prompt, verbatim. Not ours -- see ``THIRD_PARTY_NOTICES.md``.

``BEAM_JUDGE_PROMPT`` from `mastra-ai/observational-memory-beam
<https://github.com/mastra-ai/observational-memory-beam>`_ at 2e7b37e,
``src/judge/prompt.ts``, extracted from the TypeScript source rather than
retyped. Pinned by sha256 in ``tests/conversation/test_judges.py``.
"""

JUDGE = (
    "\n"
    "You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.\n"
    "\n"
    "## EVALUATION INPUTS\n"
    "- QUESTION (what the user asked): <question>\n"
    "- RUBRIC CRITERION (what to check): <rubric_item>\n"
    "- RESPONSE TO EVALUATE: <llm_response>\n"
    "\n"
    "## EVALUATION RUBRIC:\n"
    "The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate. \n"
    "\n"
    "**IMPORTANT**: Pay careful attention to whether the rubric specifies:\n"
    "- **Positive requirements** (things the response SHOULD include/do)\n"
    '- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")\n'
    "\n"
    "## RESPONSIVENESS REQUIREMENT (anchored to the QUESTION)\n"
    "A compliant response must be **on-topic with respect to the QUESTION** and attempt to answer it.\n"
    "- If the response does not address the QUESTION, score **0.0** and stop.\n"
    "- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.\n"
    "\n"
    "## SEMANTIC TOLERANCE RULES:\n"
    "Judge by meaning, not exact wording.\n"
    "- Accept **paraphrases** and **synonyms** that preserve intent.\n"
    "- **Case/punctuation/whitespace** differences must be ignored.\n"
    "- **Numbers/currencies/dates** may appear in equivalent forms (e.g., “$68,000”, “68k”, “68,000 USD”, or “sixty-eight thousand dollars”). Treat them as equal when numerically equivalent.\n"
    "- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.\n"
    "\n"
    "## STYLE NEUTRALITY (prevents style contamination):\n"
    "Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., “itemized list”, “no citations”, “one sentence”).\n"
    "- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.\n"
    "- Only evaluate format when the rubric **explicitly** mandates it.\n"
    "\n"
    "## SCORING SCALE:\n"
    "- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.\n"
    "  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).\n"
    "  - Negative: prohibited element **absent** AND response is **responsive**.\n"
    "  \n"
    "- **0.5 (Partial Compliance)**: Partially complies.\n"
    "  - Positive: element present but minor inaccuracies/incomplete execution.\n"
    "  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.\n"
    "  \n"
    "- **0.0 (No Compliance)**: Fails to comply.\n"
    "  - Positive: required element missing or incorrect.\n"
    "  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.\n"
    "\n"
    "## EVALUATION INSTRUCTIONS:\n"
    "1. **Understand the Requirement**: Determine if the rubric is asking for something to be present (positive) or absent (negative/constraint).\n"
    "\n"
    '2. **Parse Compound Statements**: If the rubric contains multiple elements connected by "and" or commas, evaluate whether:\n'
    "   - **All elements** must be present for full compliance (1.0)\n"
    "   - **Some elements** present indicates partial compliance (0.5)\n"
    "   - **No elements** present indicates no compliance (0.0)\n"
    "   \n"
    "3. **Check Compliance**: \n"
    "   - For positive requirements: Look for the presence and quality of the required element\n"
    "   - For negative constraints: Look for the absence of the prohibited element\n"
    "\n"
    "4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.\n"
    "\n"
    "5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.\n"
    "\n"
    "## OUTPUT FORMAT:\n"
    "Return your evaluation in JSON format with two fields:\n"
    "\n"
    "{\n"
    '   "score": [your score: 1.0, 0.5, or 0.0],\n'
    '   "reason": "[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]"\n'
    "}\n"
    "\n"
    "NOTE: ONLY output the json object, without any explanation before or after that\n"
)
