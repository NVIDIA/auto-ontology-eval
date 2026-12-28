# Does earlier evidence improve a decision?

Use this offline diagnostic alongside a benchmark. It does not change the BEAM runner or judge.

1. Freeze independent case IDs, acceptable action IDs, and applicable source revisions before inspecting either output. Include past successes, failures, inconclusive records, and plausible but out-of-scope evidence. A failed attempt may be useful evidence.
2. Pair decisions on the same input, model, and budget. Only the history arm receives extra records. Give each repetition its own pair key. Keep the answer key out of model inputs.
3. Map responses to canonical actions with a deterministic extractor or blinded review. An explicit abstention can be a valid action. A missing response or provider error is not an action: report it and withhold the comparison. Record shown IDs from delivery logs, separately from cited IDs. Include only the additional evidence in these fields.
4. Report improvements and regressions separately. Keep unchanged decisions, changed ties, and cases with no useful history. Group repetitions by independent task before estimating uncertainty. A paired change does not establish that a specific citation caused it.

For example, a booking on May 10 was cancelled on May 20. The question asks for the status through May 19. Deliberately include the later turn as a negative control:

```python
from auto_ontology_eval.memory_transfer import Case, Observation, compare_pairs

plan = [Case("booking", frozenset({"booked"}), frozenset({"may10"}))]
rows = [
    Observation("booking", "control", "booked"),
    Observation("booking", "history", "cancelled",
                shown=frozenset({"may10", "may20"}), cited=frozenset({"may20"})),
]
result, = compare_pairs(plan, rows)
assert result.change == "regressed"
assert result.other_cited == {"may20"}
```

For existing rubric results, use `compare_scores(plan_keys, control_rows, history_rows)`. Pass independent planned keys and raw (key, score) pairs, with scores in [0, 1]. It rejects incomplete or duplicate rows. It reports case-weighted means and counts of gains, losses, and score ties. A score tie does not establish an unchanged action. Use one comparison per metric and never mix retrieval coverage with decision quality.

Run the synthetic checks with `uv run pytest tests/conversation/test_memory_transfer.py`. They validate the scorer, not the performance of a retrieval policy.
