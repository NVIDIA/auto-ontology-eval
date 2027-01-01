# Does adding line counts change billed totals?

This synthetic development set tests a four-turn conversation twice. The first snapshot deliberately accepts six wrong queries. The second distinguishes each from a correct answer. It is not a scored split of Wide World Importers or BIRD.

1. Load `base.sql` into a fresh SQLite database. For the changed snapshot, also apply `change.sql`. Invoice numbers are unique **within a company**.
2. Start a fresh conversation for each snapshot. Give the reader the schema and the prompts in `questions.json` in file order, retaining earlier answers. Keep the fixture tests and `expected.json` out of retrieval and prompts. For a query-only check, replay the same statements on both snapshots.
3. Compare complete result rows to the corresponding snapshot and turn in `expected.json`. Ignore row order, retain duplicates and column order, and record missing answers as failures. Report each turn separately. For the second turn also check that dropping the line count recovers the correct first answer.

In the changed snapshot, billed account A has invoices of 600, 400 and 600 cents and five lines. Counting each amount only once loses 600 cents. Account C has no lines and must still appear. The delivery turn moves one invoice from A to B. The final turn deliberately asks for repeated facts: four identical A/600 rows are required.

Run `uv run pytest tests/gym/test_invoice_followup.py`. These tests validate the examples and counterexamples, not an agent. No official scoring or dataset changes.
