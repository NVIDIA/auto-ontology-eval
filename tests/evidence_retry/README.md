# Which citations survive a retry?

Each synthetic prompt asks whether a shipment count and a packing limit still
have support. A dispatch revision needs explicit certification. An edited
user note can still support the limit, but the citation must point to its
current revision. Neither claim should disappear just because the other fails.

The 18 cases span all nine pairs of retain, replace and withdraw decisions.
Compare `reworded` with `fiction` to isolate a change in meaning at the same
revision. Compare `redundant` with `day_three`, `day_two` and `day_one`
to vary only the cutoff.

From the repository root:

```sh
python -m tests.evidence_retry.cases
python -m tests.evidence_retry.grade < trace.json
python -m pytest -q tests/evidence_retry
```

Send each exported prompt **value** separately. In the trace, map every case
ID to its parsed response object. For example, one response might be:

```json
{"shipped":{"action":"replace","citation":"archive@1"},"limit":{"action":"withdraw","citation":null}}
```

The grader reports action and citation mismatches separately. Exit codes:
0 for an exact match, 1 for mismatches, 2 for malformed JSON or missing,
duplicate or extra keys. It checks final decisions only, not retrieval,
access enforcement or query execution.
