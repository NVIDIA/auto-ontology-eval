<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# BEAM

## Run it

Both commands need the env loaded first, and they must never run at the same
time: the eval reads the graph the build is wiping.

```
set -a && . ./.env && set +a
```

### 1. Build the graph

All twenty conversations need one. The turns and their vectors are already
ingested; only the graph is rebuilt over them, one conversation at a time:

```
for n in $(seq 1 20); do
  .venv/bin/python -m auto_ontology_eval.ingestion.conversation_semantic \
    beam $n --verify --subject-agent
done
```

Each takes 16–30 minutes and wipes that conversation's graph before it starts,
so the whole set is several hours. Conversations are fully isolated — each is
its own `beam_100K_<n>` scope, and building one cannot touch another — so the
loop can be interrupted and resumed at whichever conversation it reached.

Most of the time is the agentic subject pass. `--verify` and `--subject-agent`
are both optional and both change what lands, so a score is only comparable to
another score built with the same flags.

**Every 100K number in this directory was produced with both on**, which is
what the command above passes. Reproducing or extending those runs means
building with both; dropping either is a different experiment, not a cheaper
version of the same one. Neither is on by default — `--subject-agent` is
simply off when omitted, and `--verify` falls back to the
`conversation_verify_enabled` feature flag, which is off, so the build logs
`Verification is off by configuration.` and carries on without failing.

`main.py` takes both and passes them to its semantic stage. It used to take
neither, so the command below — the one a reader of this file would type —
silently built with verification off, which is the one configuration no number
here was measured on. Step 2 still skips the stage rather than reusing it,
because a scoring run has no business spending hours rebuilding graphs.

Which is why every build now writes `results/graphs/beam_100K_<n>.json`
recording what it ran with, and every run summary carries a `graphs` block
copied from those files. A conversation with no record reads as `null` rather
than as one built with everything off, and `_report` warns in two cases: when
a scored conversation has no record, and when the graphs behind one number
were not built alike. Before this existed, the only way to find out how a
measured graph had been built was to read old chat logs.

### 2. Score it

```
.venv/bin/python main.py --database-name beam --skip-migrate --skip-ingest \
  --skip-semantic --scale 100K --eval-workers 4 --run-dir results/beam-agent
```

The ReAct agent answers, with conversation search on: it writes its own
queries, reads what comes back, and may search again, reaching the graph that
step 1 builds through the same tool. That is the only arm. A single similarity
search read by one reader is precisely BEAM's RAG baseline, and they published
it for four readers — our weaker re-run of a number they already measured
would only invite being quoted as ours.

Nothing about the instrument is a flag. The judge prompt, the judge model, the
event-ordering metric and the single round all come from `config.py`. The two
options that do vary are `--scale` and `--conversations`, and leaving
`--conversations` off is the point: the run defaults to all twenty
conversations at 100K, which is what the paper's table averages. A subset is
not on that table.

Output is named after the arm, so the command above writes
`results/beam/100K/agent_r1.jsonl` and so on. To keep a run instead of letting
the next one overwrite it, point `--run-dir` at another
directory **under `results/`**, which is where the ignore rule is -- a run
directory beside the code needs its own rule, and the one that used to be
there named `results` exactly, so five variant directories were staged for
commit without anyone noticing --
the same flag and the same rule as the SQL arms, and the reason nothing is
named by hand: a score filed under a label that describes a configuration it
was not produced with is worse than no score.

Neither skip flag is optional, and both destroy work if left off.

Without `--skip-semantic`, `main.py` runs step 1 again before scoring: it
rebuilds every graph, wiping each conversation's scope first. That is hours of
model calls, and the wipe lands before the rebuild, so a run interrupted part
way leaves the conversations it reached without their vectors. This paragraph
used to say the opposite — that `beam` has no graph stage — and the command
above was missing the flag to match. It cost conversation 1's vectors, and
would have rebuilt all twenty with verification off, since the stage took no
build flags at the time and the command passed none.

Without `--skip-ingest`, the transcripts are re-ingested with `reset=True`,
which renumbers turns and breaks every citation in every graph.

Keep `--eval-workers` at 4. At 8 the embeddings endpoint has returned 429 and
killed a round, and a round that answers fewer than 20 questions **invalidates
the whole run**: `_require_one_question_set` refuses to pool means taken over
different question sets, so four rounds minus one is not three rounds, it is an
error and no overall score. The per-round files survive on disk, so the fix is
to re-run only the short rounds.

**The score to beat is 0.358** — the paper's own memory system, LIGHT, at 100K
with its best reader. Their RAG baseline reached 0.323, so beating that alone
says only that we beat naive retrieval.

### What the agent answers under

Nothing to export: these are library defaults, recorded onto every answer row
by `agent_limits` and reported in the summary, so a finished run says what it
was produced with rather than relying on the command that started it.

| Setting | Default | Env var |
| --- | --- | --- |
| Conversation search result size | 24,000 chars | `TEXT_TO_SQL_REACT_MAX_CONVERSATION_OBSERVATION_CHARS` |
| Any other tool result | 8,000 chars | `TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS` |
| Tool calls per question | 24 | `TEXT_TO_SQL_REACT_MAX_TOOL_CALLS` |

A transcript turn runs an order of magnitude longer than a catalog entry, which
is why conversation search has a ceiling of its own. Setting the general one
narrows conversations with it — a smaller context window is the usual reason
for setting it, and that reason applies to every source.

One setting belongs to the build rather than the score:
`CONVERSATION_EXTRACT_KNOWN_CAP` limits how many already-extracted nodes are
listed in each extraction window's prompt. Off by default, which lists them
all. Capping it saves prompt tokens at the cost of a window being unable to see
a node it may then introduce again under another name.

---

[Beyond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs](https://arxiv.org/abs/2510.27246)
(ICLR 2026), [upstream implementation](https://github.com/mohammadtavakoli78/BEAM),
data on the Hub as [Mohammadta/BEAM](https://huggingface.co/datasets/Mohammadta/BEAM)
and [Mohammadta/BEAM-10M](https://huggingface.co/datasets/Mohammadta/BEAM-10M).

100 synthetic multi-session conversations, 2,000 probing questions, scored by an
LLM judge against hand-written rubrics. 20 conversations at 100K tokens, 35 at
500K, 35 at 1M, 10 at 10M; 20 questions per conversation, two for each of ten
memory abilities.

The paper calls the smallest scale 128K and the dataset files call it 100K. This
directory uses 100K throughout, because that is what has to be fetched.

## How a score is computed

One instrument: the paper's own, so that a number of ours lands on the table
they published rather than on a scale nobody else has used. Their judge prompt,
the judge model their code hardcodes, their rank correlation for event ordering
and their single pass. All of it is fixed in `config.py`, not by a flag, and
recorded on every scored row and in every summary as `judge_prompt` so a
verdict read back later can be checked against the instrument it is being
compared as.

Each question carries a rubric: a list of **nuggets**, atomic self-contained
claims the response has to satisfy. The judge sees one nugget and the response
— **not the question**, which is the defect described below — and returns
`0.0`, `0.5` or `1.0`. Every nugget is then judged a second time with the
question supplied, which is the one place this harness departs from upstream;
both scores are recorded and only the first is comparable to their table.
Verdicts are recorded as returned rather than rounded
onto that three-point scale, because upstream does no rounding and a judge
drifting off its own scale is worth seeing. The question's score is the mean
over its nuggets, for nine of the ten abilities. At 100K that is 400 questions
and 1,051 nuggets, a median of 2 per question and up to 9.

Event ordering is the exception, scored the way their `compute_metrics.py`
scores it: an LLM aligns the events the response lists against the rubric's
sequence, and the score is Kendall tau-b over the two rank vectors, mapped onto
[0, 1]. Events the response never mentioned take a sentinel rank, which is why
the published cells sit below the 0.5 that means no correlation at all.

There is no gold answer to diff against: BEAM ships a non-empty
`ideal_response` for its 40 abstention questions and leaves it blank for all
360 others. The rubric is the reference.

An unparseable or failed judge reply **raises** rather than scoring 0.0, so a
judge outage cannot be read as a system that answered badly. Connection-shaped
endpoint failures are retried below the judge first, so a blip does not fail a
round.

Per-conversation ability scores are averaged across conversations, then the ten
ability means are averaged into the headline number. With two questions per
ability per conversation that equals a flat mean over questions; it is kept as
a two-level average so a dropped question does not silently reweight an
ability.

## Why the paper's numbers are so much lower than they look

The paper scored its best RAG baseline **0.323** and its own method **0.358**
over all twenty 100K conversations. Those are low in absolute terms for
reasons that belong to the instrument rather than to the systems, and reading
a number of ours means knowing them.

| | What the instrument does |
|---|---|
| Judge prompt | rubric nugget + response, with no question (scored again with it, reported separately) |
| Judge model | `gpt-4.1-mini`, temperature 0 |
| Judge failure | raises |
| Verdicts | as returned |
| Event ordering | Kendall tau-b over aligned events |
| Reader | theirs: GPT-4.1-nano, Gemini-2.0-flash, Qwen2.5-32B, Llama-4-Maverick. Ours: the agent |
| Scope | 20 conversations, 400 questions |
| Repeats | one pass, temperature 0 |

The judge model is the one thing the paper never states. It says only "an LLM
judge (Listing 20)". It comes from upstream's code, which hardcodes it and
hands that one client to all ten ability evaluators:

```python
# src/llm.py
gpt_llm_obj = BuildLLm(model_url=None,
                       model_name="gpt-4.1-mini",
                       api_key=cfg["gpt"]["api_key"],
                       temperature=0)
```

### The 100K table

The paper's Table 1 at 100K. **LC** is long-context (the whole conversation in
the prompt), **RAG** is their turn-pair retrieval baseline, **LIGHT** is their
own memory system. Bold is the best cell in each row. Ours is deliberately
not in it: the benchmark is still being brought up, and a work-in-progress
number sitting in the published table would be read as a result.

| Ability | Qwen LC | Qwen RAG | Qwen LIGHT | Llama LC | Llama RAG | Llama LIGHT | Gemini LC | Gemini RAG | Gemini LIGHT | Nano LC | Nano RAG | Nano LIGHT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abstention | 0.300 | 0.650 | 0.475 | 0.200 | **0.800** | 0.600 | **0.800** | **0.800** | 0.675 | 0.475 | **0.800** | 0.575 |
| contradiction_resolution | 0.031 | 0.025 | 0.037 | 0.025 | 0.031 | 0.031 | 0.006 | **0.050** | 0.018 | 0.012 | 0.018 | 0.031 |
| event_ordering | 0.192 | 0.201 | **0.205** | 0.190 | 0.162 | 0.166 | 0.181 | 0.191 | 0.166 | 0.181 | 0.169 | 0.177 |
| information_extraction | 0.425 | 0.338 | 0.479 | 0.510 | 0.392 | 0.518 | 0.333 | 0.341 | 0.464 | 0.273 | 0.362 | **0.538** |
| instruction_following | 0.400 | 0.375 | 0.362 | 0.412 | 0.375 | 0.412 | 0.275 | 0.287 | 0.362 | **0.425** | 0.350 | 0.400 |
| knowledge_update | 0.437 | 0.275 | 0.362 | 0.300 | 0.350 | **0.450** | 0.125 | 0.325 | 0.300 | 0.275 | 0.375 | 0.375 |
| multi_session_reasoning | 0.222 | 0.203 | 0.281 | 0.152 | 0.225 | 0.353 | 0.200 | 0.148 | 0.225 | 0.178 | 0.263 | **0.365** |
| preference_following | 0.554 | 0.379 | 0.566 | 0.450 | 0.512 | **0.625** | 0.300 | 0.416 | 0.462 | 0.437 | 0.550 | **0.625** |
| summarization | 0.128 | 0.074 | 0.232 | 0.065 | 0.111 | **0.238** | 0.018 | 0.093 | 0.139 | 0.028 | 0.083 | 0.202 |
| temporal_reasoning | 0.112 | 0.162 | 0.112 | 0.100 | **0.275** | 0.187 | 0.187 | 0.150 | 0.125 | 0.112 | 0.125 | 0.162 |
| **Average** | 0.280 | 0.269 | 0.311 | 0.240 | 0.323 | **0.358** | 0.242 | 0.280 | 0.294 | 0.239 | 0.309 | 0.345 |

The same numbers are in `reference.py`, where a test recomputes each column's
average from its ten abilities and checks it against the average the paper
printed.

Four things this table says.

- **The reader is worth as much as the method.** One unchanged RAG setup scores
  0.269 to 0.323 depending only on which model writes the answer — as wide as
  the gap between their baseline and their own system. Any number of ours is
  produced by a reader they did not run, so it is not a like-for-like cell in
  this table.
- **0.358 is the number to beat**, not 0.323. Beating the RAG baseline only
  says we beat naive retrieval; beating LIGHT says we beat their memory
  system, which is the claim worth making.
- **Contradiction resolution is near zero for everyone** — the best cell in the
  whole table is 0.050. An ability nobody can do is not where a gap will come
  from.
- **Event ordering sits below chance.** `tau_norm` maps tau-b onto [0, 1], so
  0.5 is no correlation at all and every published cell is under 0.21. The
  sentinel rank puts everything a response failed to mention at the bottom of
  one vector and everything it invented at the bottom of the other, which reads
  as anti-correlation. Scoring near 0.5 here would already be an improvement.

### The one metric that is not theirs

Our headline scores event ordering by its rubric nuggets. The paper's table
above scores that one ability by `tau_norm` instead.

Upstream computes both. `evaluate_event_ordering` in `compute_metrics.py` runs
the rank correlation and then puts the same rubric through
`unified_llm_judge_base_prompt`, storing the result as `llm_judge_score`;
`report_results.py` then takes `tau_norm` for event ordering and
`llm_judge_score` for the other nine. So the nugget figure is BEAM's own, and
BEAM declines to publish it.

Every vendor result we are ranked against publishes the nugget figure. Cognee
reports `beam_rubric` as its headline with `kendall_tau` beside it; mem0 scores
nuggets and calls tau "additional"; Hindsight implements tau and then states
in `score_result` that all categories are scored by nuggets "NOT Kendall-tau —
for head-to-head parity with mem0/the field". Mastra and past.dev publish
neither the metric nor an artifact to infer it from.

Both numbers are therefore on every run:

| Summary key | Event ordering by | Compare against |
|---|---|---|
| `overall` | rubric nuggets | other vendors' published scores |
| `overall_paper_metric` | `tau_norm`, reported with `event_ordering_tau_norm` | **the table above, including 0.358** |

At 100K the gap between them is about four points, and none of it is the run.

## Layout

```
beam/
  run.py             the benchmark: answer, judge, pool the rounds
  config.py          the published setup: their judge model, one round
  judge.py           BEAM's judge: each nugget scored with the question and without
  prompts.py         their prompt text, verbatim and MIT (THIRD_PARTY_NOTICES.md)
  endpoint.py        reaching a model, retries, reading a score out of a reply
  scoring.py         tau-b, then question scores to ability means to the overall
  reference.py       their published 100K table, checked against itself
```

Flat, because there is one instrument. A nested package here would have to
divide the judge from the plumbing it uses and the config that names it, and
when that was tried the two levels imported each other in both directions —
which is what a boundary looks like once it has stopped being one.

`endpoint.py` stays separate from `judge.py` for a different reason: reaching
a model and deciding what an answer is worth are different jobs, and the
retry has to sit *below* the point where a verdict is formed. A dropped
connection that became a 0.0 would be indistinguishable from an answer that
failed its rubric.

`prompts.py` is the one file here that is not ours. It holds BEAM's three
judging prompts as string literals and nothing else — no helper, no loader —
so the whole file can carry their MIT header and their copyright truthfully.
That is also why the substitution helpers live in `judge.py` instead: a file
that mixes their text with our code cannot state a licence cleanly, and this
repository is public.

Nothing in it may be edited.
`tests/conversation/test_vendored_prompts.py` pins the sha256 of each string,
since a prompt changed by accident would move our score while still looking
like a comparison. It hashes the values rather than the file, so reformatting
the Python around them is free. Eight lines end in whitespace that the test
lists by line number, because an editor trimming on save is the likeliest way
this breaks and a bare hash mismatch would not say so.

Two steps live outside this directory, because neither is specific to BEAM.
`scripts/seed/seed_beam.py` fetches the corpus into `datasets/beam/<scale>/`,
with the other corpora's seed scripts.
`auto_ontology_eval.ingestion.conversation_ingest` writes the turns and
`auto_ontology_eval.ingestion.conversation_semantic` rebuilds the graph over
them, both beside their SQL counterparts and neither specific to BEAM: a
rebuild reads turns out of the store, and a turn is a turn whether two roles or
forty people said it.

There is no way to check a graph you already have without rebuilding it. There
was one — a repair pass that judged the stored edges in about five minutes and
deleted the contradicted ones — and it was dropped: the same judgement runs
inside a build under `--verify`, where it can act on what it finds before the
write rather than having to delete behind it.

Run output lands in the repository's `results/beam/`, which is git-ignored
along with the rest of `results/`.

`prompts.py` holds only judging prompts. BEAM's RAG answer prompt is
deliberately absent: this benchmark does not re-run their retrieval baseline,
so nothing would read it, and vendored text nothing reads is text that rots.

## Scoring with NeMo Gym's BEAM server

`gym_export.py` turns an answers file into the inputs and rollouts that `gym eval
reverify` reads, so Gym's `resources_servers/beam` does the judging instead of
`judge.py`. Use a Gym checkout with the upstream-identical judge
([NVIDIA-NeMo/Gym#7626](https://github.com/NVIDIA-NeMo/Gym/pull/7626)); keep this
repo on `nemo-gym==0.7.0`, whose lock is unaffected.

```
.venv/bin/python -m auto_ontology_eval.beam.gym_export --scale 100K --tag agent
cd <Gym checkout>
gym eval reverify --config resources_servers/beam/configs/beam.yaml --model-type vllm_model \
  --inputs <repo>/results/beam/100K/agent_gym_inputs.jsonl \
  --rollouts <repo>/results/beam/100K/agent_gym_rollouts.jsonl \
  --output <repo>/results/beam/100K/agent_gym_scored.jsonl --overwrite \
  +judge_api_key=$KEY +judge_model_name=azure/openai/gpt-4.1-mini +allow_openai_version_skew=true \
  +beam.resources_servers.beam.judge_scale=partial \
  +beam.resources_servers.beam.strict_upstream=true
```

Those four settings are what make the judge upstream's: `gpt-4.1-mini` at temperature 0,
the 0 / 0.5 / 1 scale, and no answer clean-up. `allow_openai_version_skew` is needed only
while the Gym checkout's `openai` differs from its own pin. Event ordering is reported as
`tau_norm`, as upstream does, so compare `overall` here with BEAM's published table, and
not with `overall` from `judge.py`, which scores that ability by nuggets.
