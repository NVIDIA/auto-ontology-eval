# BIRD-Interact: how to run it and read the results

This is the single onboarding doc for BIRD-Interact in this repo. Individual
scripts have their own docstrings/`--help` with full flag details — this page
ties them together and calls out the things that are easy to miss.

## Scope — read this first

- **c-Interact and a-Interact.** c-Interact is the default; a-Interact runs
  through `run_all_bird_interact.py --mode a-interact` (see
  [a-Interact](#a-interact) below). The other run scripts are c-Interact only.
- **Query-category tasks only.** Management tasks are explicitly excluded —
  `scripts/bird_interact/run_all_bird_interact.py` hardcodes a `category == "query"` filter
  (`_load_tasks`, look for `# Hardcoded: query category only`). If you write a
  new run script, carry this filter forward or call out that it doesn't.
- Two dataset variants are supported: **Lite** (~300 tasks / 18 DBs) and
  **Full** (600 tasks / 22 DBs).
- See also the [BIRD-Interact entry](../../README.md#benchmarks-and-datasets) in the top-level README.md.

## Pipeline flow

Each task runs `init → Phase 1 (clarify + generate SQL) → [Phase 1 debug retry
if wrong] → Phase 2 (follow-up + generate SQL) → [Phase 2 debug retry if
wrong]`. Phase 1 is the only phase that asks the user clarifying questions —
Phase 2 asks none.

**Clarification (Phase 1 only).** Each turn checks output type, resolves
entities against the schema/KB, and scans for incomplete formulas, then an
LLM decides ASK or PROCEED. After each answer, **merge question** (`merge.py`)
folds it into the running question, preserving prior formulas/definitions, so
SQL generation sees one coherent question instead of a scattered Q&A
transcript.

**Debug phase.** If a submitted SQL fails, an execution error is relayed back
verbatim; a wrong-but-executable result gets a generic retry prompt plus a
couple of correctness checklists instead. Straight to another SQL-generation
attempt.

**Follow-up (Phase 2).** No clarification. **Merge follow-up question**
(`followup_merge.py`) rewrites the follow-up into a self-contained question by
resolving references against the Phase 1 question and its SQL, carrying forward
the columns/tables/formulas/values it depends on.

```
init
├─ Phase 1
│   ├─ clarify loop: ask user ⇄ merge question   (repeats until ready)
│   ├─ generate SQL → submit
│   └─ if failed → debug retry (no clarify) → submit
├─ phase_transition
├─ Phase 2
│   ├─ merge follow-up question
│   ├─ generate SQL → submit
│   └─ if failed → debug retry → submit
└─ cleanup
```

## 1. Seed the dataset

```bash
uv run python scripts/bird_interact/seed_bird_interact.py --dataset lite   # or: full
```

This sparse-clones the upstream ADK repo (`github.com/bird-bench/BIRD-Interact`,
ADK code + Docker `env/` only) into `third_party/BIRD-Interact/`, downloads the
task JSONL from HuggingFace (`birdsql/bird-interact-<variant>`), and builds
`datasets/bird_interact[_full]/` (public JSONL, combined JSONL, `manifest.json`,
`gt/` placeholder, and a `<db>/metadata.json` per database built from the
upstream column meanings — see [Column meanings](#column-meanings)).
It also links `BIRD-Interact-ADK/bird-interact-<variant>` to the snapshot: the
ADK's `db_environment` and the adapter's KB loader read the dataset there.
`--dataset` is required, no default. Use `--force` to
re-download.

## 2. Get Ground Truth (GT)

GT SQLs and test cases are **not** in the public repo/dataset — without them,
scoring is incomplete (the seeder falls back to the public JSONL as a
plumbing-only placeholder).

Two ways to get the GT file:
- **Email** `bird.bench25@gmail.com` with subject exactly
  `[bird-interact-<variant> GT&Test Cases]` (e.g. `[bird-interact-lite GT&Test Cases]`).
  Files arrive automatically within ~30 minutes.
- **Shared team drive** — the GT files have also been saved there; check before
  emailing if you just need a copy a teammate already has.

Drop the received file at:

```
datasets/bird_interact[_full]/gt/bird_interact_data_with_gt.jsonl
```

Then re-run the seeder (step 1) to regenerate the combined data file that the
runners actually read.

## 3. Start the Bird services

```bash
scripts/bird_interact/start_bird_services.sh
```

Starts ADK's `user_simulator` (`:6001`) and `db_environment` (`:6002`).
**Always use this wrapper, never ADK's own `start_services.sh` directly** — it
applies our required ADK patches first (`scripts/bird_interact/patches/adk_*.patch`) and refuses to
start unpatched. Without the patch, Phase 2 scoring for
`labor_certification_applications` (FULL dataset) silently mis-grades due to a
Postgres 63-char identifier truncation collision — see
`auto_ontology_eval/bird_interact/known_issues.py` for the full mechanism.

Resolves the ADK checkout via `$BIRD_INTERACT_ADK_DIR` if set, else
`third_party/BIRD-Interact/BIRD-Interact-ADK`. `START_BIRD_SERVICES_DRY_RUN=1`
prints the command instead of running it.

You'll also need the Bird PostgreSQL task DBs running (Docker) and
`pg_wrappers` shims set up for `:6002` scoring — the seeder prints the exact
commands at the end of step 1 (`docker compose up -d ...`,
`scripts/bird_interact/setup_pg_wrappers.py`).

## 4. Run

Three run scripts, same underlying pipeline (`init → phase1 [→ debug] → phase2 [→ debug]`):

| Script | Use for |
| --- | --- |
| `scripts/bird_interact/smoke_bird_interact.py` | One task, minimal — sanity-check the three-port setup end to end, then shuts the adapter down. |
| `scripts/bird_interact/eval_bird_interact.py` | One task, full parity with the real orchestrator flow (pick by `--instance-id`, `--db`, or `--random`). |
| `scripts/bird_interact/run_all_bird_interact.py` | Batch/overnight — all (or filtered) query tasks, adapter started once and reused, results written incrementally so a crash doesn't lose progress. |
| `scripts/bird_interact/run_bird_interact_cinteract.py` | Runs the **official** Bird c-Interact orchestrator (not our own re-implementation) against the Auto-Ontology adapter. ⚠️ Its manual uvicorn bootstrap does **not** go through `start_bird_services.sh`, so it does **not** apply the ADK patches — prefer one of the scripts above unless you specifically need the official orchestrator, and if you do use it, apply `scripts/bird_interact/patches/adk_p1snap_name_collision.patch` to the ADK checkout manually first (the script prints a loud warning if it detects the checkout is unpatched). |

All three (except `run_bird_interact_cinteract.py`) require `:6001` and
`:6002` already up (step 3) and start the Auto-Ontology adapter themselves (default port
`:6003`).

`run_all_bird_interact.py` is the one you'll use for scored runs. Key flags:

| Flag | Purpose |
| --- | --- |
| `--data` | Path to the combined GT jsonl (default: `datasets/bird_interact/bird_interact_data_with_gt.jsonl`). Point this at `bird_interact_full/...` to run Full. |
| `--output` | Output stem → `results/<stem>/<stem>.jsonl` + `.csv` (default `cinteract_query_all`). |
| `--limit N` | Cap number of tasks. |
| `--difficulty {simple,moderate,challenging}` | Filter to one tier. |
| `--shuffle` | Randomize task order. **Not seeded** — there is no `random.seed()` call anywhere in the pipeline, so a shuffled run's task order is not reproducible between runs. If you need a reproducible subset, use `--include`/`--force-include` with explicit instance IDs instead. |
| `--include IDS...` / `--exclude IDS...` | Run only / skip specific instance_ids. |
| `--force-include IDS...` | Guarantee these instance_ids are in the run, fill the rest of `--limit` from the remaining pool. |
| `--agent-port` (default 6003) | Auto-Ontology adapter port. |
| `--agent {coordinator,unified}` | a-Interact only: which agent answers each task (see [Unified agent](#unified-agent)). Sets `AO_BIRD_AGENT` for the adapter, over `.env`; default is `AO_BIRD_AGENT`, else `coordinator`. |
| `--phase-timeout` (default 1800s for a-interact, 600s for c-interact) | Per `run_session` HTTP call. a-Interact matches the reference orchestrator's 1800s; c-Interact stays at 600s. |
| `--health-timeout` (default 10s) | Per-service health-check timeout before giving up. |
| `--overwrite` | Overwrite an existing output stem instead of failing. |

Recommended for long runs (prevents the Mac from sleeping mid-run):

```bash
caffeinate -i uv run python scripts/bird_interact/run_all_bird_interact.py --output my_run_name
```

## Column meanings

The seeder turns each database's upstream `<db>_column_meaning_base.json`
into `datasets/bird_interact[_full]/<db>/metadata.json`, which ingestion
stamps onto the catalog as column descriptions, so they reach Auto
Ontology's semantic layer and embeddings. JSONB columns keep their per-field
meanings as `field.path: meaning` lines. Run
`main.py --database-name bird_interact --skip-eval` (or `bird_interact_full`)
after seeding to ingest them. For these two the compile stores the sample-value
flags off, so it never samples or probes source values.

In a-Interact the reference agent pays for these (`get_all_column_meanings`,
1 coin); building them into the ontology gives them to Auto Ontology free on
every task. Report a-Interact numbers as "ontology built with the dataset's
column documentation".

## Schema-only control

Use the batch runner with `--schema-only` for either protocol. Prepare the task
databases, ground truth and ADK services as above. Skip Auto Ontology catalog
ingestion and semantic compilation. Set `GYM_MODEL` and
`DEFAULT_MODELS_API_KEY` for the answering model. Optionally set
`GYM_MODEL_URL` to an OpenAI-compatible API base ending in `/v1`.

```sh
data=datasets/bird_interact_full/bird_interact_data_with_gt.jsonl
uv run python scripts/bird_interact/run_all_bird_interact.py --data "$data" --schema-only --limit 2
uv run python scripts/bird_interact/run_all_bird_interact.py --data "$data" --mode a-interact --schema-only --limit 2
```

The model sees the raw ADK schema and question. It can ask the simulator
for clarification, revise rejected SQL and answer a follow-up after a pass.
It has no catalog, column meanings, knowledge base or data exploration tools.
c-Interact keeps its clarification limit and one debug retry per failed
submission in each phase. a-Interact charges 1 coin for schema, 2 per
clarification and 3 per submission from the usual budget. Both use the
same ADK grader as their Auto Ontology runs.

Omit `--agent` with `--schema-only`. Default output names end in
`_schema_only`, and JSONL records carry `"bird_agent": "schema_only"`.
Resume a run with its original policy.

## a-Interact

`--mode a-interact` follows the reference ADK's `orchestrator/ainteract.py`:
one `run_session` call per task, carrying only the database name, the
ambiguous query and a bird-coin budget of `6 + 2 × ambiguities + 2 × patience`
(patience = 3). That call waits 1800 seconds, the same limit as
`run_agent_session` in the reference orchestrator. The adapter then runs the
whole task inside that call —
Phase 1, debug retries, the user simulator's phase transition, the follow-up
and its retries — and charges every action at the reference tool prices
(`auto_ontology_eval/bird_interact/budget.py`):

| Action | Cost |
| --- | --- |
| Schema + all column meanings + all KB definitions, bought once at session start | 1 + 1 + 1 |
| Each query Auto Ontology runs against the database (`execute_sql`) | 1 |
| `ask_user` | 2 |
| `submit_sql` | 3 |

What differs from c-Interact:

- **No fixed debug retry.** A phase keeps resubmitting while the budget lasts.
  It stops early if a debug turn regenerates SQL that already failed, since a
  resubmission would be graded the same.
- **Asks are budget-bound.** An ask is allowed while the balance still covers
  the ask and one submission, which is the reference rule. Phase 2 still asks
  nothing.
- **Phase 1 holds 4 coins in the same wallet.** A phase-1 query or ask is
  refused when it would leave fewer than 4 coins. `submit_sql` can spend those
  coins, including a debug submission and one that spends the wallet to zero.
  Phase 2 has no floor: its queries spend until fewer than 1 coin remains. A
  refused query is not treated as a bad SQL statement: generation stops and
  the SQL already produced is submitted. An empty submit action falls back to
  that last generated SQL; if none exists, it stops without paying for an empty
  submission. If the user simulator returns its failure fallback, further asks
  stop, so a dead simulator cannot spend the rest of the wallet on empty
  answers.
- **Reward ignores retries.** The grader awards 0.7 / 0.3 for a pass however
  many submissions it took; c-Interact's 0.5 / 0.2 debug rewards don't apply.
- **Budget rules match the reference callbacks.** A submission is allowed even
  when the balance can't cover it, as the final action. One that spends the
  balance to zero also ends the task, even after a Phase 1 pass.
- **Auto Ontology's own queries are charged as `execute_sql`.** Each session
  gets its connectors wrapped in `MeteredConnector` (`budget.py`), which
  charges every `execute()` 1 coin and refuses one the balance can't cover,
  as the reference tool does. They still run against the base database
  directly, not through the DB environment. Schema introspection on the
  connector stays free, since the schema was already bought.

Output records carry `initial_budget`, `budget_used`, charged and refused
query counts (`queries`, `queries_refused`), per-phase submission counts and a `stop_reason` (`done`, `budget_exhausted`, `repeated_sql`, ...)
in place of c-Interact's debug columns, plus `bird_agent`, `asks`,
`coins_by_tool` and, for the unified agent, `lookups`,
`lookups_before_first_ask` and `agent_trajectory`. The default output stem is
`ainteract_query_all`. `analyze_bird_interact.py` is written for c-Interact
records; on an a-Interact run it adds a "Bird-Coin Usage" section split by
agent.

### Unified agent

`AO_BIRD_AGENT=unified` (or `--agent unified`) replaces the coordinator's
step-by-step loop for a-Interact with one budget-aware Auto Ontology ReAct
episode per task (`auto_ontology.retrieval.interactive.run_interactive_task`).
The model itself:

- looks up the semantic layer (`retrieve` with `purpose=information`: terms,
  attributes, column meanings, JSONB keys) and the task's knowledge base, which
  the adapter bought up front (`purpose=knowledge`), for free, and asks the user
  only what those leave open — one question per `ask_user`;
- reads a `BUDGET:` line after every tool call (`Budget.status_line`) and
  decides how to spend it: `ask_user` 2, `submit` 3, `run_sql` 1. A submission
  goes to the grader as written — neither run locally first nor rewritten — so
  it costs exactly 3 coins. Questions are allowed while one leaves 6 coins
  (`ASK_KEEP`, two submissions), and after a wrong grade the agent must ask
  before submitting again while it can still afford to. A phase's first
  submission waits until no more than 10 coins are left
  (`FIRST_SUBMIT_MAX_LEFT`) while a question can still be asked;
- gets each submission's grade back in the same episode: a wrong one is fixed
  and resubmitted, a Phase 1 pass brings the follow-up question into the same
  conversation, and the episode ends on a Phase 2 pass or when no submission
  is affordable.

The adapter still buys schema, column meanings and KB for 3 coins up front.
It charges the reference prices and relays asks, submissions and the phase
transition. It does not cap clarification turns, hold a Phase 1 query floor,
or stop on a repeated SQL: `ask_user` is offered only while it leaves a
submission's 3 coins, and the episode refuses to resend a query already
graded wrong. The numeric-type and row-order rewrites the coordinator applies
before grading are shared with it. The similar-table row counts `retrieve`
would run are off (`TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS=0`), so `retrieve`
stays free, and `retrieve` always shows descriptions and column meanings whole
(`TEXT_TO_SQL_REACT_CLIP_CATALOG=false`, over `.env`). Requires an Auto Ontology install that has
`run_interactive_task`; the coordinator runs on older pins.

Compare the two on the same subset:

```bash
uv run python scripts/bird_interact/run_all_bird_interact.py --mode a-interact \
  --agent coordinator --include <ids...> --output ab_coordinator
uv run python scripts/bird_interact/run_all_bird_interact.py --mode a-interact \
  --agent unified --include <ids...> --output ab_unified
```

## 5. Results — where and what format

Each run writes to `results/<stem>/`:

- **`<stem>.jsonl`** — rich per-task run records (dialogue history, extracted
  entities, timing, generated SQL per phase, etc.). Join with the source
  dataset by `instance_id` for difficulty/ambiguity fields — the run record
  itself only carries run-time data.
- **`<stem>.csv`** — lightweight, written incrementally (crash-safe). Columns:
  `instance_id, dataset, database, max_turn, turns_used, phase1_passed,
  phase1_debug_ran, phase2_passed, phase2_debug_ran, total_reward,
  exec_error_p1, exec_error_p2, error`.
- **`<stem>_adapter.log`** — Auto-Ontology adapter stdout/stderr for the run.

Then run analysis on the JSONL:

```bash
python scripts/bird_interact/analyze_bird_interact.py results/<stem>/<stem>.jsonl
```

This produces (all under `results/<stem>/`, no LLM calls, joins with the
source dataset for difficulty/ambiguity fields):

- **`<stem>_report.txt`** — full text report (tee'd from stdout).
- **`<stem>_analysis.json`** — structured version of the same analysis.
- **`<stem>_charts.png`** / **`<stem>_charts_diag.png`** — score distribution
  and diagnostic charts.
- **`<stem>_instances.txt`** — plain list of instance IDs in the run.

**"SR" = Success Rate.** The report's "Leaderboard-style SR" section prints
four SR variants (denominator = number of tasks that ran without a hard
error), each as `n/total (pct%)`:

- `P1 SR (no debug)` — Phase 1 passed on the first try.
- `P1 SR (+debug)` — Phase 1 passed either on the first try or after the debug retry.
- `Follow-up SR (no debug)` — Phase 2 passed on the first try (only tasks with a follow-up).
- `Follow-up SR (+debug)` — Phase 2 passed first try or after debug retry.

## Environment variables

| Variable | Used by | Purpose |
| --- | --- | --- |
| `BIRD_INTERACT_ADK_DIR` | `start_bird_services.sh`, `eval_bird_interact.py`, `run_bird_interact_cinteract.py` | Overrides the ADK checkout path (default `third_party/BIRD-Interact/BIRD-Interact-ADK`). Not in `.env.example`. |
| `START_BIRD_SERVICES_DRY_RUN` | `start_bird_services.sh` | Set to print the command instead of running it. |
| `AO_BIRD_AGENT` | adapter (`server.py`) | `coordinator` (default) or `unified`: which agent answers an a-Interact task. c-Interact always uses the coordinator. |
| `BIRD_INTERACT_REQUIRE_KB_CHILDREN` | adapter (`server.py`) | Set to `1` to make the adapter refuse to start when it finds no `children_knowledge` links for its databases. Off by default: the adapter starts and its `[kb] startup:` log line says what loaded. |

General prerequisites (Postgres, `.env`, `uv sync`) are covered in the
top-level [README.md](../../README.md#quickstart) — they apply here too.

## Known issues

- **`labor_certification_applications` name-collision bug** — see
  `auto_ontology_eval/bird_interact/known_issues.py`. Fixed by
  `scripts/bird_interact/patches/adk_p1snap_name_collision.patch`, applied automatically (and
  mandatorily) by `start_bird_services.sh`. If you bypass that script (e.g.
  `run_bird_interact_cinteract.py`'s manual bootstrap), this bug can silently
  overwrite a real Phase 1 pass with `reward=0` and mis-grade Phase 2 against
  Phase 1's solution instead of the follow-up's.

## Work process and solution method

### Clarification

Initially, most failures were due to insufficient clarification. The fix was
to examine conversation flows to identify which questions users tended not to
answer, then add guards to catch them — LLM-based guards like a completeness
check (especially useful for questions with an incompletely specified
formula), and deterministic guards like flagging 2+ close VDB hits (an
embedding-distance gap check, not regex).

Eventually, a large majority of remaining failures were categorized as
SQL-generation failures rather than clarification failures. That drove the
next debugging stage, handled two ways:

### SQL-generation

- **Error buckets** — use an LLM to compare GT SQL against submitted SQL
  across hundreds of tasks, producing a short failure reason for each. Cluster
  those reasons by similarity into failure "buckets," each tagged with how
  many tasks it affects. That count, combined with how solvable the bucket
  looked, set the priority for which bugs to address first. Typical fixes
  were adding a guard, an entry in a prompt, or another line in the debug
  seed.

- **Outliers** — scan the codebase for non-standard errors, such as timeouts
  or unusual cases (e.g. the submitted SQL being identical to gold, which
  pointed to a different class of bug). Example fixes included adding
  fallback options so a single LLM crash doesn't lose all information for
  that task.