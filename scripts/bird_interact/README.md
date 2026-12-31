# BIRD-Interact: how to run it and read the results

This is the single onboarding doc for BIRD-Interact in this repo. Individual
scripts have their own docstrings/`--help` with full flag details — this page
ties them together and calls out the things that are easy to miss.

## Scope — read this first

- **a-Interact only.** The adapter speaks the reference ADK's a-Interact
  protocol (`orchestrator/ainteract.py`) and refuses any other mode.
- **Query-category tasks only.** Management tasks are explicitly excluded —
  `scripts/bird_interact/run_all_bird_interact.py` hardcodes a `category == "query"` filter
  (`_load_tasks`, look for `# Hardcoded: query category only`). If you write a
  new run script, carry this filter forward or call out that it doesn't.
- Two dataset variants are supported: **Lite** (~300 tasks / 18 DBs) and
  **Full** (600 tasks / 22 DBs).
- See also the [BIRD-Interact entry](../../README.md#benchmarks-and-datasets) in the top-level README.md.

## Pipeline flow

Each task is one `run_session` call carrying only the database name, the
ambiguous query and a bird-coin budget. Inside that call one budget-aware Auto
Ontology ReAct episode (`auto_ontology.retrieval.interactive.run_interactive_task`)
works through both phases:

```
init_session (buy schema + column meanings + KB: 3 coins)
└─ run_session
    ├─ Phase 1: retrieve (free) ⇄ ask_user (2) ⇄ run_sql (1) → submit (3)
    │   └─ wrong grade → fix and resubmit while the budget lasts
    ├─ phase_transition (on a Phase 1 pass with a follow-up)
    └─ Phase 2: same tools, follow-up question in the same conversation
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
runner actually reads.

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

`scripts/bird_interact/run_all_bird_interact.py` runs all (or filtered) query
tasks. It requires `:6001` and `:6002` already up (step 3), starts the
Auto-Ontology adapter itself once (default port `:6003`) and reuses it, and
writes results incrementally so a crash doesn't lose progress. Key flags:

| Flag | Purpose |
| --- | --- |
| `--data` | Path to the combined GT jsonl (default: `datasets/bird_interact/bird_interact_data_with_gt.jsonl`). Point this at `bird_interact_full/...` to run Full. |
| `--output` | Output stem → `results/<stem>/<stem>.jsonl` + `.csv` (default `ainteract_query_all`). |
| `--limit N` | Cap number of tasks. |
| `--difficulty {simple,moderate,challenging}` | Filter to one tier. |
| `--shuffle` | Randomize task order. **Not seeded** — there is no `random.seed()` call anywhere in the pipeline, so a shuffled run's task order is not reproducible between runs. If you need a reproducible subset, use `--include`/`--force-include` with explicit instance IDs instead. |
| `--include IDS...` / `--exclude IDS...` | Run only / skip specific instance_ids. |
| `--force-include IDS...` | Guarantee these instance_ids are in the run, fill the rest of `--limit` from the remaining pool. |
| `--agent-port` (default 6003) | Auto-Ontology adapter port. |
| `--phase-timeout` (default 1800s) | Per `run_session` HTTP call, the reference orchestrator's limit. |
| `--health-timeout` (default 10s) | Per-service health-check timeout before giving up. |
| `--workers N` | Tasks run concurrently, at most one per database. |
| `--overwrite` / `--resume` | Replace an existing output stem, or append to it and skip the tasks it already has. |
| `--schema-only` | Run the [schema-only control](#schema-only-control) instead of Auto Ontology. |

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

The reference agent pays for these (`get_all_column_meanings`, 1 coin), and so
does the adapter, once per task. Building them into the ontology additionally
makes them searchable. Report numbers as "ontology built with the dataset's
column documentation".

## Budget

The budget is the reference `6 + 2 × ambiguities + 2 × patience` (patience =
3). Every action is charged at the reference tool prices
(`auto_ontology_eval/bird_interact/budget.py`):

| Action | Cost |
| --- | --- |
| Schema + all column meanings + all KB definitions, bought once at session start | 1 + 1 + 1 |
| Each query Auto Ontology runs against the database (`execute_sql`) | 1 |
| `ask_user` | 2 |
| `submit_sql` | 3 |

- **No fixed debug retry.** A phase keeps resubmitting while the budget lasts.
- **Reward ignores retries.** The grader awards 0.7 / 0.3 for a pass however
  many submissions it took.
- **Budget rules match the reference callbacks.** A submission is allowed even
  when the balance can't cover it, as the final action. One that spends the
  balance to zero also ends the task, even after a Phase 1 pass.
- **Auto Ontology's own queries are charged as `execute_sql`.** Each session
  gets its connectors wrapped in `MeteredConnector` (`budget.py`), which
  charges every `execute()` 1 coin and refuses one the balance can't cover,
  as the reference tool does. A refused query reaches the agent as a refusal,
  not as a SQL error to fix. Queries still run against the base database
  directly, not through the DB environment. Schema introspection on the
  connector stays free, since the schema was already bought.
- **A dead user simulator stops the asking.** If the simulator returns its
  failure fallback, further asks are refused, so it cannot spend the rest of
  the wallet on empty answers.

## The agent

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

The adapter charges the reference prices and relays asks, submissions and the
phase transition. It does not cap clarification turns or stop on a repeated
SQL: `ask_user` is offered only while it leaves two submissions' 6 coins, and
the episode refuses to resend a query already graded wrong. The similar-table
row counts `retrieve` would run are off
(`TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS=0`), so `retrieve` stays free, and
`retrieve` always shows descriptions and column meanings whole
(`TEXT_TO_SQL_REACT_CLIP_CATALOG=false`, over `.env`).

## Schema-only control

Use the batch runner with `--schema-only`. Prepare the task databases, ground
truth and ADK services as above. Skip Auto Ontology catalog ingestion and
semantic compilation. Set `GYM_MODEL` and `DEFAULT_MODELS_API_KEY` for the
answering model. Optionally set `GYM_MODEL_URL` to an OpenAI-compatible API
base ending in `/v1`.

```sh
data=datasets/bird_interact_full/bird_interact_data_with_gt.jsonl
uv run python scripts/bird_interact/run_all_bird_interact.py --data "$data" --schema-only --limit 2
```

The model sees the raw ADK schema and question. It can ask the simulator
for clarification, revise rejected SQL and answer a follow-up after a pass.
It has no catalog, column meanings, knowledge base or data exploration tools.
It is charged 1 coin for the schema, 2 per clarification and 3 per submission
from the usual budget, and graded by the same ADK grader as Auto Ontology.
Its Phase 1 asks stop once they would leave fewer than 4 coins
(`PHASE1_QUERY_FLOOR`), and it stops early if it regenerates SQL that already
failed, since a resubmission would be graded the same.

Default output names end in `_schema_only`, and JSONL records carry
`"bird_agent": "schema_only"`. Resume a run with its original policy.

## 5. Results — where and what format

Each run writes to `results/<stem>/`:

- **`<stem>.jsonl`** — rich per-task run records (dialogue history, tool
  trajectory, the agent's trajectory, timing, submitted SQL per phase, etc.).
  Join with the source dataset by `instance_id` for difficulty/ambiguity
  fields — the run record itself only carries run-time data.
- **`<stem>.csv`** — lightweight, written incrementally (crash-safe). Columns:
  `instance_id, dataset, database, initial_budget, budget_used, turns_used,
  queries, queries_refused, phase1_passed, phase1_submits, phase2_passed,
  phase2_submits, total_reward, exec_error_p1, exec_error_p2, stop_reason,
  bird_agent, asks, lookups_before_first_ask, error`.
- **`<stem>_adapter.log`** — Auto-Ontology adapter stdout/stderr for the run.

`stop_reason` is `done`, `budget_exhausted`, `agent_<reason>` for the
episode's own end, or, for the schema-only control, `repeated_sql`,
`empty_sql`, `ask_unaffordable` or `max_agent_steps`.

Then run analysis on the JSONL:

```bash
python scripts/bird_interact/analyze_bird_interact.py results/<stem>/<stem>.jsonl
```

This produces (all under `results/<stem>/`, no LLM calls, joins with the
source dataset for difficulty/ambiguity fields):

- **`<stem>_report.txt`** — full text report (tee'd from stdout), including
  bird-coin usage by agent.
- **`<stem>_analysis.json`** — structured version of the same analysis.
- **`<stem>_charts.png`** / **`<stem>_charts_diag.png`** — score distribution
  and diagnostic charts.
- **`<stem>_instances.txt`** — plain list of instance IDs in the run.

**"SR" = Success Rate.** The report's "Leaderboard-style SR" section prints
four SR variants (denominator = number of tasks that ran without a hard
error), each as `n/total (pct%)`:

- `P1 SR (first submit)` — Phase 1 passed on its first submission.
- `P1 SR (any submit)` — Phase 1 passed on any submission.
- `Follow-up SR (first submit)` — Phase 2 passed on its first submission (tasks without a follow-up count once Phase 1 passed).
- `Follow-up SR (any submit)` — Phase 2 passed on any submission.

## Environment variables

| Variable | Used by | Purpose |
| --- | --- | --- |
| `BIRD_INTERACT_ADK_DIR` | `start_bird_services.sh`, adapter (`server.py`) | Overrides the ADK checkout path (default `third_party/BIRD-Interact/BIRD-Interact-ADK`). Not in `.env.example`. |
| `START_BIRD_SERVICES_DRY_RUN` | `start_bird_services.sh` | Set to print the command instead of running it. |
| `BIRD_INTERACT_REQUIRE_KB_CHILDREN` | adapter (`server.py`) | The adapter refuses to start when none of its databases has `children_knowledge` links under the ADK checkout, which means the dataset is not linked there (re-run the seeder). Set to `0` to start anyway. Its `[kb] startup:` log line says what loaded. |
| `BIRD_SCHEMA_ONLY` | adapter (`server.py`) | `1` runs the schema-only control; set by `--schema-only`. |

General prerequisites (Postgres, `.env`, `uv sync`) are covered in the
top-level [README.md](../../README.md#quickstart) — they apply here too.

## Known issues

- **`labor_certification_applications` name-collision bug** — see
  `auto_ontology_eval/bird_interact/known_issues.py`. Fixed by
  `scripts/bird_interact/patches/adk_p1snap_name_collision.patch`, applied automatically (and
  mandatorily) by `start_bird_services.sh`. If you start the ADK services any
  other way, this bug can silently overwrite a real Phase 1 pass with
  `reward=0` and mis-grade Phase 2 against Phase 1's solution instead of the
  follow-up's.
