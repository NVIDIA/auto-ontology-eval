# Dataset file formats

Each dataset lives in `datasets/<name>/`. The folder name is the dataset name
that `main.py --database-name` selects.

```
datasets/<name>/
  evaluation.json        # questions and gold SQL (required)
  metadata.json          # table and column descriptions (optional)
  custom_analyses.json   # named example analyses (optional)
```

The examples below use `wideworldimporters`.

## `evaluation.json`

A JSON array of question objects. The benchmark reads these fields:

| Field         | Required | Purpose                                                              |
| ------------- | :------: | -------------------------------------------------------------------- |
| `question_id` |    no    | ID both arms are joined on. Defaults to a hash of the question.      |
| `db_id`       |   yes    | Database the question runs against.                                  |
| `question`    |   yes    | Natural-language question sent to both arms.                         |
| `evidence`    |    no    | Hint text appended to the question.                                  |
| `SQL`         |   yes    | Gold SQL.                                                            |
| `difficulty`  |    no    | Groups accuracy by difficulty in the report.                         |

```json
[
  {
    "question_id": 3,
    "db_id": "WIDEWORLDIMPORTERS",
    "question": "calculate the customer count by state province name",
    "evidence": "",
    "SQL": "select sp.stateprovincename as state_province_name, count(c.customerid) as customer_count from sales.customers c join application.cities ct on c.deliverycityid = ct.cityid join application.stateprovinces sp on ct.stateprovinceid = sp.stateprovinceid group by sp.stateprovincename order by state_province_name desc;",
    "difficulty": ""
  }
]
```

## `metadata.json`

An object keyed by table name. Ingestion uses it to add descriptions and sample
values to Auto-Ontology's catalog, and skips this step when the file is absent.

```json
{
  "sales.customers": {
    "description": "One row per customer account.",
    "columns": [
      {
        "name": "customername",
        "description": "Display name of the customer.",
        "value_examples": ["Tailspin Toys", "Wingtip Toys"]
      }
    ]
  }
}
```

## `custom_analyses.json`

An array of named example analyses. During ingestion, each one is parsed against
the ingested schema, added to the ontology as a custom analysis, and embedded
for retrieval.

```json
[
  {
    "name": "Americas Region Countries",
    "description": "Countries that belong to the Americas region.",
    "sql": "select region from application.countries where region like '%Americas%'"
  }
]
```

For BIRD, the repository's own descriptions and analyses live in
`inputs/annotations/` and take precedence over the downloaded dataset's copies;
see [the ingestion guide](../auto_ontology_eval/ingestion/README.md).

## Conversation corpora

Transcripts live under `datasets/` too, one directory per corpus and one
subdirectory per revision — a scale, in BEAM's case. It is git-ignored:
regenerable and large, so the seed script is the thing worth reviewing rather
than its output.

```
datasets/beam/<scale>/
  conversations/<id>.json   # role-tagged sessions, fetched by scripts/seed/seed_beam.py
  source.json               # what was fetched, and the hash that pins it
  questions.csv             # the question set, as published
```

The subdirectory is never named by a caller. Each format's reader owns its own
layout, the way a SQL connector owns its dialect, so ingesting any corpus takes
a name and a revision and nothing else:

```bash
uv run python -m auto_ontology_eval.ingestion.conversation_ingest beam
uv run python -m auto_ontology_eval.ingestion.conversation_ingest beam --revision 100K
```

One conversation is one memory scope, named `<corpus>_<revision>_<id>`. The
scope is what a vector search filters on, so pooling a workspace would let a
question about one conversation be answered from another. The revision is in the
name because turn indices only mean anything against the export that produced
them — which is also why `questions.csv` sits beside the export it cites
rather than with the code.

### BEAM

Synthetic and two-party: one user, one assistant, across sittings. Scored the
way the paper scored it, against the **0.358** their own memory system reached
at 100K — their judge prompt, the judge model their code hardcodes and a
single pass — so none of those is a command-line flag. The judging is NeMo Gym's
BEAM server. The headline, `overall`, is the paper's own metric (event ordering
by its rank correlation), so it is comparable to 0.358; the rubric-nugget
figure that some vendors publish for all ten abilities is reported beside it as
`overall_nugget_mean`. See
[`auto_ontology_eval/beam/config.py`](../auto_ontology_eval/beam/config.py).
