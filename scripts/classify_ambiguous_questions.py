"""Flag the questions whose wording leaves open a choice that changes the answer.

Reads only each question and its evidence, never the gold SQL or results, and
asks the model whether the question has one of the ambiguities the
interpretations prompt addresses: which date places a row in a period, which
rows count, and what one unit of a count is. Writes one row per question:

    question_id,ambiguous,reason

The resources server's custom_prompts_questions_csv reads the rows marked
ambiguous=true and sends the custom prompt to those questions only.

    cd ~/GSF && set -a && source <repo>/.env && set +a && \
    PYTHONPATH=<repo> uv run python <repo>/scripts/classify_ambiguous_questions.py \
        TASKS.jsonl OUT.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ontology_sql_eval.env import load_env

load_env()
from auto_ontology.utils.llm_invoke import get_llm_client  # noqa: E402

PROMPT = """\
You review questions that will be answered by one SQL query over a business \
database. Decide whether the question's wording leaves open a choice that \
would change the answer, of one of these kinds:
- which date or timestamp places a row in a period, when the records plausibly \
carry several (for example ordered, approved, shipped, delivered, finished);
- which rows count, when the question names or implies a status, kind or type \
whose boundary is unclear;
- what one unit of a count is (each entity once, or each occurrence).

Only these kinds count. Do not flag output formatting, rounding, tie-breaking, \
column naming, or choices the question or its evidence settles. Flag a \
question only when a careful analyst would have to pick between readings.

QUESTION
{question}
{evidence}
Reply with JSON only: {{"ambiguous": true or false, "reason": "<one short sentence>"}}"""


def classify(client, task: dict) -> dict:
    evidence = (task.get("evidence") or "").strip()
    text = PROMPT.format(
        question=task["question"].strip(),
        evidence=f"\nEVIDENCE\n{evidence}\n" if evidence else "",
    )
    for _ in range(3):
        try:
            reply = client.invoke(text)
            content = getattr(reply, "content", reply)
            if isinstance(content, list):
                content = "".join(
                    c.get("text", "") if isinstance(c, dict) else str(c)
                    for c in content
                )
            match = re.search(r"\{.*\}", str(content), re.DOTALL)
            verdict = json.loads(match.group(0)) if match else {}
            return {
                "question_id": str(task["id"]),
                "ambiguous": bool(verdict.get("ambiguous")),
                "reason": str(verdict.get("reason") or "").strip(),
            }
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"[:200]
    raise RuntimeError(f"{task['id']}: {error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", type=Path, help="JSONL with id, question, evidence")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    tasks = [json.loads(line) for line in args.tasks.open() if line.strip()]
    client = get_llm_client(max_tokens=300)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda t: classify(client, t), tasks))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "ambiguous", "reason"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "ambiguous": str(row["ambiguous"]).lower()})
    flagged = sum(r["ambiguous"] for r in rows)
    print(
        f"{flagged}/{len(rows)} questions flagged ambiguous -> {args.out}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
