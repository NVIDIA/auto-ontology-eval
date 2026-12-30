# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge a finished run's answers again, beside the judging it already has.

    python -m auto_ontology_eval.beam.rejudge results/beam-notes-v2 --judgings 3

Writes ``agent_r1_judge2.jsonl`` and on next to ``agent_r1.jsonl``; the
monitor averages every question over all of them.

With ``--judge``, the answers are judged by another system's BEAM judge
instead (see :mod:`auto_ontology_eval.beam.judges`), written under ``--out``:

    python -m auto_ontology_eval.beam.rejudge results/beam-100K \\
        --judge mastra --out results/beam-100K-mastra
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .judges import (
    JUDGES,
    judge_with_nuggets,
    judge_with_omnimem,
    missing_answer_settings,
)
from .run import rejudge_answers

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path, nargs="+")
    parser.add_argument("--judgings", type=int, default=3)
    parser.add_argument("--scale", default="100K")
    parser.add_argument("--tag", default="agent_r1")
    parser.add_argument("--judge-model")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--judge",
        choices=JUDGES,
        help="Another system's BEAM judge instead of BEAM's own.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="With --judge: where its verdicts go. Required, so a rerun of "
        "another system's judge never lands beside BEAM's.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        help="With --judge: judgings to average, instead of the judge's own count.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="With --judge omnimem or hindsight: the local checkout or file "
        "their judge is read from.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.judge is not None:
        if args.out is None or len(args.run_dir) != 1:
            parser.error("--judge takes one run directory and --out")
        missing = missing_answer_settings(args.run_dir[0] / args.scale, args.judge)
        if missing:
            logger.warning(
                "These answers were not made with what the %s judge's published "
                "numbers were answered with (%s), so its score is not comparable "
                "to them. Answer again with main.py --judge %s.",
                args.judge,
                ", ".join(f"{k}={v}" for k, v in missing.items()),
                args.judge,
            )
        if args.judge == "omnimem":
            if args.source is None:
                parser.error("--judge omnimem needs --source, an OmniMemEval checkout")
            judge_with_omnimem(
                answers_dir=args.run_dir[0],
                out_dir=args.out,
                scale=args.scale,
                source=args.source,
                tag=args.tag,
                workers=args.workers,
            )
        else:
            judge_with_nuggets(
                args.judge,
                answers_dir=args.run_dir[0],
                out_dir=args.out,
                scale=args.scale,
                tag=args.tag,
                workers=args.workers,
                rounds=args.rounds,
                source=args.source,
            )
        return 0
    for run_dir in args.run_dir:
        rejudge_answers(
            scale=args.scale,
            tag=args.tag,
            judgings=args.judgings,
            judge_model=args.judge_model,
            workers=args.workers,
            results_dir=run_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
