from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from auto_ontology_eval.ingestion import supplements
from tests.ingestion.test_annotation_pipeline import AnnotationPipelineTest


def _questions(root: str, rows: list[dict]) -> None:
    folder = Path(root, "datasets", "beaverbench")
    folder.mkdir(parents=True)
    (folder / "evaluation.json").write_text(json.dumps(rows))


class EvidenceItemsTest(unittest.TestCase):
    def test_items_are_pooled_per_database_and_counted_once(self) -> None:
        rows = [
            {
                "db_id": "dw",
                "domain_knowledge": ["Fiscal year starts in July.", "A\nB"],
            },
            {
                "db_id": "dw",
                "evidence": "fiscal  year starts in july.\nRooms are spaces.",
            },
            {"db_id": "nova", "domain_knowledge": ["Only nova."]},
            {"db_id": "dw", "evidence": ""},
        ]
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(supplements, "REPO_ROOT", Path(root)),
        ):
            _questions(root, rows)
            self.assertEqual(
                supplements.evidence_items("beaverbench", "dw"),
                ["Fiscal year starts in July.", "A\nB", "Rooms are spaces."],
            )

    def test_a_benchmark_without_questions_has_no_items(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(supplements, "REPO_ROOT", Path(root)),
        ):
            self.assertEqual(supplements.evidence_items("beaverbench", "dw"), [])


class LoadEvidenceSupplementsTest(unittest.TestCase):
    def test_beaver_evidence_is_loaded(self) -> None:
        with (
            patch.object(supplements, "evidence_items", return_value=["x", "y"]),
            patch.object(supplements, "load_supplements", return_value=2) as load,
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(supplements.SUPPLEMENTS_FROM_EVIDENCE_ENV, None)
            self.assertEqual(
                supplements.load_evidence_supplements("dw", {"beaverbench"}), 2
            )
        load.assert_called_once_with(["x", "y"])

    def test_other_benchmarks_and_the_switch_load_nothing(self) -> None:
        cases = [
            ({"bird"}, {}),
            (set(), {}),
            ({"beaverbench"}, {"SUPPLEMENTS_FROM_EVIDENCE": "false"}),
        ]
        for benchmarks, env in cases:
            with (
                self.subTest(benchmarks=benchmarks, env=env),
                patch.dict(os.environ, env),
                patch.object(supplements, "load_supplements") as load,
            ):
                self.assertEqual(
                    supplements.load_evidence_supplements("dw", benchmarks), 0
                )
                load.assert_not_called()


class RunSemanticLoadsFirstTest(unittest.TestCase):
    def test_supplements_are_loaded_before_the_compile(self) -> None:
        semantic, compile_semantic = AnnotationPipelineTest._semantic_module()
        events: list[str] = []
        compile_semantic.side_effect = lambda db: events.append("compile")
        with (
            patch.object(semantic, "apply_saved_descriptions"),
            patch.object(
                semantic,
                "load_evidence_supplements",
                side_effect=lambda db, benchmarks: events.append(
                    f"load {db} {sorted(benchmarks)}"
                ),
            ),
        ):
            semantic.run_semantic("dw", "beaverbench")
        self.assertEqual(events, ["load dw ['beaverbench']", "compile"])
