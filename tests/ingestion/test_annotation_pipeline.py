from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import main


class AnnotationPipelineTest(unittest.TestCase):
    @staticmethod
    def _semantic_module():
        compile_semantic = MagicMock(return_value=7)
        auto_ontology_semantic = types.ModuleType("auto_ontology.semantic")
        auto_ontology_compile = types.ModuleType("auto_ontology.semantic.compile")
        auto_ontology_compile.run_semantic_compilation = compile_semantic
        module_name = "auto_ontology_eval.ingestion.semantic"
        sys.modules.pop(module_name, None)
        with patch.dict(
            sys.modules,
            {
                "auto_ontology.semantic": auto_ontology_semantic,
                "auto_ontology.semantic.compile": auto_ontology_compile,
            },
        ):
            semantic = importlib.import_module(module_name)
        return semantic, compile_semantic

    def test_semantic_compile_automatically_applies_saved_descriptions(self) -> None:
        semantic, compile_semantic = self._semantic_module()
        with patch.object(semantic, "apply_saved_descriptions") as apply_descriptions:
            self.assertEqual(semantic.run_semantic("cards", benchmark_name="bird"), 7)
        compile_semantic.assert_called_once_with("cards")
        apply_descriptions.assert_called_once_with("cards", "bird")

    def test_semantic_preserves_global_annotation_fallback(self) -> None:
        semantic, compile_semantic = self._semantic_module()
        with patch.object(semantic, "apply_saved_descriptions") as apply_descriptions:
            self.assertEqual(semantic.run_semantic("wideworldimporters"), 7)
        compile_semantic.assert_called_once_with("wideworldimporters")
        apply_descriptions.assert_called_once_with("wideworldimporters", None)

    def test_semantic_compile_can_skip_sample_values(self) -> None:
        semantic, compile_semantic = self._semantic_module()
        events: list[object] = []
        compile_semantic.side_effect = lambda db: events.append(("compile", db))

        @contextlib.contextmanager
        def flags_set(flags):
            events.append(("set", flags))
            yield
            events.append("restored")

        with (
            patch.object(semantic, "apply_saved_descriptions"),
            patch.object(semantic, "flags_stored", flags_set),
        ):
            semantic.run_semantic(
                "alien", benchmark_name="bird_interact", probe_sample_values=False
            )
        self.assertEqual(
            events,
            [("set", semantic.NO_SAMPLE_VALUE_FLAGS), ("compile", "alien"), "restored"],
        )
        flags = semantic.NO_SAMPLE_VALUE_FLAGS
        self.assertIs(flags["columns_sample_values_enabled"], False)
        self.assertIs(flags["distinct_value_probing_enabled"], False)
        self.assertIs(flags["description_sample_values_enabled"], True)

    def test_flags_set_through_env_without_configurations_table(self) -> None:
        """Without the frontend there is no table; the env must carry the flags."""
        semantic, _ = self._semantic_module()
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = (False,)
        connect = MagicMock()
        connect.return_value.__enter__.return_value = conn
        flags = {
            "columns_sample_values_enabled": False,
            "data_profiling_enabled": False,
            "description_sample_values_enabled": True,
        }
        with (
            patch.object(semantic.psycopg, "connect", connect),
            patch.object(semantic, "get_postgres_connection_string"),
            patch.dict(os.environ, {"DATA_PROFILING_ENABLED": "true"}),
        ):
            os.environ.pop("COLUMNS_SAMPLE_VALUES_ENABLED", None)
            os.environ.pop("DESCRIPTION_SAMPLE_VALUES_ENABLED", None)
            with semantic.flags_stored(flags):
                self.assertEqual(os.environ["COLUMNS_SAMPLE_VALUES_ENABLED"], "false")
                self.assertEqual(os.environ["DATA_PROFILING_ENABLED"], "false")
                self.assertEqual(
                    os.environ["DESCRIPTION_SAMPLE_VALUES_ENABLED"], "true"
                )
            self.assertNotIn("COLUMNS_SAMPLE_VALUES_ENABLED", os.environ)
            self.assertNotIn("DESCRIPTION_SAMPLE_VALUES_ENABLED", os.environ)
            self.assertEqual(os.environ["DATA_PROFILING_ENABLED"], "true")
        conn.execute.assert_called_once()
        conn.commit.assert_not_called()

    def test_main_passes_benchmark_name_to_each_ingest(self) -> None:
        ingest = types.ModuleType("auto_ontology_eval.ingestion.ingest")
        ingest.run_ingest = MagicMock()
        connection_strings = "sqlite:///first.sqlite,sqlite:///second.sqlite"
        with (
            patch.dict(os.environ, {"CONNECTION_STRINGS": connection_strings}),
            patch.dict(sys.modules, {"auto_ontology_eval.ingestion.ingest": ingest}),
        ):
            main.stage_ingest("bird")

        self.assertEqual(ingest.run_ingest.call_count, 2)
        ingest.run_ingest.assert_any_call("sqlite:///first.sqlite", "bird", reset=True)
        ingest.run_ingest.assert_any_call("sqlite:///second.sqlite", "bird", reset=True)

    def test_main_forwards_no_reset_to_each_ingest(self) -> None:
        """Resetting is the default; --no-reset has to reach every database.

        One connection string left resetting while another was asked not to
        would clear half a multi-database benchmark, and the ingest that did
        the clearing would report success.
        """
        ingest = types.ModuleType("auto_ontology_eval.ingestion.ingest")
        ingest.run_ingest = MagicMock()
        connection_strings = "sqlite:///first.sqlite,sqlite:///second.sqlite"
        with (
            patch.dict(os.environ, {"CONNECTION_STRINGS": connection_strings}),
            patch.dict(sys.modules, {"auto_ontology_eval.ingestion.ingest": ingest}),
        ):
            main.stage_ingest("bird", reset=False)

        self.assertEqual(ingest.run_ingest.call_count, 2)
        for call in ingest.run_ingest.call_args_list:
            self.assertIs(call.kwargs["reset"], False)

    def test_main_separates_database_from_benchmark_for_one_connection(self) -> None:
        for probe in (True, False):
            with self.subTest(probe_sample_values=probe):
                self._check_stage_semantic(probe)

    def _check_stage_semantic(self, probe: bool) -> None:
        ingest = types.ModuleType("auto_ontology_eval.ingestion.ingest")
        ingest.database_name_for = MagicMock(return_value="california_schools")
        semantic = types.ModuleType("auto_ontology_eval.ingestion.semantic")
        semantic.run_semantic = MagicMock()
        connection_string = "sqlite:///california_schools.sqlite"
        with (
            patch.dict(os.environ, {"CONNECTION_STRINGS": connection_string}),
            patch.dict(
                sys.modules,
                {
                    "auto_ontology_eval.ingestion.ingest": ingest,
                    "auto_ontology_eval.ingestion.semantic": semantic,
                },
            ),
        ):
            main.stage_semantic("bird", probe_sample_values=probe)

        ingest.database_name_for.assert_called_once_with(connection_string)
        semantic.run_semantic.assert_called_once_with(
            "california_schools", "bird", probe_sample_values=probe
        )

    def test_main_leaves_sample_values_to_the_compile(self) -> None:
        with patch.object(main, "stage_semantic") as stage_semantic:
            main.main(
                [
                    "--database-name",
                    "bird_interact_full",
                    "--skip-migrate",
                    "--skip-ingest",
                    "--skip-eval",
                ]
            )
        stage_semantic.assert_called_once_with("bird_interact_full")

    def test_sample_values_are_skipped_only_for_bird_interact(self) -> None:
        semantic, _ = self._semantic_module()
        expected = {"bird": True, "bird_interact": False, "bird_interact_full": False}
        for benchmark, probe in expected.items():
            with self.subTest(benchmark=benchmark):
                self.assertIs(
                    semantic.samples_source_values("any_db", benchmark), probe
                )

    def test_without_a_benchmark_the_dataset_folder_decides(self) -> None:
        semantic, _ = self._semantic_module()
        with tempfile.TemporaryDirectory() as root:
            datasets = Path(root, "datasets")
            (datasets / "bird_interact_full" / "archeology_scan").mkdir(parents=True)
            (datasets / "bird" / "dev" / "card_games").mkdir(parents=True)
            with patch.object(semantic, "REPO_ROOT", Path(root)):
                self.assertEqual(
                    semantic.benchmarks_holding("archeology_scan"),
                    {"bird_interact_full"},
                )
                self.assertEqual(semantic.benchmarks_holding("card_games"), {"bird"})
                self.assertFalse(
                    semantic.samples_source_values("archeology_scan", None)
                )
                self.assertTrue(semantic.samples_source_values("card_games", None))
                self.assertTrue(semantic.samples_source_values("unknown", None))

    def test_semantic_compile_infers_skipping_sample_values(self) -> None:
        semantic, compile_semantic = self._semantic_module()

        @contextlib.contextmanager
        def flags_set(flags):
            yield

        with (
            patch.object(semantic, "apply_saved_descriptions"),
            patch.object(
                semantic, "flags_stored", MagicMock(wraps=flags_set)
            ) as stored,
        ):
            semantic.run_semantic("archeology_scan", "bird_interact_full")
            semantic.run_semantic("california_schools", "bird")
        stored.assert_called_once_with(semantic.NO_SAMPLE_VALUE_FLAGS)
        self.assertEqual(compile_semantic.call_count, 2)

    def test_main_without_connection_strings_does_not_compile_bird_interact(
        self,
    ) -> None:
        semantic, compile_semantic = self._semantic_module()
        for benchmark in sorted(semantic.NO_SAMPLE_VALUE_BENCHMARKS):
            with (
                self.subTest(benchmark=benchmark),
                patch.dict(os.environ, {"CONNECTION_STRINGS": ""}),
                patch.dict(
                    sys.modules, {"auto_ontology_eval.ingestion.semantic": semantic}
                ),
                self.assertRaisesRegex(EnvironmentError, "CONNECTION_STRINGS"),
            ):
                main.stage_semantic(benchmark)
        compile_semantic.assert_not_called()

    def test_an_unrecognised_database_warns_that_it_samples(self) -> None:
        semantic, compile_semantic = self._semantic_module()
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(semantic, "REPO_ROOT", Path(root)),
            patch.object(semantic, "apply_saved_descriptions"),
            self.assertLogs(semantic.logger, "WARNING") as logs,
        ):
            semantic.run_semantic("dw")
        compile_semantic.assert_called_once_with("dw")
        self.assertIn("compiling dw with source sampling", logs.output[0])

    def test_benchmarks_holding_reads_the_database_name_literally(self) -> None:
        semantic, _ = self._semantic_module()
        with tempfile.TemporaryDirectory() as root:
            (Path(root, "datasets", "bird_interact", "a[b]")).mkdir(parents=True)
            (Path(root, "datasets", "bird", "dev", "ab")).mkdir(parents=True)
            with patch.object(semantic, "REPO_ROOT", Path(root)):
                self.assertEqual(semantic.benchmarks_holding("a[b]"), {"bird_interact"})
                self.assertEqual(semantic.benchmarks_holding("a[!x]"), set())

    def test_sample_values_can_be_forced_either_way(self) -> None:
        semantic, _ = self._semantic_module()
        expected = {
            (): None,
            ("--sample-values",): True,
            ("--no-sample-values",): False,
        }
        for argv, probe in expected.items():
            with self.subTest(argv=argv):
                self.assertIs(
                    semantic._parse_args(list(argv)).probe_sample_values, probe
                )
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            semantic._parse_args(["--sample-values", "--no-sample-values"])


if __name__ == "__main__":
    unittest.main()
