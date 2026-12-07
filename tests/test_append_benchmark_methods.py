import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from fundus_benchmark.reproduce_vptta_rim import (
    AUDITED_METHODS,
    append_source_results,
    read_csv,
    refresh_combined_summary,
    write_csv,
    write_provenance,
)


class AppendBenchmarkMethodsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "A_BKAI"
        self.source.mkdir()
        self.staged = self.source / "tact_grata_continual"
        self.staged.mkdir()
        self.old = dict(source_code="A", source_domain="BKAI", data_mode="authors_preprocessed",
                        target_counts={"CVC-ClinicDB": 1}, seed=42, evaluated_checkpoint_sha256="original",
                        methods=["source_only", "vptta"], method_states={"vptta": {"updates": 1}})
        write_provenance(self.source / "provenance.json", self.old)
        self.old_rows = self.scores("source_only", 60, 0) + self.scores("vptta", 65, 5)
        write_csv(self.source / "summary.csv", self.old_rows)
        self.new = dict(self.old, methods=list(AUDITED_METHODS), image_normalization="minmax",
                        method_states={method: {"update_steps": 1} for method in AUDITED_METHODS})
        write_provenance(self.staged / "provenance.json", self.new)
        write_csv(self.staged / "summary.csv", self.scores("tact", 75, None, n_empty_foreground=0)
                  + self.scores("grata_continual", 72, None, n_empty_foreground=0))
        for root, method, score in ((self.source, "source_only", 60), (self.staged, "tact", 75),
                                    (self.staged, "grata_continual", 72)):
            method_path = root / method
            method_path.mkdir()
            write_csv(method_path / "summary.csv", self.scores(method, score, None))
            write_csv(method_path / "per_image.csv",
                      [dict(domain="CVC-ClinicDB", sample_id="1", mean_dice=score)])

    @staticmethod
    def scores(method, dice, delta, **extra):
        return [dict(method=method, domain=domain, n=1, mean_dice=dice, delta_vs_source_only_pp=delta, **extra)
                for domain in ("CVC-ClinicDB", "image_weighted", "domain_macro")]

    def test_merge_moves_methods_and_updates_both_legacy_summaries(self):
        original = read_csv(self.source / "summary.csv")
        refresh_combined_summary(self.root, {"A": "BKAI"})
        original_root = read_csv(self.root / "summary.csv")
        no_evaluation = Mock(side_effect=AssertionError("Expected reuse of staged results"))
        for _ in range(2):
            append_source_results(self.source, AUDITED_METHODS, no_evaluation)
            refresh_combined_summary(self.root, {"A": "BKAI"})

        no_evaluation.assert_not_called()
        self.assertFalse(self.staged.exists())
        self.assertTrue((self.source / "tact" / "append_record" / "provenance.json").is_file())
        self.assertTrue((self.source / "grata_continual" / "per_image.csv").is_file())
        source_rows = read_csv(self.source / "summary.csv")
        root_rows = read_csv(self.root / "summary.csv")
        self.assertEqual(source_rows[:len(original)], original)
        self.assertEqual(root_rows[:len(original_root)], original_root)
        self.assertEqual(len(source_rows), 12)
        self.assertEqual(len(root_rows), 12)
        self.assertEqual([float(row["delta_vs_source_only_pp"]) for row in root_rows[6:]],
                         [15, 15, 15, 12, 12, 12])
        self.assertEqual(list(root_rows[0]), list(original_root[0]))
        provenance = json.loads((self.source / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["methods"], ["source_only", "vptta", *AUDITED_METHODS])
        self.assertEqual(provenance["method_states"]["vptta"], {"updates": 1})

    def test_rejects_other_source_weights_before_moving_any_results(self):
        write_provenance(self.staged / "provenance.json", dict(self.new, evaluated_checkpoint_sha256="other"))
        with self.assertRaisesRegex(ValueError, "evaluated_checkpoint_sha256"):
            append_source_results(self.source, AUDITED_METHODS, Mock())
        self.assertTrue((self.staged / "tact" / "per_image.csv").is_file())
        self.assertFalse((self.source / "tact").exists())

    def test_rejects_a_different_sample_even_with_the_same_target_counts(self):
        write_csv(self.staged / "grata_continual" / "per_image.csv",
                  [dict(domain="CVC-ClinicDB", sample_id="different", mean_dice=72)])
        with self.assertRaisesRegex(ValueError, "target images or order"):
            append_source_results(self.source, AUDITED_METHODS, Mock())
        self.assertFalse((self.source / "tact").exists())

    def test_rerun_replaces_already_merged_scores_without_duplicates(self):
        append_source_results(self.source, AUDITED_METHODS, Mock())
        refresh_combined_summary(self.root, {"A": "BKAI"})
        staged = self.source / ".append-methods-fresh" / "results"
        staged.mkdir(parents=True)
        write_provenance(staged / "provenance.json", self.new)
        scores = self.scores("tact", 81, None) + self.scores("grata_continual", 84, None)
        write_csv(staged / "summary.csv", scores)
        for method, score in (("tact", 81), ("grata_continual", 84)):
            path = staged / method
            path.mkdir()
            write_csv(path / "summary.csv", self.scores(method, score, None))
            write_csv(path / "per_image.csv", [dict(domain="CVC-ClinicDB", sample_id="1", mean_dice=score)])
        evaluation = Mock(return_value=staged)
        append_source_results(self.source, AUDITED_METHODS, evaluation, rerun=True)
        evaluation.assert_called_once()
        self.assertEqual(evaluation.call_args.args[2], [("CVC-ClinicDB", "1")])
        refresh_combined_summary(self.root, {"A": "BKAI"})

        rows = read_csv(self.root / "summary.csv")
        self.assertEqual(len(rows), 12)
        self.assertEqual([int(row["mean_dice"]) for row in rows], [60] * 3 + [65] * 3 + [81] * 3 + [84] * 3)
        self.assertEqual([float(row["delta_vs_source_only_pp"]) for row in rows[6:]], [21] * 3 + [24] * 3)
        backup, = self.source.glob(".previous-methods-*")
        self.assertEqual(read_csv(backup / "tact" / "summary.csv")[0]["mean_dice"], "75")
        self.assertEqual(read_csv(backup / "grata_continual" / "summary.csv")[0]["mean_dice"], "72")
        self.assertFalse(staged.parent.exists())

    def test_failed_rerun_retains_already_merged_results(self):
        append_source_results(self.source, AUDITED_METHODS, Mock())
        before = (self.source / "summary.csv").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            append_source_results(self.source, AUDITED_METHODS,
                                  Mock(side_effect=RuntimeError("evaluation failed")), rerun=True)
        self.assertEqual((self.source / "summary.csv").read_bytes(), before)
        self.assertTrue((self.source / "tact" / "per_image.csv").is_file())
        self.assertFalse(list(self.source.glob(".previous-methods-*")))
