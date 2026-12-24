"""Check the inference entry point without downloading files or training."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import artifacts
import evaluate
from run_experiment import settings


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)

    def test_matching_report_rows(self):
        rows = evaluate.select("all", "all", "all")
        self.assertEqual(len(rows), 28)
        expected = {f"{r['dataset']}-{r['method']}-{r['seed']}.pt" for r in rows}
        self.assertEqual(expected, set(artifacts.MANIFEST["published"]))
        self.assertEqual(len(rows), len(expected))
        for ds in ("beauty", "kuairand"):
            with self.assertRaises(SystemExit):
                evaluate.select(ds, "gru4rec", "2024")
            with self.assertRaises(SystemExit):
                evaluate.select(ds, "ssd4rec", "2025")

    def test_four_models_by_default(self):
        rows = evaluate.select("grocery", "all", "2024")
        self.assertEqual([r["method"] for r in rows], list(evaluate.MODELS))

    def test_cache_integrity_and_offline_mode(self):
        path = self.cache / "grocery-ssd4rec-2024.pt"
        with patch("urllib.request.urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                artifacts.checkpoint(self.cache, "grocery", "ssd4rec", 2024, offline=True)
            path.write_bytes(b"different run")
            with self.assertRaises(ValueError):
                artifacts.checkpoint(self.cache, "grocery", "ssd4rec", 2024)
            self.assertEqual(path.read_bytes(), b"different run")
            network.assert_not_called()

    def test_line_endings_do_not_change_grocery_content(self):
        path = self.cache / "train.csv"
        path.write_bytes(b"a\nb\n")
        expected = hashlib.sha256(b"a\r\nb\r\n").hexdigest()
        artifacts.verify(path, expected, grocery=True)
        with self.assertRaises(ValueError):
            artifacts.verify(path, expected)
        path.write_bytes(b"a\nc\n")
        with self.assertRaises(ValueError):
            artifacts.verify(path, expected, grocery=True)

    def test_extension_study_configs(self):
        for ds, layers, norm, dropout in (("beauty", 1, 0, 0.4), ("kuairand", 2, 1, 0.2)):
            for method in ("ssd4rec", "tr-ssd4rec"):
                cfg = settings(ds, method, 2024, "torch", "")
                self.assertEqual((cfg["num_layers"], cfg["norm_embedding"], cfg["dropout"]),
                                 (layers, norm, dropout))
                self.assertEqual((cfg["emb_size"], cfg["history_max"]), (256, 50))
                if method == "tr-ssd4rec":
                    self.assertEqual(cfg["repeat_gate_mode"], "signed")
                    self.assertEqual(cfg["repeat_reference"], cfg["warm_start"])
            with self.assertRaises(SystemExit):
                settings(ds, "sasrec", 2024, "torch", "")
