"""Checks for the public experiment names, paired inputs and result tables."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_experiment as experiment
from summarize import read_runs


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        root = patch.object(experiment, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)

    def config(self, method, execute=False):
        cmd = experiment.command("grocery", method, 2025, "torch", "", execute)
        return dict(zip(cmd[3::2], cmd[4::2]))

    def test_each_test_row_has_a_reproduction_command(self):
        groups = read_runs(ROOT / "benchmarks" / "test.csv", "method")
        self.assertEqual({name for ds, name in groups if ds == "grocery"}, set(experiment.MODELS))
        self.assertEqual({name for ds, name in groups if ds == "ml1m"},
                         {"gru4rec", "sasrec", "ssd4rec", "ssd4rec-continue", "tr-ssd4rec", "tr-ssd4rec-frozen"})
        for (dataset, method), rows in groups.items():
            for row in rows:
                cmd = experiment.command(dataset, method, int(row["seed"]), "mamba2", "0")
                cfg = dict(zip(cmd[3::2], cmd[4::2]))
                self.assertEqual(cfg["--dataset"], experiment.DATA[dataset])
                self.assertEqual(cfg["--random_seed"], row["seed"])
                self.assertEqual(Path(cfg["--output_dir"]).name, method)
                self.assertTrue((ROOT / "src" / Path(cmd[2]).name).is_file())

    def test_gate_and_item_weighting_are_independent(self):
        for name, enabled, gate in [("positive-gate", "0", "positive"),
                                    ("weighted-positive", "1", "positive"),
                                    ("tr-ssd4rec", "1", "signed")]:
            cfg = self.config(name)
            self.assertEqual(cfg["--model_name"], "TRSSD4Rec")
            self.assertEqual(cfg["--repeat_token_enable"], enabled)
            self.assertEqual(cfg["--repeat_gate_mode"], gate)
        self.assertEqual(self.config("repeat-gate")["--model_name"], "SSD4RecRepeat")
        self.assertNotIn("--repeat_reference", self.config("mlp-gate"))
        self.assertNotIn("--temporal_gate", self.config("ssd4rec-continue"))

    def test_pairing_requires_the_same_seed_and_checkpoint(self):
        with self.assertRaisesRegex(SystemExit, "Run ssd4rec"):
            self.config("tr-ssd4rec", execute=True)
        path = self.root / "results/torch/grocery/2025/ssd4rec/best.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"preview fixture")
        for name in experiment.FINETUNING:
            cfg = self.config(name, execute=True)
            self.assertEqual(Path(cfg["--warm_start"]), path)
            if name == "tr-ssd4rec":
                self.assertEqual(cfg["--reference_mode"], "dynamic_detach")
                self.assertNotIn("--repeat_reference", cfg)
            elif name not in {"ssd4rec-continue", "mlp-gate"}:
                self.assertEqual(cfg["--repeat_reference"], cfg["--warm_start"])
                self.assertEqual(cfg["--repeat_reference_sha256"], cfg["--warm_start_sha256"])
        with self.assertRaisesRegex(SystemExit, "Output exists"):
            self.config("ssd4rec", execute=True)

    def test_incomplete_or_duplicate_seeds_are_rejected(self):
        path = self.root / "runs.csv"
        for seeds in ((2024, 2026), (2024, 2024, 2026)):
            path.write_text("dataset,method,seed\n" + "".join(
                f"grocery,ssd4rec,{seed}\n" for seed in seeds), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_runs(path, "method")
