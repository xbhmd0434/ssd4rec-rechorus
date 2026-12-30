"""Checks for the public experiment names, paired inputs and result tables."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import artifacts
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

    def prepare_splits(self, dataset):
        directory = self.root / "data" / experiment.DATA[dataset]
        directory.mkdir(parents=True)
        for phase in ("train", "dev", "test"):
            (directory / (phase + ".csv")).write_text("user_id\titem_id\ttime\n", encoding="utf-8")

    def test_window_validation_is_dev_only_and_keeps_the_original_checkpoint(self):
        expected = {"k3": (3, 0), "k5": (5, 0), "k7": (7, 0), "k5_t12": (5, 12)}
        groups = read_runs(ROOT / "benchmarks" / "validation.csv", "variant")
        self.assertEqual(set(groups), {("ml1m", v) for v in [*expected, "k5_aux"]})
        for variant, (k, threshold) in expected.items():
            for row in groups["ml1m", variant]:
                seed = int(row["seed"])
                args = ("ml1m", "tr-ssd4rec-frozen", seed, "mamba2", "0")
                cmd = experiment.command(*args, validation_variant=variant)
                self.assertEqual(Path(cmd[2]).name, "finetune.py")
                cfg = dict(zip(cmd[3::2], cmd[4::2]))
                out = self.root / "results/mamba2/ml1m" / str(seed)
                self.assertEqual(cfg["--mode"], "tune")
                self.assertEqual(cfg["--reference_mode"], "frozen")
                self.assertEqual(cfg["--repeat_gate_mode"], "signed")
                self.assertEqual(cfg["--window_mode"], "fixed")
                self.assertEqual(cfg["--recent_k"], str(k))
                self.assertEqual(cfg["--window_min_history"], str(threshold))
                self.assertEqual(cfg["--window_min_early"], "1")
                self.assertEqual(Path(cfg["--warm_start"]), out / "ssd4rec" / "best.pt")
                self.assertEqual(cfg["--repeat_reference"], cfg["--warm_start"])
                self.assertEqual(Path(cfg["--output_dir"]), out / "validation" / variant)
                final = experiment.settings(*args)
                self.assertEqual(final["mode"], "final")
                self.assertEqual(final["output_dir"], out / "tr-ssd4rec-frozen")
        self.assertFalse((self.root / "results").exists())

    def test_window_validation_rejects_other_protocols(self):
        for dataset, method, variant in [("grocery", "tr-ssd4rec-frozen", "k5"),
                                         ("ml1m", "tr-ssd4rec", "k3"),
                                         ("ml1m", "ssd4rec", "k5_t12"),
                                         ("ml1m", "tr-ssd4rec-frozen", "k5_aux")]:
            with self.assertRaisesRegex(SystemExit, "Window validation"):
                experiment.command(dataset, method, 2024, "torch", "", validation_variant=variant)

    def test_run_rejects_missing_splits_before_starting_a_process(self):
        self.prepare_splits("ml1m")
        (self.root / "data/ML_1MTOPK/dev.csv").unlink()
        argv = ["run_experiment.py", "--dataset", "ml1m", "--run"]
        with patch.object(sys, "argv", argv), patch.object(experiment.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, r"Missing dev.csv.*artifacts.py --dataset ml1m"):
                experiment.main()
            run.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_preview_skips_verification_and_run_rejects_bad_data(self):
        self.prepare_splits("grocery")
        argv = ["run_experiment.py"]
        with patch.object(sys, "argv", argv), patch.object(experiment.subprocess, "run") as run, \
                patch.object(artifacts, "ensure_data", wraps=artifacts.ensure_data) as verify, \
                patch("builtins.print"):
            experiment.main()
            verify.assert_not_called()
            argv.append("--run")
            with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                experiment.main()
            verify.assert_called_once_with(self.root / "data", "grocery", offline=True)
            run.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_window_cli_rejects_reusing_validation_output(self):
        self.prepare_splits("ml1m")
        splits = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (self.root / "data/ML_1MTOPK").glob("*.csv")}
        out = self.root / "results/mamba2/ml1m/2024"
        (out / "ssd4rec").mkdir(parents=True)
        (out / "ssd4rec/best.pt").write_bytes(b"paired checkpoint")
        argv = ["run_experiment.py", "--dataset", "ml1m", "--method", "token",
                "--validation-variant", "k5_t12", "--run"]
        with patch.object(sys, "argv", argv), patch.object(experiment.subprocess, "run") as run, \
                patch.dict(artifacts.MANIFEST["splits"], ml1m=splits), patch("builtins.print"):
            experiment.main()
            self.assertTrue((self.root / "data/manifests/ML_1MTOPK.json").is_file())
            cmd = run.call_args.args[0]
            cfg = dict(zip(cmd[3::2], cmd[4::2]))
            self.assertEqual(cfg["--mode"], "tune")
            self.assertEqual(cfg["--window_min_history"], "12")
            self.assertEqual(cfg["--warm_start_sha256"], cfg["--repeat_reference_sha256"])
            self.assertNotEqual(cfg["--warm_start_sha256"], "PREVIEW")
            (out / "validation/k5_t12").mkdir(parents=True)
            with self.assertRaisesRegex(SystemExit, "Output exists"):
                experiment.main()
            run.assert_called_once()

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
