"""Exercise the real command parsers and stage-two checkpoint loading on CPU."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import finetune
import run_experiment as experiment
import train


def parse(cmd):
    with patch.object(sys, "argv", cmd[2:]):
        return (finetune if Path(cmd[2]).name == "finetune.py" else train).parse_args()


class FinetuneTests(unittest.TestCase):
    def test_all_six_methods_share_the_exact_backbone(self):
        corpus = SimpleNamespace(n_items=40, n_users=6)
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, "ROOT", Path(tmp)):
            args, cls = parse(experiment.command("grocery", "ssd4rec", 2024, "torch", ""))
            args.device = torch.device("cpu")
            baseline = cls(args, corpus).state_dict()
            output = Path(args.output_dir)
            output.mkdir(parents=True)
            torch.save(baseline, output / "best.pt")
            for name in experiment.FINETUNING:
                with self.subTest(method=name):
                    cmd = experiment.command("grocery", name, 2024, "torch", "", execute=True)
                    options, model = parse(cmd)
                    options.device = args.device
                    state = model(options, corpus).state_dict()
                    for key, tensor in baseline.items():
                        self.assertTrue(torch.equal(tensor, state[key]), key)
                    if hasattr(options, "repeat_reference"):
                        self.assertTrue(torch.equal(state["repeat_reference_embedding"],
                                                    baseline["item_embedding.weight"]))

    def test_mismatched_reference_is_rejected_before_loading(self):
        for name in ("repeat-gate", "tr-ssd4rec"):
            for flag in ("--repeat_reference", "--repeat_reference_sha256"):
                with self.subTest(method=name, flag=flag):
                    cmd = experiment.command("grocery", name, 2024, "torch", "")
                    cmd[cmd.index(flag) + 1] = "different"
                    with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                        parse(cmd)
                    self.assertIn("Evidence and warm", errors.getvalue())
