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
    def test_all_methods_share_the_exact_backbone(self):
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
                    if name == "tr-ssd4rec":
                        self.assertNotIn("repeat_reference_embedding", state)
                        self.assertEqual(options.reference_mode, "dynamic_detach")
                    elif getattr(options, "repeat_reference", ""):
                        self.assertTrue(torch.equal(state["repeat_reference_embedding"],
                                                    baseline["item_embedding.weight"]))

    def test_mismatched_reference_is_rejected_before_loading(self):
        for name in ("repeat-gate", "tr-ssd4rec-frozen"):
            for flag in ("--repeat_reference", "--repeat_reference_sha256"):
                with self.subTest(method=name, flag=flag):
                    cmd = experiment.command("grocery", name, 2024, "torch", "")
                    cmd[cmd.index(flag) + 1] = "different"
                    with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                        parse(cmd)
                    self.assertIn("Evidence and warm", errors.getvalue())

    def test_current_table_is_seen_but_evidence_is_detached(self):
        import argparse
        from models.sequential.TRSSD4Rec import TRSSD4Rec
        args = TRSSD4Rec.parse_model_args(argparse.ArgumentParser()).parse_args([])
        args.device, args.ssd_backend, args.recent_k = torch.device("cpu"), "torch", 5
        args.emb_size, args.headdim, args.num_layers = 64, 16, 1
        args.dropout, args.maskratio = 0., 0.
        model = TRSSD4Rec(args, SimpleNamespace(n_items=40, n_users=6)).eval()
        table = model.item_embedding.weight
        self.assertFalse(model.evidence_embedding().requires_grad)
        self.assertEqual(model.evidence_embedding().data_ptr(), table.data_ptr())
        feed = dict(history_items=torch.tensor([[1, 1, 1, 1, 1, 1, 2]]),
                    lengths=torch.tensor([7]), item_id=torch.tensor([[2, 3]]))
        with torch.no_grad():
            table[1:3].copy_(torch.eye(2, 64))
        out = model(feed)
        self.assertEqual(out["token_isolation_penalty"][0, -1].item(), 1.)
        self.assertFalse(out["token_isolation_penalty"].requires_grad)
        out["prediction"].sum().backward()
        self.assertGreater(table.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            table[2].copy_(table[1])
        self.assertEqual(model(feed)["token_isolation_penalty"][0, -1].item(), 0.)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(dict(model.state_dict(), repeat_reference_embedding=table.detach()))
