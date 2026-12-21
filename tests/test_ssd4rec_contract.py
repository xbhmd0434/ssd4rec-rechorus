"""ReChorus contracts and learnability checks for the SSD4Rec port."""

import argparse
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.sequential.SSD4Rec import SSD4Rec, BiSSDLayer, pack_histories


def make_model(**overrides):
    parser = SSD4Rec.parse_model_args(argparse.ArgumentParser())
    args = parser.parse_args([])
    options = dict(device=torch.device("cpu"), emb_size=8, d_state=3,
                   d_conv=3, expand=2, headdim=4, num_layers=1,
                   dropout=0., maskratio=0., norm_embedding=0,
                   ssd_backend="torch", torch_chunk_size=4,
                   history_max=10, buffer=0)
    options.update(overrides)
    for key, value in options.items():
        setattr(args, key, value)
    torch.manual_seed(2026)
    return SSD4Rec(args, SimpleNamespace(n_items=20, n_users=3))


def make_feed():
    return {"history_items": torch.tensor([[1, 2, 3, 0], [5, 0, 0, 0], [7, 8, 0, 0]]),
            "lengths": torch.tensor([3, 1, 2]),
            "item_id": torch.tensor([[4, 11, 12], [6, 13, 14], [9, 15, 16]]),
            "user_id": torch.tensor([1, 1, 2]), "batch_size": 3, "phase": "train"}


class PackingTests(unittest.TestCase):
    def test_lengths_preserve_internal_mask_and_exclude_padding(self):
        history = torch.tensor([[1, 0, 3, 99], [4, 88, 88, 88], [5, 6, 77, 77]])
        packed = pack_histories(history, torch.tensor([3, 1, 2]))
        torch.testing.assert_close(packed["flat_items"], torch.tensor([1, 0, 3, 4, 5, 6]))
        torch.testing.assert_close(packed["cum_lengths"], torch.tensor([3, 4, 6]))
        torch.testing.assert_close(packed["seq_idx"], torch.tensor([[0, 0, 0, 1, 2, 2]], dtype=torch.int32))
        torch.testing.assert_close(packed["flip_index"], torch.tensor([2, 1, 0, 3, 5, 4]))
        torch.testing.assert_close(packed["flat_items"][packed["flip_index"]], torch.tensor([3, 0, 1, 4, 6, 5]))
        torch.testing.assert_close(packed["flip_index"][packed["flip_index"]], torch.arange(6))

    def test_mask_keeps_length_boundaries_and_does_not_mutate_input(self):
        feed = make_feed()
        original = feed["history_items"].clone()
        normal = pack_histories(original, feed["lengths"])
        masked = pack_histories(feed["history_items"], feed["lengths"], mask_ratio=1., training=True)
        self.assertEqual(torch.count_nonzero(masked["flat_items"]).item(), 0)
        self.assertEqual(masked["flat_items"].numel(), 6)
        for key in ["seq_idx", "cum_lengths", "flip_index"]:
            torch.testing.assert_close(masked[key], normal[key])
        torch.testing.assert_close(feed["history_items"], original)
        unmasked_eval = pack_histories(original, feed["lengths"], mask_ratio=1., training=False)
        torch.testing.assert_close(unmasked_eval["flat_items"], normal["flat_items"])

    def test_invalid_lengths_fail_before_model(self):
        for lengths in [[0, 2], [1, 4], [-1, 2]]:
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                pack_histories(torch.ones(2, 3, dtype=torch.long), torch.tensor(lengths))


class _SegmentCumulativeSum(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, values, seq_idx=None):
        self.calls += 1
        result = []
        state = torch.zeros_like(values[:, 0])
        for t in range(values.shape[1]):
            if t == 0 or seq_idx[0, t] != seq_idx[0, t - 1]:
                state = torch.zeros_like(state)
            state = state + values[:, t]
            result.append(state)
        return torch.stack(result, dim=1)


class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_unflipped_backward_fusion_and_shared_module(self):
        layer = BiSSDLayer(beta=.25, d_model=2, d_state=2, d_conv=2,
                           expand=2, dropout=0., num_layers=1, headdim=2)
        scan = _SegmentCumulativeSum()
        layer.forward_ssd = scan
        layer.LayerNorm = nn.Identity()
        layer.ffn = nn.Identity()
        x = torch.tensor([[[1., 10.], [2., 20.], [3., 30.], [4., 40.]]])
        segments = torch.tensor([[0, 0, 0, 1]], dtype=torch.int32)
        flip = torch.tensor([2, 1, 0, 3])
        got = layer(x, segments, flip)
        forward = torch.tensor([[[1., 10.], [3., 30.], [6., 60.], [4., 40.]]])
        backward = torch.tensor([[[3., 30.], [5., 50.], [6., 60.], [4., 40.]]])
        expected = x + forward + .25 * backward
        torch.testing.assert_close(got, expected)
        self.assertEqual(scan.calls, 2)
        self.assertFalse(torch.allclose(got, x + forward + .25 * backward[:, flip]))

    def test_encode_reads_last_position_in_each_segment(self):
        model = make_model()
        # Identity's normal one-argument signature is adapted explicitly.
        class IgnoreIndices(nn.Module):
            def forward(self, x, seq_idx, flip_index):
                return x
        model.BiSSD_layers = nn.ModuleList([IgnoreIndices()])
        with torch.no_grad():
            model.item_embedding.weight.copy_(torch.arange(20 * 8).reshape(20, 8))
        packed = pack_histories(make_feed()["history_items"], make_feed()["lengths"])
        got = model.encode(**packed)
        torch.testing.assert_close(got, model.item_embedding(torch.tensor([3, 5, 8])))

    def test_packed_and_separate_models_and_histories_are_isolated(self):
        model = make_model(num_layers=2).eval()
        feed = make_feed()
        packed = pack_histories(feed["history_items"], feed["lengths"])
        all_representations = model.encode(**packed)
        individual = []
        for i in range(3):
            separate = pack_histories(feed["history_items"][i:i + 1], feed["lengths"][i:i + 1])
            individual.append(model.encode(**separate))
        torch.testing.assert_close(all_representations, torch.cat(individual), atol=5e-6, rtol=5e-5)
        changed = {**feed, "history_items": feed["history_items"].clone()}
        changed["history_items"][0, :3] = torch.tensor([17, 18, 19])
        torch.testing.assert_close(model(feed)["prediction"][1:], model(changed)["prediction"][1:], atol=0, rtol=0)
        changed_padding = {**feed, "history_items": feed["history_items"].clone()}
        changed_padding["history_items"][1, 1:] = 19
        changed_padding["history_items"][2, 2:] = 18
        torch.testing.assert_close(model(feed)["prediction"], model(changed_padding)["prediction"], atol=0, rtol=0)

    def test_candidate_permutation_restore_and_inherited_bpr(self):
        model = make_model().eval()
        feed = make_feed()
        baseline = model(feed)["prediction"]
        permutation = torch.tensor([[2, 0, 1], [1, 2, 0], [0, 2, 1]])
        shuffled_feed = {**feed, "item_id": feed["item_id"].gather(1, permutation)}
        shuffled = model(shuffled_feed)["prediction"]
        torch.testing.assert_close(shuffled, baseline.gather(1, permutation))
        restored = torch.zeros_like(shuffled).scatter(1, permutation, shuffled)
        torch.testing.assert_close(restored, baseline)
        loss = model.loss({"prediction": restored})
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(loss, model.loss({"prediction": baseline}))
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        # Single-negative BPR has an independently known logistic form.
        two = torch.tensor([[.4, -.1], [-.2, .6]], requires_grad=True)
        expected = torch.nn.functional.softplus(two[:, 1] - two[:, 0]).mean()
        torch.testing.assert_close(model.loss({"prediction": two}), expected)

    def test_zero_mask_embedding_is_learnable(self):
        model = make_model(maskratio=1.).train()
        self.assertIsNone(model.item_embedding.padding_idx)
        out = model(make_feed())
        model.loss(out).backward()
        self.assertGreater(model.item_embedding.weight.grad[0].abs().sum().item(), 0.)

    def test_tiny_training_reduces_loss_and_ranks_all_targets_first(self):
        model = make_model().train()
        feed = make_feed()
        optimizer = torch.optim.Adam(model.parameters(), lr=.02)
        initial = model.loss(model(feed)).detach().item()
        for _ in range(70):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(feed))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            predictions = model.eval()(feed)["prediction"]
            final = model.loss({"prediction": predictions}).item()
        self.assertLess(final, initial * .15, msg=f"BPR did not overfit: {initial:.6f} -> {final:.6f}")
        self.assertTrue(torch.all(predictions[:, 0] > predictions[:, 1:].max(dim=1).values))


class DatasetContractTests(unittest.TestCase):
    def test_dataset_excludes_target_and_collate_preserves_candidates(self):
        model = make_model(maskratio=1.)
        rows = pd.DataFrame({"user_id": [1, 1, 1], "item_id": [2, 3, 4],
                             "time": [10, 20, 30], "position": [0, 1, 2],
                             "neg_items": [np.array([10, 11])] * 3})
        corpus = SimpleNamespace(data_df={"train": rows, "dev": rows},
                                 user_his={1: [(2, 10), (3, 20), (4, 30)]})
        train = SSD4Rec.Dataset(model, corpus, "train")
        self.assertEqual(len(train), 2, "First interactions with empty history must be filtered")
        examples = [train[i] for i in range(len(train))]
        np.testing.assert_array_equal(examples[0]["history_items"], [2])
        np.testing.assert_array_equal(examples[1]["history_items"], [2, 3])
        for example in examples:
            self.assertNotIn(example["item_id"][0], example["history_items"])
        batch = train.collate_batch(examples)
        # ReChorus inherits NumPy's platform integer width (int32 on Windows).
        torch.testing.assert_close(batch["item_id"], torch.tensor([[3, 10, 11], [4, 10, 11]]), check_dtype=False)
        torch.testing.assert_close(batch["lengths"], torch.tensor([1, 2]), check_dtype=False)
        torch.testing.assert_close(batch["cum_lengths"], torch.tensor([1, 3]))
        torch.testing.assert_close(batch["seq_idx"], torch.tensor([[0, 1, 1]], dtype=torch.int32))
        self.assertEqual(torch.count_nonzero(batch["flat_items"]).item(), 0)
        dev = SSD4Rec.Dataset(model, corpus, "dev")
        dev_batch = dev.collate_batch([dev[i] for i in range(len(dev))])
        torch.testing.assert_close(dev_batch["flat_items"], torch.tensor([2, 2, 3]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
