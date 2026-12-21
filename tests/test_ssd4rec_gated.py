"""Semantic and training contracts for the two optional SSD4Rec gates."""

import argparse
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.sequential.SSD4Rec import SSD4Rec, pack_histories
from models.sequential.SSD4RecGated import (
    SSD4RecGated, cosine_interest_distance, split_packed_history,
)


def make_model(model_class=SSD4RecGated, **overrides):
    parser = model_class.parse_model_args(argparse.ArgumentParser())
    args = parser.parse_args([])
    options = dict(device=torch.device("cpu"), emb_size=16, d_state=8,
                   d_conv=3, expand=2, headdim=8, num_layers=1,
                   dropout=0., maskratio=0., norm_embedding=0,
                   ssd_backend="torch", torch_chunk_size=4,
                   history_max=20, buffer=0, recent_k=5,
                   gate_hidden_size=8)
    options.update(overrides)
    for name, value in options.items():
        setattr(args, name, value)
    torch.manual_seed(20261205)
    return model_class(args, SimpleNamespace(n_items=40, n_users=6))


def copy_common_weights(source, target):
    source_state, target_state = source.state_dict(), target.state_dict()
    missing = set(source_state) - set(target_state)
    if missing:
        raise AssertionError(f"Backbone state paths changed: {sorted(missing)}")
    target.load_state_dict(source_state, strict=False)


def make_feed():
    return {
        "history_items": torch.tensor([
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
            [2, 3, 4, 5, 6, 0, 0, 0, 0],
            [7, 8, 9, 10, 11, 12, 0, 0, 0],
            [13, 14, 15, 16, 17, 18, 19, 20, 21],
        ]),
        "lengths": torch.tensor([1, 5, 6, 9]),
        "item_id": torch.tensor([[22, 31], [23, 32], [24, 33], [25, 34]]),
        "user_id": torch.tensor([1, 1, 2, 3]),
        "batch_size": 4,
        "phase": "train",
    }


def subset_feed(feed, indices):
    return {**feed,
            **{key: feed[key][indices] for key in
               ("history_items", "lengths", "item_id", "user_id")},
            "batch_size": len(indices)}


def packed_segment(packed, index):
    end = int(packed["cum_lengths"][index])
    start = 0 if index == 0 else int(packed["cum_lengths"][index - 1])
    return packed["flat_items"][start:end]


class SegmentSum(nn.Module):
    """An independent recurrent oracle with a visible reset at each segment."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, seq_idx=None):
        self.calls += 1
        result = []
        for t in range(x.shape[1]):
            if t == 0 or seq_idx[0, t] != seq_idx[0, t - 1]:
                state = torch.zeros_like(x[:, t])
            state = state + x[:, t]
            result.append(state)
        return torch.stack(result, dim=1)


class IdentityLayer(nn.Module):
    def forward(self, x, seq_idx, flip_index):
        return x


class GatedContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_off_preserves_baseline_state_and_exact_predictions(self):
        for beta in (.1, 0.):
            with self.subTest(beta=beta):
                baseline = make_model(SSD4Rec, num_layers=2, beta=beta).eval()
                model = make_model(direction_gate="off", temporal_gate="off",
                                   num_layers=2, beta=beta).eval()
                copy_common_weights(baseline, model)
                self.assertEqual(set(baseline.state_dict()), set(model.state_dict()))
                torch.testing.assert_close(model(make_feed())["prediction"],
                                           baseline(make_feed())["prediction"], rtol=0, atol=0)

    def test_gate_construction_preserves_backbone_and_rng(self):
        baseline = make_model(SSD4Rec, num_layers=2)
        baseline_state = {name: value.clone() for name, value in baseline.state_dict().items()}
        baseline_rng = torch.get_rng_state().clone()
        for direction, temporal in (("off", "off"), ("dynamic", "off"),
                                    ("off", "dynamic"), ("dynamic", "dynamic")):
            with self.subTest(direction=direction, temporal=temporal):
                model = make_model(direction_gate=direction, temporal_gate=temporal, num_layers=2)
                self.assertTrue(torch.equal(torch.get_rng_state(), baseline_rng),
                                "Gate construction advanced the backbone's random stream")
                state = model.state_dict()
                for name, expected in baseline_state.items():
                    self.assertIn(name, state)
                    self.assertTrue(torch.equal(state[name], expected),
                                    f"Gate construction changed initial backbone tensor {name}")

    def test_unaligned_rescaled_fixed_direction_recovers_original_beta(self):
        baseline = make_model(SSD4Rec, beta=.1, num_layers=2).eval()
        model = make_model(direction_gate="fixed", direction_align=0,
                           direction_scale=1.1, beta=.1, num_layers=2).eval()
        copy_common_weights(baseline, model)
        torch.testing.assert_close(model(make_feed())["prediction"],
                                   baseline(make_feed())["prediction"], rtol=2e-5, atol=2e-6)

    def test_aligned_direction_combines_matching_time_coordinates(self):
        model = make_model(direction_gate="fixed", direction_align=1,
                           direction_scale=1., beta=.1)
        layer = model.BiSSD_layers[0]
        scan = SegmentSum()
        layer.forward_ssd = scan
        layer.LayerNorm = layer.dropout = layer.ffn = nn.Identity()
        channels = torch.arange(1., 17.)
        x = torch.tensor([1., 2., 3., 4.])[None, :, None] * channels
        ids = torch.tensor([[0, 0, 0, 1]], dtype=torch.int32)
        flip = torch.tensor([2, 1, 0, 3])
        actual = layer(x, ids, flip)
        # Forward sums: [1,3,6,4]. Suffix sums in original positions: [6,5,3,4].
        expected = torch.tensor([27 / 11, 57 / 11, 96 / 11, 8.])[None, :, None] * channels
        torch.testing.assert_close(actual, expected)
        self.assertEqual(scan.calls, 2)

    def test_temporal_split_preserves_content_and_independent_boundaries(self):
        feed = make_feed()
        feed["history_items"][2, 2] = 0  # Internal masking must not alter the split.
        packed = pack_histories(feed["history_items"], feed["lengths"])
        split = split_packed_history(packed, recent_k=5)
        self.assertEqual(split["flat_items"].numel(), 21)
        self.assertEqual(split["cum_lengths"].numel(), 6)
        torch.testing.assert_close(split["has_long"], torch.tensor([False, False, True, True]))
        for i, length in enumerate(feed["lengths"].tolist()):
            recent_idx, long_idx = int(split["recent_index"][i]), int(split["long_index"][i])
            expected = feed["history_items"][i, :length]
            torch.testing.assert_close(packed_segment(split, recent_idx), expected[-5:])
            if length <= 5:
                self.assertEqual(long_idx, -1)
            else:
                torch.testing.assert_close(packed_segment(split, long_idx), expected[:-5])
        self.assertEqual(torch.unique(split["seq_idx"]).numel(), 6)
        torch.testing.assert_close(split["flip_index"][split["flip_index"]], torch.arange(21))

    def test_temporal_fixed_fusion_uses_early_and_recent_readouts(self):
        model = make_model(temporal_gate="fixed", recent_k=5).eval()
        model.BiSSD_layers = nn.ModuleList([IdentityLayer()])
        with torch.no_grad():
            model.item_embedding.weight.copy_(torch.arange(40 * 16).reshape(40, 16) / 100.)
        feed = make_feed()
        # Last items of the early segments are 7 and 16, not the full-history last items.
        expected_items = [(1, 1), (6, 6), (7, 12), (16, 21)]
        expected_user = torch.stack([
            .5 * (model.item_embedding.weight[early] + model.item_embedding.weight[recent])
            for early, recent in expected_items
        ])
        expected_scores = (expected_user[:, None] * model.item_embedding(feed["item_id"])).sum(-1)
        torch.testing.assert_close(model(feed)["prediction"], expected_scores)

    def test_recent_only_discards_early_tokens_and_matches_truncated_history(self):
        feed = make_feed()
        packed = pack_histories(feed["history_items"], feed["lengths"])
        split = split_packed_history(packed, recent_k=5, recent_only=True)
        self.assertEqual(split["flat_items"].numel(), 16)
        self.assertEqual(split["cum_lengths"].numel(), 4)
        self.assertTrue((split["long_index"] == -1).all())
        truncated = torch.zeros(4, 5, dtype=torch.long)
        for i, length in enumerate(feed["lengths"].tolist()):
            expected = feed["history_items"][i, max(0, length - 5):length]
            torch.testing.assert_close(packed_segment(split, int(split["recent_index"][i])), expected)
            truncated[i, :len(expected)] = expected
        baseline = make_model(SSD4Rec).eval()
        model = make_model(temporal_gate="recent").eval()
        copy_common_weights(baseline, model)
        expected = baseline({**feed, "history_items": truncated,
                             "lengths": feed["lengths"].clamp(max=5)})["prediction"]
        output = model(feed)
        torch.testing.assert_close(output["prediction"], expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(output["temporal_weights"], torch.ones(4, 1))

    def test_short_histories_fall_back_to_unchanged_full_history_encoder(self):
        baseline = make_model(SSD4Rec).eval()
        feed = subset_feed(make_feed(), [0, 1])
        for mode in ("fixed", "global", "dynamic", "recent"):
            with self.subTest(mode=mode):
                model = make_model(temporal_gate=mode).eval()
                copy_common_weights(baseline, model)
                output = model(feed)
                torch.testing.assert_close(output["prediction"], baseline(feed)["prediction"],
                                           rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(output["temporal_weights"], torch.ones(2, 1))

    def test_complete_masking_keeps_temporal_lengths_and_finite_scores(self):
        model = make_model(direction_gate="dynamic", temporal_gate="dynamic", maskratio=1.).train()
        feed = make_feed()
        masked = pack_histories(feed["history_items"], feed["lengths"], mask_ratio=1., training=True)
        split = split_packed_history(masked, recent_k=5)
        self.assertEqual(split["flat_items"].numel(), 21)
        self.assertEqual(torch.count_nonzero(split["flat_items"]).item(), 0)
        for i, length in enumerate(feed["lengths"].tolist()):
            self.assertEqual(packed_segment(split, int(split["recent_index"][i])).numel(), min(length, 5))
            if length > 5:
                self.assertEqual(packed_segment(split, int(split["long_index"][i])).numel(), length - 5)
        output = model({**feed, **masked})
        self.assertTrue(torch.isfinite(output["prediction"]).all())
        self.assertTrue(torch.isfinite(output["interest_distance"]).all())
        model.loss(output).backward()
        self.assertGreater(model.item_embedding.weight.grad[0].abs().sum().item(), 0.)

    def test_prepacked_history_is_not_masked_a_second_time(self):
        model = make_model(temporal_gate="dynamic", maskratio=1., dropout=0.)
        feed = make_feed()
        feed["history_items"][2, 2] = 0
        prepared = {**feed, **pack_histories(feed["history_items"], feed["lengths"])}
        evaluation = model.eval()(prepared)["prediction"]
        training = model.train()(prepared)["prediction"]
        torch.testing.assert_close(training, evaluation, rtol=0, atol=0)

    def test_packed_predictions_match_individual_histories_and_ignore_neighbors(self):
        feed = make_feed()
        for direction, temporal in (("dynamic", "off"), ("off", "dynamic"), ("dynamic", "dynamic")):
            with self.subTest(direction=direction, temporal=temporal):
                model = make_model(direction_gate=direction, temporal_gate=temporal, num_layers=2).eval()
                together = model(feed)["prediction"]
                separate = torch.cat([model(subset_feed(feed, [i]))["prediction"] for i in range(4)])
                torch.testing.assert_close(together, separate, rtol=5e-5, atol=5e-6)
                changed = {**feed, "history_items": feed["history_items"].clone()}
                changed["history_items"][2, :6] = torch.tensor([31, 32, 33, 34, 35, 36])
                torch.testing.assert_close(model(changed)["prediction"][[0, 1, 3]],
                                           together[[0, 1, 3]], rtol=0, atol=0)

    def test_gates_and_zero_norm_distance_are_finite_and_bounded(self):
        model = make_model(direction_gate="dynamic", temporal_gate="dynamic").eval()
        with torch.no_grad():
            model.item_embedding.weight.zero_()
        output = model(make_feed())
        distance, weights = output["interest_distance"], output["temporal_weights"]
        self.assertTrue(torch.isfinite(distance).all())
        self.assertTrue(((distance >= 0) & (distance <= 2)).all())
        self.assertTrue(((weights >= 0) & (weights <= 1)).all())
        for layer in model.BiSSD_layers:
            self.assertTrue(torch.isfinite(layer.last_gate_weights).all())
            self.assertTrue(((layer.last_gate_weights >= 0) & (layer.last_gate_weights <= 1)).all())

    def test_cosine_distance_has_known_values_and_differentiates_both_inputs(self):
        recent = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., 0.]], dtype=torch.float16)
        early = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 0.]], dtype=torch.float16)
        distance = cosine_interest_distance(recent, early)
        self.assertEqual(distance.dtype, torch.float32)
        torch.testing.assert_close(distance, torch.tensor([[0.], [2.], [1.], [1.]]))
        recent = torch.tensor([[1., 2., 3.]], requires_grad=True)
        early = torch.tensor([[3., 2., 1.]], requires_grad=True)
        cosine_interest_distance(recent, early).sum().backward()
        for value in (recent, early):
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().sum().item(), 0.)

    def test_bpr_updates_each_enabled_gate_and_the_encoder(self):
        feed = make_feed()
        for direction, temporal, distance in (("dynamic", "off", 1), ("off", "dynamic", 1),
                                              ("dynamic", "dynamic", 1), ("off", "dynamic", 0)):
            with self.subTest(direction=direction, temporal=temporal, distance=distance):
                model = make_model(direction_gate=direction, temporal_gate=temporal,
                                   temporal_use_distance=distance).train()
                groups = {"encoder": [(n, p) for n, p in model.named_parameters() if "forward_ssd" in n]}
                if direction == "dynamic":
                    groups["direction"] = [(n, p) for n, p in model.named_parameters()
                                           if ".gate_mlp." in n]
                if temporal == "dynamic":
                    groups["temporal"] = [(n, p) for n, p in model.named_parameters()
                                          if n.startswith("temporal_gate_mlp.")]
                self.assertTrue(all(groups.values()))
                initial = {n: p.detach().clone() for group in groups.values() for n, p in group}
                had_gradient = {name: False for name in groups}
                optimizer = torch.optim.Adam(model.parameters(), lr=.01)
                for _ in range(5):
                    optimizer.zero_grad(set_to_none=True)
                    loss = model.loss(model(feed))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for name, parameters in groups.items():
                        grads = [p.grad for _, p in parameters if p.grad is not None]
                        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                        had_gradient[name] |= any(g.abs().sum().item() > 0 for g in grads)
                    optimizer.step()
                for name, parameters in groups.items():
                    self.assertTrue(had_gradient[name], f"{name} has no nonzero BPR gradient")
                    self.assertTrue(any(not torch.equal(initial[n], p.detach()) for n, p in parameters),
                                    f"{name} did not update")

    def test_candidates_do_not_change_history_gates(self):
        model = make_model(direction_gate="dynamic", temporal_gate="dynamic").eval()
        feed = make_feed()
        output = model(feed)
        first_info = {name: value.clone() for name, value in model.last_gate_info.items()}
        first_direction = [layer.last_gate_weights.clone() for layer in model.BiSSD_layers]
        changed = model({**feed, "item_id": feed["item_id"].flip(1)})
        torch.testing.assert_close(changed["prediction"], output["prediction"].flip(1))
        for name, value in first_info.items():
            torch.testing.assert_close(model.last_gate_info[name], value, rtol=0, atol=0)
        for layer, expected in zip(model.BiSSD_layers, first_direction):
            torch.testing.assert_close(layer.last_gate_weights, expected, rtol=0, atol=0)

    def test_state_dict_roundtrip_preserves_predictions_and_gate_values(self):
        model = make_model(direction_gate="dynamic", temporal_gate="dynamic").eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "gate" in name:
                    parameter.add_(.13)
        original = model(make_feed())
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = make_model(direction_gate="dynamic", temporal_gate="dynamic").eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        actual = restored(make_feed())
        for name in ("prediction", "temporal_weights", "interest_distance"):
            torch.testing.assert_close(actual[name], original[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
