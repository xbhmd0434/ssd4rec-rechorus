"""Variable-window boundaries, true baseline bypass, batch isolation, and gradients."""
import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
from test_ssd4rec_repeat_token import RepeatTokenContracts
from models.sequential.SSD4Rec import SSD4Rec, pack_histories
from models.sequential.SSD4RecGated import split_packed_history
from models.sequential.SSD4RecRepeatToken import repeat_token_support
from utils.recent_window import select_recent_lengths


class WindowContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        RepeatTokenContracts.setUpClass()
        cls.factory = RepeatTokenContracts()

    @classmethod
    def tearDownClass(cls):
        RepeatTokenContracts.tearDownClass()

    def test_policy_threshold_ceil_caps_and_minimum_early(self):
        lengths = torch.tensor([1, 8, 14, 15, 16, 30, 50, 100])
        actual = select_recent_lengths(lengths, mode='ratio')
        self.assertEqual(actual.tolist(), [1, 8, 14, 3, 4, 6, 10, 10])
        self.assertEqual(select_recent_lengths(torch.tensor([14, 15, 16]), fixed_k=10).tolist(), [14, 10, 10])
        self.assertEqual(select_recent_lengths(torch.tensor([15]), fixed_k=12).tolist(), [15])
        for kw in [dict(ratio=0), dict(ratio=float('nan')), dict(k_min=11), dict(min_early=0)]:
            with self.assertRaises(ValueError):
                select_recent_lengths(lengths, **kw)

    def test_vector_split_preserves_tokens_masks_and_reverse_boundaries(self):
        h = torch.tensor([[1, 0, 2, 3, 4, 5, 6], [7, 0, 8, 0, 0, 0, 0]])
        p = pack_histories(h, torch.tensor([7, 3]))
        s = split_packed_history(p, torch.tensor([2, 3]))
        self.assertTrue(torch.equal(s['flat_items'], p['flat_items']))
        self.assertEqual(s['cum_lengths'].tolist(), [5, 7, 10])
        self.assertEqual(s['has_long'].tolist(), [True, False])
        self.assertEqual(s['flat_items'][s['flip_index']].tolist(), [4, 3, 2, 0, 1, 6, 5, 8, 0, 7])

    def test_vector_evidence_matches_independent_scalar_windows(self):
        h = torch.tensor([[1, 1, 1, 1, 2, 5, 3], [1, 1, 1, 2, 5, 2, 3]])
        lens = torch.tensor([7, 7])
        ks = torch.tensor([3, 5])
        e = repeat_token_support(h, lens, self.factory.embedding, ks)
        for i, k in enumerate(ks.tolist()):
            single = repeat_token_support(h[i:i+1], lens[i:i+1], self.factory.embedding, k)
            for key in ('repeat_support', 'repeat_evidence'):
                torch.testing.assert_close(e[key][i:i+1], single[key])
            for key in ('token_isolation_penalty', 'token_companion_support'):
                torch.testing.assert_close(e[key][i:i+1, :k], single[key])

    def test_short_rows_equal_baseline_in_mixed_batch_and_receive_no_gate_gradient(self):
        model = self.factory.build_model(window_mode='ratio', window_min_history=15,
                                         window_min_early=5, repeat_gate_mode='token_plus_v1')
        lens = torch.tensor([3, 14, 15, 20])
        h = torch.ones((4, 20), dtype=torch.long)
        for row, length in enumerate(lens.tolist()):
            h[row, length-1] = 3
            h[row, length:] = 0
        feed = dict(history_items=h, lengths=lens, item_id=torch.tensor([[1, 2, 3]]).expand(4, -1))
        out = model(feed)
        base = SSD4Rec.forward(model, feed)
        torch.testing.assert_close(out['prediction'][:2], base['prediction'][:2], atol=1e-6, rtol=1e-5)
        self.assertEqual(out['effective_recent_k'].tolist(), [3, 14, 3, 4])
        self.assertEqual(out['has_long'].tolist(), [False, False, True, True])
        torch.testing.assert_close(out['flat_token_retention'][:17], torch.ones(17))
        # L=15,k=3 has padded evidence slots beyond its last index in this batch.
        # They must not overwrite the real outlier penalty with zero.
        self.assertLess(out['flat_token_retention'][31].item(), 1.0)
        for row, length in enumerate(lens.tolist()):
            single = model(dict(history_items=h[row:row+1, :length], lengths=lens[row:row+1],
                                item_id=feed['item_id'][row:row+1]))
            torch.testing.assert_close(out['prediction'][row:row+1], single['prediction'], atol=1e-6, rtol=1e-5)
        model.zero_grad()
        out['prediction'][:2].square().sum().backward()
        for name, parameter in model.named_parameters():
            if 'gate' in name or 'repeat_' in name:
                self.assertTrue(parameter.grad is None or torch.count_nonzero(parameter.grad) == 0, name)

    def test_long_rows_train_penalty_and_batch_segmentation_has_finite_gradients(self):
        model = self.factory.build_model(window_mode='ratio', window_min_history=15,
                                         window_min_early=5, repeat_gate_mode='token_plus_v1').train()
        h = torch.ones((2, 20), dtype=torch.long)
        h[:, -1] = 3
        out = model(dict(history_items=h, lengths=torch.tensor([20, 20]), item_id=torch.tensor([[1, 3], [2, 1]])))
        model.loss(out).backward()
        self.assertNotEqual(model.repeat_token_penalty_raw.grad.item(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__ == '__main__':
    unittest.main()
