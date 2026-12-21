# -*- coding: UTF-8 -*-
"""Contract tests for token-level single-vector repeat penalty (SSD4RecRepeatToken)."""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

from models.sequential.SSD4Rec import pack_histories
from models.sequential.SSD4RecRepeat import SSD4RecRepeat
from models.sequential.SSD4RecRepeatToken import SSD4RecRepeatToken, repeat_token_support


class RepeatTokenContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix='repeat-token-test-')
        cls.reference = Path(cls.temp.name) / 'reference.pt'
        cls.embedding = torch.zeros((40, 16), dtype=torch.float32)
        # Orthogonal semantic directions: item 1 (old basketball), item 2 & 5 (new swimming), item 3 (outlier snack)
        cls.embedding[1, 0] = 1.0
        cls.embedding[2, 1] = 1.0
        cls.embedding[5, 1] = 1.0
        cls.embedding[3, 2] = 1.0
        torch.save({'item_embedding.weight': cls.embedding}, cls.reference)
        cls.reference_sha = hashlib.sha256(cls.reference.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def build_model(self, **overrides):
        parser = SSD4RecRepeatToken.parse_model_args(argparse.ArgumentParser())
        args = parser.parse_args([
            '--repeat_reference', str(self.reference),
            '--repeat_reference_sha256', self.reference_sha,
        ])
        options = dict(
            device=torch.device('cpu'), emb_size=16, d_state=8, d_conv=3,
            expand=2, headdim=8, num_layers=1, dropout=0.0, maskratio=0.0,
            norm_embedding=0, ssd_backend='torch', torch_chunk_size=4,
            history_max=20, buffer=0, recent_k=5, gate_hidden_size=8,
            temporal_gate='dynamic', temporal_use_distance=0,
        )
        options.update(overrides)
        for k, v in options.items():
            setattr(args, k, v)
        torch.manual_seed(20261208)
        return SSD4RecRepeatToken(args, SimpleNamespace(n_items=40, n_users=6)).eval()

    def test_single_accidental_click_penalizes_only_that_token(self):
        # Early=[1,1,1], Recent=[1, 1, 1, 1, 3] -> only slot 4 (item 3) is an isolated outlier!
        history = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 3]], dtype=torch.long)
        lengths = torch.tensor([8], dtype=torch.long)
        ev = repeat_token_support(history, lengths, self.embedding, recent_k=5, rho=0.8, tau=2.0, token_tau=1.0)
        p = ev['token_isolation_penalty'][0]

        # Slots 0..3 are old interest (item 1) -> zero penalty! Slot 4 is isolated outlier -> penalty 1.0!
        torch.testing.assert_close(p[:4], torch.zeros(4))
        self.assertAlmostEqual(p[4].item(), 1.0, places=6)

        model = self.build_model(repeat_token_penalty_init=1.0)
        cand = torch.tensor([[1, 2, 3]], dtype=torch.long)
        out = model({'history_items': history, 'lengths': lengths, 'item_id': cand})
        retention = out['flat_token_retention']
        # All 7 normal tokens (3 early + 4 recent) keep exact retention 1.0; only final outlier token is exp(-1.0)
        torch.testing.assert_close(retention[:7], torch.ones(7))
        self.assertAlmostEqual(retention[7].item(), float(torch.exp(torch.tensor(-1.0)).item()), places=5)

    def test_coherent_repeated_new_interest_is_protected_while_incoherent_pair_is_penalized(self):
        # Row 0: Early=[1,1], Recent=[1, 1, 2, 5, 2] -> 3 coherent swimming items (2, 5, 2 share direction e_1)
        # Row 1: Early=[1,1], Recent=[1, 1, 1, 2, 3] -> 2 mutually orthogonal novel outliers (2 _|_ 3)
        history = torch.tensor([
            [1, 1, 1, 1, 2, 5, 2],
            [1, 1, 1, 1, 1, 2, 3],
        ], dtype=torch.long)
        lengths = torch.tensor([7, 7], dtype=torch.long)
        ev = repeat_token_support(history, lengths, self.embedding, recent_k=5, rho=0.8, tau=2.0, token_tau=1.0)
        p = ev['token_isolation_penalty']

        # Coherent new items in Row 0 have strong companion support -> small isolation penalty (< 0.3)
        self.assertTrue(torch.all(p[0, 2:] < 0.30))
        # Mutually orthogonal novel items in Row 1 do NOT excuse each other -> full penalty 1.0 on both!
        self.assertAlmostEqual(p[1, 3].item(), 1.0, places=6)
        self.assertAlmostEqual(p[1, 4].item(), 1.0, places=6)

    def test_short_history_fallback_and_cross_user_batch_isolation(self):
        model = self.build_model()
        seq_long = torch.tensor([[1, 1, 1, 1, 2, 1, 3]], dtype=torch.long)   # L=7 > 5
        seq_short = torch.tensor([[1, 2, 3, 0, 0, 0, 0]], dtype=torch.long)  # L=3 <= 5
        cand = torch.tensor([[1, 2, 3, 5]], dtype=torch.long)

        out_long = model({'history_items': seq_long, 'lengths': torch.tensor([7]), 'item_id': cand})
        out_short = model({'history_items': seq_short[:, :3], 'lengths': torch.tensor([3]), 'item_id': cand})
        # Short sequence L<=5 has g=1 and all token retentions == 1.0
        self.assertEqual(out_short['temporal_weights'].item(), 1.0)
        torch.testing.assert_close(out_short['flat_token_retention'], torch.ones(3))

        # Mixed batch [long, short] must match individual predictions
        batch_items = torch.cat([seq_long, seq_short], dim=0)
        batch_lens = torch.tensor([7, 3], dtype=torch.long)
        packed = pack_histories(batch_items, batch_lens, mask_ratio=0.0, training=False)
        out_batch = model({'history_items': batch_items, 'lengths': batch_lens,
                           'item_id': cand.expand(2, -1), **packed})
        torch.testing.assert_close(out_batch['prediction'][0], out_long['prediction'][0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_batch['prediction'][1], out_short['prediction'][0], atol=1e-5, rtol=1e-5)

    def test_gradient_flows_to_token_penalty_and_frozen_table_stays_unchanged(self):
        model = self.build_model()
        model.train()
        before_table = model.repeat_reference_embedding.clone()
        history = torch.tensor([[1, 1, 1, 1, 1, 1, 3], [1, 1, 1, 2, 5, 2, 5]], dtype=torch.long)
        lengths = torch.tensor([7, 7], dtype=torch.long)
        cands = torch.tensor([[1, 3], [2, 1]], dtype=torch.long)
        out = model({'history_items': history, 'lengths': lengths, 'item_id': cands})
        loss = model.loss(out)
        loss.backward()
        self.assertIsNotNone(model.repeat_token_penalty_raw.grad)
        self.assertTrue(torch.isfinite(model.repeat_token_penalty_raw.grad).all())
        self.assertNotEqual(model.repeat_token_penalty_raw.grad.item(), 0.0)
        self.assertTrue(torch.equal(before_table, model.repeat_reference_embedding))

    def test_disabled_token_penalty_with_v1_gate_matches_repeat_v1_exactly(self):
        # 2x2 factorial contract: repeat_token_enable=0 + token_plus_v1 must exactly equal SSD4RecRepeat
        parser = SSD4RecRepeat.parse_model_args(argparse.ArgumentParser())
        args = parser.parse_args([
            '--repeat_reference', str(self.reference),
            '--repeat_reference_sha256', self.reference_sha,
        ])
        options = dict(
            device=torch.device('cpu'), emb_size=16, d_state=8, d_conv=3,
            expand=2, headdim=8, num_layers=1, dropout=0.0, maskratio=0.0,
            norm_embedding=0, ssd_backend='torch', torch_chunk_size=4,
            history_max=20, buffer=0, recent_k=5, gate_hidden_size=8,
            temporal_gate='dynamic', temporal_use_distance=0,
        )
        for k, v in options.items():
            setattr(args, k, v)
        torch.manual_seed(20261208)
        base = SSD4RecRepeat(args, SimpleNamespace(n_items=40, n_users=6)).eval()
        tok = self.build_model(repeat_token_enable=0, repeat_gate_mode='token_plus_v1')
        tok.load_state_dict(base.state_dict(), strict=False)

        history = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 3], [1, 1, 1, 2, 5, 2, 5, 0]], dtype=torch.long)
        lengths = torch.tensor([8, 7], dtype=torch.long)
        cand = torch.tensor([[1, 2, 3, 5], [1, 2, 3, 5]], dtype=torch.long)
        out_base = base({'history_items': history, 'lengths': lengths, 'item_id': cand})
        out_tok = tok({'history_items': history, 'lengths': lengths, 'item_id': cand})
        torch.testing.assert_close(out_tok['prediction'], out_base['prediction'], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_tok['temporal_weights'], out_base['temporal_weights'], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_tok['flat_token_retention'], torch.ones_like(out_tok['flat_token_retention']))


if __name__ == '__main__':
    unittest.main()
