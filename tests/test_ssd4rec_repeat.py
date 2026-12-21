"""Independent mathematical and training contracts for repeat-support fusion."""

import argparse
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
from models.sequential.SSD4Rec import SSD4Rec, pack_histories
from models.sequential.SSD4RecGated import SSD4RecGated
from models.sequential.SSD4RecRepeat import SSD4RecRepeat, repeat_support
from test_ssd4rec_gated import make_feed, subset_feed


def oracle(history, lengths, embedding, k, rho, tau):
    """Scalar loop, independent of the batched implementation."""
    evidence = []
    for row, length in zip(history.tolist(), lengths.tolist()):
        old = row[:max(0, length - k)]
        recent = row[max(0, length - k):length]
        if not old:
            evidence.append(0.)
            continue
        mean = embedding[old].float().mean(0)
        if mean.norm() <= 1e-8:
            evidence.append(0.)
            continue
        total = 0.
        for i in range(len(recent)):
            a = embedding[recent[i]].float()
            if a.norm() <= 1e-8:
                continue
            ni = 1 - max(0., min(1., float(F.cosine_similarity(a, mean, dim=0))))
            for j in range(i + 1, len(recent)):
                b = embedding[recent[j]].float()
                if b.norm() <= 1e-8:
                    continue
                nj = 1 - max(0., min(1., float(F.cosine_similarity(b, mean, dim=0))))
                similarity = max(0., min(1., float(F.cosine_similarity(a, b, dim=0))))
                total += rho ** (2 * len(recent) - 2 - i - j) * ni * nj * similarity
        evidence.append(total)
    e = torch.tensor(evidence, dtype=torch.float32)[:, None]
    return e, -torch.expm1(-e / tau)


class RepeatContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix='repeat-test-')
        cls.reference = Path(cls.temp.name) / 'reference.pt'
        cls.embedding = torch.sin(torch.arange(40 * 16, dtype=torch.float32).reshape(40, 16) * .13)
        cls.embedding[:5].zero_()
        cls.embedding[1, 0] = 1.
        cls.embedding[2, 1] = 1.
        cls.embedding[3, 2] = 1.
        cls.embedding[4, 0] = -1.
        torch.save({'item_embedding.weight': cls.embedding}, cls.reference)
        cls.reference_sha = hashlib.sha256(cls.reference.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def model(self, cls=SSD4RecRepeat, **overrides):
        parser = cls.parse_model_args(argparse.ArgumentParser())
        argv = ['--repeat_reference', str(self.reference), '--repeat_reference_sha256', self.reference_sha] if cls is SSD4RecRepeat else []
        args = parser.parse_args(argv)
        options = dict(device=torch.device('cpu'), emb_size=16, d_state=8,
                       d_conv=3, expand=2, headdim=8, num_layers=1, dropout=0.,
                       maskratio=0., norm_embedding=0, ssd_backend='torch',
                       torch_chunk_size=4, history_max=20, buffer=0, recent_k=5,
                       gate_hidden_size=8, temporal_gate='dynamic', temporal_use_distance=0)
        options.update(overrides)
        for key, value in options.items():
            setattr(args, key, value)
        torch.manual_seed(20261206)
        return cls(args, SimpleNamespace(n_items=40, n_users=6))

    def support(self, history, lengths=None, **kwargs):
        history = torch.as_tensor(history, dtype=torch.long)
        lengths = torch.as_tensor(lengths if lengths is not None else [history.shape[1]] * history.shape[0])
        return repeat_support(history, lengths, self.embedding, recent_k=5, **kwargs)

    def test_known_counts_no_self_pairs_and_old_majority_is_not_support(self):
        histories = [[1, 1, 1, 1, 1, 2], [1, 1, 1, 1, 2, 2],
                     [1, 1, 1, 2, 2, 2], [1, 2, 2, 2, 2, 2]]
        result = self.support(histories, rho=1., tau=2.)
        expected = torch.tensor([[0.], [1.], [3.], [10.]])
        torch.testing.assert_close(result['repeat_evidence'], expected)
        torch.testing.assert_close(result['repeat_support'], 1 - torch.exp(-expected / 2))
        self.assertTrue(result['has_long'].all())
        self.assertTrue(torch.all(torch.diff(result['repeat_support'].flatten()) > 0))

    def test_last_old_click_keeps_existing_new_interest_pairs(self):
        result = self.support([[1, 1, 1, 2, 2, 2], [1, 1, 2, 2, 2, 1]], rho=1.)
        torch.testing.assert_close(result['repeat_evidence'], torch.full((2, 1), 3.))

    def test_incoherent_novel_items_do_not_support_each_other(self):
        result = self.support([[1, 1, 1, 1, 2, 3]], rho=1.)
        self.assertEqual(result['repeat_evidence'].item(), 0.)

    def test_decay_gives_recent_pairs_more_weight(self):
        result = self.support([[1, 2, 2, 1, 1, 1], [1, 1, 1, 1, 2, 2]], rho=.8)
        torch.testing.assert_close(result['repeat_evidence'], torch.tensor([[.8 ** 7], [.8]]))

    def test_scalar_oracle_matches_mixed_lengths_and_nonunit_vectors(self):
        history = torch.tensor([[5, 9, 15, 22, 6, 12, 7, 4], [1, 8, 9, 2, 21, 20, 1, 1],
                                [2, 5, 1, 1, 1, 1, 1, 1]])
        lengths = torch.tensor([8, 6, 2])
        result = repeat_support(history, lengths, self.embedding, 5, .8, 2.)
        expected_e, expected_r = oracle(history, lengths, self.embedding, 5, .8, 2.)
        torch.testing.assert_close(result['repeat_evidence'], expected_e, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(result['repeat_support'], expected_r, atol=2e-6, rtol=2e-5)

    def test_padding_and_other_users_do_not_change_support(self):
        history = torch.tensor([[1, 1, 1, 2, 2, 2, 39, 38], [3, 2, 3, 2, 2, 3, 1, 1]])
        lengths = torch.tensor([6, 8])
        result = repeat_support(history, lengths, self.embedding, 5)
        one = repeat_support(history[:1, :6], lengths[:1], self.embedding, 5)
        torch.testing.assert_close(result['repeat_evidence'][:1], one['repeat_evidence'], rtol=0, atol=0)
        history[0, 6:] = 0
        history[1] = 4
        changed = repeat_support(history, lengths, self.embedding, 5)
        torch.testing.assert_close(changed['repeat_evidence'][:1], one['repeat_evidence'], rtol=0, atol=0)

    def test_short_and_zero_norm_histories_have_finite_zero_support(self):
        history = torch.tensor([[2, 2, 2, 2, 2, 0, 0], [0, 0, 2, 2, 2, 2, 2],
                                [1, 4, 2, 2, 2, 2, 2], [1, 0, 0, 0, 0, 2, 0]])
        result = repeat_support(history, torch.tensor([5, 7, 7, 6]), self.embedding.half(), 5)
        torch.testing.assert_close(result['repeat_evidence'], torch.zeros(4, 1))
        torch.testing.assert_close(result['repeat_support'], torch.zeros(4, 1))
        self.assertEqual(result['repeat_evidence'].dtype, torch.float32)
        self.assertEqual(result['has_long'].tolist(), [False, True, True, True])

    def test_invalid_support_parameters_and_lengths_rejected(self):
        history, lengths = torch.ones(1, 6, dtype=torch.long), torch.tensor([6])
        for kwargs in ({'rho': 0.}, {'rho': 1.1}, {'tau': 0.}, {'tau': float('nan')}, {'recent_k': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                repeat_support(history, lengths, self.embedding, **{'recent_k': 5, **kwargs})
        for bad_lengths in (torch.tensor([0]), torch.tensor([7]), torch.tensor([6, 6])):
            with self.subTest(lengths=bad_lengths), self.assertRaises(ValueError):
                repeat_support(history, bad_lengths, self.embedding, 5)

    def test_reference_sha_and_shape_checked(self):
        with self.assertRaises(ValueError):
            self.model(repeat_reference_sha256='0' * 64)
        with self.assertRaises(ValueError):
            self.model(emb_size=8)

    def test_new_gate_preserves_backbone_parameters_and_rng(self):
        old = self.model(SSD4RecGated, temporal_use_distance=1)
        old_rng = torch.get_rng_state().clone()
        new = self.model()
        self.assertTrue(torch.equal(torch.get_rng_state(), old_rng))
        new_state = new.state_dict()
        for name, tensor in old.state_dict().items():
            if not name.startswith('temporal_gate_mlp.'):
                torch.testing.assert_close(new_state[name], tensor, rtol=0, atol=0)

    def test_short_history_fallback_matches_original_encoder(self):
        model = self.model().eval()
        baseline = self.model(SSD4Rec).eval()
        feed = subset_feed(make_feed(), [0, 1])
        actual = model(feed)
        torch.testing.assert_close(actual['prediction'], baseline(feed)['prediction'], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual['temporal_weights'], torch.ones(2, 1))
        torch.testing.assert_close(actual['repeat_support'], torch.zeros(2, 1))

    def test_formula_and_conditional_monotonicity(self):
        model = self.model().eval()
        feed = subset_feed(make_feed(), [2, 3])
        values = []
        for support in (0., .5, 1.):
            fake = dict(repeat_support=torch.full((2, 1), support), repeat_evidence=torch.zeros(2, 1),
                        has_long=torch.ones(2, dtype=torch.bool))
            with patch('models.sequential.SSD4RecRepeat.repeat_support', return_value=fake):
                out = model(feed)
            lam, mu = F.softplus(model.repeat_positive_raw), F.softplus(model.repeat_negative_raw)
            expected = torch.sigmoid(out['base_gate_logit'] + lam * out['interest_distance'] * support
                                     - mu * out['interest_distance'] * (1 - support))
            torch.testing.assert_close(out['temporal_weights'], expected)
            values.append(out['temporal_weights'])
        self.assertTrue(torch.all(values[1] >= values[0]) and torch.all(values[2] >= values[1]))
        self.assertTrue(torch.any(values[2] > values[0]))

    def test_evidence_uses_unmasked_history_and_packed_input_not_remasked(self):
        model, feed = self.model(maskratio=1.).train(), make_feed()
        expected = repeat_support(feed['history_items'], feed['lengths'], self.embedding, 5)
        packed = pack_histories(feed['history_items'], feed['lengths'], mask_ratio=1., training=True)
        with patch('models.sequential.SSD4RecRepeat.pack_histories', side_effect=AssertionError('remasked')):
            output = model({**feed, **packed})
        torch.testing.assert_close(output['repeat_evidence'], expected['repeat_evidence'])
        self.assertTrue(torch.isfinite(output['prediction']).all())
        with patch('models.sequential.SSD4RecRepeat.pack_histories', wraps=pack_histories) as packer:
            unpacked_output = model(feed)
        self.assertEqual(packer.call_count, 1)
        torch.testing.assert_close(output['prediction'], unpacked_output['prediction'], rtol=0, atol=0)

    def test_mask_rng_consumed_once_and_missing_raw_history_rejected(self):
        model, feed = self.model(maskratio=.3).train(), make_feed()
        torch.manual_seed(919)
        packed = pack_histories(feed['history_items'], feed['lengths'], mask_ratio=.3, training=True)
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(919)
        model(feed)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        with self.assertRaises(ValueError):
            model({**packed, 'item_id': feed['item_id']})

    def test_raw_flat_alternative_matches_padded_and_mismatched_lengths_fail(self):
        model, feed = self.model().eval(), make_feed()
        packed = pack_histories(feed['history_items'], feed['lengths'])
        padded = model({**feed, **packed})
        raw_flat = model({**packed, 'raw_flat_items': packed['flat_items'], 'item_id': feed['item_id']})
        for key in ('prediction', 'temporal_weights', 'repeat_evidence', 'repeat_support'):
            torch.testing.assert_close(raw_flat[key], padded[key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            model({**feed, **packed, 'lengths': feed['lengths'] + 1})

    def test_candidates_and_other_users_do_not_change_gates(self):
        model, feed = self.model(direction_gate='dynamic').eval(), make_feed()
        out = model(feed)
        changed = model({**feed, 'item_id': feed['item_id'].flip(1)})
        torch.testing.assert_close(changed['prediction'], out['prediction'].flip(1))
        for key in ('temporal_weights', 'repeat_evidence', 'repeat_support', 'interest_distance'):
            torch.testing.assert_close(changed[key], out[key], rtol=0, atol=0)
        separate = torch.cat([model(subset_feed(feed, [i]))['prediction'] for i in range(4)])
        torch.testing.assert_close(out['prediction'], separate, rtol=5e-5, atol=5e-6)

    def test_bpr_updates_trainable_gate_and_encoder_but_not_reference(self):
        model, feed = self.model().train(), make_feed()
        reference_before = model.repeat_reference_embedding.clone()
        groups = {'encoder': [(n, p) for n, p in model.named_parameters() if 'forward_ssd' in n],
                  'base_gate': [(n, p) for n, p in model.named_parameters() if 'temporal_gate_mlp' in n],
                  'positive': [('repeat_positive_raw', model.repeat_positive_raw)],
                  'negative': [('repeat_negative_raw', model.repeat_negative_raw)]}
        initial = {n: p.detach().clone() for group in groups.values() for n, p in group}
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(feed))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            optimizer.step()
        for group, parameters in groups.items():
            self.assertTrue(parameters, group)
            self.assertTrue(any(not torch.equal(initial[n], p.detach()) for n, p in parameters), group)
        self.assertNotIn('repeat_reference_embedding', dict(model.named_parameters()))
        self.assertFalse(model.repeat_reference_embedding.requires_grad)
        self.assertIsNone(model.repeat_reference_embedding.grad)
        torch.testing.assert_close(reference_before, model.repeat_reference_embedding, rtol=0, atol=0)

    def test_checkpoint_roundtrip_keeps_evidence_and_predictions(self):
        model = self.model().eval()
        with torch.no_grad():
            model.repeat_positive_raw.add_(.7)
            model.temporal_gate_mlp[-1].bias.add_(.13)
        expected = model(make_feed())
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = self.model().eval()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        actual = restored(make_feed())
        for key in ('prediction', 'temporal_weights', 'repeat_evidence', 'repeat_support', 'base_gate_logit'):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_reload_rejects_evidence_not_matching_reference(self):
        model = self.model().eval()
        tampered = {key: value.clone() for key, value in model.state_dict().items()}
        tampered['repeat_reference_embedding'][2, 0] += 1
        with self.assertRaises(RuntimeError):
            model.load_state_dict(tampered)


if __name__ == '__main__':
    unittest.main(verbosity=2)
