"""Repeated-interest evidence for the SSD4Rec early/recent fusion gate.

Evidence uses detached current vectors or a frozen control and unmasked, prediction-time history only.
The original gated model and its data collator remain unchanged.
"""

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.sequential.SSD4Rec import pack_histories
from models.sequential.SSD4RecGated import (
    SSD4RecGated, cosine_interest_distance, split_packed_history,
)


@torch.no_grad()
def repeat_support(history_items, lengths, embedding, recent_k, rho=0.8, tau=2.0):
    """Return pair evidence, its bounded score, and the early-segment mask.

    Actual ID 0 and zero-norm vectors are unknown evidence, never new-interest
    votes. Padding is ignored by length. A missing/zero-norm old prototype
    supplies zero evidence. Shapes are [B,1], [B,1], and [B], respectively.
    """
    if not isinstance(recent_k, int) or recent_k < 1:
        raise ValueError('recent_k must be a positive integer.')
    if not math.isfinite(rho) or not 0 < rho <= 1 or not math.isfinite(tau) or tau <= 0:
        raise ValueError('rho must be in (0,1] and tau must be positive.')
    if history_items.ndim != 2 or lengths.ndim != 1 or embedding.ndim != 2:
        raise ValueError('Expected histories [B,L], lengths [B], and embedding [N,D].')
    batch, width = history_items.shape
    lengths = lengths.to(device=history_items.device, dtype=torch.long)
    if batch == 0 or lengths.numel() != batch or torch.any(lengths < 1) or torch.any(lengths > width):
        raise ValueError('History lengths must be positive and within the padded width.')
    if embedding.device != history_items.device or not torch.isfinite(embedding).all():
        raise ValueError('Evidence embedding must be finite and on the history device.')
    positions = torch.arange(width, device=lengths.device)[None, :]
    valid = positions < lengths[:, None]
    ids = history_items.long()
    if torch.any(valid & ((ids < 0) | (ids >= embedding.shape[0]))):
        raise ValueError('History item is outside the item vocabulary.')
    ids = torch.where(valid, ids, torch.zeros_like(ids))
    vectors = F.embedding(ids, embedding).float()
    known = valid & (ids != 0) & (vectors.norm(dim=-1) > 1e-8)
    vectors = torch.where(known[..., None], vectors, torch.zeros_like(vectors))
    early_lengths = (lengths - recent_k).clamp_min(0)
    has_long = early_lengths > 0
    early_mask = positions < early_lengths[:, None]
    prototype = (vectors * early_mask[..., None]).sum(dim=1) / early_lengths.clamp_min(1)[:, None]
    prototype_valid = has_long & (prototype.norm(dim=-1) > 1e-8)
    prototype = F.normalize(prototype, dim=-1, eps=1e-8)

    recent_lengths = lengths.clamp(max=recent_k)
    slots = torch.arange(recent_k, device=lengths.device)[None, :]
    indices = (early_lengths[:, None] + slots).clamp(max=width - 1)
    recent = vectors.gather(1, indices[..., None].expand(-1, -1, vectors.shape[-1]))
    recent_known = known.gather(1, indices) & (slots < recent_lengths[:, None])
    unit = F.normalize(recent, dim=-1, eps=1e-8)
    novelty = 1 - (unit * prototype[:, None, :]).sum(dim=-1).clamp(0, 1)
    novelty = novelty * recent_known * prototype_valid[:, None]
    similarity = torch.bmm(unit, unit.transpose(1, 2)).clamp(0, 1)
    ages = (recent_lengths[:, None] - 1 - slots).clamp_min(0)
    weights = torch.pow(torch.tensor(rho, device=lengths.device), ages) * novelty
    pairs = weights[:, :, None] * weights[:, None, :] * similarity
    evidence = pairs.triu(diagonal=1).sum(dim=(1, 2)).unsqueeze(-1)
    support = -torch.expm1(-evidence / tau)
    return dict(repeat_evidence=evidence, repeat_support=support, has_long=has_long)


def _raw_histories(feed):
    """Read original histories; packed flat_items may already contain masks."""
    if 'history_items' in feed and 'lengths' in feed:
        histories, lengths = feed['history_items'], feed['lengths']
        if 'cum_lengths' in feed:
            actual = torch.diff(feed['cum_lengths'].long(), prepend=feed['cum_lengths'].new_zeros(1).long())
            if not torch.equal(actual, lengths.to(actual.device).long()):
                raise ValueError('Raw and packed history lengths differ.')
        return histories, lengths
    if 'raw_flat_items' not in feed or 'cum_lengths' not in feed:
        raise ValueError('Repeat evidence requires unmasked history_items/lengths or raw_flat_items/cum_lengths.')
    raw, cumulative = feed['raw_flat_items'], feed['cum_lengths'].long()
    if raw.ndim != 1 or cumulative.ndim != 1 or cumulative.numel() == 0:
        raise ValueError('Invalid raw packed history.')
    lengths = torch.diff(cumulative, prepend=cumulative.new_zeros(1))
    if torch.any(lengths < 1) or cumulative[-1] != raw.numel():
        raise ValueError('Invalid raw packed history boundaries.')
    width = int(lengths.max())
    positions = torch.arange(width, device=raw.device)[None, :]
    indices = (cumulative - lengths)[:, None] + positions
    histories = raw[indices.clamp(max=raw.numel() - 1)]
    return torch.where(positions < lengths[:, None], histories, torch.zeros_like(histories)), lengths


class SSD4RecRepeat(SSD4RecGated):
    extra_log_args = SSD4RecGated.extra_log_args + [
        'reference_mode', 'repeat_reference', 'repeat_reference_sha256', 'repeat_rho',
        'repeat_tau', 'repeat_strength_init']

    @staticmethod
    def parse_model_args(parser):
        parser = SSD4RecGated.parse_model_args(parser)
        parser.add_argument('--reference_mode', choices=['dynamic_detach', 'frozen'], default='frozen')
        parser.add_argument('--repeat_reference', default='')
        parser.add_argument('--repeat_reference_sha256', default='')
        parser.add_argument('--repeat_rho', type=float, default=0.8)
        parser.add_argument('--repeat_tau', type=float, default=2.0)
        parser.add_argument('--repeat_strength_init', type=float, default=1.0)
        parser.set_defaults(temporal_gate='dynamic', temporal_use_distance=0)
        return parser

    def __init__(self, args, corpus):
        if args.temporal_gate != 'dynamic' or args.temporal_use_distance != 0:
            raise ValueError('Repeat fusion requires temporal_gate=dynamic and temporal_use_distance=0; distance is explicit.')
        if not math.isfinite(args.repeat_rho) or not 0 < args.repeat_rho <= 1:
            raise ValueError('repeat_rho must be in (0,1].')
        if not math.isfinite(args.repeat_tau) or args.repeat_tau <= 0:
            raise ValueError('repeat_tau must be positive.')
        if not math.isfinite(args.repeat_strength_init) or args.repeat_strength_init <= 0:
            raise ValueError('repeat_strength_init must be positive.')
        super().__init__(args, corpus)
        self.reference_mode = args.reference_mode
        if self.reference_mode == 'frozen':
            self._load_reference(args, corpus)
        elif args.repeat_reference or args.repeat_reference_sha256:
            raise ValueError('Dynamic evidence uses the current item table only.')
        self._init_strengths(args)

    def evidence_embedding(self):
        if self.reference_mode == 'dynamic_detach':
            return self.item_embedding.weight.detach()
        return self.repeat_reference_embedding

    def _load_reference(self, args, corpus):
        if not args.repeat_reference or not args.repeat_reference_sha256:
            raise ValueError('Frozen evidence requires a reference checkpoint and SHA-256.')
        reference = Path(args.repeat_reference)
        actual_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
        if actual_sha != args.repeat_reference_sha256.lower():
            raise ValueError('Frozen reference checkpoint SHA256 differs.')
        checkpoint = torch.load(reference, map_location='cpu', weights_only=True)
        frozen = checkpoint.get('item_embedding.weight')
        if not isinstance(frozen, torch.Tensor) or frozen.shape != (corpus.n_items, args.emb_size):
            raise ValueError('Frozen evidence vocabulary or embedding width differs.')
        if not frozen.is_floating_point() or not torch.isfinite(frozen).all():
            raise ValueError('Frozen evidence embedding must contain finite floating-point values.')
        self.register_buffer('repeat_reference_embedding', frozen.detach().float().clone())

    def _init_strengths(self, args):
        initial = args.repeat_strength_init + math.log(-math.expm1(-args.repeat_strength_init))
        self.repeat_positive_raw = nn.Parameter(torch.tensor(initial))
        self.repeat_negative_raw = nn.Parameter(torch.tensor(initial))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + 'repeat_reference_embedding'
        if self.reference_mode == 'frozen' and key in state_dict and not torch.equal(state_dict[key].detach().cpu(), self.repeat_reference_embedding.detach().cpu()):
            error_msgs.append('Checkpoint frozen evidence table differs from the hash-bound reference.')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(self, feed_dict):
        self.check_list = []
        histories, lengths = _raw_histories(feed_dict)
        evidence = repeat_support(histories, lengths, self.evidence_embedding(),
                                  self.recent_k, self.repeat_rho, self.repeat_tau)
        packed = feed_dict if 'flat_items' in feed_dict else pack_histories(
            histories, lengths, mask_ratio=self.maskratio, training=self.training)
        segments = split_packed_history(packed, self.recent_k)
        states = self.encode(segments['flat_items'], segments['cum_lengths'],
                             segments['seq_idx'], segments['flip_index'])
        recent = states[segments['recent_index']]
        has_long = segments['has_long']
        early = states[segments['long_index'].clamp_min(0)]
        early = torch.where(has_long[:, None], early, torch.zeros_like(early))
        distance = cosine_interest_distance(recent, early)
        distance = torch.where(has_long[:, None], distance, torch.zeros_like(distance))
        base = self.temporal_gate_mlp(torch.cat((recent, early), dim=-1))
        support = evidence['repeat_support']
        correction = distance * (F.softplus(self.repeat_positive_raw) * support
                                 - F.softplus(self.repeat_negative_raw) * (1 - support))
        weight = torch.sigmoid(base.float() + correction).to(recent.dtype)
        weight = torch.where(has_long[:, None], weight, torch.ones_like(weight))
        representation = weight * recent + (1 - weight) * early
        diagnostics = dict(temporal_weights=weight, interest_distance=distance,
                           has_long=has_long, repeat_evidence=evidence['repeat_evidence'],
                           repeat_support=support, base_gate_logit=base)
        self.last_gate_info = {key: value.detach() for key, value in diagnostics.items()}
        candidates = self.item_embedding(feed_dict['item_id'].long())
        return dict(prediction=(representation[:, None, :] * candidates).sum(-1), **diagnostics)
