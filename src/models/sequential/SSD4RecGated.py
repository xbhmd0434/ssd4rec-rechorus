# -*- coding: UTF-8 -*-
"""Input-dependent direction and early/recent fusion for SSD4Rec.

Both gates default to off, preserving the original model and initialization.
History splitting uses packed boundaries: token 0 remains a real masked event.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.sequential.SSD4Rec import SSD4Rec, pack_histories
from utils.recent_window import as_recent_lengths


def split_packed_history(packed, recent_k, recent_only=False):
    """Split each packed history into nonempty early/recent segments.

    Return the usual four packed tensors plus recent_index[B], long_index[B]
    (-1 for missing early segments), and has_long[B]. Segment indices address
    the rows returned by SSD4Rec.encode. No masking or item-value filtering is
    performed; recent_only discards early tokens for the recent-only ablation.
    """
    flat = packed['flat_items']
    cumulative = packed['cum_lengths'].to(device=flat.device, dtype=torch.long)
    if flat.ndim != 1 or cumulative.ndim != 1 or cumulative.numel() == 0:
        raise ValueError('Expected nonempty packed flat_items[T] and cum_lengths[B].')
    lengths = torch.diff(cumulative, prepend=cumulative.new_zeros(1))
    if torch.any(lengths < 1) or cumulative[-1] != flat.numel():
        raise ValueError('cum_lengths must increase strictly and end at the token count.')
    recent_lengths = as_recent_lengths(lengths, recent_k)
    long_lengths = lengths - recent_lengths
    has_long = long_lengths > 0
    if recent_only:
        sample_ids = torch.repeat_interleave(torch.arange(lengths.numel(), device=flat.device), lengths)
        positions = torch.arange(flat.numel(), device=flat.device)
        flat = flat[positions >= (cumulative - recent_lengths)[sample_ids]]
        segment_lengths = recent_lengths
        recent_index = torch.arange(lengths.numel(), device=flat.device)
        long_index = torch.full_like(recent_index, -1)
    else:
        segment_lengths = torch.stack((long_lengths, recent_lengths), dim=1).reshape(-1)
        segment_lengths = segment_lengths[segment_lengths > 0]
        recent_index = (has_long.long() + 1).cumsum(0) - 1
        long_index = torch.where(has_long, recent_index - 1, -1)
    segment_cumulative = segment_lengths.cumsum(0)
    segment_starts = segment_cumulative - segment_lengths
    ids = torch.repeat_interleave(torch.arange(segment_lengths.numel(), device=flat.device), segment_lengths)
    positions = torch.arange(flat.numel(), device=flat.device)
    flip_index = segment_starts[ids] + segment_cumulative[ids] - 1 - positions
    return dict(flat_items=flat, cum_lengths=segment_cumulative,
                seq_idx=ids.to(torch.int32).unsqueeze(0), flip_index=flip_index,
                recent_index=recent_index, long_index=long_index, has_long=has_long)


def _gate_mlp(input_size, hidden_size, initial_logit):
    gate = nn.Sequential(nn.Linear(input_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, 1))
    # Initialize only the new gate; never reinitialize the pretrained backbone.
    nn.init.normal_(gate[0].weight, mean=0.0, std=0.02)
    nn.init.zeros_(gate[0].bias)
    nn.init.zeros_(gate[2].weight)
    nn.init.constant_(gate[2].bias, initial_logit)
    return gate


def cosine_interest_distance(recent, early):
    """Differentiable float32 cosine distance in [0, 2], including zero norms."""
    cosine = F.cosine_similarity(recent.float(), early.float(), dim=-1, eps=1e-8)
    return 1 - cosine.clamp(-1, 1).unsqueeze(-1)


class GatedBiSSDLayer(nn.Module):
    """Reuse an existing BiSSD layer, retaining its backbone state_dict keys."""

    def __init__(self, original, mode, align, scale, d_model, hidden_size):
        super().__init__()
        self.beta, self.num_layers = original.beta, original.num_layers
        self.forward_ssd = original.forward_ssd
        self.LayerNorm, self.dropout, self.ffn = original.LayerNorm, original.dropout, original.ffn
        self.mode, self.align, self.scale = mode, bool(align), scale
        self.initial_weight = 1.0 / (1.0 + self.beta)
        initial_logit = -math.log(self.beta)
        if mode == 'dynamic':
            self.gate_mlp = _gate_mlp(d_model * 2, hidden_size, initial_logit)
        elif mode == 'global':
            self.gate_logit = nn.Parameter(torch.tensor(initial_logit))
        self.last_gate_weights = None

    def forward(self, item_emb, item_idx, flip_index):
        forward_state = self.forward_ssd(item_emb, seq_idx=item_idx)
        backward_state = self.forward_ssd(item_emb[:, flip_index, :], seq_idx=item_idx)
        if self.align:
            backward_state = backward_state[:, flip_index, :]
        if self.mode == 'dynamic':
            weight = torch.sigmoid(self.gate_mlp(torch.cat((forward_state, backward_state), dim=-1)))
        elif self.mode == 'global':
            weight = torch.sigmoid(self.gate_logit).to(forward_state.dtype).expand(*forward_state.shape[:-1], 1)
        else:
            weight = forward_state.new_full((*forward_state.shape[:-1], 1), self.initial_weight)
        self.last_gate_weights = weight.detach()
        hidden = self.scale * (weight * forward_state + (1 - weight) * backward_state) + item_emb
        return self.ffn(self.dropout(self.LayerNorm(hidden)))


class SSD4RecGated(SSD4Rec):
    extra_log_args = SSD4Rec.extra_log_args + [
        'direction_gate', 'direction_align', 'direction_scale', 'temporal_gate',
        'temporal_use_distance', 'recent_k', 'gate_hidden_size']

    @staticmethod
    def parse_model_args(parser):
        parser = SSD4Rec.parse_model_args(parser)
        parser.add_argument('--direction_gate', choices=['off', 'fixed', 'global', 'dynamic'], default='off')
        parser.add_argument('--direction_align', type=int, choices=[0, 1], default=1)
        parser.add_argument('--direction_scale', type=float, default=1.0)
        parser.add_argument('--temporal_gate', choices=['off', 'fixed', 'global', 'dynamic', 'recent'], default='off')
        parser.add_argument('--temporal_use_distance', type=int, choices=[0, 1], default=1)
        parser.add_argument('--recent_k', type=int, default=5)
        parser.add_argument('--gate_hidden_size', type=int, default=32)
        return parser

    def __init__(self, args, corpus):
        if not math.isfinite(args.beta) or (args.direction_gate != 'off' and args.beta <= 0):
            raise ValueError('beta must be finite, and positive when direction gating is enabled.')
        if not math.isfinite(args.direction_scale) or args.direction_scale <= 0:
            raise ValueError('direction_scale must be finite and positive.')
        if not isinstance(args.recent_k, int) or args.recent_k < 1:
            raise ValueError('recent_k must be a positive integer.')
        if not isinstance(args.gate_hidden_size, int) or args.gate_hidden_size < 1:
            raise ValueError('gate_hidden_size must be a positive integer.')
        # Construct/initialize the baseline before introducing any new modules.
        super().__init__(args, corpus)
        # Gate construction must not perturb later data sampling/masking RNG.
        with torch.random.fork_rng(devices=[]):
            if self.direction_gate != 'off':
                self.BiSSD_layers = nn.ModuleList([
                    GatedBiSSDLayer(layer, self.direction_gate, self.direction_align,
                                   self.direction_scale, self.emb_size, self.gate_hidden_size)
                    for layer in self.BiSSD_layers])
            if self.temporal_gate == 'dynamic':
                self.temporal_gate_mlp = _gate_mlp(
                    2 * self.emb_size + int(self.temporal_use_distance), self.gate_hidden_size, 0.0)
            elif self.temporal_gate == 'global':
                self.temporal_gate_logit = nn.Parameter(torch.tensor(0.0))
        self.last_gate_info = {}

    def forward(self, feed_dict):
        if self.temporal_gate == 'off':
            self.last_gate_info = {}
            return super().forward(feed_dict)
        self.check_list = []
        packed = feed_dict if 'flat_items' in feed_dict else pack_histories(
            feed_dict['history_items'], feed_dict['lengths'],
            mask_ratio=self.maskratio, training=self.training)
        segments = split_packed_history(packed, self.recent_k, self.temporal_gate == 'recent')
        states = self.encode(segments['flat_items'], segments['cum_lengths'],
                             segments['seq_idx'], segments['flip_index'])
        recent = states[segments['recent_index']]
        has_long = segments['has_long']
        if self.temporal_gate == 'recent':
            representation = recent
            weight = recent.new_ones((recent.shape[0], 1))
            distance = recent.new_zeros((recent.shape[0], 1), dtype=torch.float32)
        else:
            early = states[segments['long_index'].clamp_min(0)]
            early = torch.where(has_long[:, None], early, torch.zeros_like(early))
            distance = cosine_interest_distance(recent, early)
            distance = torch.where(has_long[:, None], distance, torch.zeros_like(distance))
            if self.temporal_gate == 'dynamic':
                inputs = [recent, early]
                if self.temporal_use_distance:
                    inputs.append(distance.to(recent.dtype))
                weight = torch.sigmoid(self.temporal_gate_mlp(torch.cat(inputs, dim=-1)))
            elif self.temporal_gate == 'global':
                weight = torch.sigmoid(self.temporal_gate_logit).to(recent.dtype).expand(recent.shape[0], 1)
            else:
                weight = recent.new_full((recent.shape[0], 1), 0.5)
            weight = torch.where(has_long[:, None], weight, torch.ones_like(weight))
            representation = weight * recent + (1 - weight) * early
        diagnostics = dict(temporal_weights=weight, interest_distance=distance, has_long=has_long)
        self.last_gate_info = {key: value.detach() for key, value in diagnostics.items()}
        candidates = self.item_embedding(feed_dict['item_id'].long())
        prediction = (representation[:, None, :] * candidates).sum(-1)
        return dict(prediction=prediction, **diagnostics)
