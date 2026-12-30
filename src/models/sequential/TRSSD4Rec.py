# -*- coding: UTF-8 -*-
"""TR-SSD4Rec: item-level reweighting followed by repeat-aware segment fusion.

Before encoding, each recent item is scored independently. We compute
per-token novelty n_i and per-token companion support r_i (from j != i within
the recent window), yielding a token-specific isolation anomaly score:

    p_i = n_i * (1 - r_i) in [0, 1]

Tokens with high novelty and low companion support are attenuated toward the
learned mask embedding before BiSSD_layers. These are heuristic scores, not
ground-truth noise labels; normal items may also receive attenuation.
The signed gate then applies positive and negative corrections to the recent segment.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.sequential.SSD4Rec import pack_histories
from models.sequential.SSD4RecGated import cosine_interest_distance, split_packed_history
from models.sequential.SSD4RecRepeat import SSD4RecRepeat, _raw_histories
from utils.recent_window import as_recent_lengths, select_recent_lengths, validate_window


@torch.no_grad()
def repeat_token_support(history_items, lengths, embedding, recent_k,
                         rho=0.8, tau=2.0, token_tau=1.0):
    """Compute both segment-level pair support and per-token isolation penalties.

    Returns a dict containing:
        repeat_evidence:          [B, 1] global pair sum E
        repeat_support:           [B, 1] global score r = 1 - exp(-E / tau)
        token_novelty:            [B, k] per-slot novelty n_i in [0, 1]
        token_companion_evidence: [B, k] per-slot companion evidence E_i (j != i)
        token_companion_support:  [B, k] per-slot companion score r_i in [0, 1)
        token_isolation_penalty:  [B, k] p_i = n_i * (1 - r_i) in [0, 1]
        recent_indices:           [B, k] column indices in padded history_items
        recent_active:            [B, k] bool mask for valid recent slots with has_long
        has_long:                 [B] bool mask (lengths > recent_k)
    """
    if not math.isfinite(rho) or not 0 < rho <= 1:
        raise ValueError('rho must be in (0, 1].')
    if not math.isfinite(tau) or tau <= 0 or not math.isfinite(token_tau) or token_tau <= 0:
        raise ValueError('tau and token_tau must be positive.')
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

    recent_lengths = as_recent_lengths(lengths, recent_k)
    slot_count = recent_k if isinstance(recent_k, int) else int(recent_lengths.max().item())
    early_lengths = lengths - recent_lengths
    has_long = early_lengths > 0
    early_mask = positions < early_lengths[:, None]
    prototype = (vectors * early_mask[..., None]).sum(dim=1) / early_lengths.clamp_min(1)[:, None]
    prototype_valid = has_long & (prototype.norm(dim=-1) > 1e-8)
    prototype = F.normalize(prototype, dim=-1, eps=1e-8)

    slots = torch.arange(slot_count, device=lengths.device)[None, :]
    indices = (early_lengths[:, None] + slots).clamp(max=width - 1)
    recent = vectors.gather(1, indices[..., None].expand(-1, -1, vectors.shape[-1]))
    slot_valid = slots < recent_lengths[:, None]
    recent_known = known.gather(1, indices) & slot_valid

    unit = F.normalize(recent, dim=-1, eps=1e-8)
    novelty = 1.0 - (unit * prototype[:, None, :]).sum(dim=-1).clamp(0.0, 1.0)
    active_known = recent_known & prototype_valid[:, None]
    novelty = novelty * active_known.float()

    similarity = torch.bmm(unit, unit.transpose(1, 2)).clamp(0.0, 1.0)
    known_pairs = active_known[:, :, None] & active_known[:, None, :]
    similarity = similarity * known_pairs.float()

    ages = (recent_lengths[:, None] - 1 - slots).clamp_min(0)
    recency_w = torch.pow(torch.tensor(rho, device=lengths.device, dtype=torch.float32), ages)
    weighted_novelty = recency_w * novelty

    # 1. Global pair evidence
    pairs = weighted_novelty[:, :, None] * weighted_novelty[:, None, :] * similarity
    evidence = pairs.triu(diagonal=1).sum(dim=(1, 2)).unsqueeze(-1)
    support = -torch.expm1(-evidence / tau)

    # 2. Per-token companion evidence E_i = sum_{j != i} w_j * n_j * s_{ij}
    off_diag_mask = 1.0 - torch.eye(slot_count, device=lengths.device, dtype=torch.float32)[None, :, :]
    off_diag_sim = similarity * off_diag_mask
    companion_evidence = torch.bmm(off_diag_sim, weighted_novelty.unsqueeze(-1)).squeeze(-1)
    companion_evidence = companion_evidence * active_known.float()
    companion_support = -torch.expm1(-companion_evidence / token_tau)
    isolation_penalty = novelty * (1.0 - companion_support)

    return dict(
        repeat_evidence=evidence,
        repeat_support=support,
        token_novelty=novelty,
        token_companion_evidence=companion_evidence,
        token_companion_support=companion_support,
        token_isolation_penalty=isolation_penalty,
        recent_indices=indices,
        recent_active=slot_valid & has_long[:, None],
        has_long=has_long,
    )


class TRSSD4Rec(SSD4RecRepeat):
    """Token-level pre-SSD outlier attenuation on top of SSD4RecRepeat."""

    extra_log_args = SSD4RecRepeat.extra_log_args + [
        'repeat_token_enable',
        'repeat_token_tau',
        'repeat_token_penalty_init',
        'repeat_token_target',
        'repeat_gate_mode',
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = SSD4RecRepeat.parse_model_args(parser)
        parser.set_defaults(reference_mode='dynamic_detach')
        parser.add_argument('--repeat_token_enable', type=int, choices=[0, 1], default=1,
                            help='1 enables pre-SSD per-token isolation attenuation; 0 disables it (for 2x2 ablation).')
        parser.add_argument('--repeat_token_tau', type=float, default=1.0,
                            help='Temperature tau_token for per-item companion support r_i.')
        parser.add_argument('--repeat_token_penalty_init', type=float, default=1.0,
                            help='Initial positive strength gamma_tok for exp(-gamma_tok * p_i).')
        parser.add_argument('--repeat_token_target', choices=['mask', 'zero'], default='mask',
                            help='Interpolate penalized outlier embeddings toward mask token 0 or zero vector.')
        parser.add_argument('--repeat_gate_mode',
                            choices=['positive', 'none', 'signed'],
                            default='signed',
                            help='Repeat correction: signed (both terms), positive (boost only) or none.')
        parser.add_argument('--window_mode', choices=['fixed', 'ratio'], default='fixed')
        parser.add_argument('--window_ratio', type=float, default=0.2)
        parser.add_argument('--window_k_min', type=int, default=3)
        parser.add_argument('--window_k_max', type=int, default=10)
        parser.add_argument('--window_min_history', type=int, default=0,
                            help='0 uses the standard split rule. The k5_t12 validation variant uses 12.')
        parser.add_argument('--window_min_early', type=int, default=1)
        return parser

    def __init__(self, args, corpus):
        # Defaults also allow historical config.json files to be loaded unchanged.
        for name, default in dict(window_mode='fixed', window_ratio=0.2, window_k_min=3,
                                  window_k_max=10, window_min_history=0, window_min_early=1).items():
            setattr(self, name, getattr(args, name, default))
        validate_window(self.window_mode, self.window_ratio, self.window_k_min,
                        self.window_k_max, self.window_min_history, self.window_min_early)
        if not math.isfinite(args.repeat_token_tau) or args.repeat_token_tau <= 0:
            raise ValueError('repeat_token_tau must be finite and positive.')
        if not math.isfinite(args.repeat_token_penalty_init) or args.repeat_token_penalty_init <= 0:
            raise ValueError('repeat_token_penalty_init must be finite and positive.')
        super().__init__(args, corpus)
        self.repeat_token_enable = int(getattr(args, 'repeat_token_enable', 1))
        if self.repeat_token_enable not in (0, 1):
            raise ValueError('repeat_token_enable must be 0 or 1.')
        self.repeat_token_tau = float(args.repeat_token_tau)
        self.repeat_token_penalty_init = float(args.repeat_token_penalty_init)
        self.repeat_token_target = args.repeat_token_target
        self.repeat_gate_mode = args.repeat_gate_mode
        if self.repeat_gate_mode not in ('positive', 'none', 'signed'):
            raise ValueError('Unknown repeat gate mode.')

        init_g = self.repeat_token_penalty_init
        raw_g = init_g + math.log(-math.expm1(-init_g))
        self.repeat_token_penalty_raw = nn.Parameter(torch.tensor(raw_g))

    def _scatter_flat_penalties(self, histories, lengths, evidence, flat_items):
        """Map per-slot recent isolation penalties [B, k] onto packed flat tokens [T]."""
        batch, width = histories.shape
        lengths_dev = lengths.to(device=histories.device, dtype=torch.long)
        positions = torch.arange(width, device=histories.device)[None, :]
        valid = positions < lengths_dev[:, None]

        p_padded = torch.zeros((batch, width), dtype=torch.float32, device=histories.device)
        p_slots = evidence['token_isolation_penalty'] * evidence['recent_active'].float()
        # Padded slots may repeat the last index: zero pads must not overwrite a
        # real last-token penalty in batches with heterogeneous window sizes.
        p_padded.scatter_add_(1, evidence['recent_indices'], p_slots)
        p_flat = p_padded[valid]
        if p_flat.numel() != flat_items.numel():
            raise ValueError('Packed token count disagrees with raw valid history length.')
        # Tokens already masked to 0 during training stay pure mask tokens without penalty gradient.
        p_flat = torch.where(flat_items != 0, p_flat, torch.zeros_like(p_flat))
        return p_flat

    def encode_with_token_penalty(self, flat_items, cum_lengths, seq_idx, flip_index, p_flat):
        """Apply single-vector attenuation alpha_t = exp(-gamma * p_t) before BiSSD_layers."""
        raw_emb = self.item_embedding(flat_items.reshape(1, -1))
        gamma_tok = F.softplus(self.repeat_token_penalty_raw)
        alpha_flat = torch.exp(-gamma_tok * p_flat.to(raw_emb.dtype)).view(1, -1, 1)

        if self.repeat_token_target == 'mask':
            mask_vec = self.item_embedding.weight[0].view(1, 1, -1)
            item_emb = alpha_flat * raw_emb + (1.0 - alpha_flat) * mask_vec
        else:
            item_emb = alpha_flat * raw_emb

        if self.norm_embedding:
            item_emb = self.LayerNorm(self.embedding_dropout(item_emb))
        for layer in self.BiSSD_layers:
            item_emb = layer(item_emb, seq_idx, flip_index)
        return item_emb[0, cum_lengths.long() - 1, :], alpha_flat.squeeze(0).squeeze(-1)

    def forward(self, feed_dict):
        self.check_list = []
        histories, lengths = _raw_histories(feed_dict)
        if self.window_mode == 'fixed' and self.window_min_history == 0 and self.window_min_early == 1:
            recent_k = self.recent_k
        else:
            recent_k = select_recent_lengths(
                lengths, mode=self.window_mode, fixed_k=self.recent_k, ratio=self.window_ratio,
                k_min=self.window_k_min, k_max=self.window_k_max,
                min_history=self.window_min_history, min_early=self.window_min_early)
        evidence = repeat_token_support(
            histories,
            lengths,
            self.evidence_embedding(),
            recent_k,
            rho=self.repeat_rho,
            tau=self.repeat_tau,
            token_tau=self.repeat_token_tau,
        )
        packed = feed_dict if 'flat_items' in feed_dict else pack_histories(
            histories, lengths, mask_ratio=self.maskratio, training=self.training
        )
        segments = split_packed_history(packed, recent_k)
        if self.repeat_token_enable:
            p_flat = self._scatter_flat_penalties(histories, lengths, evidence, segments['flat_items'])
            states, alpha_flat = self.encode_with_token_penalty(
                segments['flat_items'],
                segments['cum_lengths'],
                segments['seq_idx'],
                segments['flip_index'],
                p_flat,
            )
        else:
            states = self.encode(
                segments['flat_items'],
                segments['cum_lengths'],
                segments['seq_idx'],
                segments['flip_index'],
            )
            alpha_flat = torch.ones(
                segments['flat_items'].shape[0],
                dtype=states.dtype,
                device=states.device,
            )

        recent = states[segments['recent_index']]
        has_long = segments['has_long']
        early = states[segments['long_index'].clamp_min(0)]
        early = torch.where(has_long[:, None], early, torch.zeros_like(early))
        distance = cosine_interest_distance(recent, early)
        distance = torch.where(has_long[:, None], distance, torch.zeros_like(distance))

        base = self.temporal_gate_mlp(torch.cat((recent, early), dim=-1))
        support = evidence['repeat_support']
        if self.repeat_gate_mode == 'none':
            correction = torch.zeros_like(distance)
        elif self.repeat_gate_mode == 'positive':
            # No collective segment penalty (-mu*d*(1-r)): single outliers are already
            # attenuated at token level; segment gate only boosts confirmed repeats.
            correction = distance * (F.softplus(self.repeat_positive_raw) * support)
        else:
            correction = distance * (
                F.softplus(self.repeat_positive_raw) * support
                - F.softplus(self.repeat_negative_raw) * (1.0 - support)
            )

        weight = torch.sigmoid(base.float() + correction).to(recent.dtype)
        weight = torch.where(has_long[:, None], weight, torch.ones_like(weight))
        representation = weight * recent + (1.0 - weight) * early

        diagnostics = dict(
            effective_recent_k=as_recent_lengths(lengths, recent_k),
            temporal_weights=weight,
            interest_distance=distance,
            has_long=has_long,
            repeat_evidence=evidence['repeat_evidence'],
            repeat_support=support,
            base_gate_logit=base,
            token_novelty=evidence['token_novelty'],
            token_companion_support=evidence['token_companion_support'],
            token_isolation_penalty=evidence['token_isolation_penalty'],
            flat_token_retention=alpha_flat,
        )
        self.last_gate_info = {key: value.detach() for key, value in diagnostics.items()}
        candidates = self.item_embedding(feed_dict['item_id'].long())
        return self.score_interests(recent, early, candidates, base, correction,
                                    representation, diagnostics)

    def score_interests(self, recent, early, candidates, base, correction,
                        representation, diagnostics):
        """Scoring extension point; the default preserves historical arithmetic."""
        return dict(prediction=(representation[:, None, :] * candidates).sum(-1), **diagnostics)
