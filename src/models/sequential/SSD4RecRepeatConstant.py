"""Constant-support ablation. Same state/parameters and initialization as v1."""
import math
import torch
from torch.nn import functional as F
from models.sequential.SSD4RecRepeat import SSD4RecRepeat, repeat_support, _raw_histories
from models.sequential.SSD4Rec import pack_histories
from models.sequential.SSD4RecGated import split_packed_history, cosine_interest_distance

class SSD4RecRepeatConstant(SSD4RecRepeat):
    @staticmethod
    def parse_model_args(parser):
        parser = SSD4RecRepeat.parse_model_args(parser)
        parser.add_argument('--repeat_constant_r', type=float, required=True)
        return parser

    def __init__(self, args, corpus):
        if not math.isfinite(args.repeat_constant_r) or not 0 <= args.repeat_constant_r <= 1:
            raise ValueError('Constant support must be finite and in [0,1].')
        super().__init__(args, corpus)
        self.repeat_constant_r = args.repeat_constant_r

    def forward(self, feed_dict):
        self.check_list = []
        histories, lengths = _raw_histories(feed_dict)
        evidence = repeat_support(histories, lengths, self.repeat_reference_embedding,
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
        support = torch.full_like(evidence['repeat_support'], self.repeat_constant_r)
        support = torch.where(has_long[:, None], support, torch.zeros_like(support))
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
