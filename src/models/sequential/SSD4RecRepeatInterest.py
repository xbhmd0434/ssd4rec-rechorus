"""Independent candidate-gate / branch-supervision pilots atop RepeatToken V1.

Candidate gate: extend the original first MLP layer with a zero-initialized
candidate projection, i.e. MLP([recent; early; candidate]). Branch auxiliary:
the existing ranking objective on each branch, with a fixed cosine schedule.
These are minimal adaptations, not full CLSR or MaTra4LS reproductions.
"""
import math

import torch
from torch import nn

from models.sequential.SSD4RecRepeatToken import SSD4RecRepeatToken


class SSD4RecRepeatInterest(SSD4RecRepeatToken):
    @staticmethod
    def parse_model_args(parser):
        parser = SSD4RecRepeatToken.parse_model_args(parser)
        parser.add_argument('--interest_variant', choices=['candidate', 'auxiliary'], required=True)
        parser.add_argument('--interest_aux_weight', type=float, default=0.1)
        parser.set_defaults(repeat_gate_mode='token_plus_v1', repeat_token_enable=1)
        return parser

    def __init__(self, args, corpus):
        if args.repeat_gate_mode != 'token_plus_v1' or args.repeat_token_enable != 1:
            raise ValueError('Interest pilots preserve Token+V1 including the negative correction.')
        if not math.isfinite(args.interest_aux_weight) or args.interest_aux_weight < 0:
            raise ValueError('Auxiliary weight must be finite and nonnegative.')
        super().__init__(args, corpus)
        self.interest_variant = args.interest_variant
        self.interest_aux_weight = args.interest_aux_weight
        self.current_aux_weight = args.interest_aux_weight
        if self.interest_variant == 'candidate':
            # Preserve the RNG stream and initial base function of the paired control.
            with torch.random.fork_rng(devices=[]):
                self.candidate_gate = nn.Linear(self.emb_size, args.gate_hidden_size, bias=False)
                nn.init.zeros_(self.candidate_gate.weight)

    def set_training_epoch(self, epoch, total_epochs):
        if not 1 <= epoch <= total_epochs:
            raise ValueError('Invalid auxiliary schedule epoch.')
        fraction = (epoch - 1) / max(1, total_epochs - 1)
        self.current_aux_weight = self.interest_aux_weight * (1 + math.cos(math.pi * fraction)) / 2

    def score_interests(self, recent, early, candidates, base, correction,
                        representation, diagnostics):
        result = super().score_interests(recent, early, candidates, base, correction,
                                         representation, diagnostics)
        if self.interest_variant == 'candidate':
            hidden = self.temporal_gate_mlp[0](torch.cat((recent, early), dim=-1))
            hidden = hidden[:, None, :] + self.candidate_gate(candidates)
            logit = self.temporal_gate_mlp[2](self.temporal_gate_mlp[1](hidden)).squeeze(-1)
            weight = torch.sigmoid(logit.float() + correction).to(recent.dtype)
            weight = torch.where(diagnostics['has_long'][:, None], weight, torch.ones_like(weight))
            fused = weight[..., None] * recent[:, None, :] + (1 - weight[..., None]) * early[:, None, :]
            result['prediction'] = (fused * candidates).sum(-1)
            result['candidate_temporal_weights'] = weight
        elif self.training:
            result.update(
                recent_prediction=(recent[:, None, :] * candidates).sum(-1),
                early_prediction=(early[:, None, :] * candidates).sum(-1),
                candidate_score_keys=('prediction', 'recent_prediction', 'early_prediction'))
        return result

    def loss(self, output):
        main = super().loss(output)
        self.last_loss_terms = {'main': main.detach().item()}
        if self.interest_variant != 'auxiliary' or self.current_aux_weight == 0:
            return main
        # No extra objective on the unsplit fallback: it already has one main loss.
        active = output['has_long']
        if not active.any():
            return main
        recent = super().loss({'prediction': output['recent_prediction'][active]})
        early = super().loss({'prediction': output['early_prediction'][active]})
        self.last_loss_terms.update(recent=recent.detach().item(), early=early.detach().item(),
                                    auxiliary_weight=self.current_aux_weight)
        return main + self.current_aux_weight * (recent + early)
