# -*- coding: UTF-8 -*-
"""SSD4Rec adapted from the authors' bdbfe519 implementation to ReChorus.

This port preserves fixed-beta shared bidirectional Mamba-2, mask token 0,
author initialization and the original unaligned backward-output fusion.
Training/evaluation use ReChorus candidate scoring and its inherited BPR loss.
"""

import torch
from torch import nn

from models.BaseModel import SequentialModel
from utils.ssd_backend import make_ssd_backend


def pack_histories(history_items, lengths, mask_ratio=0.0, training=False):
    """Pack right-padded histories using lengths, before applying mask token 0.

    Returns flat_items[T], seq_idx[1,T] int32, cum_lengths[B] and
    flip_index[T]. IDs inside an actual history may already be zero; they
    still occupy positions and do not change sequence boundaries.
    """
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError('mask_ratio must be in [0,1].')
    if history_items.ndim != 2 or lengths.ndim != 1:
        raise ValueError('Expected history_items=[B,L] and lengths=[B].')
    lengths = lengths.to(device=history_items.device, dtype=torch.long)
    batch, width = history_items.shape
    if batch == 0 or lengths.numel() != batch or torch.any(lengths < 1) or torch.any(lengths > width):
        raise ValueError('Every sequence must have a valid positive length.')
    positions = torch.arange(width, device=history_items.device)[None, :]
    valid = positions < lengths[:, None]
    flat = history_items[valid].long()
    cumulative = lengths.cumsum(0)
    starts = cumulative - lengths
    ids = torch.repeat_interleave(torch.arange(batch, device=flat.device), lengths)
    flat_positions = torch.arange(flat.numel(), device=flat.device)
    flip = starts[ids] + cumulative[ids] - 1 - flat_positions
    if training and mask_ratio > 0:
        flat = flat * (torch.rand(flat.shape, device=flat.device) > mask_ratio)
    return {'flat_items': flat, 'seq_idx': ids.to(torch.int32).unsqueeze(0),
            'cum_lengths': cumulative, 'flip_index': flip}


class FeedForward(nn.Module):
    def __init__(self, d_model, inner_size, dropout=0.2):
        super().__init__()
        self.w_1 = nn.Linear(d_model, inner_size)
        self.w_2 = nn.Linear(inner_size, d_model)
        self.activation = nn.GELU()
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor):
        hidden = self.dropout(self.activation(self.w_1(input_tensor)))
        hidden = self.w_2(hidden)
        return self.dropout(self.LayerNorm(hidden + input_tensor))


class BiSSDLayer(nn.Module):
    def __init__(self, beta, d_model, d_state, d_conv, expand, dropout,
                 num_layers, headdim, backend='torch', chunk_size=256, torch_chunk_size=32,
                 triton_precision='tf32x3'):
        super().__init__()
        self.beta = beta
        self.num_layers = num_layers
        self.forward_ssd = make_ssd_backend(
            backend, d_model=d_model, d_state=d_state, d_conv=d_conv,
            expand=expand, headdim=headdim, chunk_size=chunk_size,
            torch_chunk_size=torch_chunk_size, triton_precision=triton_precision)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.ffn = FeedForward(d_model, d_model * 4, dropout)

    def forward(self, item_emb, item_idx, flip_index):
        forward_state = self.forward_ssd(item_emb, seq_idx=item_idx)
        backward_state = self.forward_ssd(item_emb[:, flip_index, :], seq_idx=item_idx)
        # Deliberately retain the original implementation: do NOT flip the
        # backward output back to the forward time coordinates before fusion.
        hidden = forward_state + self.beta * backward_state + item_emb
        return self.ffn(self.dropout(self.LayerNorm(hidden)))


class SSD4Rec(SequentialModel):
    reader, runner = 'SeqReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'num_layers', 'd_state', 'd_conv', 'expand',
                      'headdim', 'beta', 'norm_embedding', 'maskratio',
                      'ssd_backend', 'ssd_chunk_size', 'torch_chunk_size', 'ssd_triton_precision']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--num_layers', type=int, default=1)
        parser.add_argument('--d_state', type=int, default=64)
        parser.add_argument('--d_conv', type=int, default=4)
        parser.add_argument('--expand', type=int, default=2)
        parser.add_argument('--headdim', type=int, default=16)
        parser.add_argument('--beta', type=float, default=0.1)
        parser.add_argument('--norm_embedding', type=int, choices=[0, 1], default=0)
        parser.add_argument('--maskratio', type=float, default=0.1)
        parser.add_argument('--ssd_backend', choices=['torch', 'mamba2'], default='torch',
                            help='torch is an unfused mathematical reference; mamba2 uses official CUDA kernels.')
        parser.add_argument('--ssd_chunk_size', type=int, default=256)
        parser.add_argument('--torch_chunk_size', type=int, default=32)
        parser.add_argument('--ssd_triton_precision', choices=['tf32x3', 'tf32'], default='tf32x3',
                            help='Official Mamba float32 dot precision; tf32 is a reduced-precision diagnostic option.')
        parser = SequentialModel.parse_model_args(parser)
        parser.set_defaults(dropout=0.2)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        for name in self.extra_log_args:
            setattr(self, name, getattr(args, name))
        if not 0 <= self.maskratio <= 1 or self.num_layers < 1:
            raise ValueError('maskratio must be in [0,1] and num_layers must be positive.')
        self.hidden_size = self.emb_size
        self.norm_embedding = bool(self.norm_embedding)
        # No padding_idx: zero is the authors' learnable masking token.
        self.item_embedding = nn.Embedding(self.item_num, self.emb_size)
        self.LayerNorm = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.embedding_dropout = nn.Dropout(self.dropout)
        self.BiSSD_layers = nn.ModuleList([
            BiSSDLayer(self.beta, self.emb_size, self.d_state, self.d_conv,
                       self.expand, self.dropout, self.num_layers, self.headdim,
                       backend=self.ssd_backend, chunk_size=self.ssd_chunk_size,
                       torch_chunk_size=self.torch_chunk_size,
                       triton_precision=self.ssd_triton_precision)
            for _ in range(self.num_layers)
        ])
        # The authors reinitialize nn.Linear and nn.Embedding with std=.02,
        # but leave Mamba dt_bias, A_log, D, Conv1d and RMSNorm at their own
        # initialization. ReChorus' generic initializer must not run here.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def encode(self, flat_items, cum_lengths, seq_idx, flip_index):
        item_emb = self.item_embedding(flat_items.reshape(1, -1))
        if self.norm_embedding:
            item_emb = self.LayerNorm(self.embedding_dropout(item_emb))
        for layer in self.BiSSD_layers:
            item_emb = layer(item_emb, seq_idx, flip_index)
        return item_emb[0, cum_lengths.long() - 1, :]

    def forward(self, feed_dict):
        self.check_list = []
        if 'flat_items' in feed_dict:
            packed = feed_dict
        else:
            packed = pack_histories(feed_dict['history_items'], feed_dict['lengths'],
                                    mask_ratio=self.maskratio, training=self.training)
        representation = self.encode(packed['flat_items'], packed['cum_lengths'],
                                     packed['seq_idx'], packed['flip_index'])
        candidates = self.item_embedding(feed_dict['item_id'].long())
        prediction = (representation[:, None, :] * candidates).sum(-1)
        return {'prediction': prediction}

    class Dataset(SequentialModel.Dataset):
        def collate_batch(self, feed_dicts):
            feed_dict = super().collate_batch(feed_dicts)
            feed_dict.update(pack_histories(
                feed_dict['history_items'], feed_dict['lengths'],
                mask_ratio=self.model.maskratio, training=self.phase == 'train'))
            return feed_dict
