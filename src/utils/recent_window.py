"""Length-only window policy shared by evidence calculation and SSD segmentation."""
import math

import torch


def as_recent_lengths(lengths, recent_k):
    """An integer preserves legacy clipping; a vector specifies each sample's k."""
    if isinstance(recent_k, int) and not isinstance(recent_k, bool) and recent_k > 0:
        return lengths.clamp(max=recent_k)
    if (not isinstance(recent_k, torch.Tensor) or recent_k.shape != lengths.shape
            or recent_k.dtype not in (torch.int32, torch.int64)):
        raise ValueError('recent_k must be a positive integer or an integer vector matching lengths.')
    recent = recent_k.to(device=lengths.device, dtype=torch.long)
    if torch.any(recent < 1) or torch.any(recent > lengths):
        raise ValueError('Per-sample recent lengths must be in [1, history length].')
    return recent


def validate_window(mode, ratio, k_min, k_max, min_history, min_early):
    if mode not in ('fixed', 'ratio') or not math.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError('Window mode must be fixed/ratio and ratio must be in (0,1).')
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (k_min, k_max, min_history, min_early)):
        raise ValueError('Window bounds and thresholds must be integers.')
    if not 1 <= k_min <= k_max or min_history < 0 or min_early < 1:
        raise ValueError('Invalid window bounds or history thresholds.')


def select_recent_lengths(lengths, *, mode='fixed', fixed_k=5, ratio=0.2,
                          k_min=3, k_max=10, min_history=15, min_early=5):
    """Use only observed, truncated lengths. Ineligible rows keep their whole history.

    Returning k=L makes the encoder use one unsplit sequence and yields zero
    anomaly evidence, bypassing both the token penalty and temporal fusion.
    """
    validate_window(mode, ratio, k_min, k_max, min_history, min_early)
    if lengths.ndim != 1 or lengths.numel() == 0 or torch.any(lengths < 1):
        raise ValueError('Expected nonempty positive lengths.')
    if not isinstance(fixed_k, int) or isinstance(fixed_k, bool) or fixed_k < 1:
        raise ValueError('fixed_k must be a positive integer.')
    if mode == 'fixed':
        wanted = torch.full_like(lengths, fixed_k)
    else:
        wanted = torch.ceil(lengths.to(torch.float64) * ratio).long().clamp(k_min, k_max)
    active = (lengths >= min_history) & (lengths - wanted >= min_early)
    return torch.where(active, wanted, lengths)
