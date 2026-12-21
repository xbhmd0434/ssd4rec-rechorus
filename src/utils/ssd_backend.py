"""SSD backends for the ReChorus port of SSD4Rec.

``torch`` is a differentiable reference of the Mamba-2 equations, using
independent padded sequences and chunked SSD contractions. It is useful on CPU
and Windows CUDA, but its timings do not measure the official fused kernels.
The architecture and initialization follow state-spaces/mamba v2.2.2. The
original reference sources and Apache-2.0 license are in vendor_reference/.
"""

import copy
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


_MAMBA_PRECISION_STATE = None
_MAMBA_BACKWARD_GUARD_STATE = None
_MAMBA222_SCAN_SHA256 = '89024564abed0c852b57befccb9c1a75041419cce3ef714c0b9c3f0bce39bdc5'


def get_mamba_runtime_status():
    """Return this process's actual precision/guard state for experiment logs."""
    return {'precision_configured': _MAMBA_PRECISION_STATE is not None,
            'precision': copy.deepcopy(_MAMBA_PRECISION_STATE),
            'backward_guard_applied': _MAMBA_BACKWARD_GUARD_STATE is not None,
            'backward_guard': copy.deepcopy(_MAMBA_BACKWARD_GUARD_STATE)}


def configure_mamba_precision(precision='tf32x3'):
    """Set a reproducible float32 policy before compiling official kernels.

    Triton 3.0 defaults to single-pass TF32 for tl.dot, independently of
    PyTorch's TF32 switches. The high-accuracy tf32x3 policy also requires a
    separate kernel cache: TRITON_F32_DEFAULT is not included in that Triton
    version's cache-invalidating environment variables. Explicit tf32 remains
    available for diagnostics, with a separate cache and recorded CLI option.

    Repeated calls for multiple SSD layers are idempotent. A conflicting
    process environment raises instead of silently choosing another policy.
    """
    global _MAMBA_PRECISION_STATE
    if precision not in ('tf32x3', 'tf32'):
        raise ValueError('Supported Mamba float32 policies: tf32x3, tf32.')
    existing_precision = os.environ.get('TRITON_F32_DEFAULT')
    if existing_precision is not None and existing_precision != precision:
        raise RuntimeError('TRITON_F32_DEFAULT=' + existing_precision +
                           ' conflicts with --ssd_triton_precision ' + precision +
                           '. Unset the environment variable or explicitly select the matching policy.')
    if _MAMBA_PRECISION_STATE is not None:
        if (_MAMBA_PRECISION_STATE['precision'] != precision or
                os.environ.get('TRITON_CACHE_DIR') != _MAMBA_PRECISION_STATE['cache_dir']):
            raise RuntimeError('Mamba precision/cache cannot change after configuration in the same process.')
        cache_dir = _MAMBA_PRECISION_STATE['cache_dir']
    else:
        default_cache = Path(__file__).resolve().parents[2] / 'outputs' / 'triton_cache' / precision
        existing_cache = os.environ.get('TRITON_CACHE_DIR')
        if existing_cache and Path(existing_cache).expanduser().resolve() != default_cache:
            cache_path = Path(existing_cache).expanduser().resolve() / ('ssd4rec_' + precision)
        else:
            cache_path = default_cache
        cache_path.mkdir(parents=True, exist_ok=True)
        cache_dir = str(cache_path)
        os.environ['TRITON_CACHE_DIR'] = cache_dir
        _MAMBA_PRECISION_STATE = {'precision': precision, 'cache_dir': cache_dir}
    os.environ['TRITON_F32_DEFAULT'] = precision
    # These do not control Triton, but keep reference convolutions and PyTorch
    # projections in full float32 for comparisons with the official kernels.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(_MAMBA_PRECISION_STATE)


def apply_mamba222_backward_guard():
    """Restrict a verified v2.2.2 autotuner to safe ddA tile configurations.

    In _chunk_scan_bwd_ddAcs_stable_kernel the main loop advances its output
    pointer by ceil(hi/N)*N, but the tail-zeroing loop starts its logical index
    at hi. With M<N, this can write beyond the current output row. Requiring
    M % N == 0 keeps these two indices aligned for every program. The source
    and math kernels are unchanged; only the candidate launch configurations
    are restricted, before that autotuner has run in this process.
    """
    global _MAMBA_BACKWARD_GUARD_STATE
    if _MAMBA_BACKWARD_GUARD_STATE is not None:
        return dict(_MAMBA_BACKWARD_GUARD_STATE)
    from mamba_ssm.ops.triton import ssd_chunk_scan

    version = importlib.metadata.version('mamba-ssm')
    if version.split('+')[0] != '2.2.2':
        raise RuntimeError('This compatibility guard is validated only for mamba-ssm 2.2.2; found ' + version)
    source_path = Path(ssd_chunk_scan.__file__).resolve()
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if source_sha256 != _MAMBA222_SCAN_SHA256:
        raise RuntimeError('Unexpected mamba 2.2.2 ssd_chunk_scan.py SHA256: ' + source_sha256 +
                           '. Review this source before applying the pinned compatibility guard.')
    kernel = ssd_chunk_scan._chunk_scan_bwd_ddAcs_stable_kernel
    if kernel.cache:
        raise RuntimeError('The mamba 2.2.2 ddA autotuner has already run. Apply the guard in a fresh process before using Mamba2.')

    def describe(config):
        return {'kwargs': dict(config.kwargs), 'num_warps': config.num_warps,
                'num_stages': config.num_stages, 'num_ctas': getattr(config, 'num_ctas', 1)}

    before = list(kernel.configs)
    safe = [config for config in before
            if config.kwargs['BLOCK_SIZE_M'] % config.kwargs['BLOCK_SIZE_N'] == 0]
    if not safe:
        raise RuntimeError('No safe mamba 2.2.2 ddA autotune configurations remain.')
    removed = [config for config in before if config not in safe]
    kernel.configs = safe
    _MAMBA_BACKWARD_GUARD_STATE = {
        'mamba_ssm_version': version,
        'source_file': 'mamba_ssm/ops/triton/ssd_chunk_scan.py',
        'source_url': 'https://github.com/state-spaces/mamba/blob/v2.2.2/mamba_ssm/ops/triton/ssd_chunk_scan.py',
        'source_sha256': source_sha256,
        'source_modified': False,
        'kernel': '_chunk_scan_bwd_ddAcs_stable_kernel',
        'rule': 'BLOCK_SIZE_M % BLOCK_SIZE_N == 0',
        'reason': 'Align main-loop output-pointer advance with tail-zeroing indices; avoid writes into adjacent ddA rows.',
        'configs_before': [describe(config) for config in before],
        'configs_after': [describe(config) for config in safe],
        'configs_removed': [describe(config) for config in removed],
    }
    report_dir = Path(__file__).resolve().parents[2] / 'outputs' / 'environment'
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / 'mamba222-compatibility.json').write_text(
        json.dumps(_MAMBA_BACKWARD_GUARD_STATE, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    logging.info('Mamba2 v2.2.2 ddA compatibility guard: %d -> %d autotune configurations; source SHA256=%s',
                 len(before), len(safe), source_sha256)
    return dict(_MAMBA_BACKWARD_GUARD_STATE)


def _segment_sum(log_decay):
    """Stable lower-triangular sums: entry i,j sums a[j+1:i+1]."""
    size = log_decay.shape[-1]
    lower = torch.ones(size, size, dtype=torch.bool, device=log_decay.device)
    strict_lower = lower.tril(-1)
    terms = log_decay.unsqueeze(-1).expand(*log_decay.shape, size)
    sums = terms.masked_fill(~strict_lower, 0).cumsum(-2)
    return sums.masked_fill(~lower.tril(), -torch.inf)


def ssd_chunk_scan(x, dt, A, B, C, D=None, chunk_size=32):
    """Apply the Mamba-2 SSD recurrence using chunked matrix contractions.

    x: [batch, length, heads, headdim]; dt: [batch, length, heads], already
    softplus-transformed; A: [heads], continuous negative decay; B/C:
    [batch, length, groups, d_state]. D is an optional skip weight [heads].

    Mathematically S_t = exp(dt_t * A) S_(t-1) +
    dt_t * x_t outer B_t, and y_t = S_t C_t + D*x_t. Chunks use the
    semiseparable matrix form; only the state between chunks is recurrent.
    Initial states are zero for each batch row. Returns y with x's shape.
    """
    if x.ndim != 4 or dt.shape != x.shape[:3]:
        raise ValueError('x must be [B,L,H,P] and dt must be [B,L,H].')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive.')
    batch, length, heads, head_dim = x.shape
    if B.shape != C.shape or B.shape[:2] != (batch, length):
        raise ValueError('B and C must have equal [B,L,G,N] shapes.')
    groups, state_dim = B.shape[2:]
    if groups < 1 or heads % groups:
        raise ValueError('The number of heads must be divisible by groups.')
    if length == 0:
        return x.clone()

    # Keep float64 for independent numerical tests, and accumulate low
    # precision input in float32 as the official kernels do for states.
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xx, dd, aa, bb, cc = (t.to(work_dtype) for t in (x, dt, A, B, C))
    if groups != heads:
        bb = bb.repeat_interleave(heads // groups, dim=2)
        cc = cc.repeat_interleave(heads // groups, dim=2)
    state = xx.new_zeros(batch, heads, head_dim, state_dim)
    outputs = []
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        # [B,H,Q,P/N] and [B,H,Q].
        xc = xx[:, start:stop].transpose(1, 2)
        dc = dd[:, start:stop].transpose(1, 2)
        bc = bb[:, start:stop].transpose(1, 2)
        cc_chunk = cc[:, start:stop].transpose(1, 2)
        ac = dc * aa.view(1, -1, 1)
        cumulative = ac.cumsum(-1)
        decay = _segment_sum(ac).exp()
        xdt = xc * dc.unsqueeze(-1)

        # Diagonal SSD block and the contribution of the preceding chunk.
        cb = torch.matmul(cc_chunk, bc.transpose(-1, -2))
        within = torch.matmul(cb * decay, xdt)
        from_previous = torch.matmul(cc_chunk, state.transpose(-1, -2))
        yc = within + from_previous * cumulative.exp().unsqueeze(-1)
        if D is not None:
            yc = yc + xc * D.to(work_dtype).view(1, -1, 1, 1)
        outputs.append(yc.transpose(1, 2))

        # State at the end of this chunk. No inverse exponentials are used.
        end_decay = (cumulative[..., -1:] - cumulative).exp()
        contribution = torch.matmul(xdt.transpose(-1, -2), bc * end_decay.unsqueeze(-1))
        state = state * cumulative[..., -1].exp().unsqueeze(-1).unsqueeze(-1) + contribution
    return torch.cat(outputs, dim=1).to(x.dtype)


class GatedRMSNorm(nn.Module):
    """Mamba-2 default: RMSNorm(x * SiLU(z)), within each group."""

    def __init__(self, dim, eps=1e-5, group_size=None, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.group_size = dim if group_size is None else group_size
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x, z):
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        gated = x.to(work_dtype) * F.silu(z.to(work_dtype))
        grouped = gated.reshape(*gated.shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (normed.reshape_as(gated) * self.weight).to(x.dtype)


class TorchMamba2(nn.Module):
    """Pure PyTorch Mamba-2 reference for the exact SSD4Rec configuration.

    Supports full d_inner SSD, default gated RMSNorm, one skip per head and
    any divisor ngroups. Distributed sharding/incremental decoding are outside
    this reference's interface. Parameter names match official Mamba2 so that
    state_dicts can be copied between the supported configurations.
    """

    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, headdim=16,
                 ngroups=1, chunk_size=32, A_init_range=(1, 16), dt_min=0.001,
                 dt_max=0.1, dt_init_floor=1e-4, bias=False, conv_bias=True,
                 device=None, dtype=None):
        super().__init__()
        factory = {'device': device, 'dtype': dtype}
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.expand, self.headdim, self.ngroups = expand, headdim, ngroups
        self.d_inner = self.d_ssm = expand * d_model
        if self.d_inner % headdim or self.d_inner < 1:
            raise ValueError('expand * d_model must be divisible by headdim.')
        self.nheads = self.d_inner // headdim
        if self.nheads % ngroups:
            raise ValueError('nheads must be divisible by ngroups.')
        if min(d_model, d_state, d_conv, chunk_size) < 1:
            raise ValueError('Model dimensions and chunk_size must be positive.')
        self.chunk_size = chunk_size
        self.rmsnorm = True
        self.norm_before_gate = False
        self.D_has_hdim = False

        proj_dim = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, proj_dim, bias=bias, **factory)
        conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim,
                                padding=d_conv - 1, bias=conv_bias, **factory)
        dt = torch.exp(torch.rand(self.nheads, **factory) *
                       (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True
        A = torch.empty(self.nheads, device=device, dtype=torch.float32).uniform_(*A_init_range)
        self.A_log = nn.Parameter(A.log().to(dtype=dtype))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True
        self.norm = GatedRMSNorm(self.d_ssm, group_size=self.d_ssm // ngroups, **factory)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory)

    def _forward_independent(self, u):
        batch, length, _ = u.shape
        z, xBC, dt = torch.split(self.in_proj(u),
                                [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state,
                                 self.nheads], dim=-1)
        # Conv1d's symmetric padding followed by left length elements gives a
        # causal convolution; separate batch rows isolate each history.
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :length].transpose(1, 2))
        x, B, C = torch.split(xBC, [self.d_inner, self.ngroups * self.d_state,
                                   self.ngroups * self.d_state], dim=-1)
        work_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        dt = F.softplus(dt.to(work_dtype) + self.dt_bias.to(work_dtype))
        A = -self.A_log.to(work_dtype).exp()
        y = ssd_chunk_scan(x.reshape(batch, length, self.nheads, self.headdim), dt, A,
                           B.reshape(batch, length, self.ngroups, self.d_state),
                           C.reshape(batch, length, self.ngroups, self.d_state),
                           D=self.D, chunk_size=self.chunk_size)
        y = self.norm(y.reshape(batch, length, self.d_inner), z)
        return self.out_proj(y)

    def forward(self, u, seq_idx=None):
        if u.ndim != 3 or u.shape[-1] != self.d_model or u.shape[1] == 0:
            raise ValueError('u must be nonempty [B,L,d_model].')
        if seq_idx is None:
            return self._forward_independent(u)
        if u.shape[0] != 1 or seq_idx.shape != u.shape[:2]:
            raise ValueError('Packed inputs require u=[1,T,D], seq_idx=[1,T].')
        ids = seq_idx[0].long()
        if ids[0].item() != 0 or torch.any(ids[1:] < ids[:-1]):
            raise ValueError('seq_idx must be consecutive, nondecreasing segment IDs starting at 0.')
        lengths = torch.bincount(ids)
        if torch.any(lengths == 0):
            raise ValueError('seq_idx must not skip segment IDs.')
        starts = lengths.cumsum(0) - lengths
        positions = torch.arange(ids.numel(), device=u.device) - starts[ids]
        padded = u.new_zeros(lengths.numel(), int(lengths.max().item()), self.d_model)
        padded[ids, positions] = u[0]
        outputs = self._forward_independent(padded)
        return outputs[ids, positions].unsqueeze(0)


def make_ssd_backend(name, *, d_model, d_state, d_conv, expand, headdim,
                     chunk_size=256, torch_chunk_size=32, triton_precision='tf32x3'):
    kwargs = dict(d_model=d_model, d_state=d_state, d_conv=d_conv,
                  expand=expand, headdim=headdim)
    if name == 'torch':
        return TorchMamba2(**kwargs, chunk_size=torch_chunk_size)
    if name == 'mamba2':
        configure_mamba_precision(triton_precision)
        try:
            from mamba_ssm import Mamba2
        except (ImportError, OSError) as exc:
            raise RuntimeError('The mamba2 backend requires the official mamba-ssm and '
                               'causal-conv1d CUDA extensions. Use a supported Linux CUDA '
                               'environment or explicitly select --ssd_backend torch.') from exc
        apply_mamba222_backward_guard()
        return Mamba2(**kwargs, chunk_size=chunk_size)
    raise ValueError('Unknown SSD backend: ' + str(name))
