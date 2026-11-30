# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from torch import Tensor


# ============================================================
# 题 11：RoPE
#   build_rope_cache(seq_len, head_dim, base=10000.0)
#       inv_freq = 1 / base ** (arange(0, head_dim, 2) / head_dim)。
#       缓存 cos、sin 均为 FP32 [seq_len, head_dim // 2]。
#   apply_rope(q, k, cos, sin, positions, interleaved=False)
#       q、k: [B, S, H, D]。positions: INT64 [B, S]，decode 位置可从非零值开始。
#       interleaved=False 时前半维和后半维配对，True 时偶数维和奇数维配对。
#       旋转为 (x1*cos - x2*sin, x1*sin + x2*cos)，按原排布还原，返回同形状的 q、k。
# ============================================================
def build_rope_cache(
    seq_len: int, head_dim: int, base: float = 10000.0
) -> tuple[Tensor, Tensor]:
    raise NotImplementedError


def apply_rope(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
    interleaved: bool = False,
) -> tuple[Tensor, Tensor]:
    raise NotImplementedError
