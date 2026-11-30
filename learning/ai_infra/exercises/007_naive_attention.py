# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 7：朴素 Attention
#   q、k、v: FP32 [B, H, S, D]，返回同形状。
#   分数以 1 / sqrt(D) 缩放。
# 要求：causal=True 时，位置 i 只能看 j <= i，用 -inf 屏蔽未来位置。
# 禁用 F.scaled_dot_product_attention。
# ============================================================
def naive_attention(q: Tensor, k: Tensor, v: Tensor, causal: bool = True) -> Tensor:
    raise NotImplementedError
