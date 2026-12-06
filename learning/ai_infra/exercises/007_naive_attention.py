# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import torch
import torch.nn.functional as F
from torch import Tensor


# ============================================================
# 题 7：朴素 Attention
#   q、k、v: FP32 [B, H, S, D]，返回同形状。
#   分数以 1 / sqrt(D) 缩放。
# 要求：causal=True 时，位置 i 只能看 j <= i，用 -inf 屏蔽未来位置。
# 禁用 F.scaled_dot_product_attention。
# ============================================================
def naive_attention(q: Tensor, k: Tensor, v: Tensor, causal: bool = True) -> Tensor:
    B, H, S, D = q.shape
    score = q @ k.transpose(-2, -1)
    scale_score = score / math.sqrt(D)
    if causal:
        seq = torch.arange(S, device=q.device)
        seq_c = seq.unsqueeze(-1)  # i
        seq_r = seq.unsqueeze(0)  # j
        mask = seq_r <= seq_c
        scale_score = torch.where(mask, scale_score, float("-inf"))
    return torch.softmax(scale_score, -1) @ v


def test_naive_attention_matches_sdpa() -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 4) for _ in range(3))
    for causal in (True, False):
        out = naive_attention(q, k, v, causal=causal)
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        torch.testing.assert_close(out, expected, msg=f"causal={causal}")


def test_causal_first_position_only_sees_itself() -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 3, 4) for _ in range(3))
    out = naive_attention(q, k, v, causal=True)
    torch.testing.assert_close(out[..., 0, :], v[..., 0, :])


if __name__ == "__main__":
    test_naive_attention_matches_sdpa()
    test_causal_first_position_only_sees_itself()
