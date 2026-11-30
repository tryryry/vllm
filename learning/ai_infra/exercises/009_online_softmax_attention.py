# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 9：在线 Softmax（单 query Decode）
#   q: [B, H, D]，k、v: [B, H, S, D]，返回 [B, H, D]。
# 要求：沿 S 按 block_size 显式循环，跨块只保留 m、l 和 acc。
#       不得预先计算完整的 [B, H, S] 分数张量，与朴素实现的误差须小于 1e-5。
# 提示：每次取旧最大值与新块最大值中的较大者，并据此重新缩放旧的 l 和 acc。
# ============================================================
def online_softmax_attention(
    q: Tensor, k: Tensor, v: Tensor, block_size: int
) -> Tensor:
    raise NotImplementedError
