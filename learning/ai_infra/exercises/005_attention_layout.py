# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 5：注意力布局变换
#   bshd_to_bhsd: [B, S, H, D] -> [B, H, S, D]
#       返回共享 storage 的 view，禁用 contiguous()。
#   flatten_heads: [B, H, S, D] -> [B, S, H * D]
#       先换轴再合并，输出须连续。
# 思考题：在注释中解释为什么换轴后通常不能直接用 view() 合并 H 和 D。
# ============================================================
def bshd_to_bhsd(x: Tensor) -> Tensor:
    raise NotImplementedError


def flatten_heads(x: Tensor) -> Tensor:
    raise NotImplementedError
