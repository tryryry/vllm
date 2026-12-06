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
# 换轴只改变stride，不移动数据
# 所以无法满足 stride[前一个元素H] = stride[后一个元素D] * size[后一个元素D]
# ============================================================
def bshd_to_bhsd(x: Tensor) -> Tensor:
    x = x.transpose(1, 2)
    return x


def flatten_heads(x: Tensor) -> Tensor:
    B, H, S, D = x.shape
    x = x.transpose(1, 2)
    x = x.contiguous()
    x = x.reshape(B, S, H * D)
    return x
