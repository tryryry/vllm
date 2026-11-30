# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 1：数值稳定 Softmax
#   x: 任意形状，dim: 归约维度
#   返回与 x 同形状、同 dtype 的概率张量。
# 要求：x 包含 1e4 量级的值时不能产生 inf 或 nan。全 -inf 的归约切片不用考虑。
# 禁用 torch.softmax、F.softmax 和 logsumexp。
# ============================================================
def stable_softmax(x: Tensor, dim: int) -> Tensor:
    raise NotImplementedError
