# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor
import torch

# ============================================================
# 题 1：数值稳定 Softmax
#   x: 任意形状，dim: 归约维度
#   返回与 x 同形状、同 dtype 的概率张量。
# 要求：x 包含 1e4 量级的值时不能产生 inf 或 nan。全 -inf 的归约切片不用考虑。
# 禁用 torch.softmax、F.softmax 和 logsumexp。
# ============================================================
def stable_softmax(x: Tensor, dim: int) -> Tensor:
   x_dtype = x.dtype
   if x_dtype == torch.float16:
       x = x.to(torch.float32)
   x_max, _ = torch.max(x, dim=dim, keepdim=True)
   x = x - x_max
   x = torch.exp(x)
   x_sum = torch.sum(x, dim=dim, keepdim=True)
   return (x / x_sum).to(x_dtype)


# ------------------------------------------------------------
# 题 1 的自测入口（实现后从仓库根目录运行）
# .venv/bin/python learning/ai_infra/exercises/001_stable_softmax.py
# ------------------------------------------------------------
def test_stable_softmax_large_logits() -> None:
    logits = torch.tensor(
        [[10000.0, 10000.0001], [-10000.0, -10000.0]], dtype=torch.float64
    )
    expected = logits.new_tensor([[0.499975, 0.500025], [0.5, 0.5]])

    torch.testing.assert_close(stable_softmax(logits, dim=1), expected)


if __name__ == "__main__":
    test_stable_softmax_large_logits()
