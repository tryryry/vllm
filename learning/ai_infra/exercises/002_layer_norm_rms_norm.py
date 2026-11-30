# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from torch import Tensor


# ============================================================
# 题 2：LayerNorm 与 RMSNorm
#   x: [..., D]，weight 和非空 bias: [D]
#   返回与 x 同形状的张量。
#   LayerNorm: (x - mean) / sqrt(var + eps) * weight + bias。
#   RMSNorm: x / sqrt(mean(x**2) + eps) * weight。
# 要求：沿最后一维归约，方差除以 D，bias=None 时省略偏置。
# 禁用 F.layer_norm、F.rms_norm 和 torch.nn.LayerNorm。
# ============================================================
def layer_norm(
    x: Tensor, weight: Tensor, bias: Tensor | None, eps: float = 1e-6
) -> Tensor:
    raise NotImplementedError


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    raise NotImplementedError
