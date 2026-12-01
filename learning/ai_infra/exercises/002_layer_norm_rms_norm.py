# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor
import torch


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
    D = x.shape[-1]
    mean = torch.sum(x, dim=-1, keepdim=True) / D
    var = torch.sum(torch.square(x - mean), dim = -1, keepdim=True) / D
    if bias is not None:
        layer_norm = (x - mean) / torch.sqrt(var + eps) * weight + bias
    else:
        layer_norm = (x - mean) / torch.sqrt(var + eps) * weight
    return layer_norm

def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    D = x.shape[-1]
    mean = torch.sum(torch.square(x), dim=-1, keepdim=True) / D
    return x / torch.sqrt(mean + eps) * weight


# ------------------------------------------------------------
# 题 2 的自测入口（实现后从仓库根目录运行）
# .venv/bin/python learning/ai_infra/exercises/002_layer_norm_rms_norm.py
# ------------------------------------------------------------
def test_layer_norm_with_and_without_bias() -> None:
    import torch.nn.functional as F

    x = torch.tensor([[1.0, 1.0, 3.0, 3.0], [4.0, 4.0, 4.0, 4.0]])
    weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    normalized_shape = (x.shape[-1],)
    eps = 1e-6

    for bias in (None, torch.tensor([0.5, -0.5, 0.5, -0.5])):
        actual = layer_norm(x, weight, bias, eps=eps)
        expected = F.layer_norm(x, normalized_shape, weight=weight, bias=bias, eps=eps)
        torch.testing.assert_close(actual, expected)


def test_rms_norm_last_dimension() -> None:
    import torch.nn.functional as F

    x = torch.tensor([[1.0, -1.0, 1.0], [4.0, 4.0, -4.0]])
    weight = torch.tensor([1.0, 2.0, 3.0])
    eps = 1e-6

    actual = rms_norm(x, weight, eps=eps)
    expected = F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    test_layer_norm_with_and_without_bias()
    test_rms_norm_last_dimension()
