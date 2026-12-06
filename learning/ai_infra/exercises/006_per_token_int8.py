# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from torch import Tensor


# ============================================================
# 题 6：Per-token 对称 INT8 量化与反量化
#   x: 浮点 [T, D]
#   量化：scale = amax(abs(x), dim=-1) / 127，q = round(x / scale)，
#         将 q 限制在 [-127, 127]，返回 INT8 q[T, D] 和 FP32 scale[T]。
#   反量化：q.float() * scale[:, None]，返回 FP32 [T, D]。
# 要求：全零行不能产生 nan，每行往返最大绝对误差不超过 scale / 2 * 1.001。
# ============================================================
def quantize_per_token_int8(x: Tensor) -> tuple[Tensor, Tensor]:
    x = x.to(torch.float32)
    x_max = torch.amax(abs(x), dim=-1, keepdim=True)  # [T, 1]
    scale = x_max / 127
    scale = torch.where(scale != 0, scale, 1)
    out = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return out, scale.squeeze(-1)


def dequantize_per_token_int8(q: Tensor, scale: Tensor) -> Tensor:
    return q.to(torch.float32) * scale[:, None]


def test_quantize_returns_int8_q_and_fp32_scale() -> None:
    x = torch.randn(3, 5, dtype=torch.float16)
    q, scale = quantize_per_token_int8(x)

    assert q.dtype == torch.int8 and q.shape == (3, 5)
    assert scale.dtype == torch.float32 and scale.shape == (3,)
    assert dequantize_per_token_int8(q, scale).dtype == torch.float32


def test_zero_row_has_no_nan() -> None:
    x = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.54, 0.3]])
    q, scale = quantize_per_token_int8(x)
    deq = dequantize_per_token_int8(q, scale)

    assert not torch.isnan(scale).any() and not torch.isnan(deq).any()
    assert torch.equal(q[0], torch.zeros(3, dtype=torch.int8))
    assert torch.equal(deq[0], torch.zeros(3))
    assert q[1, 1].item() == -127


def test_roundtrip_matches_reference_within_error_bound() -> None:
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        x = (torch.randn(16, 257) * torch.rand(16, 1) * 10).to(dtype)
        q, scale = quantize_per_token_int8(x)

        x64 = x.double()
        ref_scale = x64.abs().amax(dim=-1) / 127
        ref_q = (x64 / ref_scale[:, None]).round().clamp(-127, 127)
        torch.testing.assert_close(scale, ref_scale.float(), msg=str(dtype))
        assert (q.double() - ref_q).abs().max() <= 1, dtype
        assert q.abs().amax(dim=-1).eq(127).all(), dtype

        err = (x.float() - dequantize_per_token_int8(q, scale)).abs().amax(dim=-1)
        assert (err <= scale / 2 * 1.001).all(), dtype


if __name__ == "__main__":
    test_quantize_returns_int8_q_and_fp32_scale()
    test_zero_row_has_no_nan()
    test_roundtrip_matches_reference_within_error_bound()
