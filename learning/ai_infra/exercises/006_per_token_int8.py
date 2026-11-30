# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
    raise NotImplementedError


def dequantize_per_token_int8(q: Tensor, scale: Tensor) -> Tensor:
    raise NotImplementedError
