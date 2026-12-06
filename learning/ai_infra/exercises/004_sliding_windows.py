# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from torch import Tensor


# ============================================================
# 题 4：零拷贝滑动窗口
#   x: 长度 N 的一维张量，window 和 stride: 正整数
#   返回 [num_windows, window]，num_windows = (N - window) // stride + 1。
# 要求：用 as_strided 或手工构造 stride。输出须与 x 共享 storage，全程不得拷贝。
# 判分比较 untyped_storage().data_ptr()。禁用 Tensor.unfold 和 F.unfold。
# out[i, j] = storage[storage_offset + i * stride[0] + j * stride[1]]
# ============================================================
def sliding_windows(x: Tensor, window: int, stride: int) -> Tensor:
    N = x.shape[0]
    num_window = (N - window) // stride + 1
    out = torch.as_strided(
        x, (num_window, window), (stride * x.stride(0), 1 * x.stride(0))
    )
    return out


def test_sliding_windows_matches_unfold_without_copy() -> None:
    base = torch.arange(20.0)
    cases = [
        ("contiguous", torch.arange(10.0), 4, 2),
        ("offset", base[3:], 4, 3),
        ("strided", base[1::2], 2, 1),
        ("strided_offset", base[2::3], 3, 2),
    ]
    for name, x, window, stride in cases:
        out = sliding_windows(x, window, stride)
        expected = x.unfold(0, window, stride)

        assert torch.equal(out, expected), name
        assert out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr(), name


if __name__ == "__main__":
    test_sliding_windows_matches_unfold_without_copy()
