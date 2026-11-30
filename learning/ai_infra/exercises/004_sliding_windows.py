# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 4：零拷贝滑动窗口
#   x: 长度 N 的一维张量，window 和 stride: 正整数
#   返回 [num_windows, window]，num_windows = (N - window) // stride + 1。
# 要求：用 as_strided 或手工构造 stride。输出须与 x 共享 storage，全程不得拷贝。
# 判分比较 untyped_storage().data_ptr()。禁用 Tensor.unfold 和 F.unfold。
# ============================================================
def sliding_windows(x: Tensor, window: int, stride: int) -> Tensor:
    raise NotImplementedError
