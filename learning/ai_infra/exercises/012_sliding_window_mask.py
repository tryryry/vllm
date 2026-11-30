# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 12：滑动窗口与 Attention Sink
#   返回布尔 [S, S]，True 表示位置 i 可以注意到位置 j。
#   始终要求 j <= i。window > 0 时，还要求 i - j < window 或 j < num_sink。
#   window=0 时只保留 causal 条件。
# 要求：只用 arange 与广播比较，禁用 Python 循环。
# ============================================================
def sliding_window_mask(seq_len: int, window: int, num_sink: int = 0) -> Tensor:
    raise NotImplementedError
