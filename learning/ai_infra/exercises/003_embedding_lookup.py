# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from torch import Tensor


# ============================================================
# 题 3：Embedding 查表
#   weight: [V, D]，token_ids: 任意整型形状 [...]
#   返回 [..., D]。
# 要求：padding_idx 不为 None 时，等于该 ID 的位置输出全零行。
# 禁用 F.embedding 和 nn.Embedding。
# ============================================================
def embedding_lookup(
    weight: Tensor, token_ids: Tensor, padding_idx: int | None = None
) -> Tensor:
    raise NotImplementedError
