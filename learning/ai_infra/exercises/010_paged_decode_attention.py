# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from torch import Tensor


# ============================================================
# 题 10：分页 KV Cache 上的 Decode Attention
#   q: [B, H, D]，k_pool、v_pool: [num_pages, page_size, H, D]
#   page_table: INT64 [B, max_pages]，保存各序列的页号
#   seq_lens: INT64 [B]，每条序列的真实长度不超过 max_pages * page_size
#   返回 [B, H, D]。
# 要求：忽略页表中超出实际页数的脏数据，批量 gather 或索引取页，
#       再按真实长度屏蔽 padding。禁止沿 B 或 H 写 Python 循环。
# ============================================================
def paged_decode_attention(
    q: Tensor,
    k_pool: Tensor,
    v_pool: Tensor,
    page_table: Tensor,
    seq_lens: Tensor,
    page_size: int,
) -> Tensor:
    raise NotImplementedError
