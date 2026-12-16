
import math

import torch
import torch.nn as nn

from typing import Optional

from qkv_projection import QKVProjection
from scaled_dot_product_attention import (
    ScaledDotProductAttention
)


# ==========================================
# 循环版本：用于理解多头注意力原理
# ==========================================

class MultiHeadAttentionLoop(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int
    ):
        super().__init__()

        if (
            d_model <= 0
            or n_heads <= 0
            or d_model % n_heads != 0
        ):
            raise ValueError("隐藏维度与头数不合法")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = self.d_k

        self.projections = nn.ModuleList([
            QKVProjection(
                d_model,
                self.d_k,
                self.d_v
            )
            for _ in range(n_heads)
        ])

        self.attention = ScaledDotProductAttention()

        self.Wo = nn.Linear(
            d_model,
            d_model,
            bias=False
        )

        nn.init.xavier_uniform_(self.Wo.weight)

    def forward(self, x: torch.Tensor):

        head_outputs = []
        head_weights = []

        for projection in self.projections:

            Q, K, V = projection(x)

            output, weights = self.attention(
                Q, K, V
            )

            head_outputs.append(output)
            head_weights.append(weights)

        concat = torch.cat(
            head_outputs,
            dim=-1
        )

        output = self.Wo(concat)

        weights = torch.stack(
            head_weights,
            dim=1
        )

        return output, weights


# ==========================================
# 向量化版本：后续 Transformer 正式使用
# ==========================================


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int
    ):
        super().__init__()

        if (
            d_model <= 0
            or n_heads <= 0
            or d_model % n_heads != 0
        ):
            raise ValueError("隐藏维度与头数不合法")

        self.d_model = d_model
        self.n_heads = n_heads

        self.d_k = d_model // n_heads
        self.d_v = self.d_k

        self.Wq = nn.Linear(
            d_model, d_model, bias=False
        )

        self.Wk = nn.Linear(
            d_model, d_model, bias=False
        )

        self.Wv = nn.Linear(
            d_model, d_model, bias=False
        )

        self.Wo = nn.Linear(
            d_model, d_model, bias=False
        )

        for layer in (
            self.Wq,
            self.Wk,
            self.Wv,
            self.Wo
        ):
            nn.init.xavier_uniform_(layer.weight)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        memory: Optional[torch.Tensor] = None
    ):

        # =====================================
        # 1. 确定 Attention 类型
        # =====================================

        if memory is None:
            memory = x

        # =====================================
        # 2. 检查输入形状
        # =====================================

        if x.ndim != 3 or memory.ndim != 3:
            raise ValueError("输入必须是三维 Tensor")

        if (
            x.shape[-1] != self.d_model
            or memory.shape[-1] != self.d_model
        ):
            raise ValueError("隐藏维度不匹配")

        if x.shape[0] != memory.shape[0]:
            raise ValueError("Batch Size 不一致")

        B, T_q, D = x.shape

        T_k = memory.shape[1]

        if T_q == 0 or T_k == 0:
            raise ValueError("序列不能为空")

        H = self.n_heads
        d_k = self.d_k
        d_v = self.d_v

        # =====================================
        # 3. QKV Projection
        # =====================================

        Q = self.Wq(x)
        K = self.Wk(memory)
        V = self.Wv(memory)

        # =====================================
        # 4. Split Heads
        # =====================================

        Q = Q.reshape(
            B, T_q, H, d_k
        ).transpose(1, 2)

        K = K.reshape(
            B, T_k, H, d_k
        ).transpose(1, 2)

        V = V.reshape(
            B, T_k, H, d_v
        ).transpose(1, 2)

        # =====================================
        # 5. Attention Score
        # [B, H, T_q, T_k]
        # =====================================

        scores = Q @ K.transpose(-2, -1)

        scores = scores / math.sqrt(d_k)

        # =====================================
        # 6. Mask
        # =====================================

        if mask is not None:

            if mask.dtype != torch.bool:
                raise ValueError("Mask 必须是布尔 Tensor")

            mask = mask.to(device=scores.device)

            mask = torch.broadcast_to(
                mask,
                scores.shape
            )

            if not mask.any(dim=-1).all():
                raise ValueError(
                    "每个 Query 至少需要一个可见 Key"
                )

            scores = scores.masked_fill(
                ~mask,
                float("-inf")
            )

        # =====================================
        # 7. Softmax
        # =====================================

        weights = torch.softmax(
            scores,
            dim=-1
        )

        # =====================================
        # 8. Value Aggregation
        # [B, H, T_q, d_v]
        # =====================================

        heads = weights @ V

        # =====================================
        # 9. Concat
        # [B, T_q, H * d_v]
        # =====================================

        concat = heads.transpose(
            1, 2
        ).reshape(B, T_q, H * d_v)

        # =====================================
        # 10. Output Projection
        # [B, T_q, d_model]
        # =====================================

        output = self.Wo(concat)

        return output, weights

# ==========================================
# 独立测试
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    x = torch.randn(
        2, 3, 4,
        requires_grad=True
    )

    for model_class in (
        MultiHeadAttentionLoop,
        MultiHeadAttention
    ):

        model = model_class(
            d_model=4,
            n_heads=2
        )

        output, weights = model(x)

        assert output.shape == (2, 3, 4)
        assert weights.shape == (2, 2, 3, 3)

        num_params = sum(
            p.numel()
            for p in model.parameters()
        )

        assert num_params == 64

        loss = output.square().sum()
        loss.backward()

        for param in model.parameters():
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()

        print("模型:", model_class.__name__)
        print("输出:", output.shape)
        print("注意力权重:", weights.shape)
        print("参数量:", num_params)
        print("测试通过\n")
