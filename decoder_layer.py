
import torch
import torch.nn as nn

from typing import Optional

from multi_head_attention import MultiHeadAttention
from attention_mask import create_causal_mask
from add_norm import AddNorm
from feed_forward import FeedForward


class DecoderLayer(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()

        # 1. Masked Self-Attention
        self.self_attention = MultiHeadAttention(
            d_model,
            n_heads
        )

        self.add_norm1 = AddNorm(
            d_model,
            dropout=dropout
        )

        # 2. Cross-Attention
        self.cross_attention = MultiHeadAttention(
            d_model,
            n_heads
        )

        self.add_norm2 = AddNorm(
            d_model,
            dropout=dropout
        )

        # 3. Feed-Forward Network
        self.ffn = FeedForward(
            d_model,
            d_ff
        )

        self.add_norm3 = AddNorm(
            d_model,
            dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        # 1. 创建因果掩码
        causal_mask = create_causal_mask(
            x.shape[1],
            device=x.device
        )

        # 如果提供了额外的目标序列 Mask，
        # 将其与因果掩码组合
        if tgt_mask is not None:

            if tgt_mask.dtype != torch.bool:
                raise ValueError("Mask 必须是布尔 Tensor")

            causal_mask = causal_mask & tgt_mask.to(
                device=x.device
            )

        # 2. Masked Self-Attention
        self_output, _ = self.self_attention(
            x,
            mask=causal_mask
        )

        x = self.add_norm1(
            x,
            self_output
        )

        # 3. Cross-Attention
        cross_output, _ = self.cross_attention(
            x,
            mask=src_mask,
            memory=memory
        )

        x = self.add_norm2(
            x,
            cross_output
        )

        # 4. Feed-Forward Network
        ffn_output = self.ffn(x)

        x = self.add_norm3(
            x,
            ffn_output
        )

        return x
