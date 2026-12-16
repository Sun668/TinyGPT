
import torch
import torch.nn as nn

from typing import Optional

from multi_head_attention import MultiHeadAttention
from add_norm import AddNorm
from feed_forward import FeedForward


class EncoderLayer(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model,
            n_heads
        )

        self.add_norm1 = AddNorm(
            d_model,
            dropout=dropout
        )

        self.ffn = FeedForward(
            d_model,
            d_ff
        )

        self.add_norm2 = AddNorm(
            d_model,
            dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        # 1. Self-Attention
        attention_output, _ = self.self_attention(
            x,
            mask=src_mask
        )

        # 2. Add & Norm
        x = self.add_norm1(
            x,
            attention_output
        )

        # 3. Feed-Forward
        ffn_output = self.ffn(x)

        # 4. Add & Norm
        x = self.add_norm2(
            x,
            ffn_output
        )

        return x
