
import torch
import torch.nn as nn

from typing import Optional

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from decoder_layer import DecoderLayer


class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int = 6,
        max_len: int = 5000,
        dropout: float = 0.1
    ):
        super().__init__()

        if n_layers <= 0:
            raise ValueError("Decoder 层数必须大于 0")

        self.d_model = d_model
        self.n_layers = n_layers

        # 1. Target Embedding
        self.embedding = InputEmbedding(
            vocab_size,
            d_model
        )

        # 2. Positional Encoding
        self.position = PositionalEncoding(
            d_model,
            max_len
        )

        # 3. Embedding Dropout
        self.dropout = nn.Dropout(dropout)

        # 4. Decoder Stack
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])

    def forward(
        self,
        token_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        if token_ids.ndim != 2:
            raise ValueError("Token IDs 必须是二维 Tensor")

        if memory.ndim != 3:
            raise ValueError("Memory 必须是三维 Tensor")

        if token_ids.shape[0] != memory.shape[0]:
            raise ValueError("Batch Size 不一致")

        if memory.shape[-1] != self.d_model:
            raise ValueError("Memory 隐藏维度不匹配")

        # 1. Embedding
        x = self.embedding(token_ids)

        # 2. Positional Encoding
        x = self.position(x)

        # 3. Dropout
        x = self.dropout(x)

        # 4. 依次通过 Decoder Layer
        for layer in self.layers:

            x = layer(
                x,
                memory=memory,
                tgt_mask=tgt_mask,
                src_mask=src_mask
            )

        # 5. 返回 Decoder Hidden States
        return x
