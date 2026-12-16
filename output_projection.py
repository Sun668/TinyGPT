
import torch
import torch.nn as nn


class OutputProjection(nn.Module):

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        bias: bool = False
    ):
        super().__init__()

        if d_model <= 0 or vocab_size <= 0:
            raise ValueError("维度必须大于 0")

        self.d_model = d_model
        self.vocab_size = vocab_size

        self.linear = nn.Linear(
            d_model,
            vocab_size,
            bias=bias
        )

        nn.init.xavier_uniform_(
            self.linear.weight
        )

        if self.linear.bias is not None:

            nn.init.zeros_(
                self.linear.bias
            )

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError("输入必须是三维 Tensor")

        if x.shape[-1] != self.d_model:
            raise ValueError("隐藏维度不匹配")

        logits = self.linear(x)

        return logits
