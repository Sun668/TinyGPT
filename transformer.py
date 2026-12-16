
import torch
import torch.nn as nn

from typing import Optional

from encoder import Encoder
from decoder import Decoder
from output_projection import OutputProjection


class Transformer(nn.Module):

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        n_layers: int = 6,
        max_len: int = 5000,
        dropout: float = 0.1,
        src_pad_id: int = 0,
        tgt_pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        tie_weights: bool = True
    ):
        super().__init__()

        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.max_len = max_len

        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        if not 0 <= src_pad_id < src_vocab_size:
            raise ValueError("src_pad_id 不合法")

        if not all(
            0 <= i < tgt_vocab_size
            for i in (tgt_pad_id, bos_id, eos_id)
        ):
            raise ValueError("目标特殊 Token ID 不合法")

        if len({tgt_pad_id, bos_id, eos_id}) != 3:
            raise ValueError("目标特殊 Token ID 必须不同")

        # =====================================
        # 1. Encoder
        # =====================================

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
            max_len=max_len,
            dropout=dropout
        )

        # =====================================
        # 2. Decoder
        # =====================================

        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
            max_len=max_len,
            dropout=dropout
        )

        # =====================================
        # 3. Output Projection
        # =====================================

        self.output_projection = OutputProjection(
            d_model=d_model,
            vocab_size=tgt_vocab_size
        )

        # =====================================
        # 4. Weight Tying
        # =====================================

        if tie_weights:

            self.output_projection.linear.weight = (
                self.decoder.embedding.weight
            )

    # =========================================
    # 创建 Padding Mask
    # =========================================

    def create_padding_mask(
        self,
        token_ids: torch.Tensor,
        pad_id: int
    ) -> torch.Tensor:

        if token_ids.ndim != 2:
            raise ValueError("Token IDs 必须是二维 Tensor")

        if token_ids.shape[1] == 0:
            raise ValueError("序列不能为空")

        mask = token_ids != pad_id

        if not mask.any(dim=-1).all():
            raise ValueError("序列不能全部为 PAD")

        return mask.unsqueeze(1).unsqueeze(2)

    # =========================================
    # Encoder
    # =========================================

    def encode(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        if src_mask is None:

            src_mask = self.create_padding_mask(
                src_ids,
                self.src_pad_id
            )

        memory = self.encoder(
            src_ids,
            src_mask=src_mask
        )

        return memory

    # =========================================
    # Decoder + Output Projection
    # =========================================

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        tgt_mask = self.create_padding_mask(
            tgt_ids,
            self.tgt_pad_id
        )

        if not (tgt_ids[:, 0] == self.bos_id).all():
            raise ValueError("目标序列必须以 BOS 开始")

        hidden_states = self.decoder(
            tgt_ids,
            memory=memory,
            tgt_mask=tgt_mask,
            src_mask=src_mask
        )

        logits = self.output_projection(
            hidden_states
        )

        return logits

    # =========================================
    # 完整前向传播
    # =========================================

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor
    ) -> torch.Tensor:

        src_mask = self.create_padding_mask(
            src_ids,
            self.src_pad_id
        )

        memory = self.encode(
            src_ids,
            src_mask=src_mask
        )

        logits = self.decode(
            tgt_ids,
            memory=memory,
            src_mask=src_mask
        )

        return logits

    # =========================================
    # 自回归生成
    # =========================================

    @torch.no_grad()
    def generate(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 20
    ) -> torch.Tensor:

        if max_new_tokens < 0:
            raise ValueError("生成长度不能为负数")

        if max_new_tokens + 1 > self.max_len:
            raise ValueError("生成长度超过位置编码范围")

        # 保存调用前的训练状态
        was_training = self.training

        self.eval()

        try:

            # 1. 创建源序列 Mask
            src_mask = self.create_padding_mask(
                src_ids,
                self.src_pad_id
            )

            # 2. Encoder 只执行一次
            memory = self.encode(
                src_ids,
                src_mask=src_mask
            )

            B = src_ids.shape[0]

            # 3. 所有目标序列从 BOS 开始
            generated = torch.full(
                (B, 1),
                self.bos_id,
                dtype=torch.long,
                device=src_ids.device
            )

            # 4. 记录每个样本是否已经结束
            finished = torch.zeros(
                B,
                dtype=torch.bool,
                device=src_ids.device
            )

            # 5. 自回归生成
            for _ in range(max_new_tokens):

                logits = self.decode(
                    generated,
                    memory=memory,
                    src_mask=src_mask
                )

                # 取最后一个位置的 Logits
                next_logits = logits[:, -1, :].clone()

                # 禁止未结束的序列生成 PAD 和 BOS
                next_logits[:, self.tgt_pad_id] = float("-inf")
                next_logits[:, self.bos_id] = float("-inf")

                # 贪心解码
                next_token = next_logits.argmax(
                    dim=-1
                )

                # 已结束的样本只补 PAD
                next_token = torch.where(
                    finished,
                    torch.full_like(
                        next_token,
                        self.tgt_pad_id
                    ),
                    next_token
                )

                # 拼接新生成的 Token
                generated = torch.cat(
                    [
                        generated,
                        next_token.unsqueeze(1)
                    ],
                    dim=1
                )

                # 更新结束状态
                finished = finished | (
                    next_token == self.eos_id
                )

                # 所有样本结束，提前停止
                if finished.all():
                    break

            return generated

        finally:

            # 恢复调用前的训练状态
            self.train(was_training)
