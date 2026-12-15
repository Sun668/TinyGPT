
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):

    # 显式声明 Buffer 的类型
    pe: torch.Tensor

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000
    ):
        super().__init__()

        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError("d_model 必须是正偶数")

        if max_len <= 0:
            raise ValueError("max_len 必须大于 0")

        # 1. 生成位置索引
        # [max_len, 1]
        position = torch.arange(
            max_len,
            dtype=torch.float32
        ).unsqueeze(1)

        # 2. 生成偶数维度索引
        # [d_model / 2]
        dimension = torch.arange(
            0,
            d_model,
            2,
            dtype=torch.float32
        )

        # 3. 计算角频率
        div_term = 10000 ** (
            -dimension / d_model
        )

        # 4. 广播计算角度
        # [max_len, d_model / 2]
        angles = position * div_term

        # 5. 创建位置编码矩阵
        pe = torch.zeros(
            max_len,
            d_model
        )

        # 6. 偶数列填充 Sin
        pe[:, 0::2] = torch.sin(angles)

        # 7. 奇数列填充 Cos
        pe[:, 1::2] = torch.cos(angles)

        # 8. 增加 Batch 维度
        # [1, max_len, d_model]
        pe = pe.unsqueeze(0)

        # 9. 注册固定位置编码
        self.register_buffer("pe", pe)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        # x: [B, T, d_model]

        if x.ndim != 3:
            raise ValueError("输入必须是三维 Tensor")

        if x.shape[-1] != self.pe.shape[-1]:
            raise ValueError("隐藏维度不匹配")

        if x.shape[1] > self.pe.shape[1]:
            raise ValueError("序列长度超过 max_len")

        # 获取实际序列长度 T
        seq_len = x.shape[1]

        # 截取前 T 个位置的编码
        # [1, T, d_model]
        position = self.pe[:, :seq_len, :]

        # 保持数据类型一致
        position = position.to(dtype=x.dtype)

        # 广播相加
        # [B, T, d_model]
        return x + position


if __name__ == "__main__":

    encoder = PositionalEncoding(
        d_model=4,
        max_len=10
    )

    x = torch.zeros(2, 3, 4)

    output = encoder(x)

    print("输入形状:", x.shape)
    print("PE 形状:", encoder.pe.shape)
    print("输出形状:", output.shape)
    print("输出:\n", output)

    assert output.shape == (2, 3, 4)
    assert torch.allclose(output, encoder.pe[:, :3, :])
    assert len(list(encoder.parameters())) == 0
    assert "pe" in encoder.state_dict()

    print("所有测试通过")
