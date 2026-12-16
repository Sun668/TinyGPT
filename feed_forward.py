
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_ff: int
    ):
        super().__init__()

        if d_model <= 0 or d_ff <= 0:
            raise ValueError("维度必须大于 0")

        self.d_model = d_model
        self.d_ff = d_ff

        # 第一层：扩大隐藏维度
        # d_model -> d_ff
        self.linear1 = nn.Linear(
            d_model,
            d_ff
        )

        # 非线性激活函数
        self.activation = nn.ReLU()

        # 第二层：恢复隐藏维度
        # d_ff -> d_model
        self.linear2 = nn.Linear(
            d_ff,
            d_model
        )

        # 初始化权重
        nn.init.xavier_uniform_(
            self.linear1.weight
        )

        nn.init.xavier_uniform_(
            self.linear2.weight
        )

        # 初始化偏置
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        if x.ndim == 0 or x.shape[-1] != self.d_model:
            raise ValueError("输入隐藏维度不匹配")

        # [B, T, d_model]
        # -> [B, T, d_ff]
        z = self.linear1(x)

        # [B, T, d_ff]
        h = self.activation(z)

        # [B, T, d_ff]
        # -> [B, T, d_model]
        output = self.linear2(h)

        return output


if __name__ == "__main__":

    torch.manual_seed(42)

    ffn = FeedForward(
        d_model=4,
        d_ff=16
    )

    x = torch.randn(
        2, 3, 4,
        requires_grad=True
    )

    output = ffn(x)

    print("输入:", x.shape)
    print("输出:", output.shape)

    # 测试 1：输出形状
    assert output.shape == (2, 3, 4)

    # 测试 2：参数量
    num_params = sum(
        p.numel()
        for p in ffn.parameters()
    )

    assert num_params == 148

    # 测试 3：验证逐 Token 计算
    single_output = ffn(x[0, 0])

    assert torch.allclose(
        output[0, 0],
        single_output,
        atol=1e-6
    )

    # 测试 4：反向传播
    loss = output.square().mean()

    loss.backward()

    for name, param in ffn.named_parameters():

        assert param.grad is not None

        assert torch.isfinite(param.grad).all()

        print(
            name,
            "参数形状:", param.shape,
            "梯度形状:", param.grad.shape
        )

    assert x.grad is not None

    print("参数量:", num_params)
    print("所有测试通过")
