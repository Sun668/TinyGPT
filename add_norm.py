
import torch
import torch.nn as nn


class LayerNorm(nn.Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5
    ):
        super().__init__()

        if d_model <= 0 or eps <= 0:
            raise ValueError("参数必须大于 0")

        self.d_model = d_model
        self.eps = eps

        # 可训练缩放参数
        # [d_model]
        self.gamma = nn.Parameter(
            torch.ones(d_model)
        )

        # 可训练偏移参数
        # [d_model]
        self.beta = nn.Parameter(
            torch.zeros(d_model)
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        if x.ndim == 0 or x.shape[-1] != self.d_model:
            raise ValueError("输入隐藏维度不匹配")

        # 1. 计算每个 Token 的均值
        mean = x.mean(
            dim=-1,
            keepdim=True
        )

        # 2. 计算每个 Token 的方差
        var = x.var(
            dim=-1,
            unbiased=False,
            keepdim=True
        )

        # 3. 标准化
        x_hat = (x - mean) / torch.sqrt(
            var + self.eps
        )

        # 4. 可训练缩放与偏移
        output = (
            self.gamma * x_hat
            + self.beta
        )

        return output


class AddNorm(nn.Module):

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        eps: float = 1e-5
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        self.norm = LayerNorm(
            d_model,
            eps
        )

    def forward(
        self,
        x: torch.Tensor,
        sublayer_output: torch.Tensor
    ) -> torch.Tensor:

        if x.shape != sublayer_output.shape:
            raise ValueError("残差相加的形状必须一致")

        # 1. 对子层输出应用 Dropout
        fx = self.dropout(sublayer_output)

        # 2. 残差连接
        residual = x + fx

        # 3. Layer Normalization
        output = self.norm(residual)

        return output


if __name__ == "__main__":

    torch.manual_seed(42)

    d_model = 4

    x = torch.randn(
        2, 3, 4,
        requires_grad=True
    )

    fx = torch.randn(
        2, 3, 4,
        requires_grad=True
    )

    # 关闭 Dropout，方便数学验证
    add_norm = AddNorm(
        d_model,
        dropout=0.0
    )

    output = add_norm(x, fx)

    # 1. 验证形状
    assert output.shape == (2, 3, 4)

    # 2. 与官方 LayerNorm 对比
    official = nn.LayerNorm(
        d_model,
        eps=1e-5
    )

    expected = official(x + fx)

    assert torch.allclose(
        output,
        expected,
        atol=1e-6
    )

    # 3. 验证参数量
    num_params = sum(
        p.numel()
        for p in add_norm.parameters()
    )

    assert num_params == 8

    # 4. 验证均值
    assert torch.allclose(
        output.mean(dim=-1),
        torch.zeros(2, 3),
        atol=1e-6
    )

    # 5. 验证方差
    assert torch.allclose(
        output.var(
            dim=-1,
            unbiased=False
        ),
        torch.ones(2, 3),
        atol=1e-3
    )

    # 6. 验证反向传播
    upstream_grad = torch.randn_like(output)

    output.backward(upstream_grad)

    assert add_norm.norm.gamma.grad is not None
    assert add_norm.norm.beta.grad is not None

    for param in add_norm.parameters():
        assert torch.isfinite(param.grad).all()

    assert x.grad is not None
    assert fx.grad is not None

    # 7. 残差相加两条路径的梯度一致
    # 此处 x 和 fx 是相互独立的输入
    assert torch.allclose(
        x.grad,
        fx.grad
    )

    # 8. 验证方差为零时不会产生 NaN
    constant = torch.ones(2, 3, 4)

    constant_output = add_norm.norm(constant)

    assert torch.isfinite(
        constant_output
    ).all()

    print("输出形状:", output.shape)
    print("参数量:", num_params)

    print(
        "Gamma 梯度:",
        add_norm.norm.gamma.grad
    )

    print(
        "Beta 梯度:",
        add_norm.norm.beta.grad
    )

    print("所有测试通过")
