
import torch
import torch.nn as nn


class QKVProjection(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_k: int,
        d_v: int
    ):
        super().__init__()

        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v

        # Query 权重矩阵
        # [d_model, d_k]
        self.Wq = nn.Parameter(
            torch.empty(d_model, d_k)
        )

        # Key 权重矩阵
        # [d_model, d_k]
        self.Wk = nn.Parameter(
            torch.empty(d_model, d_k)
        )

        # Value 权重矩阵
        # [d_model, d_v]
        self.Wv = nn.Parameter(
            torch.empty(d_model, d_v)
        )

        # Xavier 初始化
        nn.init.xavier_uniform_(self.Wq)
        nn.init.xavier_uniform_(self.Wk)
        nn.init.xavier_uniform_(self.Wv)

    def forward(
        self,
        x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        # 检查输入形状
        # [B, T, d_model]
        if x.ndim != 3:
            raise ValueError("输入必须是三维 Tensor")

        if x.shape[-1] != self.d_model:
            raise ValueError("输入隐藏维度不匹配")

        # Query: [B, T, d_k]
        Q = x @ self.Wq

        # Key: [B, T, d_k]
        K = x @ self.Wk

        # Value: [B, T, d_v]
        V = x @ self.Wv

        return Q, K, V

if __name__ == "__main__":

    torch.manual_seed(42)

    projection = QKVProjection(
        d_model=4,
        d_k=2,
        d_v=2
    )

    x = torch.randn(2, 3, 4)

    Q, K, V = projection(x)

    print("X:", x.shape)
    print("Wq:", projection.Wq.shape)
    print("Wk:", projection.Wk.shape)
    print("Wv:", projection.Wv.shape)

    print("Q:", Q.shape)
    print("K:", K.shape)
    print("V:", V.shape)

    # 统计参数量
    num_params = sum(
        p.numel()
        for p in projection.parameters()
    )

    print("参数量:", num_params)

    assert Q.shape == (2, 3, 2)
    assert K.shape == (2, 3, 2)
    assert V.shape == (2, 3, 2)

    assert num_params == 24

    print("所有形状测试通过")

        # 保存前向传播前的权重
    original_Wq = projection.Wq.detach().clone()
    original_Wk = projection.Wk.detach().clone()
    original_Wv = projection.Wv.detach().clone()

    # 人为构造一个教学用 Loss
    loss = (
        Q.square().sum()
        + K.square().sum()
        + V.square().sum()
    )

    # 反向传播
    loss.backward()

    print("Wq.grad:\n", projection.Wq.grad)
    print("Wk.grad:\n", projection.Wk.grad)
    print("Wv.grad:\n", projection.Wv.grad)

    # 验证梯度存在
    assert projection.Wq.grad is not None
    assert projection.Wk.grad is not None
    assert projection.Wv.grad is not None

    # backward 不应该修改权重数值
    assert torch.equal(projection.Wq, original_Wq)
    assert torch.equal(projection.Wk, original_Wk)
    assert torch.equal(projection.Wv, original_Wv)

    print("梯度测试通过")

    linear_q = nn.Linear(
        4, 2, bias=False
    )

    with torch.no_grad():
        linear_q.weight.copy_(
            projection.Wq.T
        )

    Q_custom = x @ projection.Wq
    Q_linear = linear_q(x)

    assert torch.allclose(
        Q_custom,
        Q_linear
    )

    print("自定义投影与 Linear 计算一致")