
import math
import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Q: [B, T_q, d_k]
        # K: [B, T_k, d_k]
        # V: [B, T_k, d_v]

        # 检查输入维度
        if Q.ndim != 3 or K.ndim != 3 or V.ndim != 3:
            raise ValueError("Q、K、V 必须是三维 Tensor")

        if Q.shape[0] != K.shape[0] or K.shape[0] != V.shape[0]:
            raise ValueError("Batch Size 不一致")

        if Q.shape[-1] != K.shape[-1]:
            raise ValueError("Q 和 K 的特征维度必须相同")

        if K.shape[1] != V.shape[1]:
            raise ValueError("K 和 V 的序列长度必须相同")

        d_k = Q.shape[-1]

        if d_k == 0 or K.shape[1] == 0:
            raise ValueError("Key 维度和序列长度不能为空")

        # 1. 计算 Attention Score
        # [B, T_q, d_k] @ [B, d_k, T_k]
        # -> [B, T_q, T_k]
        scores = Q @ K.transpose(-2, -1)

        # 2. Scale
        scaled_scores = scores / math.sqrt(d_k)

        # 3. Softmax
        # 沿 Key 维度进行归一化
        weights = torch.softmax(
            scaled_scores,
            dim=-1
        )

        # 4. 聚合 Value
        # [B, T_q, T_k] @ [B, T_k, d_v]
        # -> [B, T_q, d_v]
        output = weights @ V

        return output, weights


if __name__ == "__main__":

    import torch.nn.functional as F

    torch.manual_seed(42)

    attention = ScaledDotProductAttention()

    Q = torch.randn(
        2, 3, 2, requires_grad=True
    )

    K = torch.randn(
        2, 3, 2, requires_grad=True
    )

    V = torch.randn(
        2, 3, 4, requires_grad=True
    )

    output, weights = attention(Q, K, V)

    # 测试 1：输出形状
    assert output.shape == (2, 3, 4)

    # 测试 2：权重形状
    assert weights.shape == (2, 3, 3)

    # 测试 3：每行权重之和为 1
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(2, 3)
    )

    # 测试 4：与 PyTorch 官方实现对比
    expected = F.scaled_dot_product_attention(
        Q.unsqueeze(1),
        K.unsqueeze(1),
        V.unsqueeze(1)
    ).squeeze(1)

    assert torch.allclose(
        output, expected, atol=1e-6
    )

    # 测试 5：不同 Batch 独立计算
    single_output, _ = attention(
        Q[:1], K[:1], V[:1]
    )

    assert torch.allclose(
        output[0], single_output[0]
    )

    # 测试 6：反向传播
    loss = output.square().sum()
    loss.backward()

    for tensor in (Q, K, V):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()

    # 测试 7：没有独立可训练参数
    assert len(list(attention.parameters())) == 0

    print("Q:", Q.shape)
    print("K:", K.shape)
    print("V:", V.shape)
    print("Weights:", weights.shape)
    print("Output:", output.shape)

    print("所有测试通过")
