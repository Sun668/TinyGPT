
import math
import torch
import torch.nn as nn


class InputEmbedding(nn.Module):

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model

        # 初始化可训练参数，仅在创建模块时执行
        # Shape: [vocab_size, d_model]
        self.weight = nn.Parameter(
            torch.randn(vocab_size, d_model)
            / math.sqrt(d_model)
        )

    def forward(self, token_ids: torch.Tensor):

        # 根据 Token ID 查表
        # [B, T] -> [B, T, d_model]
        x = self.weight[token_ids]

        # 原始 Transformer Embedding 缩放
        x = x * math.sqrt(self.d_model)

        return x


if __name__ == "__main__":

    torch.manual_seed(42)

    embedding = InputEmbedding(
        vocab_size=6,
        d_model=4
    )

    token_ids = torch.tensor([
        [0, 1, 2],
        [0, 1, 3]
    ], dtype=torch.long)

    # 保存前向传播前的参数
    original_weight = embedding.weight.detach().clone()
    original_parameter = embedding.weight

    x = embedding(token_ids)

    print("Token IDs:\n", token_ids)
    print("Embedding 权重:\n", embedding.weight)
    print("Embedding 输出:\n", x)

    print("输入形状:", token_ids.shape)
    print("权重形状:", embedding.weight.shape)
    print("输出形状:", x.shape)
    print("参数量:", embedding.weight.numel())

    # 测试 1：输出形状正确
    assert x.shape == (2, 3, 4)

    # 测试 2：参数量正确
    assert embedding.weight.numel() == 24

    # 测试 3：相同 Token 的向量一致
    assert torch.allclose(x[0, 0], x[1, 0])
    assert torch.allclose(x[0, 1], x[1, 1])

    # 测试 4：前向传播没有修改权重
    assert torch.equal(embedding.weight, original_weight)

    # 测试 5：没有重新创建 Parameter
    assert embedding.weight is original_parameter

    # 测试 6：重复前向传播结果一致
    assert torch.allclose(x, embedding(token_ids))

    # 测试 7：缩放公式正确
    expected = original_weight[token_ids] * math.sqrt(4)
    assert torch.allclose(x, expected)

    # 测试 8：梯度可以正常传播
    loss = x.sum()
    loss.backward()

    assert embedding.weight.grad is not None

    print("所有测试通过")
