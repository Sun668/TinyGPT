
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 实验 1：创建词表和 Embedding 矩阵
# ==========================================

print("\n===== 实验 1：Embedding 矩阵 =====")

vocab = {
    "I": 0,
    "love": 1,
    "AI": 2,
    "you": 3,
    "cat": 4,
    "dog": 5
}

vocab_size = len(vocab)
d_model = 4

E = torch.tensor([
    [ 0.2,  0.1, -0.3,  0.8],  # I
    [ 0.5,  0.7,  0.1, -0.2],  # love
    [-0.1,  0.8,  0.4,  0.3],  # AI
    [ 0.3,  0.2, -0.1,  0.5],  # you
    [ 0.9, -0.2,  0.3,  0.1],  # cat
    [ 0.8, -0.1,  0.4,  0.2]   # dog
])

print("词表:", vocab)
print("Embedding Table:\n", E)
print("矩阵形状:", E.shape)
print("元素数量:", E.numel())


# ==========================================
# 实验 2：文本转换为 Token ID
# ==========================================

print("\n===== 实验 2：Token ID =====")

text = "I love AI"

tokens = text.split()

token_ids = torch.tensor(
    [vocab[token] for token in tokens],
    dtype=torch.long
)

print("原始文本:", text)
print("Tokens:", tokens)
print("Token IDs:", token_ids)


# ==========================================
# 实验 3：One-Hot Embedding
# 数学公式：X = UE
# ==========================================

print("\n===== 实验 3：One-Hot Embedding =====")

one_hot = F.one_hot(
    token_ids,
    num_classes=vocab_size
).float()

X_matmul = one_hot @ E

print("One-Hot:\n", one_hot)
print("One-Hot 形状:", one_hot.shape)

print("Embedding 输出:\n", X_matmul)
print("输出形状:", X_matmul.shape)


# ==========================================
# 实验 4：索引查表
# 数学公式：OneHot(i)E = E[i]
# ==========================================

print("\n===== 实验 4：索引查表 =====")

X_lookup = E[token_ids]

print("查表结果:\n", X_lookup)

print(
    "查表与矩阵乘法是否一致:",
    torch.allclose(X_matmul, X_lookup)
)

assert torch.allclose(X_matmul, X_lookup)


# ==========================================
# 实验 5：实现基础可训练 Embedding
# 暂时不进行 sqrt(d_model) 缩放
# ==========================================

print("\n===== 实验 5：自定义 Embedding =====")


class SimpleEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model):
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(vocab_size, d_model)
        )

    def forward(self, token_ids):
        return self.weight[token_ids]


embedding = SimpleEmbedding(
    vocab_size,
    d_model
)

# 使用固定权重，方便验证
with torch.no_grad():
    embedding.weight.copy_(E)

X = embedding(token_ids)

print("Embedding 权重:\n", embedding.weight)
print("是否需要梯度:", embedding.weight.requires_grad)
print("Embedding 输出:\n", X)
print("输出形状:", X.shape)


# ==========================================
# 实验 6：Embedding 反向传播
# 数学公式：L = sum((e - y)^2)
# ==========================================

print("\n===== 实验 6：反向传播 =====")

# love 的 Token ID 为 1
love_id = torch.tensor([1])

# 人为设置的教学目标向量
target = torch.tensor([
    [1.0, 1.0, 0.0, 0.0]
])

# 创建优化器
optimizer = torch.optim.SGD(
    embedding.parameters(),
    lr=0.1
)

# 清空梯度
optimizer.zero_grad()

# 前向传播
output = embedding(love_id)

print("更新前的 love 向量:\n", output.detach())

# 计算平方误差
loss = ((output - target) ** 2).sum()

print("Loss:", loss.item())

# 反向传播
loss.backward()

print("Embedding 梯度:\n", embedding.weight.grad)

# 更新参数
optimizer.step()

print(
    "更新后的 love 向量:\n",
    embedding.weight[1].detach()
)


# ==========================================
# 实验 7：与 PyTorch 官方 Embedding 对比
# ==========================================

print("\n===== 实验 7：官方 Embedding 对比 =====")

official_embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=d_model
)

with torch.no_grad():
    official_embedding.weight.copy_(
        embedding.weight
    )

X_custom = embedding(token_ids)
X_official = official_embedding(token_ids)

print("自定义 Embedding:\n", X_custom)
print("官方 Embedding:\n", X_official)

print(
    "两种实现是否一致:",
    torch.allclose(X_custom, X_official)
)

assert torch.allclose(X_custom, X_official)


# ==========================================
# 实验 8：原始 Transformer Embedding 缩放
# 数学公式：X = E[token_ids] * sqrt(d_model)
# ==========================================

print("\n===== 实验 8：Embedding 缩放 =====")

X_original = E[token_ids]

scale = math.sqrt(d_model)

X_scaled = X_original * scale

print("缩放系数:", scale)
print("缩放前:\n", X_original)
print("缩放后:\n", X_scaled)


# ==========================================
# 实验 9：Batch Embedding
# [B, T] -> [B, T, d_model]
# ==========================================

print("\n===== 实验 9：Batch Embedding =====")

batch_token_ids = torch.tensor([
    [0, 1, 2],  # I love AI
    [0, 1, 3]   # I love you
])

X_batch = E[batch_token_ids] * scale

print("输入 Token IDs:\n", batch_token_ids)
print("输入形状:", batch_token_ids.shape)

print("Embedding 输出:\n", X_batch)
print("输出形状:", X_batch.shape)
