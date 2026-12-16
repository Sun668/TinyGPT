import math
import torch

Q = torch.tensor([
    [4., 6.],
    [2., 2.],
    [2., 4.]
])

K = torch.tensor([
    [6., 4.],
    [2., 2.],
    [4., 2.]
])

V = torch.tensor([
    [1., 4.],
    [2., 1.],
    [0., 3.]
])

print("Q:", Q.shape)
print("K:", K.shape)
print("V:", V.shape)

# 第一步：计算 Attention Score

scores = Q @ K.T

print("Attention Score:\n", scores)
print("Score shape:", scores.shape)

# 第二步：缩放

d_k = Q.shape[-1]

scaled_scores = scores / math.sqrt(d_k)

print("d_k:", d_k)
print("缩放后的 Score:\n", scaled_scores)

# 第三步：计算注意力权重

weights = torch.softmax(
    scaled_scores,
    dim=-1
)

print("Attention Weights:\n", weights)

print("每一行的权重之和:")
print(weights.sum(dim=-1))

# 第四步：聚合 Value

output = weights @ V

print("Attention Output:\n", output)
print("Output shape:", output.shape)

Q_batch = Q.unsqueeze(0).repeat(2, 1, 1)
K_batch = K.unsqueeze(0).repeat(2, 1, 1)
V_batch = V.unsqueeze(0).repeat(2, 1, 1)

print("Q:", Q_batch.shape)
print("K:", K_batch.shape)

K_transposed = K_batch.transpose(-2, -1)

print("转置后的 K:", K_transposed.shape)

scores_batch = Q_batch @ K_transposed

weights_batch = torch.softmax(
    scores_batch / math.sqrt(d_k),
    dim=-1
)

output_batch = weights_batch @ V_batch

print("Score:", scores_batch.shape)
print("Weight:", weights_batch.shape)
print("Output:", output_batch.shape)