import torch
import torch.nn as nn

from qkv_projection import QKVProjection
from scaled_dot_product_attention import (
    ScaledDotProductAttention
)

torch.manual_seed(42)

d_model = 4
n_heads = 2
d_k = 2
d_v = 2

X = torch.tensor([
    [
        [1., 2., 3., 4.],
        [2., 1., 0., 1.],
        [0., 1., 2., 3.]
    ]
])

print("输入 X:", X.shape)

projection1 = QKVProjection(
    d_model, d_k, d_v
)

projection2 = QKVProjection(
    d_model, d_k, d_v
)

Q1, K1, V1 = projection1(X)

Q2, K2, V2 = projection2(X)

print("Head 1 Q:\n", Q1)
print("Head 2 Q:\n", Q2)

print("Head 1 Q shape:", Q1.shape)
print("Head 2 Q shape:", Q2.shape)

attention = ScaledDotProductAttention()

head1, weights1 = attention(Q1, K1, V1)

head2, weights2 = attention(Q2, K2, V2)

print("Head 1 Output:\n", head1)
print("Head 2 Output:\n", head2)

print("Head 1 shape:", head1.shape)
print("Head 2 shape:", head2.shape)

concat = torch.cat(
    [head1, head2],
    dim=-1
)

print("Concat:\n", concat)
print("Concat shape:", concat.shape)

Wo = nn.Linear(
    n_heads * d_v,
    d_model,
    bias=False
)

nn.init.xavier_uniform_(Wo.weight)

output = Wo(concat)

print("最终输出:\n", output)
print("最终输出形状:", output.shape)