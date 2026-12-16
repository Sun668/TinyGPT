
import torch

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from qkv_projection import QKVProjection
from scaled_dot_product_attention import ScaledDotProductAttention


torch.manual_seed(42)

vocab_size = 6
d_model = 4
n_heads = 2

d_k = d_model // n_heads
d_v = d_k

# 初始化模块
embedding = InputEmbedding(
    vocab_size, d_model
)

position = PositionalEncoding(
    d_model, max_len=100
)

projection = QKVProjection(
    d_model, d_k, d_v
)

attention = ScaledDotProductAttention()

# 输入 Token IDs
token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

# 1. Embedding
x_emb = embedding(token_ids)

# 2. Positional Encoding
x = position(x_emb)

# 3. QKV Projection
Q, K, V = projection(x)

# 4. Scaled Dot-Product Attention
output, weights = attention(Q, K, V)

print("Token IDs:", token_ids.shape)
print("Embedding:", x_emb.shape)
print("Embedding + PE:", x.shape)

print("Q:", Q.shape)
print("K:", K.shape)
print("V:", V.shape)

print("Attention Weights:", weights.shape)
print("Attention Output:", output.shape)

print("\nAttention Weights:\n", weights)
print("\nAttention Output:\n", output)

# 验证完整链路的反向传播
loss = output.square().sum()

loss.backward()

assert embedding.weight.grad is not None

assert projection.Wq.grad is not None
assert projection.Wk.grad is not None
assert projection.Wv.grad is not None

assert position.pe.grad is None

print("\n完整 Attention 链路测试通过")
