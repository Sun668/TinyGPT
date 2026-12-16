
import torch

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from qkv_projection import QKVProjection


torch.manual_seed(42)

vocab_size = 6
d_model = 4
n_heads = 2

d_k = d_model // n_heads
d_v = d_k

# 初始化三个模块
embedding = InputEmbedding(
    vocab_size, d_model
)

position = PositionalEncoding(
    d_model, max_len=100
)

projection = QKVProjection(
    d_model, d_k, d_v
)

# 输入两句话
token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

# 1. Input Embedding
x_emb = embedding(token_ids)

# 2. Positional Encoding
x = position(x_emb)

# 3. QKV Projection
Q, K, V = projection(x)

print("Token IDs:", token_ids.shape)
print("Embedding:", x_emb.shape)
print("Embedding + PE:", x.shape)
print("Q:", Q.shape)
print("K:", K.shape)
print("V:", V.shape)

# 验证整个计算链路的梯度
loss = (
    Q.square().sum()
    + K.square().sum()
    + V.square().sum()
)

loss.backward()

assert embedding.weight.grad is not None

assert projection.Wq.grad is not None
assert projection.Wk.grad is not None
assert projection.Wv.grad is not None

assert position.pe.grad is None

print("完整链路梯度测试通过")
