
import torch

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from multi_head_attention import MultiHeadAttention
from add_norm import AddNorm


torch.manual_seed(42)

vocab_size = 6
d_model = 4
n_heads = 2

embedding = InputEmbedding(
    vocab_size,
    d_model
)

position = PositionalEncoding(
    d_model,
    max_len=100
)

attention = MultiHeadAttention(
    d_model,
    n_heads
)

add_norm = AddNorm(
    d_model,
    dropout=0.0
)

token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

# 1. Input Embedding
x_emb = embedding(token_ids)

# 2. Positional Encoding
x = position(x_emb)

# 3. Multi-Head Attention
attention_output, weights = attention(x)

# 4. Add & Norm
output = add_norm(
    x,
    attention_output
)

print("Embedding:", x_emb.shape)
print("Embedding + PE:", x.shape)
print("Attention Output:", attention_output.shape)
print("Add & Norm Output:", output.shape)

print("最终输出:\n", output)

# 人为构造教学训练目标
target = torch.randn_like(output)

loss = (output - target).square().mean()

loss.backward()

# 验证梯度贯穿所有可训练组件
assert embedding.weight.grad is not None

for param in attention.parameters():
    assert param.grad is not None

for param in add_norm.parameters():
    assert param.grad is not None

assert position.pe.grad is None

print("完整链路梯度测试通过")
