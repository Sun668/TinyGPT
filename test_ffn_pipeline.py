
import torch

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from multi_head_attention import MultiHeadAttention
from add_norm import AddNorm
from feed_forward import FeedForward


torch.manual_seed(42)

vocab_size = 6
d_model = 4
n_heads = 2
d_ff = 16

# 初始化各个组件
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

# Attention 后面的 Add & Norm
add_norm1 = AddNorm(
    d_model,
    dropout=0.0
)

ffn = FeedForward(
    d_model,
    d_ff
)

# FFN 后面的 Add & Norm
add_norm2 = AddNorm(
    d_model,
    dropout=0.0
)

token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

# 1. Embedding
x = embedding(token_ids)

print("Embedding:", x.shape)

# 2. Positional Encoding
x = position(x)

print("Embedding + PE:", x.shape)

# 3. Multi-Head Attention
attention_output, weights = attention(x)

print("Attention Output:", attention_output.shape)

# 4. 第一次 Add & Norm
x = add_norm1(x, attention_output)

print("Add & Norm 1:", x.shape)

# 5. Feed-Forward Network
ffn_output = ffn(x)

print("FFN Output:", ffn_output.shape)

# 6. 第二次 Add & Norm
output = add_norm2(x, ffn_output)

print("Add & Norm 2:", output.shape)

# 人为构造训练目标
target = torch.randn_like(output)

loss = (output - target).square().mean()

loss.backward()

# 验证梯度贯穿整个计算链路
modules = {
    "Embedding": embedding,
    "Attention": attention,
    "AddNorm1": add_norm1,
    "FFN": ffn,
    "AddNorm2": add_norm2
}

for name, module in modules.items():

    for param in module.parameters():

        assert param.grad is not None

        assert torch.isfinite(param.grad).all()

    print(name, "梯度测试通过")

assert position.pe.grad is None

assert output.shape == (2, 3, 4)

print("完整链路测试通过")
