
import torch

from encoder import Encoder
from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from multi_head_attention import MultiHeadAttention
from attention_mask import create_causal_mask
from add_norm import AddNorm


torch.manual_seed(42)

d_model = 4
n_heads = 2

# 源语言 Encoder
encoder = Encoder(
    vocab_size=10,
    d_model=d_model,
    n_heads=n_heads,
    d_ff=16,
    n_layers=2,
    max_len=100,
    dropout=0.0
)

# 目标语言 Embedding
target_embedding = InputEmbedding(
    vocab_size=8,
    d_model=d_model
)

target_position = PositionalEncoding(
    d_model,
    max_len=100
)

# Decoder 的两个独立 Attention
self_attention = MultiHeadAttention(
    d_model,
    n_heads
)

cross_attention = MultiHeadAttention(
    d_model,
    n_heads
)

add_norm1 = AddNorm(
    d_model,
    dropout=0.0
)

add_norm2 = AddNorm(
    d_model,
    dropout=0.0
)

# 源语言长度为 5
src_ids = torch.tensor([
    [0, 1, 2, 3, 4],
    [1, 2, 3, 4, 5]
], dtype=torch.long)

# 目标语言长度为 3
tgt_ids = torch.tensor([
    [0, 1, 2],
    [0, 2, 3]
], dtype=torch.long)

# =====================================
# 1. Encoder
# =====================================

memory = encoder(src_ids)

print("Encoder Memory:", memory.shape)

# =====================================
# 2. Decoder Embedding
# =====================================

x = target_embedding(tgt_ids)

x = target_position(x)

print("Decoder Input:", x.shape)

# =====================================
# 3. Masked Self-Attention
# =====================================

causal_mask = create_causal_mask(
    x.shape[1],
    device=x.device
)

self_output, self_weights = self_attention(
    x,
    mask=causal_mask
)

x = add_norm1(x, self_output)

print("Self-Attention:", x.shape)

# =====================================
# 4. Cross-Attention
# =====================================

cross_output, cross_weights = cross_attention(
    x,
    memory=memory
)

x = add_norm2(x, cross_output)

print("Cross-Attention:", x.shape)

print("Self Weights:", self_weights.shape)
print("Cross Weights:", cross_weights.shape)

# =====================================
# 5. 验证端到端梯度
# =====================================

target = torch.randn_like(x)

loss = (x - target).square().mean()

loss.backward()

modules = {
    "Encoder": encoder,
    "Target Embedding": target_embedding,
    "Self-Attention": self_attention,
    "Cross-Attention": cross_attention,
    "AddNorm1": add_norm1,
    "AddNorm2": add_norm2
}

for name, module in modules.items():

    for param_name, param in module.named_parameters():

        assert param.grad is not None, (
            f"{name}.{param_name} 没有梯度"
        )

        assert torch.isfinite(param.grad).all(), (
            f"{name}.{param_name} 梯度异常"
        )

    print(name, "梯度测试通过")

assert x.shape == (2, 3, 4)

print("完整链路测试通过")
