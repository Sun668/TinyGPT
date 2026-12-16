
import torch

from embedding import InputEmbedding
from positional_encoding import PositionalEncoding
from encoder_layer import EncoderLayer


torch.manual_seed(42)

vocab_size = 6
d_model = 4
n_heads = 2
d_ff = 16

embedding = InputEmbedding(
    vocab_size,
    d_model
)

position = PositionalEncoding(
    d_model,
    max_len=100
)

encoder_layer = EncoderLayer(
    d_model=d_model,
    n_heads=n_heads,
    d_ff=d_ff,
    dropout=0.0
)

token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

# 1. Token Embedding
x = embedding(token_ids)

print("Embedding:", x.shape)

# 2. Positional Encoding
x = position(x)

print("Embedding + PE:", x.shape)

# 3. Encoder Layer
output = encoder_layer(x)

print("Encoder Output:", output.shape)
print("Encoder Output:\n", output)

# 4. 验证反向传播
target = torch.randn_like(output)

loss = (output - target).square().mean()

loss.backward()

assert embedding.weight.grad is not None

for param in encoder_layer.parameters():
    assert param.grad is not None

assert position.pe.grad is None

print("完整链路测试通过")
