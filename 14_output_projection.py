
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedding import InputEmbedding
from output_projection import OutputProjection


torch.manual_seed(42)

B = 2
T = 3

d_model = 4
vocab_size = 6

# =====================================
# 1. 初始化输出投影
# =====================================

projection = OutputProjection(
    d_model=d_model,
    vocab_size=vocab_size
)

# 模拟 Decoder 输出
hidden_states = torch.randn(
    B, T, d_model,
    requires_grad=True
)

logits = projection(hidden_states)

assert logits.shape == (2, 3, 6)

print("Hidden States:", hidden_states.shape)
print("Logits:", logits.shape)

# =====================================
# 2. Softmax
# =====================================

probs = torch.softmax(
    logits,
    dim=-1
)

assert torch.allclose(
    probs.sum(dim=-1),
    torch.ones(B, T)
)

print("概率分布:", probs.shape)

# =====================================
# 3. 正确的 Token ID
# =====================================

labels = torch.tensor([
    [1, 2, 3],
    [1, 4, 5]
], dtype=torch.long)

print("Labels:", labels.shape)

# =====================================
# 4. Cross-Entropy Loss
# =====================================

criterion = nn.CrossEntropyLoss()

loss = criterion(
    logits.reshape(-1, vocab_size),
    labels.reshape(-1)
)

print("Cross-Entropy Loss:", loss.item())

# 手动计算交叉熵
log_probs = F.log_softmax(
    logits,
    dim=-1
)

correct_log_probs = log_probs.gather(
    dim=-1,
    index=labels.unsqueeze(-1)
)

manual_loss = -correct_log_probs.mean()

assert torch.allclose(
    loss,
    manual_loss,
    atol=1e-6
)

print("交叉熵计算验证通过")

# =====================================
# 5. 验证 Logits 梯度
# =====================================

logits.retain_grad()

loss.backward()

one_hot = F.one_hot(
    labels,
    num_classes=vocab_size
).to(dtype=logits.dtype)

expected_grad = (
    probs.detach() - one_hot
) / (B * T)

assert logits.grad is not None

assert torch.allclose(
    logits.grad,
    expected_grad,
    atol=1e-6
)

print("Logits 梯度公式验证通过")

assert hidden_states.grad is not None

assert projection.linear.weight.grad is not None

print("Hidden States 梯度:",
      hidden_states.grad.shape)

print("Output Weight 梯度:",
      projection.linear.weight.grad.shape)

# =====================================
# 6. Weight Tying
# =====================================

embedding = InputEmbedding(
    vocab_size=vocab_size,
    d_model=d_model
)

tied_projection = OutputProjection(
    d_model=d_model,
    vocab_size=vocab_size
)

# 绑定同一个 Parameter
tied_projection.linear.weight = embedding.weight

assert (
    tied_projection.linear.weight
    is embedding.weight
)

token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

x = embedding(token_ids)

tied_logits = tied_projection(x)

assert tied_logits.shape == (2, 3, 6)

tied_loss = criterion(
    tied_logits.reshape(-1, vocab_size),
    labels.reshape(-1)
)

tied_loss.backward()

assert embedding.weight.grad is not None

assert (
    tied_projection.linear.weight.grad
    is embedding.weight.grad
)

print("Weight Tying 测试通过")

# =====================================
# 7. 检查共享后的参数量
# =====================================

modules = nn.ModuleList([
    embedding,
    tied_projection
])

num_params = sum(
    p.numel()
    for p in modules.parameters()
)

assert num_params == 24

print("共享后参数量:", num_params)

print("\n所有测试通过")
