
import torch

from multi_head_attention import MultiHeadAttention
from attention_mask import create_causal_mask


torch.manual_seed(42)

B = 2
T = 4
d_model = 4
n_heads = 2

attention = MultiHeadAttention(
    d_model,
    n_heads
)

x = torch.randn(
    B, T, d_model,
    requires_grad=True
)

mask = create_causal_mask(
    T,
    device=x.device
)

# =====================================
# 1. Masked Attention
# =====================================

output, weights = attention(
    x,
    mask=mask
)

print("输入形状:", x.shape)
print("Mask 形状:", mask.shape)
print("输出形状:", output.shape)
print("权重形状:", weights.shape)

assert output.shape == (2, 4, 4)
assert weights.shape == (2, 2, 4, 4)

# =====================================
# 2. 检查未来位置权重是否为零
# =====================================

future_weights = weights[..., ~mask]

assert torch.all(future_weights == 0)

print("未来位置权重全部为 0")

# =====================================
# 3. 检查每行权重之和
# =====================================

assert torch.allclose(
    weights.sum(dim=-1),
    torch.ones(B, n_heads, T)
)

print("每行权重之和为 1")

# =====================================
# 4. 检查因果性
# =====================================

x_changed = x.detach().clone()

# 修改后两个 Token
x_changed[:, 2:, :] += 10.0

changed_output, _ = attention(
    x_changed,
    mask=mask
)

# 前两个 Token 的输出必须保持不变
assert torch.allclose(
    output[:, :2, :],
    changed_output[:, :2, :],
    atol=1e-6
)

print("修改未来 Token 不影响过去")

# =====================================
# 5. 对比没有 Mask 的 Attention
# =====================================

unmasked_output, _ = attention(x)

unmasked_changed, _ = attention(x_changed)

difference = (
    unmasked_output[:, :2, :]
    - unmasked_changed[:, :2, :]
).abs().max()

print(
    "无 Mask 时前缀输出变化:",
    difference.item()
)

# =====================================
# 6. 验证反向传播
# =====================================

loss = output.square().mean()

loss.backward()

for name, param in attention.named_parameters():

    assert param.grad is not None
    assert torch.isfinite(param.grad).all()

assert x.grad is not None

print("反向传播测试通过")

# =====================================
# 7. 查看注意力矩阵
# =====================================

print("\nBatch 1, Head 1:")

print(weights[0, 0].detach())

print("\n所有测试通过")
