
import torch

from encoder_layer import EncoderLayer


torch.manual_seed(42)

B = 2
T = 3
d_model = 4
n_heads = 2
d_ff = 16

encoder_layer = EncoderLayer(
    d_model=d_model,
    n_heads=n_heads,
    d_ff=d_ff,
    dropout=0.0
)

# 模拟 Embedding + PE 后的输入
x = torch.randn(
    B, T, d_model,
    requires_grad=True
)

# =====================================
# 1. 前向传播
# =====================================

output = encoder_layer(x)

print("输入形状:", x.shape)
print("输出形状:", output.shape)

assert output.shape == x.shape

# =====================================
# 2. 验证参数量
# =====================================

num_params = sum(
    p.numel()
    for p in encoder_layer.parameters()
)

assert num_params == 228

print("总参数量:", num_params)

# =====================================
# 3. 查看所有注册的参数
# =====================================

print("\n===== 模型参数 =====")

for name, param in (
    encoder_layer.named_parameters()
):
    print(name, param.shape)

# =====================================
# 4. 验证两个 LayerNorm 参数独立
# =====================================

assert (
    encoder_layer.add_norm1.norm.gamma
    is not
    encoder_layer.add_norm2.norm.gamma
)

# =====================================
# 5. 验证反向传播
# =====================================

target = torch.randn_like(output)

loss = (output - target).square().mean()

loss.backward()

print("\n===== 参数梯度 =====")

for name, param in (
    encoder_layer.named_parameters()
):

    assert param.grad is not None

    assert torch.isfinite(param.grad).all()

    print(name, param.grad.shape)

assert x.grad is not None

print("\n所有测试通过")
