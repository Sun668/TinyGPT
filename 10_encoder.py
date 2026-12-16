
import torch

from encoder import Encoder


torch.manual_seed(42)

encoder = Encoder(
    vocab_size=6,
    d_model=4,
    n_heads=2,
    d_ff=16,
    n_layers=6,
    max_len=100,
    dropout=0.0
)

token_ids = torch.tensor([
    [0, 1, 2],
    [0, 1, 3]
], dtype=torch.long)

# =====================================
# 1. 前向传播
# =====================================

memory = encoder(token_ids)

assert memory.shape == (2, 3, 4)

print("Token IDs:", token_ids.shape)
print("Encoder Memory:", memory.shape)

# =====================================
# 2. 参数量检查
# =====================================

num_params = sum(
    p.numel()
    for p in encoder.parameters()
)

assert num_params == 1392

print("总参数量:", num_params)

# =====================================
# 3. 检查各层参数独立
# =====================================

weights = [
    layer.self_attention.Wq.weight
    for layer in encoder.layers
]

assert len({id(w) for w in weights}) == 6

print("六层 Query 参数相互独立")

# =====================================
# 4. 创建优化器
# =====================================

optimizer = torch.optim.AdamW(
    encoder.parameters(),
    lr=0.001,
    weight_decay=0.0
)

# 保存更新前的 Query 权重
before = [
    w.detach().clone()
    for w in weights
]

# =====================================
# 5. 反向传播
# =====================================

target = torch.randn_like(memory)

optimizer.zero_grad()

loss = (memory - target).square().mean()

loss.backward()

for name, param in encoder.named_parameters():

    assert param.grad is not None
    assert torch.isfinite(param.grad).all()

# 固定位置编码不需要梯度
assert encoder.position.pe.grad is None

# 打印每层 Query 梯度的范数
for i, w in enumerate(weights):

    assert w.grad is not None

    print(
        f"Layer {i + 1} Wq grad norm:",
        w.grad.norm().item()
    )

# =====================================
# 6. 更新参数
# =====================================

optimizer.step()

for i, w in enumerate(weights):

    assert not torch.equal(
        w,
        before[i]
    )

    print(
        f"Layer {i + 1} 权重更新成功"
    )

print("所有测试通过")
