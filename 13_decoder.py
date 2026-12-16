
import torch

from encoder import Encoder
from decoder import Decoder


torch.manual_seed(42)

d_model = 4
n_heads = 2
d_ff = 16
n_layers = 2

# =====================================
# 1. 初始化 Encoder
# =====================================

encoder = Encoder(
    vocab_size=10,
    d_model=d_model,
    n_heads=n_heads,
    d_ff=d_ff,
    n_layers=n_layers,
    max_len=100,
    dropout=0.0
)

# =====================================
# 2. 初始化 Decoder
# =====================================

decoder = Decoder(
    vocab_size=8,
    d_model=d_model,
    n_heads=n_heads,
    d_ff=d_ff,
    n_layers=n_layers,
    max_len=100,
    dropout=0.0
)

# 源序列长度为 5
src_ids = torch.tensor([
    [0, 1, 2, 3, 4],
    [1, 2, 3, 4, 5]
], dtype=torch.long)

# 目标序列长度为 3
tgt_ids = torch.tensor([
    [0, 1, 2],
    [0, 2, 3]
], dtype=torch.long)

# =====================================
# 3. Encoder 前向传播
# =====================================

memory = encoder(src_ids)

# 保留中间 Tensor 的梯度，方便观察
memory.retain_grad()

assert memory.shape == (2, 5, 4)

print("Encoder Memory:", memory.shape)

# =====================================
# 4. Decoder 前向传播
# =====================================

output = decoder(
    tgt_ids,
    memory=memory
)

assert output.shape == (2, 3, 4)

print("Decoder Output:", output.shape)

# =====================================
# 5. 参数量检查
# =====================================

encoder_params = sum(
    p.numel()
    for p in encoder.parameters()
)

decoder_params = sum(
    p.numel()
    for p in decoder.parameters()
)

assert encoder_params == 496
assert decoder_params == 632

print("Encoder 参数量:", encoder_params)
print("Decoder 参数量:", decoder_params)

# =====================================
# 6. 参数独立性检查
# =====================================

for layer in decoder.layers:

    assert (
        layer.self_attention.Wq.weight
        is not
        layer.cross_attention.Wq.weight
    )

assert (
    decoder.layers[0].cross_attention.Wq.weight
    is not
    decoder.layers[1].cross_attention.Wq.weight
)

print("参数独立性测试通过")

# =====================================
# 7. 完整 Decoder 因果性测试
# =====================================

changed_ids = tgt_ids.clone()

# 修改最后一个目标 Token
changed_ids[:, -1] = 7

with torch.no_grad():

    changed_output = decoder(
        changed_ids,
        memory=memory
    )

assert torch.allclose(
    output[:, :2, :],
    changed_output[:, :2, :],
    atol=1e-6
), "Decoder 存在未来信息泄漏"

print("Decoder 因果性测试通过")

# =====================================
# 8. 验证端到端反向传播
# =====================================

target = torch.randn_like(output)

loss = (output - target).square().mean()

loss.backward()

assert memory.grad is not None

assert torch.isfinite(memory.grad).all()

print("Memory 梯度:", memory.grad.shape)

modules = {
    "Encoder": encoder,
    "Decoder": decoder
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

print("所有测试通过")
