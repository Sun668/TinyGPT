
import torch
import torch.nn as nn

from transformer import Transformer


torch.manual_seed(42)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

# =====================================
# 1. 初始化完整 Transformer
# =====================================

model = Transformer(
    src_vocab_size=10,
    tgt_vocab_size=8,
    d_model=4,
    n_heads=2,
    d_ff=16,
    n_layers=2,
    max_len=100,
    dropout=0.0,
    src_pad_id=PAD_ID,
    tgt_pad_id=PAD_ID,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    tie_weights=True
)

# =====================================
# 2. 构造训练数据
# =====================================

src_ids = torch.tensor([
    [3, 4, 5, 2, 0],
    [6, 7, 2, 0, 0]
], dtype=torch.long)

tgt_ids = torch.tensor([
    [1, 3, 4, 5, 2],
    [1, 6, 4, 2, 0]
], dtype=torch.long)

# Decoder 输入与正确标签错位一位
tgt_input = tgt_ids[:, :-1]

labels = tgt_ids[:, 1:]

print("Source IDs:", src_ids.shape)
print("Target Input:", tgt_input.shape)
print("Labels:", labels.shape)

# =====================================
# 3. 检查参数量
# =====================================

num_params = sum(
    p.numel()
    for p in model.parameters()
)

assert num_params == 1128, (
    f"参数量错误: {num_params}"
)

print("模型参数量:", num_params)

# =====================================
# 4. 检查 Weight Tying
# =====================================

assert (
    model.decoder.embedding.weight
    is model.output_projection.linear.weight
)

print("Weight Tying 测试通过")

# =====================================
# 5. 完整前向传播
# =====================================

logits = model(
    src_ids,
    tgt_input
)

assert logits.shape == (2, 4, 8)

print("Logits:", logits.shape)

# =====================================
# 6. Padding Mask 测试
# =====================================

src_mask = model.create_padding_mask(
    src_ids,
    PAD_ID
)

assert src_mask.shape == (2, 1, 1, 5)

assert src_mask.sum().item() == 7

print("Source Mask:", src_mask.shape)

# 额外增加源序列右侧 PAD
extra_src = torch.cat([
    src_ids,
    torch.zeros(2, 2, dtype=torch.long)
], dim=1)

with torch.no_grad():

    padded_logits = model(
        extra_src,
        tgt_input
    )

assert torch.allclose(
    logits,
    padded_logits,
    atol=1e-5
), "源序列 Padding 影响了预测结果"

print("Source Padding Mask 测试通过")

# =====================================
# 7. 因果性测试
# =====================================

changed_tgt = tgt_input.clone()

# 修改未来目标 Token
changed_tgt[:, -1] = 7

with torch.no_grad():

    changed_logits = model(
        src_ids,
        changed_tgt
    )

assert torch.allclose(
    logits[:, :-1, :],
    changed_logits[:, :-1, :],
    atol=1e-5
), "模型存在未来信息泄漏"

print("完整模型因果性测试通过")

# =====================================
# 8. Cross-Entropy Loss
# =====================================

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0
)

optimizer.zero_grad()

loss = criterion(
    logits.reshape(-1, 8),
    labels.reshape(-1)
)

print("训练 Loss:", loss.item())

# =====================================
# 9. 反向传播
# =====================================

loss.backward()

for name, param in model.named_parameters():

    assert param.grad is not None, (
        f"{name} 没有梯度"
    )

    assert torch.isfinite(param.grad).all(), (
        f"{name} 梯度异常"
    )

print("完整模型梯度测试通过")

# =====================================
# 10. 优化器更新
# =====================================

old_weight = (
    model.encoder.embedding.weight
    .detach()
    .clone()
)

optimizer.step()

assert not torch.equal(
    old_weight,
    model.encoder.embedding.weight
)

print("Encoder 参数更新成功")

# =====================================
# 11. 自回归生成
# =====================================

generated = model.generate(
    src_ids,
    max_new_tokens=6
)

print("生成结果:")
print(generated)

assert generated.shape[0] == 2

assert generated.shape[1] <= 7

assert torch.all(
    generated[:, 0] == BOS_ID
)

assert not generated.requires_grad

assert model.training

# =====================================
# 12. 检查 EOS 后只出现 PAD
# =====================================

for row in generated.tolist():

    if EOS_ID in row:

        eos_position = row.index(EOS_ID)

        assert all(
            token == PAD_ID
            for token in row[eos_position + 1:]
        )

print("自回归生成测试通过")

print("\n所有测试通过")
