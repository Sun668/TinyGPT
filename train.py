
import math

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from transformer import Transformer

from dataset import (
    PAD_ID,
    BOS_ID,
    EOS_ID,
    VOCAB_SIZE,
    ID_TO_TOKEN,
    create_datasets,
    collate_fn,
    decode_tokens
)


# =====================================
# 1. 训练配置
# =====================================

DEVICE = torch.device("cpu")

BATCH_SIZE = 32
EPOCHS = 30

PEAK_LR = 0.001
WARMUP_STEPS = 200

MODEL_CONFIG = {
    "src_vocab_size": VOCAB_SIZE,
    "tgt_vocab_size": VOCAB_SIZE,
    "d_model": 64,
    "n_heads": 4,
    "d_ff": 256,
    "n_layers": 2,
    "max_len": 32,
    "dropout": 0.1,
    "src_pad_id": PAD_ID,
    "tgt_pad_id": PAD_ID,
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
    "tie_weights": True
}


# =====================================
# 2. 学习率调度
# =====================================

def get_learning_rate(step):

    return PEAK_LR * min(
        step / WARMUP_STEPS,
        math.sqrt(WARMUP_STEPS / step)
    )


# =====================================
# 3. 完整序列比较
# =====================================

def canonical_sequence(ids):

    result = []

    for token in ids:

        if token == PAD_ID:
            continue

        result.append(token)

        if token == EOS_ID:
            break

    return result


# =====================================
# 4. 验证函数
# =====================================

@torch.no_grad()
def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    total_tokens = 0
    correct_tokens = 0

    total_sequences = 0
    correct_sequences = 0

    for src_ids, tgt_ids in loader:

        src_ids = src_ids.to(DEVICE)
        tgt_ids = tgt_ids.to(DEVICE)

        tgt_input = tgt_ids[:, :-1]
        labels = tgt_ids[:, 1:]

        # Teacher Forcing 验证
        logits = model(
            src_ids,
            tgt_input
        )

        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            labels.reshape(-1)
        )

        valid = labels != PAD_ID

        num_tokens = valid.sum().item()

        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        predictions = logits.argmax(dim=-1)

        correct_tokens += (
            (predictions == labels) & valid
        ).sum().item()

        # 真正的自回归生成验证
        generated = model.generate(
            src_ids,
            max_new_tokens=6
        )

        for pred, target in zip(
            generated.tolist(),
            tgt_ids.tolist()
        ):

            total_sequences += 1

            if (
                canonical_sequence(pred)
                ==
                canonical_sequence(target)
            ):

                correct_sequences += 1

    return (
        total_loss / total_tokens,
        correct_tokens / total_tokens,
        correct_sequences / total_sequences
    )


# =====================================
# 5. 训练入口
# =====================================

def main():

    torch.manual_seed(42)

    # 创建训练集与验证集
    train_dataset, val_dataset = create_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # 初始化 Transformer
    model = Transformer(
        **MODEL_CONFIG
    ).to(DEVICE)

    num_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Device:", DEVICE)
    print("模型参数量:", num_params)
    print("训练集:", len(train_dataset))
    print("验证集:", len(val_dataset))

    # 交叉熵
    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID
    )

    # AdamW 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PEAK_LR,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.01
    )

    global_step = 0

    best_val_loss = float("inf")

    # =================================
    # Epoch 循环
    # =================================

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        total_tokens = 0

        # =============================
        # Batch 循环
        # =============================

        for src_ids, tgt_ids in train_loader:

            src_ids = src_ids.to(DEVICE)
            tgt_ids = tgt_ids.to(DEVICE)

            # 1. 目标序列错位
            tgt_input = tgt_ids[:, :-1]
            labels = tgt_ids[:, 1:]

            # 2. 清除上一轮梯度
            optimizer.zero_grad(
                set_to_none=True
            )

            # 3. 前向传播
            logits = model(
                src_ids,
                tgt_input
            )

            # 4. 计算 Loss
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                labels.reshape(-1)
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Loss 出现 NaN 或 Inf")

            # 5. 反向传播
            loss.backward()

            # 6. 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True
            )

            # 7. 更新学习率
            global_step += 1

            lr = get_learning_rate(
                global_step
            )

            for group in optimizer.param_groups:

                group["lr"] = lr

            # 8. 更新模型参数
            optimizer.step()

            # 9. 统计有效 Token Loss
            num_tokens = (
                labels != PAD_ID
            ).sum().item()

            total_loss += (
                loss.item() * num_tokens
            )

            total_tokens += num_tokens

        train_loss = (
            total_loss / total_tokens
        )

        # =================================
        # 每个 Epoch 结束后验证
        # =================================

        val_loss, token_acc, seq_acc = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Step {global_step:04d} | "
            f"LR {lr:.6f} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Token Acc {token_acc:.2%} | "
            f"Sequence Acc {seq_acc:.2%}"
        )

        # =================================
        # 保存验证 Loss 最低的模型
        # =================================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "model_config": MODEL_CONFIG,
                    "model_state_dict": model.state_dict(),
                    "id_to_token": ID_TO_TOKEN,
                    "epoch": epoch,
                    "val_loss": val_loss
                },
                "transformer_best.pt"
            )

        # =================================
        # 展示一个验证集样本
        # =================================

        src, tgt = val_dataset[0]

        generated = model.generate(
            src.unsqueeze(0).to(DEVICE),
            max_new_tokens=6
        )

        print(
            "  Input: ",
            decode_tokens(src.tolist())
        )

        print(
            "  Target:",
            decode_tokens(tgt.tolist())
        )

        print(
            "  Output:",
            decode_tokens(generated[0].tolist())
        )

    print("\n训练结束")
    print("最佳验证 Loss:", best_val_loss)
    print("模型已保存至 transformer_best.pt")


if __name__ == "__main__":

    main()
