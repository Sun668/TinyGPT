
import random
import itertools

import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

ID_TO_TOKEN = [
    "PAD",
    "BOS",
    "EOS",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F"
]

TOKEN_TO_ID = {
    token: i
    for i, token in enumerate(ID_TO_TOKEN)
}

VOCAB_SIZE = len(ID_TO_TOKEN)


class ReverseDataset(Dataset):

    def __init__(self, sequences):

        self.sequences = sequences

    def __len__(self):

        return len(self.sequences)

    def __getitem__(self, index):

        tokens = list(self.sequences[index])

        # Encoder 输入
        src = tokens + [EOS_ID]

        # 完整目标序列
        tgt = (
            [BOS_ID]
            + tokens[::-1]
            + [EOS_ID]
        )

        return (
            torch.tensor(src, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long)
        )


def create_datasets(
    train_size=4000,
    val_size=500,
    seed=42
):

    # 枚举长度为 2~5 的全部可能序列
    sequences = []

    for length in range(2, 6):

        sequences.extend(
            itertools.product(
                range(3, VOCAB_SIZE),
                repeat=length
            )
        )

    rng = random.Random(seed)

    rng.shuffle(sequences)

    if train_size + val_size > len(sequences):
        raise ValueError("数据集大小超过可用序列数量")

    train_sequences = sequences[:train_size]

    val_sequences = sequences[
        train_size:train_size + val_size
    ]

    return (
        ReverseDataset(train_sequences),
        ReverseDataset(val_sequences)
    )


def collate_fn(batch):

    src_list, tgt_list = zip(*batch)

    src_ids = pad_sequence(
        src_list,
        batch_first=True,
        padding_value=PAD_ID
    )

    tgt_ids = pad_sequence(
        tgt_list,
        batch_first=True,
        padding_value=PAD_ID
    )

    return src_ids, tgt_ids


def decode_tokens(token_ids):

    tokens = []

    for token_id in token_ids:

        if token_id == EOS_ID:
            break

        if token_id in (PAD_ID, BOS_ID):
            continue

        tokens.append(
            ID_TO_TOKEN[token_id]
        )

    return " ".join(tokens)


if __name__ == "__main__":

    from torch.utils.data import DataLoader

    train_dataset, val_dataset = create_datasets()

    print("训练集大小:", len(train_dataset))
    print("验证集大小:", len(val_dataset))

    loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn
    )

    src_ids, tgt_ids = next(iter(loader))

    print("Source:")
    print(src_ids)

    print("Target:")
    print(tgt_ids)

    print("Source Shape:", src_ids.shape)
    print("Target Shape:", tgt_ids.shape)

    for src, tgt in zip(src_ids, tgt_ids):

        print(
            decode_tokens(src.tolist()),
            "->",
            decode_tokens(tgt.tolist())
        )
