
import torch
from typing import Optional


def create_causal_mask(
    seq_len: int,
    device: Optional[torch.device] = None
) -> torch.Tensor:

    if seq_len <= 0:
        raise ValueError("序列长度必须大于 0")

    mask = torch.ones(
        seq_len,
        seq_len,
        dtype=torch.bool,
        device=device
    )

    mask = torch.tril(mask)

    return mask


if __name__ == "__main__":

    mask = create_causal_mask(4)

    print(mask)
    print("Mask shape:", mask.shape)

    assert mask.shape == (4, 4)
    assert mask.sum().item() == 10

    print("所有测试通过")
