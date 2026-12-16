
import torch

from transformer import Transformer

from dataset import (
    TOKEN_TO_ID,
    ID_TO_TOKEN,
    EOS_ID,
    decode_tokens
)


DEVICE = torch.device("cpu")


def load_model():

    checkpoint = torch.load(
        "transformer_best.pt",
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint["id_to_token"] != ID_TO_TOKEN:

        raise ValueError("模型词表与当前词表不一致")

    model = Transformer(
        **checkpoint["model_config"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("模型加载成功")
    print("训练 Epoch:", checkpoint["epoch"])
    print("验证 Loss:", checkpoint["val_loss"])

    return model


def encode_source(text):

    tokens = text.upper().split()

    if not tokens:
        raise ValueError("输入不能为空")

    for token in tokens:

        if token not in ("A", "B", "C", "D", "E", "F"):

            raise ValueError(
                f"不支持的 Token: {token}"
            )

    token_ids = [
        TOKEN_TO_ID[token]
        for token in tokens
    ]

    token_ids.append(EOS_ID)

    return torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE
    )


def predict(model, text):

    src_ids = encode_source(text)

    generated = model.generate(
        src_ids,
        max_new_tokens=src_ids.shape[1]
    )

    return decode_tokens(
        generated[0].tolist()
    )


def main():

    model = load_model()

    examples = [
        "A B C",
        "F E D",
        "A C B E",
        "F B A C D",
        "A A B C"
    ]

    print("\n固定样本测试：")

    for text in examples:

        expected = " ".join(
            text.split()[::-1]
        )

        output = predict(model, text)

        print("Input: ", text)
        print("Target:", expected)
        print("Output:", output)
        print()

    print("请输入 A~F 组成的序列")
    print("输入 exit 退出")

    while True:

        text = input("\nInput: ").strip()

        if text.lower() == "exit":
            break

        try:

            output = predict(model, text)

            print("Output:", output)

        except ValueError as error:

            print(error)


if __name__ == "__main__":

    main()
