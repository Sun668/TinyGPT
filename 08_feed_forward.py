
import torch
import torch.nn as nn

# 1. 输入
X = torch.tensor([
    [1., 2.]
])

# 2. 第一层权重
W1 = torch.tensor([
    [1.,  1., -1., 2.],
    [1., -1.,  1., 0.]
])

b1 = torch.zeros(4)

# 3. 第二层权重
W2 = torch.tensor([
    [1., 0.],
    [0., 1.],
    [1., 1.],
    [0., 1.]
])

b2 = torch.zeros(2)

# 4. 第一层 Linear
Z = X @ W1 + b1

# 5. ReLU
H = torch.relu(Z)

# 6. 第二层 Linear
Y = H @ W2 + b2

print("输入 X:", X)
print("第一层输出 Z:", Z)
print("ReLU 输出 H:", H)
print("最终输出 Y:", Y)

assert torch.equal(
    Z,
    torch.tensor([[3., -1., 1., 2.]])
)

assert torch.equal(
    H,
    torch.tensor([[3., 0., 1., 2.]])
)

assert torch.equal(
    Y,
    torch.tensor([[4., 3.]])
)

# 验证去掉激活函数后，
# 两层 Linear 可以合并为一层

Y_without_relu = (X @ W1 + b1) @ W2 + b2

W_combined = W1 @ W2
b_combined = b1 @ W2 + b2

Y_combined = X @ W_combined + b_combined

assert torch.allclose(
    Y_without_relu,
    Y_combined
)

print("无激活函数时的输出:", Y_without_relu)
print("合并 Linear 后的输出:", Y_combined)

print("所有测试通过")
