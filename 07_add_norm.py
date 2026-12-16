import torch
import torch.nn as nn

x = torch.tensor([
    [1., 2., 3., 4.]
], requires_grad=True)

# 简化的子层 F(X)
fx = x * 0.1

# 不带残差连接
y_normal = fx

# 带残差连接
y_residual = x + fx

print("原始输入:", x)
print("子层输出:", fx)
print("残差输出:", y_residual)

# 分别计算两种结构的输入梯度
grad_normal = torch.autograd.grad(
    y_normal.sum(),
    x,
    retain_graph=True
)[0]

grad_residual = torch.autograd.grad(
    y_residual.sum(),
    x
)[0]

print("普通网络梯度:", grad_normal)
print("残差网络梯度:", grad_residual)

print("\n===== LayerNorm 实验 =====")

x = torch.tensor([
    [1., 2., 3., 4.],
    [10., 20., 30., 40.]
])

eps = 1e-5

# 1. 计算均值
mean = x.mean(
    dim=-1,
    keepdim=True
)

# 2. 计算方差
var = x.var(
    dim=-1,
    unbiased=False,
    keepdim=True
)

# 3. 标准化
x_hat = (x - mean) / torch.sqrt(
    var + eps
)

# 4. 缩放与偏移
gamma = torch.ones(4)
beta = torch.zeros(4)

output = gamma * x_hat + beta

print("输入:\n", x)
print("均值:\n", mean)
print("方差:\n", var)
print("标准化结果:\n", x_hat)
print("最终输出:\n", output)