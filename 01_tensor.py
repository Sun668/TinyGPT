
import torch
import torch.nn as nn


# ==========================================
# 实验 1：Tensor 基础
# ==========================================

print("\n===== 实验 1：Tensor 基础 =====")

x = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 6.0, 7.0, 8.0],
    [9.0, 10.0, 11.0, 12.0]
])

print("Tensor:\n", x)
print("形状:", x.shape)
print("维度数量:", x.ndim)
print("元素数量:", x.numel())


# ==========================================
# 实验 2：Batch、Sequence、Model Dimension
# ==========================================

print("\n===== 实验 2：B、T、D =====")

B = 2  # Batch Size
T = 3  # Sequence Length
D = 4  # Model Dimension

x = torch.randn(B, T, D)

print("Tensor:\n", x)
print("形状:", x.shape)
print("元素数量:", x.numel())


# ==========================================
# 实验 3：矩阵乘法
# 数学公式：Y = XW
# ==========================================

print("\n===== 实验 3：矩阵乘法 =====")

X = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],
    [2.0, 1.0, 0.0, 1.0],
    [0.0, 1.0, 2.0, 3.0]
])

W = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [0.0, 1.0]
])

Y = X @ W

print("X:\n", X)
print("X 形状:", X.shape)

print("W:\n", W)
print("W 形状:", W.shape)

print("Y:\n", Y)
print("Y 形状:", Y.shape)


# ==========================================
# 实验 4：PyTorch Linear 层
# 数学公式：Y = XA^T
# ==========================================

print("\n===== 实验 4：Linear 层 =====")

linear = nn.Linear(
    in_features=4,
    out_features=2,
    bias=False
)

print("随机初始化权重:\n", linear.weight)
print("权重形状:", linear.weight.shape)

# 将手动定义的 W 复制到 Linear 层
with torch.no_grad():
    linear.weight.copy_(W.T)

Y_manual = X @ W
Y_linear = linear(X)

print("手动矩阵乘法:\n", Y_manual)
print("Linear 层输出:\n", Y_linear)

print(
    "两种计算是否一致:",
    torch.allclose(Y_manual, Y_linear)
)

assert torch.allclose(Y_manual, Y_linear)


# ==========================================
# 实验 5：QKV 线性投影
# 暂时只计算 QKV，不计算 Attention
# ==========================================

print("\n===== 实验 5：QKV 线性投影 =====")

d_model = 4
n_heads = 2

d_k = d_model // n_heads
d_v = d_k

Wq = nn.Linear(d_model, d_k, bias=False)
Wk = nn.Linear(d_model, d_k, bias=False)
Wv = nn.Linear(d_model, d_v, bias=False)

Q = Wq(X)
K = Wk(X)
V = Wv(X)

print("d_model:", d_model)
print("d_k:", d_k)
print("d_v:", d_v)

print("X:\n", X)
print("Q:\n", Q)
print("K:\n", K)
print("V:\n", V)

print("X 形状:", X.shape)
print("Q 形状:", Q.shape)
print("K 形状:", K.shape)
print("V 形状:", V.shape)
