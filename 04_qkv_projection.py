import torch
import torch.nn as nn

X = torch.tensor([
    [1., 2., 3., 4.],
    [2., 1., 0., 1.],
    [0., 1., 2., 3.]
])

Wq = torch.tensor([
    [1., 0.],
    [0., 1.],
    [1., 0.],
    [0., 1.]
])

Wk = torch.tensor([
    [0., 1.],
    [1., 0.],
    [0., 1.],
    [1., 0.]
])

Wv = torch.tensor([
    [1., 0.],
    [0., 0.],
    [0., 0.],
    [0., 1.]
])

Q = X @ Wq
K = X @ Wk
V = X @ Wv

print("Q:\n", Q)
print("K:\n", K)
print("V:\n", V)

print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)


Wq = nn.Parameter(Wq.clone())
Wk = nn.Parameter(Wk.clone())
Wv = nn.Parameter(Wv.clone())

Q = X @ Wq
K = X @ Wk
V = X @ Wv

print(Wq.requires_grad)
print(Q.requires_grad)
print(Q.grad_fn)


Wq = nn.Parameter(torch.empty(4, 2))
Wk = nn.Parameter(torch.empty(4, 2))
Wv = nn.Parameter(torch.empty(4, 2))

nn.init.xavier_uniform_(Wq)
nn.init.xavier_uniform_(Wk)
nn.init.xavier_uniform_(Wv)