"""Backpropagation — MLP

Implement the forward AND backward passes of a 2-layer MLP entirely by
hand — no `torch.autograd`, no `.backward()`, no `requires_grad`.

Architecture (weights follow the `nn.Linear` convention, W: (out, in)):

    h = x @ W1.T + b1      # (batch, d_hidden)  pre-activation
    a = relu(h)            # (batch, d_hidden)  hidden activation
    y = a @ W2.T + b2      # (batch, d_out)     output

Part 1 — forward
=================
Compute y, caching whatever intermediates the backward pass will need.

Args:
    x: (batch, d_in)
Returns:
    y: (batch, d_out)

Part 2 — backward
==================
Given the upstream gradient dout = dL/dy, derive (chain rule!) and
compute the gradient of the loss w.r.t. every parameter and the input.
Must be called after `forward`.

Args:
    dout: (batch, d_out) — gradient of the loss w.r.t. y.
Returns:
    dict with keys "x", "W1", "b1", "W2", "b2" — each gradient has the
    same shape as the tensor it differentiates.
"""

import math
import torch


class MLP:
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        # Parameters are plain tensors — autograd is off by design.
        # (Initialisation is provided so tests can mirror it; don't change.)
        def linear_init(out_f: int, in_f: int) -> tuple[torch.Tensor, torch.Tensor]:
            bound = 1.0 / math.sqrt(in_f)
            W = torch.empty(out_f, in_f).uniform_(-bound, bound)
            b = torch.empty(out_f).uniform_(-bound, bound)
            return W, b

        self.W1, self.b1 = linear_init(d_hidden, d_in)
        self.W2, self.b2 = linear_init(d_out, d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.matmul(self.W1, x) + self.b1 # []
        h2 = torch.sigmoid(h1)
        y = torch.matmul(self.W2, h2) + self.b2
        return y

    def backward(self, dout: torch.Tensor) -> dict[str, torch.Tensor]:
        # TODO: compute gradients w.r.t. x, W1, b1, W2, b2
        dh2 = self.W2
        dh1 = dh2 * h2 * (1 - h2)
        dx = 
        return dx
