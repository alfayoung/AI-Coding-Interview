"""Validation for backprop_mlp: manual gradients vs torch.autograd ground truth."""

import pytest
import torch
import torch.nn.functional as F

from problems.backprop_mlp.solution import MLP
from utils.check import check_close

SHAPES = [
    # (batch, d_in, d_hidden, d_out)
    (1, 4, 8, 2),
    (8, 16, 32, 10),
    (5, 7, 13, 3),
]


def autograd_forward_backward(mlp, x, dout):
    """Rebuild the same computation with autograd leaves and backprop dout."""
    x = x.clone().requires_grad_(True)
    W1 = mlp.W1.clone().requires_grad_(True)
    b1 = mlp.b1.clone().requires_grad_(True)
    W2 = mlp.W2.clone().requires_grad_(True)
    b2 = mlp.b2.clone().requires_grad_(True)

    y = torch.sigmoid(x @ W1.T + b1) @ W2.T + b2
    y.backward(dout)

    grads = {"x": x.grad, "W1": W1.grad, "b1": b1.grad, "W2": W2.grad, "b2": b2.grad}
    return y.detach(), grads


@pytest.mark.parametrize("batch,d_in,d_hidden,d_out", SHAPES)
def test_forward(batch, d_in, d_hidden, d_out):
    torch.manual_seed(0)
    mlp = MLP(d_in, d_hidden, d_out)
    x = torch.randn(batch, d_in)

    expected = torch.sigmoid(x @ mlp.W1.T + mlp.b1) @ mlp.W2.T + mlp.b2
    actual = mlp.forward(x)
    check_close(actual, expected, name="forward")


@pytest.mark.parametrize("batch,d_in,d_hidden,d_out", SHAPES)
def test_backward_random_upstream_grad(batch, d_in, d_hidden, d_out):
    torch.manual_seed(1)
    mlp = MLP(d_in, d_hidden, d_out)
    x = torch.randn(batch, d_in)
    dout = torch.randn(batch, d_out)

    _, expected = autograd_forward_backward(mlp, x, dout)

    mlp.forward(x)
    actual = mlp.backward(dout)

    for name in ["x", "W1", "b1", "W2", "b2"]:
        check_close(actual[name], expected[name], name=f"d{name}")


def test_backward_mse_loss():
    """End-to-end: gradient of mean-squared-error loss through the MLP."""
    torch.manual_seed(2)
    batch, d_in, d_hidden, d_out = 16, 8, 24, 4
    mlp = MLP(d_in, d_hidden, d_out)
    x = torch.randn(batch, d_in)
    target = torch.randn(batch, d_out)

    y = mlp.forward(x)
    dout = 2.0 * (y - target) / y.numel()  # d(MSE)/dy
    actual = mlp.backward(dout)

    # autograd ground truth for the full loss
    W1 = mlp.W1.clone().requires_grad_(True)
    b1 = mlp.b1.clone().requires_grad_(True)
    W2 = mlp.W2.clone().requires_grad_(True)
    b2 = mlp.b2.clone().requires_grad_(True)
    loss = F.mse_loss(torch.sigmoid(x @ W1.T + b1) @ W2.T + b2, target)
    loss.backward()

    check_close(actual["W1"], W1.grad, name="dW1 (mse)")
    check_close(actual["b1"], b1.grad, name="db1 (mse)")
    check_close(actual["W2"], W2.grad, name="dW2 (mse)")
    check_close(actual["b2"], b2.grad, name="db2 (mse)")
