"""Validation for backprop_attention: manual gradients vs torch.autograd."""

import math

import pytest
import torch
import torch.nn.functional as F

from problems.backprop_attention.solution import (
    attention_backward,
    attention_forward,
    softmax_backward,
)
from utils.check import check_close

ATTN_SHAPES = [
    # (Q shape, KV seq_len) — covers single-head, multi-head, cross-attention
    ((1, 4, 8), 4),
    ((2, 16, 32), 16),
    ((2, 4, 10, 16), 10),  # (batch, heads, seq, d_head)
    ((2, 7, 16), 13),      # seq_q != seq_kv
]


def make_qkv(q_shape, seq_kv):
    *lead, seq_q, d = q_shape
    Q = torch.randn(*lead, seq_q, d)
    K = torch.randn(*lead, seq_kv, d)
    V = torch.randn(*lead, seq_kv, d)
    return Q, K, V


@pytest.mark.parametrize("shape", [(8,), (4, 16), (2, 5, 32), (2, 3, 4, 8)])
def test_softmax_backward(shape):
    torch.manual_seed(0)
    S = torch.randn(shape, requires_grad=True)
    dP = torch.randn(shape)

    P = torch.softmax(S, dim=-1)
    P.backward(dP)

    actual = softmax_backward(P.detach(), dP)
    check_close(actual, S.grad, name=f"dS {shape}")


@pytest.mark.parametrize("q_shape,seq_kv", ATTN_SHAPES)
def test_attention_forward(q_shape, seq_kv):
    torch.manual_seed(1)
    Q, K, V = make_qkv(q_shape, seq_kv)

    scale = 1.0 / math.sqrt(Q.shape[-1])
    P_expected = F.softmax((Q @ K.transpose(-1, -2)) * scale, dim=-1)
    O_expected = P_expected @ V

    O, P = attention_forward(Q, K, V)
    check_close(O, O_expected, name="O")
    check_close(P, P_expected, name="P")


@pytest.mark.parametrize("q_shape,seq_kv", ATTN_SHAPES)
def test_attention_backward(q_shape, seq_kv):
    torch.manual_seed(2)
    Q, K, V = make_qkv(q_shape, seq_kv)
    dO = torch.randn_like(Q)

    # autograd ground truth
    Qa = Q.clone().requires_grad_(True)
    Ka = K.clone().requires_grad_(True)
    Va = V.clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(Q.shape[-1])
    O = F.softmax((Qa @ Ka.transpose(-1, -2)) * scale, dim=-1) @ Va
    O.backward(dO)

    _, P = attention_forward(Q, K, V)
    dQ, dK, dV = attention_backward(Q, K, V, P, dO)

    check_close(dQ, Qa.grad, name="dQ", atol=1e-4, rtol=1e-4)
    check_close(dK, Ka.grad, name="dK", atol=1e-4, rtol=1e-4)
    check_close(dV, Va.grad, name="dV", atol=1e-4, rtol=1e-4)
