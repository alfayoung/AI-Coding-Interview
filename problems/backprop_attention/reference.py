"""Reference: manual backward pass of scaled dot-product attention."""

import math
import torch


def softmax_backward(P: torch.Tensor, dP: torch.Tensor) -> torch.Tensor:
    """Softmax Jacobian-vector product along the last dim.

    With p = softmax(s):  dp_i/ds_j = p_i (delta_ij - p_j), so
        ds = p * (dp - sum_j(dp_j * p_j))
    """
    return P * (dP - (dP * P).sum(dim=-1, keepdim=True))


def attention_forward(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """O = softmax(Q K^T / sqrt(d)) V; also returns P for the backward pass."""
    scale = 1.0 / math.sqrt(Q.shape[-1])
    S = (Q @ K.transpose(-1, -2)) * scale  # (..., seq_q, seq_kv)
    P = torch.softmax(S, dim=-1)
    O = P @ V
    return O, P


def attention_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    P: torch.Tensor,
    dO: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backprop dO through O = P V, P = softmax(S), S = Q K^T / sqrt(d).

    For C = A @ B:  dA = dC @ B.T,  dB = A.T @ dC.
    """
    scale = 1.0 / math.sqrt(Q.shape[-1])

    # O = P @ V
    dV = P.transpose(-1, -2) @ dO           # (..., seq_kv, d_head)
    dP = dO @ V.transpose(-1, -2)           # (..., seq_q, seq_kv)

    # P = softmax(S)
    dS = softmax_backward(P, dP)            # (..., seq_q, seq_kv)

    # S = (Q @ K.T) * scale
    dQ = (dS @ K) * scale                   # (..., seq_q, d_head)
    dK = (dS.transpose(-1, -2) @ Q) * scale  # (..., seq_kv, d_head)

    return dQ, dK, dV
