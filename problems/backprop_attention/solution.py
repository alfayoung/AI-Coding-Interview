"""Backpropagation — Attention

Implement the backward pass of scaled dot-product attention entirely by
hand — no `torch.autograd`, no `.backward()`.

Forward definition (batched over any leading dims, e.g. (B, L, D) or
(B, H, L, D); seq_q and seq_kv may differ):

    S = Q @ K.T / sqrt(d_head)     # (..., seq_q, seq_kv)  scores
    P = softmax(S, dim=-1)         # (..., seq_q, seq_kv)  attention weights
    O = P @ V                      # (..., seq_q, d_head)  output

Part 1 — softmax backward
==========================
Given P = softmax(S, dim=-1) and the upstream gradient dP = dL/dP,
compute dS = dL/dS. Derive the softmax Jacobian-vector product — the
result only needs P and dP, not S.

Args:
    P:  (..., N) — softmax output.
    dP: (..., N) — upstream gradient w.r.t. P.
Returns:
    dS: (..., N) — gradient w.r.t. the logits S.

Part 2 — attention forward
===========================
Compute O, and also return P (the backward pass needs it).

Args:
    Q: (..., seq_q,  d_head)
    K: (..., seq_kv, d_head)
    V: (..., seq_kv, d_head)
Returns:
    (O, P) — O: (..., seq_q, d_head), P: (..., seq_q, seq_kv)

Part 3 — attention backward
============================
Given the forward inputs, the cached P, and the upstream gradient dO,
compute gradients w.r.t. Q, K and V.

Args:
    Q, K, V: as in the forward pass.
    P:  (..., seq_q, seq_kv) — attention weights from the forward pass.
    dO: (..., seq_q, d_head) — upstream gradient w.r.t. O.
Returns:
    (dQ, dK, dV) — same shapes as Q, K, V.
"""

import math
import torch


def softmax_backward(P: torch.Tensor, dP: torch.Tensor) -> torch.Tensor:
    # TODO: implement the softmax Jacobian-vector product
    raise NotImplementedError


def attention_forward(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: compute O and P
    raise NotImplementedError


def attention_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    P: torch.Tensor,
    dO: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # TODO: compute dQ, dK, dV
    raise NotImplementedError
