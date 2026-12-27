"""Reference: manual forward/backward of a 2-layer sigmoid MLP, no autograd."""

import math
import torch


class MLPRef:
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        def linear_init(out_f: int, in_f: int) -> tuple[torch.Tensor, torch.Tensor]:
            bound = 1.0 / math.sqrt(in_f)
            W = torch.empty(out_f, in_f).uniform_(-bound, bound)
            b = torch.empty(out_f).uniform_(-bound, bound)
            return W, b

        self.W1, self.b1 = linear_init(d_hidden, d_in)
        self.W2, self.b2 = linear_init(d_out, d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """y = sigmoid(x @ W1.T + b1) @ W2.T + b2, caching intermediates."""
        self.x = x                        # (B, d_in)
        self.h = x @ self.W1.T + self.b1  # (B, d_hidden)
        self.a = torch.sigmoid(self.h)    # (B, d_hidden)
        y = self.a @ self.W2.T + self.b2  # (B, d_out)
        return y

    def backward(self, dout: torch.Tensor) -> dict[str, torch.Tensor]:
        """Chain rule through linear -> sigmoid -> linear.

        For y = a @ W.T + b:  dW = dout.T @ a,  db = dout.sum(0),  da = dout @ W.
        For a = sigmoid(h):   dh = da * a * (1 - a).
        """
        dW2 = dout.T @ self.a                    # (d_out, d_hidden)
        db2 = dout.sum(dim=0)                    # (d_out,)
        da = dout @ self.W2                      # (B, d_hidden)

        dh = da * self.a * (1.0 - self.a)        # (B, d_hidden)

        dW1 = dh.T @ self.x                      # (d_hidden, d_in)
        db1 = dh.sum(dim=0)                      # (d_hidden,)
        dx = dh @ self.W1                        # (B, d_in)

        return {"x": dx, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
