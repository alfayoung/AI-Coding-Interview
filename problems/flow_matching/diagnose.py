"""Diagnostic: isolate whether the blob symptom comes from the FM algorithm
(solution.py) or from the 32-dim embedded setup in train.py.

Part A: train FlowMatching in pure 2D (no embedding). If the algorithm is
        correct, samples should form a Swiss roll.
Part B: train in 32-dim embedded space (same as train.py), then measure the
        in-plane vs orthogonal norm of samples along the ODE trajectory.
"""

import torch
from solution import FlowMatching
from train import Embedding, sample_swiss_roll
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def train_model(dim, embedder=None, n_epochs=3000, batch_size=256):
    model = FlowMatching(dim)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(n_epochs):
        x1 = sample_swiss_roll(batch_size)
        if embedder is not None:
            x1 = embedder.proj(x1)
        loss = model(x1)
        loss.backward()
        optim.step()
        optim.zero_grad()
        if epoch % 500 == 0:
            print(f"  epoch {epoch:4d}  loss {loss.item():.4f}")
    return model


def main():
    torch.manual_seed(0)

    print("=== Part A: pure 2D (no embedding) ===")
    model2d = train_model(2)
    gen2d = model2d.sample(2000)
    print(f"  2D generated: mean {gen2d.mean(0).tolist()}, std {gen2d.std(0).tolist()}")
    real = sample_swiss_roll(2000)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(real[:, 0], real[:, 1], s=2, alpha=0.5)
    axes[0].set_title("real")
    axes[1].scatter(gen2d[:, 0], gen2d[:, 1], s=2, alpha=0.5)
    axes[1].set_title("generated (pure 2D)")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
    plt.tight_layout()
    plt.savefig("diag_2d.png", dpi=120)

    print("=== Part B: 32-dim embedded ===")
    embedder = Embedding(2, 32)
    model32 = train_model(32, embedder)

    # sample manually, tracking components
    n = 2000
    x = torch.randn(n, 32)
    n_steps = 100
    dt = 1.0 / n_steps
    with torch.no_grad():
        for i in range(n_steps):
            if i % 25 == 0 or i == n_steps - 1:
                in_plane = embedder.unproj(x)
                ortho = x - embedder.proj(in_plane)
                print(
                    f"  t={i * dt:.2f}  |in-plane|={in_plane.norm(dim=1).mean():.3f}"
                    f"  |ortho|={ortho.norm(dim=1).mean():.3f}"
                )
            t = torch.full((n, 1), i * dt)
            x = x + model32.model(x, t) * dt
    in_plane = embedder.unproj(x)
    ortho = x - embedder.proj(in_plane)
    print(
        f"  t=1.00  |in-plane|={in_plane.norm(dim=1).mean():.3f}"
        f"  |ortho|={ortho.norm(dim=1).mean():.3f}"
    )
    real_norm = sample_swiss_roll(2000).norm(dim=1).mean()
    print(f"  target |in-plane| (real data): {real_norm:.3f}, target |ortho|: 0")


if __name__ == "__main__":
    main()
