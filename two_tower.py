import numpy as np
import torch
import torch.nn as nn


class TwoTower(nn.Module):
    """User tower (small neural net) + item tower (embedding table)."""

    def __init__(self, user_dim=16, n_items=2000, emb_dim=16, hidden=64):
        super().__init__()
        self.user_tower = nn.Sequential(
            nn.Linear(user_dim, hidden), nn.ReLU(), nn.Linear(hidden, emb_dim)
        )
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.item_emb.weight, std=0.01)   # start all products near zero
        nn.init.constant_(self.item_bias.weight, -3.0)    # start with a low click score

    def forward(self, users, items):
        """Score of each (user, item) pair -> shape (batch,)."""
        u = self.user_tower(users)
        v = self.item_emb(items)
        return (u * v).sum(dim=1) + self.item_bias(items).squeeze(1)

    def all_scores(self, users):
        """Score of every product for each user -> shape (n_users, n_items)."""
        u = self.user_tower(users)
        return u @ self.item_emb.weight.T + self.item_bias.weight.T


def train(model, users, items, rewards, epochs=10, batch_size=512, lr=0.01, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(users, dtype=torch.float32)
    A = torch.tensor(items, dtype=torch.long)
    R = torch.tensor(rewards, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()                      # binary cross-entropy on raw scores
    n = len(R)
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss = loss_fn(model(X[idx], A[idx]), R[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1:2d}  loss {total / n:.4f}")
    return model


class TwoTowerGenerator:
    """Wraps the trained model so it works like our other generators."""

    def __init__(self, model, k=50, name="two-tower"):
        self.model, self.k, self.name = model, k, name

    def candidates(self, users):
        with torch.no_grad():
            s = self.model.all_scores(torch.tensor(users, dtype=torch.float32)).numpy()
        return np.argpartition(-s, self.k, axis=1)[:, :self.k]


def bce(model, X, A, R):
    with torch.no_grad():
        return nn.functional.binary_cross_entropy_with_logits(model(X, A), R).item()


def train_val(model, users, items, rewards, val_share=0.1, epochs=15,
              batch_size=1024, lr=0.005, weight_decay=1e-5, seed=0):
    """Train with a validation set; keep the epoch with the best validation loss."""
    torch.manual_seed(seed)
    X = torch.tensor(users, dtype=torch.float32)
    A = torch.tensor(items, dtype=torch.long)
    R = torch.tensor(rewards, dtype=torch.float32)
    perm = torch.randperm(len(R))
    n_val = int(val_share * len(R))
    va, tr = perm[:n_val], perm[n_val:]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    p = R[tr].mean().item()
    print(f"baseline loss (always predict {p:.3f}): "
          f"{-(p * np.log(p) + (1 - p) * np.log(1 - p)):.4f}")
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        order = tr[torch.randperm(len(tr))]
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            loss = loss_fn(model(X[idx], A[idx]), R[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        tr_loss = bce(model, X[tr], A[tr], R[tr])
        va_loss = bce(model, X[va], A[va], R[va])
        flag = ""
        if va_loss < best:
            best, flag = va_loss, "  <- best"
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch + 1:2d}  train {tr_loss:.4f}  validation {va_loss:.4f}{flag}")
    model.load_state_dict(best_state)
    return model
