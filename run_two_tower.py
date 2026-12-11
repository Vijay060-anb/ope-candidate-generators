import numpy as np
import pandas as pd
import torch
from sim import World
from policies import EmbeddingGenerator, Ranker
from two_tower import TwoTower, train, TwoTowerGenerator

world = World()
ranker = Ranker(world)

# Train on the logged data
logs = pd.read_parquet("logs_A.parquet")
users_log = np.load("users_A.npy")
X = users_log[logs["user_id"].to_numpy()]
model = train(TwoTower(), X, logs["shown_item"].to_numpy(), logs["reward"].to_numpy())
torch.save(model.state_dict(), "two_tower.pt")
model.eval()

# Compare with the simulated generators on fresh users
users = world.sample_users(20_000, np.random.default_rng(7))
true = world.click_prob(users)
true_top10 = np.argsort(-true, axis=1)[:, :10]
shown_ever = np.zeros(world.n_items, dtype=bool)
shown_ever[logs["shown_item"].unique()] = True

gens = [
    EmbeddingGenerator(world, noise=0.25, name="A (logging)"),
    EmbeddingGenerator(world, noise=0.1, name="B (better)"),
    TwoTowerGenerator(model, name="Two-tower (PyTorch)"),
]
for g in gens:
    cands = g.candidates(users)
    recall = np.mean([len(set(t) & set(c)) / 10 for t, c in zip(true_top10, cands)])
    probs = ranker.probs(users, cands)
    value = (probs * np.take_along_axis(true, cands, axis=1)).sum(axis=1).mean()
    never = 100 * (~shown_ever[cands]).mean()
    print(f"{g.name:22s} recall={recall:.2f}  true click rate={value:.3f}  "
          f"candidates never shown in logs={never:.1f}%")
