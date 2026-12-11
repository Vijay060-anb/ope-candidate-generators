import numpy as np
import pandas as pd
import torch
from sim import World
from policies import EmbeddingGenerator, Ranker
from logger import serve_and_log
from two_tower import TwoTower, train_val, TwoTowerGenerator

world = World()
ranker = Ranker(world)
gen_A = EmbeddingGenerator(world, noise=0.25, name="A (logging)")

# 300,000 logged rows, made in 6 chunks of 50,000 to save memory
rng = np.random.default_rng(321)
X_parts, item_parts, reward_parts = [], [], []
for chunk in range(6):
    logs, users = serve_and_log(world, gen_A, ranker, 50_000, rng)
    X_parts.append(users)
    item_parts.append(logs["shown_item"].to_numpy())
    reward_parts.append(logs["reward"].to_numpy())
    print(f"logged chunk {chunk + 1}/6")
X = np.vstack(X_parts)
items = np.concatenate(item_parts)
rewards = np.concatenate(reward_parts)
print("rows:", len(rewards), " products ever shown:", len(np.unique(items)))

model = train_val(TwoTower(), X, items, rewards)
torch.save(model.state_dict(), "two_tower_v2.pt")
model.eval()

users = world.sample_users(20_000, np.random.default_rng(7))
true = world.click_prob(users)
true_top10 = np.argsort(-true, axis=1)[:, :10]
shown_ever = np.zeros(world.n_items, dtype=bool)
shown_ever[np.unique(items)] = True

gens = [
    gen_A,
    EmbeddingGenerator(world, noise=0.1, name="B (better)"),
    TwoTowerGenerator(model, name="Two-tower v2"),
]
for g in gens:
    cands = g.candidates(users)
    recall = np.mean([len(set(t) & set(c)) / 10 for t, c in zip(true_top10, cands)])
    probs = ranker.probs(users, cands)
    value = (probs * np.take_along_axis(true, cands, axis=1)).sum(axis=1).mean()
    never = 100 * (~shown_ever[cands]).mean()
    print(f"{g.name:16s} recall={recall:.2f}  true click rate={value:.3f}  never shown={never:.1f}%")
