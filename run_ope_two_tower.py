import numpy as np
import pandas as pd
import torch
from sim import World
from policies import EmbeddingGenerator, Ranker
from two_tower import TwoTower, TwoTowerGenerator
from estimators import replay, item_reward_model, estimate_all, diagnostics

world = World()
ranker = Ranker(world)
model = TwoTower()
model.load_state_dict(torch.load("two_tower_v2.pt"))
model.eval()

targets = [
    EmbeddingGenerator(world, noise=0.25, name="A (current)"),
    TwoTowerGenerator(model, name="Two-tower v2"),
]

# Evaluation logs: separate from the model's training data
logs = pd.read_parquet("logs_A.parquet")
users = np.load("users_A.npy")
shown = logs["shown_item"].to_numpy()
reward = logs["reward"].to_numpy()
prop = logs["propensity"].to_numpy()
m = item_reward_model(shown, reward, world.n_items)

rows = []
for gen in targets:
    p, cands, probs = replay(users, shown, gen, ranker)
    w = p / prop
    est = estimate_all(reward, w, (probs * m[cands]).sum(axis=1), m[shown])
    logit = (users[:, None, :] * world.item_emb[cands]).sum(axis=2) + world.item_bias[cands]
    truth = (probs / (1 + np.exp(-logit))).sum(axis=1).mean()
    d = diagnostics(w)
    rows.append({"target": gen.name, "TRUE": truth, **est,
                 "missing%": 100 * (1 - d["mean_w"]), "max_w": d["max_w"], "ESS": d["ESS"]})

table = pd.DataFrame(rows).set_index("target")
pd.set_option("display.width", 200)
print(table.round(3))
print("\nDoes each estimator say the two-tower beats A?")
for col in ["TRUE", "DM", "IPS", "SNIPS", "DR"]:
    gain = table.loc["Two-tower v2", col] - table.loc["A (current)", col]
    print(f"  {col:<6} {'yes' if gain > 0 else 'NO ':<4} (difference {gain:+.3f})")
