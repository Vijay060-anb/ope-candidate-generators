import numpy as np
import pandas as pd
from sim import World
from policies import EmbeddingGenerator, Ranker
from estimators import replay, item_reward_model, estimate_all, diagnostics

world = World()
ranker_log = Ranker(world)                      # ranker used when the logs were made (temperature 0.5)
ranker_sharp = Ranker(world, temperature=0.1)   # same scores, more decisive
gen_A = EmbeddingGenerator(world, noise=0.25, name="A")
gen_B = EmbeddingGenerator(world, noise=0.1, name="B")

targets = [
    ("A + logging ranker (current)", gen_A, ranker_log),
    ("A + sharp ranker",             gen_A, ranker_sharp),
    ("B + logging ranker",           gen_B, ranker_log),
    ("B + sharp ranker",             gen_B, ranker_sharp),
]

logs = pd.read_parquet("logs_A.parquet")
users = np.load("users_A.npy")
shown = logs["shown_item"].to_numpy()
reward = logs["reward"].to_numpy()
prop = logs["propensity"].to_numpy()
m = item_reward_model(shown, reward, world.n_items)

rows = []
for name, gen, rk in targets:
    p, cands, probs = replay(users, shown, gen, rk)
    w = p / prop
    est = estimate_all(reward, w, (probs * m[cands]).sum(axis=1), m[shown])
    logit = (users[:, None, :] * world.item_emb[cands]).sum(axis=2) + world.item_bias[cands]
    truth = (probs / (1 + np.exp(-logit))).sum(axis=1).mean()
    d = diagnostics(w)
    rows.append({"target": name, "TRUE": truth, **est,
                 "missing%": 100 * (1 - d["mean_w"]), "max_w": d["max_w"], "ESS": d["ESS"]})

table = pd.DataFrame(rows).set_index("target")
pd.set_option("display.width", 200)
print(table.round(3))

print("\nBest system according to each:")
for col in ["TRUE", "DM", "IPS", "SNIPS", "DR"]:
    print(f"  {col:<6} -> {table[col].idxmax()}")
