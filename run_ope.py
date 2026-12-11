import numpy as np
import pandas as pd
from sim import World
from policies import EmbeddingGenerator, PopularityGenerator, Ranker
from estimators import replay, item_reward_model, estimate_all, diagnostics

world = World()
ranker = Ranker(world)
targets = [
    EmbeddingGenerator(world, noise=0.25, name="A (current)"),
    EmbeddingGenerator(world, noise=0.1,  name="B (better)"),
    EmbeddingGenerator(world, noise=0.5,  name="Worse"),
    PopularityGenerator(world),
]

logs = pd.read_parquet("logs_A.parquet")
users = np.load("users_A.npy")
shown = logs["shown_item"].to_numpy()
reward = logs["reward"].to_numpy()
prop_A = logs["propensity"].to_numpy()

m = item_reward_model(shown, reward, world.n_items)

results = []
for gen in targets:
    p_target, cands, probs = replay(users, shown, gen, ranker)
    w = p_target / prop_A
    dm_target = (probs * m[cands]).sum(axis=1)
    est = estimate_all(reward, w, dm_target, m[shown])

    logit = (users[:, None, :] * world.item_emb[cands]).sum(axis=2) + world.item_bias[cands]
    truth = (probs / (1 + np.exp(-logit))).sum(axis=1).mean()

    results.append({"target": gen.name, "TRUE": truth, **est, **diagnostics(w)})

table = pd.DataFrame(results).set_index("target")
pd.set_option("display.width", 200)
print(table.round(3))
print("\nNaive average of the logs:", round(reward.mean(), 3))
