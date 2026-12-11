import numpy as np
import pandas as pd
from sim import World
from policies import EmbeddingGenerator, PopularityGenerator, Ranker
from logger import serve_and_log
from estimators import replay, item_reward_model, estimate_all

world = World()
ranker = Ranker(world)
gen_A = EmbeddingGenerator(world, noise=0.25, name="A (current)")
targets = [
    gen_A,
    EmbeddingGenerator(world, noise=0.1, name="B (better)"),
    EmbeddingGenerator(world, noise=0.5, name="Worse"),
    PopularityGenerator(world),
]
N_RUNS, N_USERS = 10, 20_000


def true_value(gen, users):
    cands = gen.candidates(users)
    probs = ranker.probs(users, cands)
    logit = (users[:, None, :] * world.item_emb[cands]).sum(axis=2) + world.item_bias[cands]
    return (probs / (1 + np.exp(-logit))).sum(axis=1).mean()


# Ground truth on a large fresh sample of users
truth_users = world.sample_users(50_000, np.random.default_rng(999))
truth = {g.name: true_value(g, truth_users) for g in targets}
best_true = max(truth, key=truth.get)
print("TRUE values:", {k: round(v, 3) for k, v in truth.items()})

rows = []
for run in range(N_RUNS):
    rng = np.random.default_rng(1000 + run)
    logs, users = serve_and_log(world, gen_A, ranker, N_USERS, rng)
    shown = logs["shown_item"].to_numpy()
    reward = logs["reward"].to_numpy()
    prop = logs["propensity"].to_numpy()
    m = item_reward_model(shown, reward, world.n_items)

    for gen in targets:
        p, cands, probs = replay(users, shown, gen, ranker)
        w = p / prop
        est = estimate_all(reward, w, (probs * m[cands]).sum(axis=1), m[shown])
        for name, value in est.items():
            rows.append({"run": run, "target": gen.name, "estimator": name, "estimate": value})
    print(f"run {run + 1}/{N_RUNS} done")

df = pd.DataFrame(rows)
df["truth"] = df["target"].map(truth)
df["error"] = df["estimate"] - df["truth"]

summary = df.groupby(["target", "estimator"]).agg(
    bias=("error", "mean"),
    std=("estimate", "std"),
)
summary["rmse"] = np.sqrt(summary["bias"] ** 2 + summary["std"] ** 2)
pd.set_option("display.width", 200)
print("\n=== Error per target and estimator ===")
print(summary.round(4))

# How often does each estimator pick the truly best generator?
picks = df.loc[df.groupby(["run", "estimator"])["estimate"].idxmax()]
best_rate = (picks["target"] == best_true).groupby(picks["estimator"]).mean() * 100
print(f"\n=== % of runs where the estimator picks the true best ({best_true}) ===")
print(best_rate.round(0))

df.to_csv("repeated_results.csv", index=False)
