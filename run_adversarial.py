import numpy as np
import pandas as pd
from sim import World
from policies import EmbeddingGenerator, Ranker
from logger import serve_and_log
from estimators import replay, item_reward_model, estimate_all

world = World()
ranker_log = Ranker(world)
ranker_sharp = Ranker(world, noise=0.0, temperature=0.1)
gen_A = EmbeddingGenerator(world, noise=0.25, name="A")
gen_B = EmbeddingGenerator(world, noise=0.1, name="B")

targets = [
    ("A + logging ranker (current)", gen_A, ranker_log),
    ("A + accurate ranker",             gen_A, ranker_sharp),
    ("B + logging ranker",           gen_B, ranker_log),
    ("B + accurate ranker",             gen_B, ranker_sharp),
]
CURRENT = targets[0][0]
N_RUNS, N_USERS = 10, 20_000


def true_value(gen, rk, users):
    cands = gen.candidates(users)
    probs = rk.probs(users, cands)
    logit = (users[:, None, :] * world.item_emb[cands]).sum(axis=2) + world.item_bias[cands]
    return (probs / (1 + np.exp(-logit))).sum(axis=1).mean()


def kendall_tau(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)

truth_users = world.sample_users(50_000, np.random.default_rng(999))
truth = {name: true_value(gen, rk, truth_users) for name, gen, rk in targets}
true_best = max(truth, key=truth.get)
print("TRUE values:")
for k, v in truth.items():
    print(f"  {k:<30} {v:.3f}")
print("True best:", true_best)

rows = []
for run in range(N_RUNS):
    rng = np.random.default_rng(2000 + run)
    logs, users = serve_and_log(world, gen_A, ranker_log, N_USERS, rng)
    shown = logs["shown_item"].to_numpy()
    reward = logs["reward"].to_numpy()
    prop = logs["propensity"].to_numpy()
    m = item_reward_model(shown, reward, world.n_items)
    for name, gen, rk in targets:
        p, cands, probs = replay(users, shown, gen, rk)
        w = p / prop
        est = estimate_all(reward, w, (probs * m[cands]).sum(axis=1), m[shown])
        for e, v in est.items():
            rows.append({"run": run, "target": name, "estimator": e, "estimate": v})
    print(f"run {run + 1}/{N_RUNS} done")

df = pd.DataFrame(rows)
df["error"] = df["estimate"] - df["target"].map(truth)
pd.set_option("display.width", 200)

print("\n=== Bias (average error) ===")
print(df.pivot_table(index="target", columns="estimator", values="error", aggfunc="mean").round(4))
print("\n=== Spread (std across runs) ===")
print(df.pivot_table(index="target", columns="estimator", values="estimate", aggfunc="std").round(4))

names = [t[0] for t in targets]
true_vec = [truth[n] for n in names]
summary = []
for e in ["DM", "IPS", "SNIPS", "DR"]:
    best_ok, keeps_current, taus = 0, 0, []
    for run in range(N_RUNS):
        sub = df[(df["run"] == run) & (df["estimator"] == e)].set_index("target")["estimate"]
        best_ok += sub.idxmax() == true_best
        keeps_current += sub.idxmax() == CURRENT
        taus.append(kendall_tau([sub[n] for n in names], true_vec))
    summary.append({"estimator": e,
                    "picks true best %": 100 * best_ok / N_RUNS,
                    "keeps current %": 100 * keeps_current / N_RUNS,
                    "mean Kendall tau": np.mean(taus)})
print("\n=== Ranking accuracy over", N_RUNS, "runs ===")
print(pd.DataFrame(summary).set_index("estimator").round(2))
df.to_csv("adversarial_results.csv", index=False)
