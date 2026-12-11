import numpy as np
from sim import World
from policies import EmbeddingGenerator, Ranker
from logger import serve_and_log

world = World()
ranker = Ranker(world)
gen_A = EmbeddingGenerator(world, noise=0.25, name="A (current)")

rng = np.random.default_rng(123)
logs, users = serve_and_log(world, gen_A, ranker, n_users=50_000, rng=rng)

# Save like a real data pipeline
logs.to_parquet("logs_A.parquet")
np.save("users_A.npy", users)

print(logs.head(10))
print("\nRows:", len(logs))
print("Click rate in the logs:", round(logs["reward"].mean(), 4))
print("Propensity  min / mean / max:",
      round(logs["propensity"].min(), 5), "/",
      round(logs["propensity"].mean(), 3), "/",
      round(logs["propensity"].max(), 3))
