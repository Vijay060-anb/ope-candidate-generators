import pandas as pd
from obp.dataset import OpenBanditDataset

for policy in ["random", "bts"]:
    ds = OpenBanditDataset(behavior_policy=policy, campaign="all")
    bf = ds.obtain_batch_bandit_feedback()

    print(f"\n===== Policy: {policy} =====")
    print("Rounds (log rows):     ", bf["n_rounds"])
    print("Items (n_actions):     ", bf["n_actions"])
    print("Positions (slots):     ", ds.len_list)
    print("Click rate:            ", round(bf["reward"].mean(), 4))
    print("Propensity min/mean/max:",
          round(bf["pscore"].min(), 5), "/",
          round(bf["pscore"].mean(), 5), "/",
          round(bf["pscore"].max(), 5))
    print("Context (user features) shape:", bf["context"].shape)

    logs = pd.DataFrame({
        "item": bf["action"],
        "position": bf["position"],
        "propensity": bf["pscore"],
        "reward": bf["reward"],
    })
    logs.to_parquet(f"obd_{policy}.parquet")
    print(logs.head())
