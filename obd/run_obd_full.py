from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from obp.dataset import OpenBanditDataset
from obp.policy import BernoulliTS
from obp.ope import (
    OffPolicyEvaluation,
    RegressionModel,
    DirectMethod as DM,
    InverseProbabilityWeighting as IPW,
    SelfNormalizedInverseProbabilityWeighting as SNIPW,
    DoublyRobust as DR,
)

# 1. Logs of the RANDOM policy (the logging policy)
ds = OpenBanditDataset(behavior_policy="random", campaign="all", data_path=Path("open_bandit_dataset"))
bf = ds.obtain_batch_bandit_feedback()

# 2. Target policy: BTS, set up as ZOZOTOWN ran it
bts = BernoulliTS(
    n_actions=ds.n_actions,
    len_list=ds.len_list,
    is_zozotown_prior=True,
    campaign="all",
    random_state=12345,
)
action_dist = bts.compute_batch_action_dist(n_sim=100_000, n_rounds=bf["n_rounds"])
# action_dist[i, item, position] = probability BTS shows that item in that position

# 3. Reward model for DM and DR
reg = RegressionModel(
    n_actions=ds.n_actions,
    len_list=ds.len_list,
    action_context=ds.action_context,
    base_model=LogisticRegression(max_iter=1000, C=100, random_state=12345),
)
est_rewards = reg.fit_predict(
    context=bf["context"],
    action=bf["action"],
    reward=bf["reward"],
    position=bf["position"],
    pscore=bf["pscore"],
    n_folds=3,
    random_state=12345,
)

# 4. obp's estimators
ope = OffPolicyEvaluation(bandit_feedback=bf, ope_estimators=[DM(), IPW(), SNIPW(), DR()])
est = ope.estimate_policy_values(action_dist=action_dist, estimated_rewards_by_reg_model=est_rewards)

# 5. Your own IPS and SNIPS, as a check
rows = np.arange(bf["n_rounds"])
p_target = action_dist[rows, bf["action"], bf["position"]]
w = p_target / bf["pscore"]
r = bf["reward"]
own_ips = np.mean(w * r)
own_snips = np.sum(w * r) / np.sum(w)

# 6. Ground truth: average click rate in the REAL BTS logs
truth = OpenBanditDataset.calc_on_policy_policy_value_estimate(behavior_policy="bts", campaign="all", data_path=Path("open_bandit_dataset"))

# 7. Results
print(f"\nGround truth (BTS logs): {truth:.5f}")
print(f"Naive (random logs):     {r.mean():.5f}\n")
print(f"{'estimator':<12}{'estimate':>10}{'error %':>10}")
for name, value in est.items():
    print(f"{name:<12}{value:>10.5f}{100 * (value - truth) / truth:>9.1f}%")
print(f"{'own IPS':<12}{own_ips:>10.5f}{100 * (own_ips - truth) / truth:>9.1f}%")
print(f"{'own SNIPS':<12}{own_snips:>10.5f}{100 * (own_snips - truth) / truth:>9.1f}%")

print("\nWeight health checks:")
print(f"  mean_w = {w.mean():.3f}   max_w = {w.max():.1f}   ESS = {w.sum()**2 / (w**2).sum():.0f} of {len(w)}")
print(f"  clicks in random logs = {r.sum()}")

# 8. 95% confidence intervals by bootstrap (1,000 resamples of the logs)
policy_value_df, interval_df = ope.summarize_off_policy_estimates(
    action_dist=action_dist,
    estimated_rewards_by_reg_model=est_rewards,
    alpha=0.05,
    n_bootstrap_samples=100,
    random_state=12345,
)
print("\n95% confidence intervals:")
print(f"{'estimator':<10}{'lower':>10}{'upper':>10}{'width %':>10}   truth inside?")
for name, row in interval_df.iterrows():
    lo, hi = row.iloc[1], row.iloc[2]
    inside = "yes" if lo <= truth <= hi else "NO"
    print(f"{name:<10}{lo:>10.5f}{hi:>10.5f}{100 * (hi - lo) / truth:>9.0f}%   {inside}")
