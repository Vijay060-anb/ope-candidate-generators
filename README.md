# Counterfactual evaluation of candidate generators

Can a new candidate generator be judged from old logs, before an A/B test?
This project tests DM, IPS, SNIPS and Doubly Robust (DR) off-policy estimators
in a two-stage recommender simulator where every system's true value is known,
and validates them on real logs from the Open Bandit Dataset (ZOZOTOWN).

## Key results

- **Real data, full support:** on 300,000 impressions per policy, IPS, SNIPS and DR
  estimated the Thompson Sampling policy within 1% of its true click rate.
  Own IPS/SNIPS code matches the `obp` reference exactly.
- **Missing support breaks every estimator:** when a target generator places 21-43%
  of its displays on products never shown in the logs, estimator bias is 5-19x the
  run-to-run spread, so more data does not fix it.
- **Decisions flip with the world:** when the system built on new products is truly
  best (0.315 vs 0.309), IPS and DR picked the wrong system in 10 of 10 runs,
  while SNIPS and DM, wrong in the previous test, became right.

## How to run

Simulator (Python 3, `pip install -r requirements.txt`):

    python run_logging.py      # serve and log 50,000 displays with propensities
    python run_ope.py          # four estimators vs ground truth
    python run_repeated.py     # bias and spread over 10 log sets
    python run_ranking.py      # 2x2 test, ranking accuracy
    python run_adversarial.py  # system built on new products is truly best

Real data (Python 3.10, `pip install -r obd/requirements_obd.txt`):

    cd obd && python run_obd.py

## Files

| File | Role |
|---|---|
| `sim.py` | Simulated shop: users, products, true click probabilities |
| `policies.py` | Candidate generators and softmax ranker |
| `logger.py` | Serve and log with propensities |
| `estimators.py` | DM, IPS, SNIPS, DR and weight diagnostics |
| `obd/` | Open Bandit Dataset experiments |

## References

- Gilotte et al. (2018), Offline A/B testing for Recommender Systems, WSDM
- Saito et al., Open Bandit Dataset and Pipeline (arXiv:2008.07146)
- Wang et al. (2025), Off-Policy Evaluation of Candidate Generators in Two-Stage Recommender Systems, RecSys
