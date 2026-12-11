# Counterfactual evaluation of candidate generators

**Report:** [docs/report.docx](docs/report.docx)

**Report:** [docs/report.docx](docs/report.docx)

Can a new candidate generator be judged from old logs, before an A/B test?
This project tests the DM, IPS, SNIPS and Doubly Robust (DR) off-policy estimators
in a two-stage recommender simulator where every system's true value is known,
validates them on real logs from the Open Bandit Dataset (ZOZOTOWN), and evaluates
a PyTorch two-tower generator trained on logged data.

## Key results

1. **Real data, full support: the estimators work.** On 300,000 impressions per policy,
   IPS, SNIPS and DR estimated the Thompson Sampling policy within 1% of its true
   click rate; the 95% interval narrowed from 190% to 26% versus 10,000 rows.
   Own IPS/SNIPS code matches the `obp` reference exactly.
2. **Missing support: bias that more data cannot fix.** When a target generator puts
   21-43% of its displays on products the logging system never showed for that user,
   bias is 5-19x the run-to-run spread over 10 independent log sets.
3. **Decisions flip with the world.** When the system built on new products is truly
   best (0.315 vs 0.309), IPS and DR picked the wrong one in 10 of 10 runs, while
   SNIPS and DM, wrong in the previous test, became right.
4. **A trained PyTorch two-tower beat the current generator, and IPS rejected it.**
   True click rate 0.219 vs 0.197 (+11%); IPS estimated -0.035, SNIPS and DR
   overstated the gain 2-4x. 42% of its display probability fell outside the current
   generator's candidates for the same user: check support per user, not per product.
5. **A cold-start trap in training.** With Adam's coupled weight decay, never-shown
   products drifted to the top (31% of candidates, recall 0.06); AdamW fixed it.

**Practical rule:** check the missing share (1 - mean importance weight) before
trusting any offline pick; when it is high, run a small online test.

## How to run

Simulator (Python 3, `pip install -r requirements.txt torch`):

    python run_logging.py          # serve and log 50,000 displays
    python run_ope.py              # four estimators vs ground truth
    python run_repeated.py         # bias and spread over 10 log sets
    python run_statusquo.py        # 2x2: generator x ranker temperature
    python run_ranking.py          # ranking accuracy over 10 log sets
    python run_adversarial.py      # system built on new products is truly best
    python run_two_tower_v2.py     # train the PyTorch two-tower
    python run_ope_two_tower.py    # evaluate it offline

Real data (Python 3.10, `pip install -r obd/requirements_obd.txt`):

    cd obd && python run_obd.py

## Files

| File | Role |
|---|---|
| `sim.py` | Simulated shop: users, products, true click probabilities |
| `policies.py` | Candidate generators and softmax ranker |
| `logger.py` | Serve and log with propensities |
| `estimators.py` | DM, IPS, SNIPS, DR and weight diagnostics |
| `two_tower.py` | PyTorch two-tower model and generator wrapper |
| `obd/` | Open Bandit Dataset experiments |

## Limitations

- Simplified world: 2,000 products, one display slot, clicks only.
- The Open Bandit Dataset has no candidate generation stage.
- The real-data subset uses the first 300,000 rows of each policy's log.

## References

- Gilotte et al. (2018), Offline A/B testing for Recommender Systems, WSDM
- Saito et al., Open Bandit Dataset and Pipeline, arXiv:2008.07146
- Wang et al. (2025), Off-Policy Evaluation of Candidate Generators, RecSys
- Dudik, Langford, Li (2011), Doubly Robust Policy Evaluation and Learning, ICML
