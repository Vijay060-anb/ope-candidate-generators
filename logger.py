import numpy as np
import pandas as pd


def serve_and_log(world, generator, ranker, n_users, rng):
    """Simulate live traffic: serve one product per user and log everything."""
    rows = np.arange(n_users)

    # 1. Users arrive (context)
    users = world.sample_users(n_users, rng)

    # 2. Stage 1: candidate generator picks 50 products per user
    cands = generator.candidates(users)

    # 3. Stage 2: ranker gives a display probability to each candidate
    probs = ranker.probs(users, cands)

    # 4. Pick ONE product per user at random, according to the probabilities
    u = rng.random(n_users)[:, None]
    idx = (probs.cumsum(axis=1) < u).sum(axis=1)
    idx = np.minimum(idx, probs.shape[1] - 1)       # safety against rounding
    shown = cands[rows, idx]

    # 5. Record the propensity = probability of the product actually shown
    propensity = probs[rows, idx]

    # 6. The user reacts (true click probability, known only in a simulator)
    logit = (users * world.item_emb[shown]).sum(axis=1) + world.item_bias[shown]
    p_click = 1.0 / (1.0 + np.exp(-logit))
    reward = (rng.random(n_users) < p_click).astype(int)

    # 7. Write the log
    logs = pd.DataFrame({
        "user_id": rows,
        "shown_item": shown,
        "propensity": propensity,
        "reward": reward,
        "policy": generator.name,
    })
    return logs, users
