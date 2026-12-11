import numpy as np


def replay(users, shown, generator, ranker):
    """What would this generator (+ the same ranker) have done for these users?"""
    cands = generator.candidates(users)
    probs = ranker.probs(users, cands)
    match = cands == shown[:, None]
    p_shown = (probs * match).sum(axis=1)
    return p_shown, cands, probs


def item_reward_model(shown, reward, n_items, strength=10):
    """Simple model: smoothed click rate per product (ignores the user)."""
    prior = reward.mean()
    times = np.bincount(shown, minlength=n_items)
    clicks = np.bincount(shown, weights=reward, minlength=n_items)
    return (clicks + prior * strength) / (times + strength)


def estimate_all(reward, w, dm_target, m_logged):
    """The four estimators."""
    return {
        "DM":    np.mean(dm_target),
        "IPS":   np.mean(w * reward),
        "SNIPS": np.sum(w * reward) / np.sum(w),
        "DR":    np.mean(dm_target + w * (reward - m_logged)),
    }


def diagnostics(w):
    """Health checks on the weights."""
    return {
        "mean_w":  np.mean(w),
        "max_w":   np.max(w),
        "ESS":     np.sum(w) ** 2 / np.sum(w ** 2),
        "zero_w%": 100 * np.mean(w == 0),
    }
