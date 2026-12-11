import numpy as np


class EmbeddingGenerator:
    """Retrieves the top-K products using IMPERFECT (noisy) product vectors."""

    def __init__(self, world, k=50, noise=0.25, seed=1, name="gen"):
        rng = np.random.default_rng(seed)
        self.name = name
        self.k = k
        # Learned vectors = true vectors + error. More noise = worse model.
        self.emb = world.item_emb + rng.normal(0, noise, world.item_emb.shape)
        self.bias = world.item_bias

    def candidates(self, users):
        scores = users @ self.emb.T + self.bias                   # score ALL products
        return np.argpartition(-scores, self.k, axis=1)[:, :self.k]  # keep the top K


class PopularityGenerator:
    """Same K most popular products for everyone."""

    def __init__(self, world, k=50, name="popularity"):
        self.name = name
        self.k = k
        self.top = np.argsort(-world.item_bias)[:k]

    def candidates(self, users):
        return np.tile(self.top, (len(users), 1))                  # copy for each user


class Ranker:
    """Scores the K candidates and turns scores into display probabilities."""

    def __init__(self, world, noise=0.15, temperature=0.5, seed=7):
        rng = np.random.default_rng(seed)
        self.emb = world.item_emb + rng.normal(0, noise, world.item_emb.shape)
        self.bias = world.item_bias
        self.temperature = temperature

    def probs(self, users, cands):
        # For each user: dot product with each of THEIR candidates -> (n_users, K)
        scores = (users[:, None, :] * self.emb[cands]).sum(axis=2) + self.bias[cands]
        z = scores / self.temperature
        z = z - z.max(axis=1, keepdims=True)       # numerical safety
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)    # each row sums to 1 = propensities
