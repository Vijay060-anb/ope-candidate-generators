import numpy as np


class World:
    """The simulated shop: users, products and TRUE click probabilities."""

    def __init__(self, n_items=2000, dim=16, seed=0):
        rng = np.random.default_rng(seed)
        self.n_items = n_items
        self.dim = dim
        self.item_emb = rng.normal(0, 1, (n_items, dim)) / np.sqrt(dim)
        self.item_bias = rng.normal(-5.0, 0.7, n_items)

    def sample_users(self, n, rng):
        return rng.normal(0, 1.0, (n, self.dim))

    def click_prob(self, users):
        scores = users @ self.item_emb.T + self.item_bias
        return 1.0 / (1.0 + np.exp(-scores))
