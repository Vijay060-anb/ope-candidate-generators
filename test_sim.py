import numpy as np
from sim import World

world = World()
rng = np.random.default_rng(42)

users = world.sample_users(5, rng)
probs = world.click_prob(users)

print("Product vectors:", world.item_emb.shape)
print("Users:", users.shape)
print("Click probabilities:", probs.shape)
print("Average click probability:", round(probs.mean(), 3))
print("Lowest / highest:", round(probs.min(), 4), "/", round(probs.max(), 3))

top3 = np.argsort(-probs[0])[:3]
print("User 0 favourite products:", top3, "with probs", np.round(probs[0, top3], 3))
