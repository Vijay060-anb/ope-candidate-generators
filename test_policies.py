import numpy as np
from sim import World
from policies import EmbeddingGenerator, PopularityGenerator, Ranker

world = World()
rng = np.random.default_rng(7)
users = world.sample_users(20000, rng)

true = world.click_prob(users)                      # (1000, 2000) true click probs
true_top10 = np.argsort(-true, axis=1)[:, :10]      # each user's 10 favourite products

ranker = Ranker(world)
generators = [
    EmbeddingGenerator(world, noise=0.1, name="B (better)"),
    EmbeddingGenerator(world, noise=0.25, name="A (current)"),
    EmbeddingGenerator(world, noise=0.5, name="Worse"),
    PopularityGenerator(world),
]

for gen in generators:
    cands = gen.candidates(users)
    # Recall: what share of each user's 10 favourites did the generator find?
    recall = np.mean([len(set(t) & set(c)) / 10 for t, c in zip(true_top10, cands)])
    # Expected click rate of the full pipeline (generator + ranker)
    p_show = ranker.probs(users, cands)
    true_c = np.take_along_axis(true, cands, axis=1)
    value = (p_show * true_c).sum(axis=1).mean()
    print(f"{gen.name:12s}  recall of top-10 = {recall:.2f}   true click rate = {value:.3f}")

cands = generators[1].candidates(users[:1])
p = ranker.probs(users[:1], cands)
print("\nUser 0, generator A: 5 highest display probabilities:", np.round(np.sort(p[0])[::-1][:5], 3))
print("Sum of all 50 probabilities:", round(p.sum(), 3))
