# AI16 hands-on: self-attention from scratch in NumPy, on four tokens.
# Made-up embeddings and random weights (seed 0): the arithmetic is real; useful weights only come from training.
# Run:  python attention_from_scratch.py      (needs: pip install numpy)

import numpy as np

rng = np.random.default_rng(0)
tokens = ["The", "sky", "is", "blue"]
X = rng.normal(size=(4, 4)).round(1)                # made-up embeddings: 4 tokens x 4 numbers
Wq, Wk, Wv = rng.normal(size=(3, 4, 2)).round(1)    # in a real model these are learned
d = 2                                               # numbers per query and key

Q, K, V = X @ Wq, X @ Wk, X @ Wv                    # a query, a key and a value for every token
scores = Q @ K.T / np.sqrt(d)                       # every query against every key, scaled
future = np.triu(np.ones((4, 4), dtype=bool), k=1)
scores[future] = -np.inf                            # causal mask: no looking ahead
weights = np.exp(scores - scores.max(axis=1, keepdims=True))
weights /= weights.sum(axis=1, keepdims=True)       # softmax, row by row
out = weights @ V                                   # a weighted average of the values

nums = lambda row: "  ".join(f"{x:5.2f}" for x in row)
print("token   query          key            value")
for t, q, k, v in zip(tokens, Q, K, V):
    print(f"{t:6}  {nums(q)}    {nums(k)}    {nums(v)}")
print("scores, scaled and masked (rows look at columns):")
for t, row in zip(tokens, scores):
    print(f"  {t:6}", nums(row))
print("attention weights (each row sums to 1):")
for t, row in zip(tokens, weights):
    print(f"  {t:6}", nums(row))
print("outputs:")
for t, row in zip(tokens, out):
    print(f"  {t:6}", nums(row))
