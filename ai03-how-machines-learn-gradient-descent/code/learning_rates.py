# AI03 hands-on, part 2: the same gradient descent with three learning rates.
# Run:  python learning_rates.py      (needs: pip install numpy)

import numpy as np

rng = np.random.default_rng(1)
km = rng.uniform(1, 10, size=10).round(1)
minutes = (8 + 3 * km + rng.normal(0, 3, size=10)).round()


def descend(lr, steps):
    w, b = 0.0, 0.0
    losses = {}
    for step in range(steps + 1):
        err = w * km + b - minutes
        losses[step] = np.mean(err ** 2)
        w -= lr * 2 * np.mean(err * km)
        b -= lr * 2 * np.mean(err)
    return losses


with np.errstate(over="ignore", invalid="ignore"):
    for lr in (0.001, 0.01, 0.03):
        losses = descend(lr, 1000)
        fmt = lambda v: f"{v:,.1f}" if v < 1e6 else f"{v:.1e}"   # huge numbers in scientific notation
        row = "  ".join(f"{s}: {fmt(losses[s])}" for s in (0, 1, 10, 100, 1000))
        print(f"lr {lr:<5}  loss at step  {row}")
