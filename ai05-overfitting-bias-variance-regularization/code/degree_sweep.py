# AI05 hands-on: a polynomial degree sweep on made-up delivery data.
# As the curve gets bendier, the training error keeps falling, but the validation error falls and then explodes.
# Run:  python degree_sweep.py      (needs: pip install numpy)

import numpy as np
from numpy.polynomial import Polynomial

# 40 made-up orders. Hidden rule: a lunch rush and a dinner rush, plus random noise.
rng = np.random.default_rng(0)
hour = rng.uniform(11, 23, size=40)                                   # when the order was placed (11:00 to 23:00)
minutes = 30 + 10 * np.sin(hour + 0.6) + rng.normal(0, 3, size=40)    # how long the delivery took
train, val, test = np.split(rng.permutation(40), [16, 28])            # 16 to learn from, 12 to choose with, 12 locked away


def error(curve, rows):                                               # typical miss in minutes (root mean squared error)
    return np.sqrt(np.mean((curve(hour[rows]) - minutes[rows]) ** 2))


val_errors = {}
for degree in range(1, 16):
    curve = Polynomial.fit(hour[train], minutes[train], degree)       # learn from the training orders only
    val_errors[degree] = error(curve, val)
    print(f"degree {degree:2d}   train {error(curve, train):5.2f}   validation {val_errors[degree]:13,.1f}")

best = min(val_errors, key=val_errors.get)                            # choose with the validation set
final = Polynomial.fit(hour[train], minutes[train], best)
print(f"best on validation: degree {best}")
print(f"test error, opened once: {error(final, test):.1f} minutes")
