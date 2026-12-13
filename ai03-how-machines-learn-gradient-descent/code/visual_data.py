# AI03 visual data: the real numbers behind the episode's pictures, from the same made-up deliveries as AI02.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn)

import numpy as np
from sklearn.linear_model import HuberRegressor, LinearRegression

rng = np.random.default_rng(1)
km = rng.uniform(1, 10, size=10).round(1)
minutes = (8 + 3 * km + rng.normal(0, 3, size=10)).round()
n = len(km)


def mse(w, b, x=km, y=minutes):
    return np.mean((w * x + b - y) ** 2)


best = LinearRegression().fit(km.reshape(-1, 1), minutes)
w_best, b_best = best.coef_[0], best.intercept_
print(f"best knobs (least squares): w {w_best:.3f}  b {b_best:.3f}")
print(f"loss at the start (w=0, b=0): {mse(0, 0):.1f}")
print(f"loss at the best knobs: {mse(w_best, b_best):.3f}  (square root: {np.sqrt(mse(w_best, b_best)):.2f} min)")

# The valley's shape: curvature along its two main directions (eigenvalues of the loss's Hessian).
H = 2 / n * np.array([[np.sum(km ** 2), np.sum(km)], [np.sum(km), n]])
ev = np.linalg.eigvalsh(H)
print(f"curvature: steep {ev.max():.1f}, shallow {ev.min():.2f}  (ratio {ev.max() / ev.min():.0f}x)")
print(f"largest stable learning rate (2 / steepest curvature): {2 / ev.max():.4f}")

# The first step, worked: the two slopes at w = 0, b = 0, and the step they give with lr 0.01.
err0 = 0 * km + 0 - minutes
g_w, g_b = 2 * np.mean(err0 * km), 2 * np.mean(err0)
print(f"first step: slope for w {g_w:.1f}, slope for b {g_b:.1f}; x lr 0.01 -> w moves {-0.01 * g_w:+.3f}, b moves {-0.01 * g_b:+.3f}")

# The path of plain gradient descent (lr 0.01), for the ball rolling into the valley.
print()
print("descent path, lr 0.01 (step: w, b, loss):")
w, b, lr = 0.0, 0.0, 0.01
path = []
for step in range(2001):
    if step <= 10 or step in (20, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000):
        path.append(f"{step}: {w:.3f}, {b:.3f}, {mse(w, b):.3f}")
    err = w * km + b - minutes
    w, b = w - lr * 2 * np.mean(err * km), b - lr * 2 * np.mean(err)
print("  " + "\n  ".join(path))


def steps_to_settle(x, lr, tol=0.01):
    """Steps until the loss is within 1% of its minimum."""
    target = LinearRegression().fit(x.reshape(-1, 1), minutes)
    floor = mse(target.coef_[0], target.intercept_, x)
    w, b = 0.0, 0.0
    for step in range(100000):
        if mse(w, b, x) <= floor * (1 + tol):
            return step
        err = w * x + b - minutes
        w, b = w - lr * 2 * np.mean(err * x), b - lr * 2 * np.mean(err)
    return None


z = (km - km.mean()) / km.std()
print()
print(f"steps to within 1% of the best loss: raw km, lr 0.01 -> {steps_to_settle(km, 0.01)}")
print(f"steps to within 1% of the best loss: rescaled km (mean 0, std 1), lr 0.1 -> {steps_to_settle(z, 0.1)}")

# Stochastic gradient descent: one delivery at a time, shuffled every pass (epoch).
print()
print("stochastic gradient descent, one example at a time, lr 0.005 (epoch: w, b, loss):")
srng = np.random.default_rng(0)
w, b = 0.0, 0.0
for epoch in range(1, 401):
    for i in srng.permutation(n):
        err = w * km[i] + b - minutes[i]
        w, b = w - 0.005 * 2 * err * km[i], b - 0.005 * 2 * err
    if epoch in (1, 2, 5, 20, 100, 400):
        print(f"  {epoch}: {w:.3f}, {b:.3f}, {mse(w, b):.3f}")

# One outlier: a 2.0 km delivery that took 60 minutes (stuck behind an accident).
x2 = np.append(km, 2.0)
y2 = np.append(minutes, 60.0)
ols = LinearRegression().fit(x2.reshape(-1, 1), y2)
hub = HuberRegressor().fit(x2.reshape(-1, 1), y2)
print()
print("with one outlier (2.0 km -> 60 min):")
print(f"  least squares: minutes = {ols.coef_[0]:.2f} x km + {ols.intercept_:.2f}")
print(f"  Huber (robust): minutes = {hub.coef_[0]:.2f} x km + {hub.intercept_:.2f}")
print(f"  average miss on the 10 normal deliveries: least squares {np.mean(np.abs(ols.predict(km.reshape(-1, 1)) - minutes)):.2f} min, "
      f"Huber {np.mean(np.abs(hub.predict(km.reshape(-1, 1)) - minutes)):.2f} min")
