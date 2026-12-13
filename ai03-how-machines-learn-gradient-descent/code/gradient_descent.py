# AI03 hands-on: gradient descent from scratch in NumPy, on AI02's made-up delivery data.
# Run:  python gradient_descent.py      (needs: pip install numpy scikit-learn)

import numpy as np
from sklearn.linear_model import LinearRegression

# The same 10 made-up deliveries as AI02 (hidden rule: 8 minutes + 3 per km, plus noise).
rng = np.random.default_rng(1)
km = rng.uniform(1, 10, size=10).round(1)
minutes = (8 + 3 * km + rng.normal(0, 3, size=10)).round()

w, b = 0.0, 0.0          # the two knobs, starting anywhere
lr = 0.01                # learning rate: how big a step to take

for step in range(5001):
    pred = w * km + b
    err = pred - minutes
    loss = np.mean(err ** 2)                 # mean squared error
    if step in (0, 1, 2, 3, 10, 100, 500, 1000, 2000, 5000):
        print(f"step {step:4d}  loss {loss:8.3f}  w {w:6.3f}  b {b:6.3f}")
    grad_w = 2 * np.mean(err * km)           # slope of the loss along w
    grad_b = 2 * np.mean(err)                # slope of the loss along b
    w -= lr * grad_w                         # step downhill
    b -= lr * grad_b

print(f"gradient descent: minutes = {w:.2f} x km + {b:.2f}")
check = LinearRegression().fit(km.reshape(-1, 1), minutes)
print(f"scikit-learn:     minutes = {check.coef_[0]:.2f} x km + {check.intercept_:.2f}")
