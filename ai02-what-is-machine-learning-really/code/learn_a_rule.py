# AI02 hands-on, part 1: hide a rule in some made-up data, then let scikit-learn find it from the examples alone.
# Run:  python learn_a_rule.py      (needs: pip install numpy scikit-learn)

import numpy as np
from sklearn.linear_model import LinearRegression

# Made-up delivery data. The hidden rule: 8 minutes, plus 3 minutes per km, plus some randomness (traffic, queues).
rng = np.random.default_rng(1)
km = rng.uniform(1, 10, size=10).round(1)                       # feature: distance
minutes = (8 + 3 * km + rng.normal(0, 3, size=10)).round()      # label: how long it actually took

print("examples (the model sees only these):")
for k, m in sorted(zip(km, minutes)):
    print(f"  {k:4.1f} km -> {m:3.0f} min")

model = LinearRegression()
model.fit(km.reshape(-1, 1), minutes)                           # answers in...
print(f"learned rule: minutes = {model.coef_[0]:.2f} x km + {model.intercept_:.2f}")   # ...rule out

new = np.array([[6.0]])
print(f"prediction for 6.0 km: {model.predict(new)[0]:.1f} min")
