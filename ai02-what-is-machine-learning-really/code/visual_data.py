# AI02 visual data: real numbers behind the "turn the knobs" scene, from the same made-up delivery data as
# learn_a_rule.py. For a few settings of the two knobs (minutes per km, base minutes), how far off is the model
# on average? Run:  python visual_data.py > visual_data.txt

import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(1)
km = rng.uniform(1, 10, size=10).round(1)
minutes = (8 + 3 * km + rng.normal(0, 3, size=10)).round()

model = LinearRegression().fit(km.reshape(-1, 1), minutes)
w_fit, b_fit = model.coef_[0], model.intercept_


def avg_miss(w, b):
    """Mean absolute error: the average number of minutes the prediction is off by."""
    return np.abs(w * km + b - minutes).mean()


print("data (km, minutes), sorted:")
print("  " + "  ".join(f"({k:.1f}, {m:.0f})" for k, m in sorted(zip(km, minutes))))
print(f"mean minutes: {minutes.mean():.1f}")
print()
print("knob settings -> average miss (minutes):")
settings = [
	("always guess the average", 0.0, round(minutes.mean(), 1)),
	("1 min per km + 10", 1.0, 10.0),
	("2 min per km + 10", 2.0, 10.0),
	("3 min per km + 8 (the hidden rule)", 3.0, 8.0),
	(f"learned: {w_fit:.2f} per km + {b_fit:.2f}", w_fit, b_fit),
]
for label, w, b in settings:
	print(f"  {label:38} w={w:5.2f}  b={b:5.2f}  ->  {avg_miss(w, b):5.2f}")
print()
print("learned line, prediction per example:")
for k, m in sorted(zip(km, minutes)):
	p = w_fit * k + b_fit
	print(f"  {k:4.1f} km: actual {m:3.0f}, predicted {p:5.1f}, off by {p - m:+5.1f}")
