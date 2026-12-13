# AI05 visual data: the real numbers behind the episode's pictures, from the same made-up orders as degree_sweep.py.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn)

import json
import warnings

import numpy as np
from numpy.polynomial import Polynomial
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures


def rule(h):                                                      # the hidden rule (made up): lunch and dinner rush
    return 30 + 10 * np.sin(h + 0.6)


NOISE = 3.0                                                       # random delay, standard deviation in minutes

# The same 40 orders and the same split as degree_sweep.py.
rng = np.random.default_rng(0)
hour = rng.uniform(11, 23, size=40)
minutes = rule(hour) + rng.normal(0, NOISE, size=40)
train, val, test = np.split(rng.permutation(40), [16, 28])


def rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def error(curve, rows):
    return rmse(curve(hour[rows]), minutes[rows])


def fit(d, rows=train):
    return Polynomial.fit(hour[rows], minutes[rows], d)


def clock(h):
    hh, mm = int(h), int(round((h - int(h)) * 60))
    if mm == 60:
        hh, mm = hh + 1, 0
    return f"{hh}:{mm:02d}"


print("== 1. The hidden rule (made up) ==")
print(f"  minutes = 30 + 10 x sin(hour + 0.6) + noise (standard deviation {NOISE:g} minutes)")
peaks = [np.pi / 2 - 0.6 + 4 * np.pi, np.pi / 2 - 0.6 + 6 * np.pi]    # where sin(hour + 0.6) = 1, between 11 and 23
lull = 3 * np.pi / 2 - 0.6 + 4 * np.pi                                 # where it is -1
print(f"  lunch rush peak {clock(peaks[0])} ({rule(peaks[0]):.0f} min), afternoon lull {clock(lull)} ({rule(lull):.0f} min), "
      f"dinner rush peak {clock(peaks[1])} ({rule(peaks[1]):.0f} min)")
print("  hidden rule at 0.25 h steps (hour, minutes):")
H4 = np.round(np.arange(11, 23.001, 0.25), 2)
print("  " + json.dumps([[float(h), round(float(rule(h)), 2)] for h in H4]))
print("  the 40 orders (hour, minutes, set) sorted by hour; set: train / val / test:")
which = {**{int(i): "train" for i in train}, **{int(i): "val" for i in val}, **{int(i): "test" for i in test}}
order = np.argsort(hour)
print("  " + json.dumps([[round(float(hour[i]), 2), round(float(minutes[i]), 1), which[int(i)]] for i in order]))
print(f"  training orders span {hour[train].min():.2f} to {hour[train].max():.2f} ({clock(hour[train].min())} to {clock(hour[train].max())})")

print()
print("== 2. The degree sweep (same numbers as degree_sweep.py) ==")
print("  degree: train error, validation error (typical miss in minutes, root mean squared error)")
sweep = []
for d in range(1, 16):
    c = fit(d)
    sweep.append([d, round(error(c, train), 2), round(error(c, val), 1)])
    print(f"  {d}: {error(c, train):.2f}, {error(c, val):.1f}")
print("  as JSON [degree, train, validation]: " + json.dumps(sweep))
print(f"  knobs (weights incl. the constant) at degree 15: 16, training orders: {len(train)}")
best = min(sweep, key=lambda r: r[2])[0]
print(f"  best on validation: degree {best}; its test error: {error(fit(best), test):.1f} (validation said {error(fit(best), val):.1f})")

print()
print("== 3. Three fits to draw: degree 1 (too simple), 6 (about right), 15 (too bendy) ==")
G = np.round(np.arange(11, 23.001, 0.05), 2)
print("  hours (11.00 to 23.00, step 0.05):")
print("  " + json.dumps([float(g) for g in G]))
for d in (1, 6, 15):
    print(f"  degree {d} predictions on those hours:")
    print("  " + json.dumps([round(float(v), 1) for v in fit(d)(G)]))
c1 = fit(1)
print(f"  degree 1 line: minutes = {c1.convert().coef[1]:.3f} x hour + {c1.convert().coef[0]:.2f}")
print("  validation orders and what each model predicts (hour, clock, actual, degree 1, degree 6, degree 15):")
for i in val[np.argsort(hour[val])]:
    print(f"    {hour[i]:.2f}  {clock(hour[i]):>5}  actual {minutes[i]:5.1f}  "
          f"d1 {fit(1)(hour[i]):6.1f}  d6 {fit(6)(hour[i]):6.1f}  d15 {fit(15)(hour[i]):14,.1f}")

print()
print("== 4. Bias and variance (same 16 order times, the random delays re-rolled) ==")
ht = hour[train]
GB = np.linspace(ht.min(), ht.max(), 241)                        # between the first and last training order
truth = rule(GB)


def smoother(d):
    """Predictions on GB are linear in the 16 minutes values: pred = S @ y. Column j = fit to a 1 at order j."""
    return np.column_stack([Polynomial.fit(ht, np.eye(len(ht))[j], d)(GB) for j in range(len(ht))])


print(f"  exact, not simulated: bias^2 = average (expected fit - rule)^2, variance = average spread of the fit;")
print(f"  noise^2 = {NOISE ** 2:g}; expected error^2 on a new order = bias^2 + variance + noise^2")
bv = []
for d in range(1, 16):
    S = smoother(d)
    bias2 = float(np.mean((S @ rule(ht) - truth) ** 2))
    var = float(np.mean(NOISE ** 2 * (S ** 2).sum(axis=1)))
    total = bias2 + var + NOISE ** 2
    bv.append([d, round(bias2, 2), round(var, 2), round(total, 1)])
    print(f"  {d}: bias^2 {bias2:.2f}, variance {var:,.2f}, total {total:,.1f} (typical miss {np.sqrt(total):,.1f} min)")
print("  as JSON [degree, bias^2, variance, total]: " + json.dumps(bv))
print("  ghost fits: 8 re-rolls of the random delays, same 16 order times, predictions on hours 11.0 to 23.0 step 0.1")
GG = np.round(np.arange(11, 23.001, 0.1), 1)
print("  hours: " + json.dumps([float(g) for g in GG]))
grng = np.random.default_rng(1)
rolls = [rule(ht) + grng.normal(0, NOISE, size=len(ht)) for _ in range(8)]
print("  re-rolled minutes for the 16 order times (sorted by hour), roll by roll:")
srt = np.argsort(ht)
print("  order hours: " + json.dumps([round(float(h), 2) for h in ht[srt]]))
for k, yk in enumerate(rolls):
    print(f"  roll {k + 1}: " + json.dumps([round(float(v), 1) for v in yk[srt]]))
for d in (1, 6, 15):
    print(f"  degree {d}, one curve per roll:")
    for k, yk in enumerate(rolls):
        print(f"    roll {k + 1}: " + json.dumps([round(float(v), 1) for v in Polynomial.fit(ht, yk, d)(GG)]))

print()
print("== 5. Regularization on the degree-15 model (16 training orders) ==")
x = (hour - 17) / 6                                               # the hour rescaled to -1..1 (11:00 = -1, 23:00 = 1)
poly = PolynomialFeatures(15, include_bias=False)                 # 15 features: x, x^2, ..., x^15
Ftr, Fva = poly.fit_transform(x[train, None]), poly.transform(x[val, None])
plain = fit(15).convert(domain=[11, 23], window=[-1, 1])          # the unpenalized fit, written in the same x
w0 = plain.coef[1:]
print(f"  no penalty: validation {error(fit(15), val):,.1f}, largest |weight| {np.abs(w0).max():,.1f}, "
      f"exactly-zero weights {(w0 == 0).sum()} of 15")
print("  no-penalty weights for x^1..x^15: " + json.dumps([round(float(w), 1) for w in w0]))
print("  Ridge (L2): loss = squared error + alpha x sum(weight^2)")
for a in (1e-6, 1e-4, 1e-2, 1, 10):
    r = Ridge(alpha=a).fit(Ftr, minutes[train])
    print(f"    alpha {a:g}: validation {rmse(r.predict(Fva), minutes[val]):.2f}, largest |weight| {np.abs(r.coef_).max():,.1f}, "
          f"exactly-zero weights {(r.coef_ == 0).sum()} of 15")
ridge = Ridge(alpha=0.01).fit(Ftr, minutes[train])
print("  ridge alpha 0.01 weights for x^1..x^15: " + json.dumps([round(float(w), 2) for w in ridge.coef_]))
FG = poly.transform(((G - 17) / 6)[:, None])
print("  ridge alpha 0.01 predictions on the section-3 hours:")
print("  " + json.dumps([round(float(v), 1) for v in ridge.predict(FG)]))
for a in (1e-4, 10):  # the weakest and strongest stops shown in S10, so the scene can draw their real curves
    print(f"  ridge alpha {a:g} predictions on the section-3 hours:")
    print("  " + json.dumps([round(float(v), 1) for v in Ridge(alpha=a).fit(Ftr, minutes[train]).predict(FG)]))
print("  Lasso (L1): loss = squared error / (2 x 16) + alpha x sum(|weight|)")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    lassos = {}
    for a in (1e-3, 1e-2, 1e-1, 0.3):
        las = Lasso(alpha=a, max_iter=1_000_000, tol=1e-8).fit(Ftr, minutes[train])
        lassos[a] = las
        kept = [int(k) + 1 for k in np.nonzero(las.coef_)[0]]
        print(f"    alpha {a:g}: validation {rmse(las.predict(Fva), minutes[val]):.2f}, exactly-zero weights "
              f"{(las.coef_ == 0).sum()} of 15, kept powers {kept}")
print(f"  (convergence warnings: {sum(issubclass(w.category, ConvergenceWarning) for w in caught)})")
print("  lasso alpha 0.01 weights for x^1..x^15: " + json.dumps([round(float(w), 2) for w in lassos[1e-2].coef_]))
print("  lasso alpha 0.01 predictions on the section-3 hours:")
print("  " + json.dumps([round(float(v), 1) for v in lassos[1e-2].predict(FG)]))

print()
print("== 6. Cross-validation: 5 folds over the 28 train + validation orders (test still locked) ==")
pool = np.concatenate([train, val])
folds = list(KFold(n_splits=5, shuffle=True, random_state=0).split(pool))
print("  fold sizes (held out): " + ", ".join(str(len(b)) for _, b in folds))
cv = []
for d in range(1, 16):
    errs = [error(fit(d, pool[a]), pool[b]) for a, b in folds]
    cv.append([d, [round(e, 1) for e in errs], round(float(np.mean(errs)), 2)])
    print(f"  degree {d}: folds {', '.join(f'{e:,.1f}' for e in errs)}  mean {np.mean(errs):,.2f}")
print(f"  best by cross-validation: degree {min(cv, key=lambda r: r[2])[0]}")

print()
print("== 7. More data vs a simpler model ==")
print("  training sets: our 16 orders, then more made-up orders from the same hidden rule; error measured on 1,000 fresh orders")
more = np.random.default_rng(1)
h_more = more.uniform(11, 23, size=984)
y_more = rule(h_more) + more.normal(0, NOISE, size=984)
h_all, y_all = np.concatenate([hour[train], h_more]), np.concatenate([minutes[train], y_more])
fresh = np.random.default_rng(2)
h_new = fresh.uniform(11, 23, size=1000)
y_new = rule(h_new) + fresh.normal(0, NOISE, size=1000)
for d in (1, 6, 15):
    row = []
    for n in (16, 30, 100, 1000):
        c = Polynomial.fit(h_all[:n], y_all[:n], d)
        row.append(f"{n} orders: train {rmse(c(h_all[:n]), y_all[:n]):.2f}, new {rmse(c(h_new), y_new):,.2f}")
    print(f"  degree {d}: " + " | ".join(row))
print(f"  the floor (the noise itself): {NOISE:g} minutes; the hidden rule on the 1,000 fresh orders: {rmse(rule(h_new), y_new):.2f}")
