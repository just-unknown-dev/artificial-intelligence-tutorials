# AI09 visual data: the real numbers behind the episode's pictures.
# Data:
#   - AI04's SMS Spam Collection (5,574 real text messages; UCI Machine Learning Repository, CC BY 4.0;
#     Almeida, Gomez Hidalgo & Yamakami, 2011), for the "one neuron = logistic regression" callback (section 0).
#   - The handwritten digits bundled with scikit-learn (load_digits: 1,797 images, 8 x 8 pixels, ink 0-16;
#     UCI Optical Recognition of Handwritten Digits, CC BY 4.0), for a real forward pass (section 9).
#   - Made-up data from stated rules and seeds: the four XOR points, two rings (make_circles), a wiggly curve,
#     and 100 random layers.
# Run:  python visual_data.py [path/to/SMSSpamCollection] > visual_data.txt      (needs: pip install numpy scikit-learn)
# Without a path it looks for the copy at series/02-artificial-intelligence/.cache/datasets/.

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, make_circles
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # fixed-length training runs on purpose


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=3):
    """Round a number or array for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


# ---------------------------------------------------------------------------------------------------------
print("== 0. one neuron = logistic regression (AI04's spam filter on two clues) ==")
default_sms = Path(__file__).resolve().parents[2] / ".cache" / "datasets" / "sms-spam-collection" / "SMSSpamCollection"
sms_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_sms
labels, texts = [], []
for line in open(sms_path, encoding="utf-8"):
    label, text = line.rstrip("\n").split("\t", 1)
    labels.append(1 if label == "spam" else 0)
    texts.append(text)
y_sms = np.array(labels)
digits_count = np.array([sum(ch.isdigit() for ch in t) for t in texts])
length = np.array([len(t) for t in texts])
X2 = np.column_stack([digits_count, length])
lr2 = LogisticRegression(max_iter=1000).fit(X2, y_sms)         # exactly AI04's two-clue model
(w_d, w_l), b_s = lr2.coef_[0], lr2.intercept_[0]
print(f"messages {len(texts)}, spam {int(y_sms.sum())}")
print(f"learned weights: digits {w_d:.4f}, length {w_l:.5f}; bias {b_s:.3f}")
for d, L in ((10, 120), (0, 20)):
    z = w_d * d + w_l * L + b_s
    by_hand = sigmoid(z)
    sk = lr2.predict_proba([[d, L]])[0, 1]
    print(f"a message with {d} digits and {L} characters:")
    print(f"  weighted sum: {w_d:.4f} x {d} + {w_l:.5f} x {L} = {w_d * d + w_l * L:.3f}; plus bias {b_s:.3f} = score {z:.3f}")
    print(f"  sigmoid(score) by hand {by_hand:.6f}; scikit-learn predict_proba {sk:.6f}; equal: {bool(np.isclose(by_hand, sk, rtol=0, atol=1e-12))}")
    z_nob = w_d * d + w_l * L
    print(f"  the same neuron with its bias deleted: score {z_nob:.3f}, sigmoid {sigmoid(z_nob):.3f}")
flag_with = int((lr2.decision_function(X2) > 0).sum())
flag_without = int(((X2 @ lr2.coef_[0]) > 0).sum())
print(f"messages scored above 50% spam: with the bias {flag_with} of {len(texts)} ({flag_with / len(texts):.1%}), "
      f"bias deleted {flag_without} of {len(texts)} ({flag_without / len(texts):.1%}); shortest message: {length.min()} characters")
print(f"with the bias, the 50% line for a 0-character message sits at {-b_s / w_d:.2f} digits; without it, at 0 digits")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 1. the perceptron rule (Rosenblatt): output 1 if weighted sum + bias is above 0, else 0 ==")
print("rule: after each example, weights += (target - output) x input; bias += (target - output); start at 0")
X4 = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
gates = {"AND": np.array([0, 0, 0, 1]), "OR": np.array([0, 1, 1, 1]), "XOR": np.array([0, 1, 1, 0])}
for name, t in gates.items():
    w, b = np.zeros(2), 0.0
    print(f"{name}: targets {t.tolist()}")
    for epoch in range(1, 9):
        mistakes = 0
        for xi, ti in zip(X4, t):
            out = int(xi @ w + b > 0)
            mistakes += int(out != ti)
            w += (ti - out) * xi
            b += ti - out
        right = int(((X4 @ w + b > 0).astype(int) == t).sum())
        print(f"  pass {epoch}: mistakes during the pass {mistakes}; after it w = {r(w, 0)}, b = {b:.0f}, right {right} of 4")
        if mistakes == 0:
            print(f"  converged: a pass with no mistakes")
            break
print()

# ---------------------------------------------------------------------------------------------------------
print("== 2. XOR: no straight line works; two layers do ==")
t = gates["XOR"]
angles = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
offsets = np.linspace(-2, 2, 1000)
dirs = np.column_stack([np.cos(angles), np.sin(angles)])            # 1,000 directions
proj = X4 @ dirs.T                                                   # (4 points, 1000 directions)
pred = (proj[None, :, :] + offsets[:, None, None]) > 0               # 1,000 offsets x 4 points x 1,000 directions
acc = (pred == t[None, :, None]).mean(axis=1)                        # share right, per line
print(f"straight lines tried: {acc.size:,} (1,000 directions x 1,000 offsets)")
print(f"best: {int(round(acc.max() * 4))} of 4 right ({acc.max():.0%}); lines getting 4 of 4: {int((acc == 1).sum())}")
lr_xor = LogisticRegression().fit(X4, t)
print(f"logistic regression (one sigmoid neuron) trained on XOR: probabilities {r(lr_xor.predict_proba(X4)[:, 1], 3)}, "
      f"weights {r(lr_xor.coef_[0], 3)}, bias {lr_xor.intercept_[0]:.3f}")
W1 = np.array([[1, 1], [1, 1]]); b1 = np.array([0, -1]); W2 = np.array([1, -2]); b2 = 0   # as in the hands-on
H = relu(X4 @ W1 + b1)
print("two layers, hand-set weights (same as xor_forward_pass.py): W1 = [[1, 1], [1, 1]], b1 = [0, -1], W2 = [1, -2], b2 = 0")
for xi, zi, hi, oi in zip(X4, X4 @ W1 + b1, H, H @ W2 + b2):
    print(f"  input {xi.tolist()}: hidden sums {zi.tolist()}, hidden after ReLU (the point's new position) {hi.tolist()}, output {int(oi)}")
print("  in the hidden space, the output neuron's 0.5 line is h1 - 2 x h2 = 0.5: (0,0) and (2,1) fall below (output 0), (1,0) above (output 1)")
print("  hidden neuron 1 = ReLU(x1 + x2) counts the inputs that are on; neuron 2 = ReLU(x1 + x2 - 1) only fires when both are on")
print("  in the input square, output = 0.5 on two parallel lines, x1 + x2 = 0.5 and x1 + x2 = 1.5; output is at or above 0.5 in the band between them")
g = np.linspace(-0.5, 1.5, 21)
grid = [[float(relu(np.array([a + b_, a + b_ - 1])) @ W2) for a in g] for b_ in g]
print(f"  output over the input square, x1 and x2 from -0.5 to 1.5 in steps of 0.1 (rows: x2 from -0.5 up):")
print("  " + dumps([[round(v, 2) + 0.0 for v in row] for row in grid]))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 3. activation functions ==")
zs = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
s = sigmoid(zs)
print(f"z:              {zs.tolist()}")
print(f"sigmoid(z):     {r(s)}")
print(f"tanh(z):        {r(np.tanh(zs))}")
print(f"ReLU(z):        {r(relu(zs), 1)}")
print(f"leaky ReLU(z):  {r(np.where(zs > 0, zs, 0.01 * zs), 2)}   (0.01 x z for negative z)")
print(f"slope of sigmoid: {r(s * (1 - s))}  (largest: 0.25, at z = 0)")
print(f"slope of tanh:    {r(1 - np.tanh(zs) ** 2)}  (largest: 1, at z = 0)")
print(f"slope of ReLU:    {r((zs > 0).astype(float), 0)}  (1 for every positive z, 0 for every negative z)")
print(f"ten sigmoid slopes at their best, multiplied: 0.25^10 = {0.25 ** 10:.2e} (about one millionth)")
zc = np.arange(-6, 6.01, 0.25)
print("curves for drawing, z from -6 to 6 in steps of 0.25:")
print("  sigmoid " + dumps(r(sigmoid(zc))))
print("  tanh    " + dumps(r(np.tanh(zc))))
print("  relu    " + dumps(r(relu(zc), 2)))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 4. two rings: the same ten-layer network with and without its activation ==")
Xr, yr = make_circles(n_samples=1000, noise=0.08, factor=0.5, random_state=0)   # y = 1: the inner ring
Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.3, random_state=0, stratify=yr)
is_test = np.zeros(len(Xr), dtype=bool)
_, test_idx = train_test_split(np.arange(len(Xr)), test_size=0.3, random_state=0, stratify=yr)
is_test[test_idx] = True
assert np.allclose(Xr[is_test].mean(0), Xte.mean(0))
DEEP = (8,) * 10
FIXED = dict(max_iter=2000, tol=0, n_iter_no_change=2000, random_state=0)       # 2,000 full passes, no early stop


def ring_net(activation, layers=DEEP, lr=0.001):
    return MLPClassifier(hidden_layer_sizes=layers, activation=activation, learning_rate_init=lr, **FIXED).fit(Xtr, ytr)


nets ={act: ring_net(act) for act in ("relu", "identity")}
n_params = sum(W.size + b.size for W, b in zip(nets["relu"].coefs_, nets["relu"].intercepts_))
print(f"data: {len(Xr)} made-up points (make_circles, noise 0.08, factor 0.5, random_state 0), "
      f"{len(Xtr)} training / {len(Xte)} test; inner ring = class 1")
print(f"network: 2 inputs, 10 hidden layers of 8 neurons, 1 output; {n_params} weights and biases; Adam, 2,000 passes")
for act, m in nets.items():
    print(f"  {act:8s}: training accuracy {m.score(Xtr, ytr):.1%}, test accuracy {m.score(Xte, yte):.1%}")
m_id = nets["identity"]
M, c = m_id.coefs_[0], m_id.intercepts_[0]
for W, b in zip(m_id.coefs_[1:], m_id.intercepts_[1:]):
    M, c = M @ W, c @ W + b                       # multiply the layers out: one matrix, one bias
w1, w2, c0 = M[0, 0], M[1, 0], c[0]
p_one = sigmoid(Xte @ M[:, 0] + c0)
print(f"  the identity network, multiplied out: score = {w1:.4f} x x1 + {w2:.4f} x x2 + {c0:.4f}, then the sigmoid")
print(f"    max difference from the 10-layer network's predict_proba on the test set: {np.abs(p_one - m_id.predict_proba(Xte)[:, 1]).max():.1e}")
print(f"    its boundary (score = 0) is the straight line x2 = {-w1 / w2:.4f} x x1 + {-c0 / w2:.4f}: "
      f"from ({-1.5}, {(-w1 * -1.5 - c0) / w2:.3f}) to ({1.5}, {(-w1 * 1.5 - c0) / w2:.3f})")
print(f"    it calls {m_id.predict(Xte).mean():.1%} of the test points 'inner ring'")
print("all 1,000 points as [x1, x2, class, test?]:")
print("  " + dumps([[round(float(a), 3), round(float(b), 3), int(k), int(tst)] for (a, b), k, tst in zip(Xr, yr, is_test)]))
gx = np.linspace(-1.5, 1.5, 41)
GX = np.array([[a, b] for b in gx for a in gx])
for act, m in nets.items():
    P = m.predict_proba(GX)[:, 1].reshape(41, 41)
    print(f"decision field, {act}: P(inner ring) on a 41 x 41 grid, x1 and x2 from -1.5 to 1.5 in steps of 0.075 (rows: x2 from -1.5 up):")
    print("  " + dumps(r(P, 2)))
first_inner = int(np.where(yte == 1)[0][0])
for k in (0, first_inner):                                          # the first test point (outer ring), the first inner one
    x0 = Xte[k]
    print(f"test point {k}'s forward pass through the ReLU network: input {r(x0)}, class {int(yte[k])}")
    a = x0
    for i, (W, b) in enumerate(zip(nets["relu"].coefs_, nets["relu"].intercepts_), start=1):
        z = a @ W + b
        if i <= len(DEEP):
            a = relu(z)
            print(f"  layer {i:2d}: {r(a)}  ({int((a == 0).sum())} of {a.size} zero)")
        else:
            print(f"  output  : score {z[0]:.3f}, P(inner ring) {sigmoid(z[0]):.4f}"
                  f"  (check, predict_proba: {nets['relu'].predict_proba([x0])[0, 1]:.4f})")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 5. the collapse: 100 random layers with no activation are one matrix ==")
rng = np.random.default_rng(0)
sizes = [2] + [8] * 99 + [1]                                        # 100 weight layers
Ws = [rng.normal(0, 1 / np.sqrt(sizes[i]), size=(sizes[i], sizes[i + 1])) for i in range(100)]
bs = [rng.normal(0, 0.1, size=sizes[i + 1]) for i in range(100)]
print(f"layers: 100 (2 inputs, 99 hidden layers of 8, 1 output); weights and biases: {sum(W.size + b.size for W, b in zip(Ws, bs)):,}")
pts = Xte[:5]
deep = pts
for W, b in zip(Ws, bs):
    deep = deep @ W + b                                             # layer after layer, no activation
M100, c100 = Ws[0], bs[0]
for W, b in zip(Ws[1:], bs[1:]):
    M100, c100 = M100 @ W, c100 @ W + b                             # multiply the 100 layers into one
one = pts @ M100 + c100
print(f"multiplied out: one layer with weights {r(M100[:, 0], 6)} and bias {c100[0]:.6f}")
print(f"5 test points through all 100 layers: {r(deep[:, 0], 6)}")
print(f"the same 5 points through the single layer: {r(one[:, 0], 6)}")
print(f"largest difference: {np.abs(deep - one).max():.1e}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 6. sigmoid vs tanh vs ReLU in deeper and deeper networks (the rings, 8 neurons per layer, 2,000 passes) ==")
curves = {}
for depth in (1, 2, 3, 5, 10):
    row = []
    for act in ("logistic", "tanh", "relu"):
        m = nets["relu"] if (depth, act) == (10, "relu") else ring_net(act, (8,) * depth)
        row.append(f"{'sigmoid' if act == 'logistic' else act} {m.score(Xte, yte):.1%}")
        if depth == 10:
            curves[act] = m.loss_curve_
    print(f"  {depth:2d} hidden layers: test accuracy  " + " | ".join(row))
print("ten hidden layers: training loss (log loss) every 100 passes, from pass 1 to 2,000:")
for act, lc in curves.items():
    print(f"  {'sigmoid' if act == 'logistic' else act:8s}" + dumps(r([lc[0]] + lc[99::100], 4)))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 7. dead ReLUs: neurons that output 0 for every training point ==")


def dead_neurons(m, X):
    """Per hidden layer, the (1-based) neurons that output 0 for every row of X."""
    a, dead = X, []
    for W, b in zip(m.coefs_[:-1], m.intercepts_[:-1]):
        a = relu(a @ W + b)
        dead.append([int(u) + 1 for u in np.where(a.max(axis=0) == 0)[0]])
    return dead


d_ok = dead_neurons(nets["relu"], Xtr)
print(f"the working ten-layer ReLU network (learning rate 0.001): dead per layer {[len(d) for d in d_ok]}, "
      f"total {sum(len(d) for d in d_ok)} of 80; test accuracy {nets['relu'].score(Xte, yte):.1%}")
print("  which ones (layer by layer, neurons numbered 1-8): " + dumps(d_ok))
hot = ring_net("relu", lr=0.1)
d_hot = dead_neurons(hot, Xtr)
p_hot = hot.predict_proba(Xte)[:, 1]
print(f"the same network and start, learning rate 0.1: dead per layer {[len(d) for d in d_hot]}, "
      f"total {sum(len(d) for d in d_hot)} of 80; test accuracy {hot.score(Xte, yte):.1%}")
print("  which ones: " + dumps(d_hot))
print(f"  whole layers dead: {[i + 1 for i, d in enumerate(d_hot) if len(d) == 8]}; "
      f"its answer for every test point: P(inner ring) between {p_hot.min():.4f} and {p_hot.max():.4f}")
a = Xtr
for li, (W, b) in enumerate(zip(nets["relu"].coefs_[:-1], nets["relu"].intercepts_[:-1]), start=1):
    z = a @ W + b
    a = relu(z)
    dead_units = [u for u in np.where(a.max(axis=0) == 0)[0] if np.ptp(z[:, u]) > 0.1]   # dead, input still varies
    if dead_units:
        u = dead_units[0]
        print(f"one dead neuron (working network, layer {li}, neuron {u + 1}): its weighted sum + bias over the "
              f"{len(Xtr)} training points runs from {z[:, u].min():.3f} to {z[:, u].max():.3f}, never above 0; "
              f"output 0 and slope 0 for every point")
        print("  its weighted sums, binned from -0.4 to 0.1 in steps of 0.05: "
              + dumps(np.histogram(z[:, u], bins=np.linspace(-0.4, 0.1, 11))[0].tolist()))
        break
print()

# ---------------------------------------------------------------------------------------------------------
print("== 8. universal approximation: one hidden layer of ReLUs fitting a made-up curve ==")
xs = np.linspace(-3, 3, 121).reshape(-1, 1)
ys = np.sin(2 * xs[:, 0]) + 0.3 * xs[:, 0]                          # the made-up hidden rule
print("target: y = sin(2x) + 0.3x, 121 points from x = -3 to 3 (made-up data)")
print("  target curve: " + dumps(r(ys)))
for k in (1, 3, 10, 50):
    fits = [MLPRegressor(hidden_layer_sizes=(k,), activation="relu", solver="lbfgs", max_iter=20000, tol=1e-12,
                         random_state=seed).fit(xs, ys) for seed in range(5)]
    errs = [float(np.sqrt(np.mean((f.predict(xs) - ys) ** 2))) for f in fits]
    best = fits[int(np.argmin(errs))]
    w_in, b_in, w_out = best.coefs_[0][0], best.intercepts_[0], best.coefs_[1][:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        hinge = -b_in / w_in
    inside = np.sort(hinge[(np.abs(w_in) > 0) & (np.abs(w_out) > 1e-9) & (hinge > -3) & (hinge < 3)])
    print(f"{k} hidden ReLU neurons, 5 random starts: error (root mean square) per start {r(errs)}; best {min(errs):.3f}")
    print(f"  best fit's hinges inside -3..3: {len(inside)} at {r(inside, 2)}")
    print(f"  best fit curve: " + dumps(r(best.predict(xs))))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 9. a real forward pass: 64 pixels -> 16 hidden neurons -> 10 digit scores ==")
Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16                                                         # ink 0-16 -> 0-1
Xdtr, Xdte, ydtr, ydte = train_test_split(Xd, yd, test_size=0.25, random_state=0)   # AI08's split: 1,347 / 450
net = MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0).fit(Xdtr, ydtr)
logreg = LogisticRegression(max_iter=5000).fit(Xdtr, ydtr)
n_d = sum(W.size + b.size for W, b in zip(net.coefs_, net.intercepts_))
print(f"training images {len(Xdtr)}, test images {len(Xdte)}")
print(f"network 64 -> 16 (ReLU) -> 10 ({net.out_activation_} output): {n_d:,} weights and biases "
      f"(64 x 16 + 16 = {64 * 16 + 16:,}; 16 x 10 + 10 = {16 * 10 + 10}); {net.n_iter_} passes")
print(f"test accuracy: network {net.score(Xdte, ydte):.1%}, logistic regression {logreg.score(Xdte, ydte):.1%}")
print(f"hidden neurons that never fire on any training image: {int((relu(Xdtr @ net.coefs_[0] + net.intercepts_[0]).max(0) == 0).sum())} of 16")
img = Xdte[0]
h = relu(img @ net.coefs_[0] + net.intercepts_[0])
scores = h @ net.coefs_[1] + net.intercepts_[1]
probs = np.exp(scores - scores.max()) / np.exp(scores - scores.max()).sum()
print(f"the first test image (true label {ydte[0]}), 8 x 8 ink 0-16: " + dumps((img * 16).astype(int).reshape(8, 8).tolist()))
print(f"  hidden layer after ReLU: {r(h)}  ({int((h == 0).sum())} of 16 are zero for this image)")
print(f"  output scores: {r(scores, 2)}")
print(f"  softmax probabilities: {r(probs, 4)}")
print(f"  prediction: {int(probs.argmax())} with {probs.max():.2%}; by hand = predict_proba: "
      f"{bool(np.allclose(probs, net.predict_proba([img])[0], atol=1e-12))}")
print()

# ---------------------------------------------------------------------------------------------------------
# Section 10 was added after sections 0-9 were printed; it only reads the models above, so their output is unchanged.
print("== 10. the real weights behind the diagrams (rounded) ==")
print("layout: W[i][j] = weight from neuron i of one layer to neuron j of the next (scikit-learn's coefs_); b[j] = bias of neuron j")


def rounded(m, nd):
    return [np.round(W, nd) + 0.0 for W in m.coefs_], [np.round(b, nd) + 0.0 for b in m.intercepts_]


Wd, bd = rounded(net, 3)
print("digits network (section 9), 3 decimals:")
print("  W1 (64 x 16): " + dumps(r(Wd[0], 3)))
print("  b1 (16): " + dumps(r(bd[0], 3)))
print("  W2 (16 x 10): " + dumps(r(Wd[1], 3)))
print("  b2 (10): " + dumps(r(bd[1], 3)))
scores_r = relu(Xdte @ Wd[0] + bd[0]) @ Wd[1] + bd[1]
first_idx = int(np.where((Xd == Xdte[0]).all(axis=1))[0][0])
print(f"  with these rounded weights: test accuracy {(scores_r.argmax(axis=1) == ydte).mean():.1%}; "
      f"the first test image is predicted {int(scores_r[0].argmax())}")
print(f"  the first test image is image {first_idx} of load_digits (dataset order)")
INK = "0123456789abcdefg"
print("  the 450 test images in test order, one string each (64 pixels row by row; ink 0-16 as 0-9, then a-g):")
print("  " + dumps(["".join(INK[int(v)] for v in np.round(img * 16)) for img in Xdte]))
print("  their true labels, one character each: " + "".join(str(int(v)) for v in ydte))

Xr_printed = np.array([[round(float(a), 3), round(float(b), 3)] for a, b in Xr])   # the points exactly as printed in section 4
ring_models = (
    ("ReLU, learning rate 0.001 (sections 4, 6 and 7: the working network)", nets["relu"], relu),
    ("ReLU, learning rate 0.1 (section 7: the one with dead layers)", hot, relu),
    ("identity (section 4: no activation)", nets["identity"], lambda z: z),
)
for name, m, act in ring_models:
    Wr, br = rounded(m, 4)
    print(f"ring network, {name}, 4 decimals, weight layer by weight layer (2 -> 8, then 8 -> 8 nine times, then 8 -> 1):")
    for i, (W, b) in enumerate(zip(Wr, br), start=1):
        print(f"  layer {i:2d}: W {dumps(r(W, 4))}, b {dumps(r(b, 4))}")
    a, dead = Xr_printed[~is_test], []
    for W, b in zip(Wr[:-1], br[:-1]):
        a = act(a @ W + b)
        dead.append(int((a.max(axis=0) <= 0).sum()))
    at = Xr_printed[is_test]
    for W, b in zip(Wr[:-1], br[:-1]):
        at = act(at @ W + b)
    p = sigmoid(at @ Wr[-1] + br[-1])[:, 0]
    line = f"  with these rounded weights and the printed points: test accuracy {((p > 0.5) == yr[is_test]).mean():.1%}"
    if act is relu:
        line += f"; dead per layer {dead}; P(inner ring) on the test points from {p.min():.4f} to {p.max():.4f}"
    else:
        M, c = Wr[0], br[0]
        for W, b in zip(Wr[1:], br[1:]):
            M, c = M @ W, c @ W + b
        line += f"; multiplied out: score = {M[0, 0]:.4f} x x1 + {M[1, 0]:.4f} x x2 + {c[0]:.4f}"
    print(line)
