# AI10 visual data: the real numbers behind the episode's pictures.
# Data:
#   - Made-up data from stated rules and seeds: one neuron with one made-up input (x = 3, right answer 1); the four XOR
#     inputs; AI09's two rings (make_circles(n_samples=1000, noise=0.08, factor=0.5, random_state=0), the same 700 / 300
#     split) for the vanishing and exploding gradients.
#   - The handwritten digits bundled with scikit-learn (load_digits: 1,797 images, 8 x 8 pixels; UCI Optical Recognition of
#     Handwritten Digits, CC BY 4.0), AI08's and AI09's 1,347 training images, for the cost of finding gradients (section 7).
# Everything runs in float64 with fixed seeds (torch.manual_seed, np.random.RandomState / default_rng), so reruns match,
# except the timings in section 7, which are measured on this machine (one CPU thread) and vary a little run to run.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn torch)

import json
import time
import warnings

import numpy as np
import torch
from sklearn.datasets import load_digits, make_circles
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)                                   # steadier timings in section 7


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=4):
    """Round a number or array for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(p, t):
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


# ---------------------------------------------------------------------------------------------------------
print("== 0. one neuron as a computational graph, by hand (the hands-on's numbers, with more detail) ==")
x, y, w, b = 3.0, 1.0, 0.5, -1.5
wx = w * x
z = wx + b
p = sigmoid(z)
loss = -np.log(p)
print(f"inputs: x = {x}, right answer y = {y:.0f}; knobs: w = {w}, b = {b}")
print(f"forward, node by node: w x x = {wx:.4f}; z = w x x + b = {z:.4f}; p = sigmoid(z) = {p:.4f}; loss = -log(p) = {loss:.4f}")
s_loss_p, s_p_z, s_z_w, s_z_b = -1 / p, p * (1 - p), x, 1.0
print("local slopes (each node's own slope, 'if my input moves a little, I move this many times as much'):")
print(f"  loss per p (slope of -log p) = -1/p = {s_loss_p:.4f}")
print(f"  p per z (slope of the sigmoid) = p x (1 - p) = {s_p_z:.4f}   (0.25 is its largest, at z = 0: AI09)")
print(f"  z per w = x = {s_z_w:.4f};  z per b = {s_z_b:.4f}")
d_z = s_loss_p * s_p_z
d_w, d_b = d_z * s_z_w, d_z * s_z_b
print("backward, multiplying the slopes from the loss back to each knob (the chain rule):")
print(f"  loss per p = {s_loss_p:.4f}")
print(f"  loss per z = {s_loss_p:.4f} x {s_p_z:.4f} = {d_z:.4f}")
print(f"  loss per w = {d_z:.4f} x {s_z_w:.4f} = {d_w:.4f}")
print(f"  loss per b = {d_z:.4f} x {s_z_b:.4f} = {d_b:.4f}")
print(f"AI04's shortcut: loss per z = p - y = {p - y:.4f}; loss per w = (p - y) x x = {(p - y) * x:.4f} (the same: the sigmoid's "
      f"slope and the log loss's slope cancel into prediction minus truth)")
wt = torch.tensor(w, requires_grad=True)
bt = torch.tensor(b, requires_grad=True)
lt = -torch.log(torch.sigmoid(wt * x + bt))
lt.backward()
print(f"PyTorch loss.backward(): w.grad = {wt.grad.item():.4f}, b.grad = {bt.grad.item():.4f}")


def neuron_loss(w_, b_):
    return float(-np.log(sigmoid(w_ * x + b_)))


h = 1e-4
print(f"nudge test, w + {h}: (loss(w + h) - loss(w)) / h = {(neuron_loss(w + h, b) - neuron_loss(w, b)) / h:.6f}; "
      f"centered (loss(w + h) - loss(w - h)) / 2h = {(neuron_loss(w + h, b) - neuron_loss(w - h, b)) / (2 * h):.6f}")
print(f"nudge test, b + {h}: {(neuron_loss(w, b + h) - neuron_loss(w, b)) / h:.6f}; centered {(neuron_loss(w, b + h) - neuron_loss(w, b - h)) / (2 * h):.6f}")
dw = 0.001
z1, p1, l1 = (w + dw) * x + b, sigmoid((w + dw) * x + b), neuron_loss(w + dw, b)
print(f"the chain, felt directly: nudge w by {dw}: z moves {z1 - z:+.6f} (x {(z1 - z) / dw:.3f}), "
      f"p moves {p1 - p:+.8f} (x {(p1 - p) / (z1 - z):.4f} of z's move), loss moves {l1 - loss:+.7f} "
      f"(x {(l1 - loss) / (p1 - p):.4f} of p's move); in all, x {(l1 - loss) / dw:.4f} of w's nudge")
lr = 0.1
w_new, b_new = w - lr * d_w, b - lr * d_b
print(f"one gradient-descent step (AI03), learning rate {lr}: w {w} - {lr} x ({d_w:.4f}) = {w_new:.4f}; "
      f"b {b} - {lr} x ({d_b:.4f}) = {b_new:.4f}; loss {loss:.4f} -> {neuron_loss(w_new, b_new):.4f}; p {p:.4f} -> {sigmoid(w_new * x + b_new):.4f}")
ws = np.round(np.arange(-1, 2.0001, 0.05), 2)
print("the loss as w turns, w from -1 to 2 in steps of 0.05, for a slope picture (before the step b = -1.5; after it b = -1.45):")
print("  w                " + dumps(r(ws, 2)))
print("  loss, b = -1.5   " + dumps(r([neuron_loss(v, b) for v in ws])))
print("  loss, b = -1.45  " + dumps(r([neuron_loss(v, b_new) for v in ws])))
print(f"  the tangent at w = 0.5 on the first curve has slope {d_w:.4f}; the ball sits at (0.5, {loss:.4f}) before and "
      f"({w_new:.2f}, {neuron_loss(w_new, b_new):.4f}) on the second curve after")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 1. the XOR network, from a random start (2 inputs -> 2 sigmoid hidden neurons -> 1 sigmoid output) ==")
X4 = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
T4 = np.array([0, 1, 1, 0], dtype=float)
print("same shape as AI09's hand-set XOR network (2-2-1); hidden activation sigmoid here, output sigmoid, log loss averaged over the 4 inputs")
print("layout: W[i][j] = weight from neuron i of one layer to neuron j of the next (AI09's layout); b[j] = bias of neuron j")


def xor_init(seed):
    """PyTorch's default nn.Linear start (uniform, +-1/sqrt(2) here), from torch.manual_seed(seed)."""
    torch.manual_seed(seed)
    l1, l2 = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)
    return [l1.weight.detach().numpy().T.copy(), l1.bias.detach().numpy().copy(),
            l2.weight.detach().numpy().T.copy(), l2.bias.detach().numpy().copy()]


def xor_forward(P, X=X4, act="sigmoid"):
    W1, b1, W2, b2 = P
    Z = X @ W1 + b1
    H = sigmoid(Z) if act == "sigmoid" else np.maximum(0, Z)
    return Z, H, sigmoid(H @ W2 + b2)[:, 0]


def xor_backward(P, X=X4, T=T4, act="sigmoid"):
    """Backpropagation by hand for the mean log loss: returns the gradients and the blame at each node."""
    W1, b1, W2, b2 = P
    Z, H, p = xor_forward(P, X, act)
    n = len(X)
    d_out = (p - T) / n                                    # blame at the output's sum: (prediction - truth), averaged
    gW2 = H.T @ d_out[:, None]                             # each weight: blame at its end x value at its start
    gb2 = np.array([d_out.sum()])
    d_H = d_out[:, None] @ W2.T                            # blame reaching each hidden neuron: through its weight
    slope = H * (1 - H) if act == "sigmoid" else (Z > 0).astype(float)
    d_Z = d_H * slope                                      # ...times the neuron's own slope
    gW1 = X.T @ d_Z
    gb1 = d_Z.sum(axis=0)
    d_X = d_Z @ W1.T                                       # (blame reaching the inputs: not knobs, but drawn in the picture)
    return [gW1, gb1, gW2, gb2], dict(d_out=d_out, d_H=d_H, slope=slope, d_Z=d_Z, d_X=d_X, Z=Z, H=H, p=p)


def torch_grads(P, X=X4, T=T4, act="sigmoid"):
    tp = [torch.tensor(a, requires_grad=True) for a in P]
    W1, b1, W2, b2 = tp
    Hh = torch.sigmoid(torch.tensor(X) @ W1 + b1) if act == "sigmoid" else torch.relu(torch.tensor(X) @ W1 + b1)
    out = torch.sigmoid(Hh @ W2 + b2)[:, 0]
    loss_t = torch.nn.functional.binary_cross_entropy(out, torch.tensor(T))
    loss_t.backward()
    return [a.grad.numpy() for a in tp], loss_t.item()


P0 = xor_init(0)
names = ["W1", "b1", "W2", "b2"]
print("seed 0 (the first seed that solves XOR in section 4; see the rule there), starting knobs, 4 decimals:")
for nm, a in zip(names, P0):
    print(f"  {nm}: {dumps(r(a))}")
Z0, H0, p0 = xor_forward(P0)
for xi, ti, zi, hi, pi in zip(X4, T4, Z0, H0, p0):
    print(f"  input {r(xi, 0)} (right answer {ti:.0f}): hidden sums {r(zi)}, hidden outputs {r(hi)}, output p {pi:.4f}, "
          f"its log loss {log_loss(np.array([pi]), np.array([ti])):.4f}")
print(f"  mean log loss {log_loss(p0, T4):.4f}; right (p on the correct side of 0.5): {int(((p0 > 0.5) == T4).sum())} of 4")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 2. blame flowing backward for one example: input [1, 0], right answer 1 (random start of section 1) ==")
k = 2
G1, B1 = xor_backward(P0, X4[k:k + 1], T4[k:k + 1])
Gt, _ = torch_grads(P0, X4[k:k + 1], T4[k:k + 1])
W1, b1, W2, b2 = P0
print(f"forward: inputs [1, 0]; hidden outputs {r(B1['H'][0])}; output p = {B1['p'][0]:.4f}; loss {log_loss(B1['p'], T4[k:k + 1]):.4f}")
print(f"output blame = p - y = {B1['p'][0]:.4f} - 1 = {B1['d_out'][0]:.4f}  (negative: the output should go up)")
for j in range(2):
    print(f"hidden neuron {j + 1}: weight to the output {W2[j, 0]:.4f}; blame arriving {B1['d_out'][0]:.4f} x {W2[j, 0]:.4f} = {B1['d_H'][0, j]:.4f}; "
          f"its sigmoid slope h x (1 - h) = {B1['slope'][0, j]:.4f}; its blame {B1['d_H'][0, j]:.4f} x {B1['slope'][0, j]:.4f} = {B1['d_Z'][0, j]:.4f}")
print("each weight's gradient = blame at the neuron it feeds x the value coming in (an input of 0 gets no blame):")
print(f"  dW2 (hidden -> output): {dumps(r(G1[2]))}  = {B1['d_out'][0]:.4f} x hidden outputs {r(B1['H'][0])}")
print(f"  db2: {dumps(r(G1[3]))}")
print(f"  dW1 (inputs -> hidden): {dumps(r(G1[0]))}  (row 1: x1 = 1 times each hidden blame; row 2: x2 = 0)")
print(f"  db1: {dumps(r(G1[1]))}")
print(f"  PyTorch loss.backward() on the same example: max difference {max(np.abs(a - c).max() for a, c in zip(G1, Gt)):.1e}")
print("for NetworkDiagram's `gradients` (blame per node, layer by layer: inputs, hidden, output), signed and as sizes:")
blame_layers = [B1["d_X"][0], B1["d_Z"][0], B1["d_out"]]
print("  signed " + dumps([r(v) for v in blame_layers]))
print("  sizes  " + dumps([r(np.abs(v)) for v in blame_layers]))
print("the same backward pass for all four examples (one at a time), for other cuts:")
for i in range(4):
    Gi, Bi = xor_backward(P0, X4[i:i + 1], T4[i:i + 1])
    print(f"  input {r(X4[i], 0)}, y {T4[i]:.0f}: p {Bi['p'][0]:.4f}, output blame {Bi['d_out'][0]:.4f}, hidden blame {r(Bi['d_Z'][0])}, "
          f"dW1 {dumps(r(Gi[0]))}, db1 {dumps(r(Gi[1]))}, dW2 {dumps(r(Gi[2]))}, db2 {dumps(r(Gi[3]))}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 3. one full training step by hand: forward, loss, backward (all 9 knobs), update ==")
G, B = xor_backward(P0)
Gt, lt0 = torch_grads(P0)
n_knobs = sum(a.size for a in P0)
print(f"knobs (weights and biases): {n_knobs}; the loss is the mean over the 4 inputs, so each gradient is the mean of the 4 examples' gradients")
print(f"loss before the step: {log_loss(B['p'], T4):.4f} (PyTorch: {lt0:.4f})")
for nm, gr in zip(names, G):
    print(f"  gradient d{nm}: {dumps(r(gr))}")
print(f"  check, PyTorch loss.backward(): max difference over all 9 knobs {max(np.abs(a - c).max() for a, c in zip(G, Gt)):.1e}")


def flat(P):
    return np.concatenate([a.ravel() for a in P])


def unflat(v, like):
    out, i = [], 0
    for a in like:
        out.append(v[i:i + a.size].reshape(a.shape))
        i += a.size
    return out


v0 = flat(P0)
fd = np.array([(log_loss(xor_forward(unflat(v0 + e, P0))[2], T4) - log_loss(xor_forward(unflat(v0 - e, P0))[2], T4)) / 2e-6
               for e in np.eye(len(v0)) * 1e-6])
print(f"  check, nudge test on each of the 9 knobs (centered, nudge 1e-6): max difference {np.abs(fd - flat(G)).max():.1e}; "
      f"forward passes needed: {2 * len(v0)}")
LR = 1.0
P1 = [a - LR * g for a, g in zip(P0, G)]
print(f"update, learning rate {LR}: every knob -= {LR} x its gradient")
for nm, a in zip(names, P1):
    print(f"  new {nm}: {dumps(r(a))}")
p1 = xor_forward(P1)[2]
print(f"outputs before {r(B['p'])} -> after {r(p1)}")
print(f"loss before {log_loss(B['p'], T4):.4f} -> after {log_loss(p1, T4):.4f}")
print("for NetworkDiagram (per-edge gradients, same layout as the weights) and its `gradients` prop (mean blame per node):")
print("  edge gradients " + dumps([r(G[0]), r(G[2])]))
print("  node blame, signed " + dumps([r(B['d_X'].sum(0)), r(B['d_Z'].sum(0)), r([B['d_out'].sum()])]))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 4. training XOR from scratch with backprop: plain gradient descent, all 4 inputs per step ==")
STEPS = 5000


def train_xor(seed, act="sigmoid", lr=LR, steps=STEPS, record=False):
    P = xor_init(seed)
    hist = []
    for t in range(steps + 1):
        if record:
            hist.append((t, [a.copy() for a in P], log_loss(xor_forward(P, act=act)[2], T4)))
        if t == steps:
            break
        G_, _ = xor_backward(P, act=act)
        P = [a - lr * g for a, g in zip(P, G_)]
    return P, hist


def solves(P, act="sigmoid"):
    return bool(np.array_equal((xor_forward(P, act=act)[2] > 0.5).astype(int), T4.astype(int)))


ok_sig = [solves(train_xor(s)[0]) for s in range(100)]
SHOW = ok_sig.index(True)
print(f"rule for the run shown: the first seed (0, 1, 2, ...) whose network solves XOR after {STEPS:,} steps -> seed {SHOW}")
P_end, hist = train_xor(SHOW, record=True)
print(f"seed {SHOW}, learning rate {LR}, {STEPS:,} steps (one step = one forward pass, one backward pass and one update on all 4 inputs):")
for t in (0, 1, 10, 100, 200, 300, 400, 500, 600, 700, 800, 1000, 1500, 2000, 3000, 5000):
    _, Pt, Lt = hist[t]
    print(f"  step {t:5d}: loss {Lt:.4f}; outputs {r(xor_forward(Pt)[2], 3)}")
print("  loss every 25 steps, 0 to 5,000 (201 values): " + dumps(r([hist[t][2] for t in range(0, STEPS + 1, 25)])))
first_ok = next(t for t, Pt, _ in hist if solves(Pt))
leave = next(t for t, _, Lt in hist if Lt < 0.68)
print(f"  the plateau: from step 10 to step {leave - 1} the loss stays between {min(L_ for _, _, L_ in hist[10:leave]):.4f} and "
      f"{max(L_ for _, _, L_ in hist[10:leave]):.4f}; it first drops below 0.68 at step {leave}; first step with all 4 right: {first_ok}")
print("  the 9 knobs [W1 row 1, W1 row 2, b1, W2, b2] at steps 0, 100, 500, 750, 1000, 2000, 5000 (for turning dials):")
for t in (0, 100, 500, 750, 1000, 2000, 5000):
    print(f"    step {t:5d}: {dumps(r(flat(hist[t][1]), 3))}")
print("  final knobs, 4 decimals:")
for nm, a in zip(names, P_end):
    print(f"    {nm}: {dumps(r(a))}")
Zf, Hf, pf = xor_forward(P_end)
for xi, ti, hi, pi in zip(X4, T4, Hf, pf):
    print(f"  input {r(xi, 0)} (right answer {ti:.0f}): hidden outputs (the point's new position) {r(hi, 3)}, output {pi:.4f}")
print(f"  solved: {solves(P_end)}; final loss {log_loss(pf, T4):.4f}")
off = [[r(X4[i], 0) for i in range(4) if Hf[i, j] < 0.5] for j in range(2)]
print(f"  its own rule: hidden neuron 1 switches off (below 0.5) only for {off[0]}, neuron 2 only for {off[1]}; "
      f"the output fires when either one is off (weights {r(P_end[2][:, 0], 2)}, bias {P_end[3][0]:.2f})")
w2f, b2f = P_end[2][:, 0], P_end[3][0]
print(f"  in the hidden space, the output's 0.5 line is {w2f[0]:.3f} x h1 + {w2f[1]:.3f} x h2 + {b2f:.3f} = 0, "
      f"i.e. h1 + h2 = {-b2f / w2f.mean():.3f} (using the mean weight {w2f.mean():.3f}); compare AI09's hand-set line h1 - 2 x h2 = 0.5")
g = np.linspace(-0.5, 1.5, 21)
grid = np.array([[xor_forward(P_end, np.array([[a, b_]]))[2][0] for a in g] for b_ in g])
print("  output over the input square, x1 and x2 from -0.5 to 1.5 in steps of 0.1 (rows: x2 from -0.5 up):")
print("  " + dumps(r(grid, 2)))
# the same training in PyTorch, with loss.backward() doing the backward pass
torch.manual_seed(SHOW)
l1, l2 = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)
Xt, Tt = torch.tensor(X4), torch.tensor(T4)
params = list(l1.parameters()) + list(l2.parameters())
for _ in range(STEPS):
    out = torch.sigmoid(l2(torch.sigmoid(l1(Xt))))[:, 0]
    loss_t = torch.nn.functional.binary_cross_entropy(out, Tt)
    loss_t.backward()
    with torch.no_grad():
        for prm in params:
            prm -= LR * prm.grad
            prm.grad.zero_()
P_torch = [l1.weight.detach().numpy().T, l1.bias.detach().numpy(), l2.weight.detach().numpy().T, l2.bias.detach().numpy()]
print(f"  check, the same run in PyTorch (loss.backward(), then each knob -= {LR} x grad, then zero the grads): "
      f"max difference in the final knobs {max(np.abs(a - c).max() for a, c in zip(P_end, P_torch)):.1e}")
fails = [s for s in range(100) if not ok_sig[s]]
print(f"100 random starts (seeds 0-99), same learning rate and steps: {sum(ok_sig)} of 100 solve XOR; {len(fails)} get stuck: seeds {fails}")
half_stuck = 0
for s in fails:
    pf_ = xor_forward(train_xor(s)[0])[2]
    near_half = int((np.abs(pf_ - 0.5) < 0.05).sum())
    near_right = int((np.abs(pf_ - T4) < 0.05).sum())
    half_stuck += int(near_half == 2 and near_right == 2)
    print(f"  stuck, seed {s:2d}: outputs {r(pf_, 3)}, loss {log_loss(pf_, T4):.4f}; outputs within 0.05 of 0.5: {near_half}, "
          f"within 0.05 of the right answer: {near_right}")
print(f"  stuck runs with exactly two outputs right and two frozen near 0.5: {half_stuck} of {len(fails)} "
      f"(their loss is near log(2) / 2 = {np.log(2) / 2:.4f})")
ok_relu, dead_relu = [], []
for s in range(100):
    Pr = train_xor(s, act="relu")[0]
    ok_relu.append(solves(Pr, "relu"))
    Hr = xor_forward(Pr, act="relu")[1]
    dead_relu.append(int((Hr.max(axis=0) == 0).sum()))
fail_r = [s for s in range(100) if not ok_relu[s]]
print(f"the same 100 starts with ReLU hidden neurons (AI09's activation): {sum(ok_relu)} of 100 solve XOR; of the {len(fail_r)} stuck, "
      f"{sum(1 for s in fail_r if dead_relu[s] > 0)} end with a dead hidden neuron (output 0 for all 4 inputs, so no blame reaches its weights)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 5. vanishing gradients: how much blame reaches each layer of AI09's ten-layer ring network, at the start ==")
Xr, yr = make_circles(n_samples=1000, noise=0.08, factor=0.5, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.3, random_state=0, stratify=yr)
SIZES = [2] + [8] * 10 + [1]
print(f"data: AI09's two rings, the {len(Xtr)} training points; network: 2 inputs, 10 hidden layers of 8, 1 output (AI09's shape)")


def sklearn_start(activation, seed=0):
    """scikit-learn MLPClassifier's starting weights (Glorot-uniform; factor 2 for sigmoid, 6 otherwise), from RandomState(seed)."""
    rs = np.random.RandomState(seed)
    Ws, bs = [], []
    for fi, fo in zip(SIZES[:-1], SIZES[1:]):
        bound = np.sqrt((2.0 if activation == "logistic" else 6.0) / (fi + fo))
        Ws.append(rs.uniform(-bound, bound, (fi, fo)))
        bs.append(rs.uniform(-bound, bound, fo))
    return Ws, bs


for act in ("logistic", "relu"):                           # check against scikit-learn itself (a 1e-15 learning rate: no movement)
    m = MLPClassifier(hidden_layer_sizes=(8,) * 10, activation=act, solver="sgd", learning_rate_init=1e-15, momentum=0.0,
                      max_iter=1, random_state=0).fit(Xtr, ytr)
    Ws, bs = sklearn_start(act)
    diff = max(max(np.abs(a - c).max() for a, c in zip(m.coefs_, Ws)), max(np.abs(a - c).max() for a, c in zip(m.intercepts_, bs)))
    print(f"check: these are AI09's starting weights ({'sigmoid' if act == 'logistic' else act}): max difference from scikit-learn's {diff:.1e}")


def normal_start(std_of_fan_in, seed=0):
    rng = np.random.default_rng(seed)
    return ([rng.normal(0, std_of_fan_in(fi), (fi, fo)) for fi, fo in zip(SIZES[:-1], SIZES[1:])],
            [np.zeros(fo) for fo in SIZES[1:]])


def layer_blame(Ws, bs, act):
    """Mean |blame| (|d loss / d weighted sum|) at each layer's neurons, and mean |gradient| of each layer's weights."""
    Wt = [torch.tensor(W, requires_grad=True) for W in Ws]
    bt = [torch.tensor(b_, requires_grad=True) for b_ in bs]
    a, zs, slopes, spread = torch.tensor(Xtr), [], [], []
    for i, (W, b_) in enumerate(zip(Wt, bt)):
        z_ = a @ W + b_
        z_.retain_grad()
        zs.append(z_)
        if i < len(Wt) - 1:
            a = torch.sigmoid(z_) if act == "logistic" else torch.relu(z_)
            spread.append(a.std(dim=0).mean().item())
            if act == "logistic":
                slopes.append((a * (1 - a)).mean().item())
    loss_t = torch.nn.functional.binary_cross_entropy_with_logits(zs[-1][:, 0], torch.tensor(ytr, dtype=torch.float64))
    loss_t.backward()
    blame = np.array([z_.grad.abs().mean().item() for z_ in zs])
    gw = np.array([W.grad.abs().mean().item() for W in Wt])
    norm = torch.sqrt(sum((W.grad ** 2).sum() + (b_.grad ** 2).sum() for W, b_ in zip(Wt, bt))).item()
    return dict(loss=loss_t.item(), rel=blame / blame[-1], gw=gw, slopes=slopes, spread=spread, norm=norm, Wt=Wt, bt=bt)


runs = {
    "sigmoid, AI09's start": layer_blame(*sklearn_start("logistic"), "logistic"),
    "ReLU, AI09's start": layer_blame(*sklearn_start("relu"), "relu"),
    "ReLU, He start (std = sqrt(2 / fan-in))": layer_blame(*normal_start(lambda n: np.sqrt(2 / n)), "relu"),
    "ReLU, weights twice He's size (std = 2 x sqrt(2 / fan-in))": layer_blame(*normal_start(lambda n: 2 * np.sqrt(2 / n)), "relu"),
}
print("blame reaching each layer, relative to the output's (output = 1); order: hidden layers 1-10, then the output:")
for nm, R in runs.items():
    print(f"  {nm}: {dumps([float(f'{v:.3g}') for v in R['rel']])}")
print("mean |gradient| of each weight layer's knobs (layer 1 = inputs -> hidden 1, ..., layer 11 = hidden 10 -> output):")
for nm, R in runs.items():
    print(f"  {nm}: {dumps([float(f'{v:.3g}') for v in R['gw']])}; first / last = {R['gw'][0] / R['gw'][-1]:.2e}")
Rs = runs["sigmoid, AI09's start"]
print(f"sigmoid network: average sigmoid slope at each hidden layer {r(Rs['slopes'], 3)} (never above 0.25)")
print(f"  blame shrinks by about x {(Rs['rel'][0]) ** (1 / 10):.3f} per layer (slope times the small weights); "
      f"at hidden layer 1 it is {Rs['rel'][0]:.2e} of the output's; 0.25^10 = {0.25 ** 10:.2e}")
print(f"  spread of each hidden layer's outputs across the 700 points (mean std per neuron): {dumps([float(f'{v:.3g}') for v in Rs['spread']])}")
print("AI09's results for these networks (AI09 code/visual_data.txt, section 6, 2,000 passes): 10 hidden layers: sigmoid 50.0%, "
      "tanh 100.0%, ReLU 100.0%; sigmoid loss flat at 0.6932")
print(f"starting loss: " + "; ".join(f"{nm} {R['loss']:.4f}" for nm, R in runs.items()))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 6. exploding gradients, and gradient clipping ==")
Rx = runs["ReLU, weights twice He's size (std = 2 x sqrt(2 / fan-in))"]
print(f"ReLU with weights twice He's size: blame at hidden layer 1 is {Rx['rel'][0]:.1f} x the output's; growth about x "
      f"{Rx['rel'][0] ** (1 / 10):.2f} per layer going backward; starting loss {Rx['loss']:.2f} (a coin flip scores 0.6931)")
print(f"size (norm) of the whole gradient, all {sum(W.numel() + b_.numel() for W, b_ in zip(Rx['Wt'], Rx['bt']))} knobs: "
      + "; ".join(f"{nm} {R['norm']:.3g}" for nm, R in runs.items()))
before = torch.nn.utils.clip_grad_norm_(Rx["Wt"] + Rx["bt"], max_norm=1.0)
after = torch.sqrt(sum((p_.grad ** 2).sum() for p_ in Rx["Wt"] + Rx["bt"])).item()
print(f"gradient clipping (torch.nn.utils.clip_grad_norm_, max_norm=1.0): norm {before.item():.1f} -> {after:.4f}; "
      f"same direction, smaller step")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 7. why backprop: every gradient in one backward pass, vs a nudge test per knob ==")
Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16
Xdtr, Xdte, ydtr, ydte = train_test_split(Xd, yd, test_size=0.25, random_state=0)       # AI08 / AI09's split
Xdt, ydt = torch.tensor(Xdtr), torch.tensor(ydtr)
print(f"data: {len(Xdtr):,} training images of handwritten digits (AI09's network shape); timings on one CPU thread, median of repeats")


def make_mlp(sizes, seed=0):
    torch.manual_seed(seed)
    mods = []
    for i, (fi, fo) in enumerate(zip(sizes[:-1], sizes[1:])):
        mods.append(torch.nn.Linear(fi, fo))
        if i < len(sizes) - 2:
            mods.append(torch.nn.ReLU())
    return torch.nn.Sequential(*mods)


def median_time(fn, repeats):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def cost_report(sizes, sample=None):
    net = make_mlp(sizes)
    params = list(net.parameters())
    n = sum(p_.numel() for p_ in params)
    lossf = torch.nn.CrossEntropyLoss()

    def fwd():
        with torch.no_grad():
            return lossf(net(Xdt), ydt).item()

    def fwd_bwd():
        net.zero_grad()
        lossf(net(Xdt), ydt).backward()

    fwd_bwd()
    grad = torch.cat([p_.grad.ravel() for p_ in params]).clone()
    t_f = median_time(fwd, 50)
    t_fb = median_time(fwd_bwd, 50)
    flat_params = [(p_, i) for p_ in params for i in range(p_.numel())]
    idx = np.arange(n) if sample is None else np.random.default_rng(0).choice(n, size=sample, replace=False)
    h_ = 1e-6
    base = fwd()
    t0 = time.perf_counter()
    est = []
    for k_ in idx:
        p_, i = flat_params[k_]
        with torch.no_grad():
            old = p_.view(-1)[i].item()
            p_.view(-1)[i] = old + h_
            est.append((fwd() - base) / h_)
            p_.view(-1)[i] = old
    t_nudge = time.perf_counter() - t0
    err = np.abs(np.array(est) - grad.numpy()[idx]).max()
    label = " -> ".join(str(s) for s in sizes)
    print(f"network {label} (ReLU): {n:,} weights and biases")
    print(f"  backprop: 1 forward + 1 backward pass for all {n:,} gradients: {t_fb * 1000:.2f} ms (one forward alone: {t_f * 1000:.2f} ms; "
          f"forward + backward = {t_fb / t_f:.1f} forward passes' time)")
    if sample is None:
        print(f"  nudge test: 1 + {n:,} = {n + 1:,} forward passes, one per knob: {t_nudge * 1000:.0f} ms, {t_nudge / t_fb:,.0f} x slower; "
              f"largest difference from backprop's gradients {err:.1e} (the nudge test is only approximate)")
    else:
        full = t_nudge / len(idx) * n
        print(f"  nudge test on {len(idx):,} randomly chosen knobs: {t_nudge * 1000:.0f} ms; largest difference from backprop {err:.1e}")
        print(f"  EXTRAPOLATED to all {n:,} knobs ({n + 1:,} forward passes): about {full:.0f} s, about {full / t_fb:,.0f} x slower than backprop")
    return n


n_small = cost_report([64, 16, 10])
n_big = cost_report([64, 512, 512, 10], sample=1000)
print("ARITHMETIC (not a measurement): a network with 1,000,000,000 knobs would need 1,000,000,001 forward passes for one nudge-test "
      "gradient; backprop still needs one forward and one backward pass")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 8. autograd: PyTorch records the graph as the code runs, then walks it backward ==")
wt = torch.tensor(0.5, requires_grad=True)
bt = torch.tensor(-1.5, requires_grad=True)
lt = -torch.log(torch.sigmoid(wt * 3.0 + bt))
chain, fn = [], lt.grad_fn
while fn is not None:
    chain.append(type(fn).__name__)
    nxt = [f for f, _ in fn.next_functions if f is not None and type(f).__name__ != "AccumulateGrad"]
    fn = nxt[0] if nxt else None
print("the recorded graph for the hands-on neuron, from the loss back toward w (loss.grad_fn, then .next_functions):")
print("  " + " ; ".join(chain))
print("  (Neg = the minus sign, Log = log, Sigmoid = sigmoid, Add = + b, Mul = w x 3; then AccumulateGrad writes into w.grad and b.grad)")
vals = []
for _ in range(3):
    (-torch.log(torch.sigmoid(wt * 3.0 + bt))).backward()
    vals.append(round(wt.grad.item(), 4))
print(f"w.grad after 1, 2, 3 backward calls without zeroing: {vals} (it adds up)")
wt.grad.zero_()
(-torch.log(torch.sigmoid(wt * 3.0 + bt))).backward()
print(f"after w.grad.zero_() and one more backward: {wt.grad.item():.4f}")
print("a training step in PyTorch: optimizer.zero_grad(); loss.backward(); optimizer.step()  (the optimizers themselves: AI11)")
