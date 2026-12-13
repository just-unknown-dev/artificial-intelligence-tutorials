# AI11 visual data: the real numbers behind the episode's pictures (everything except the GPU timings, which come
# from gpu_timing.py, run with a CUDA build of PyTorch).
# Data:
#   - The handwritten digits bundled with scikit-learn (load_digits: 1,797 images, 8 x 8 pixels; UCI Optical Recognition
#     of Handwritten Digits, CC BY 4.0). AI08 / AI09's split (train_test_split(test_size=0.25, random_state=0): 1,347
#     training and 450 test images), then the 1,347 split again (test_size=0.2, random_state=0) into 1,077 training and 270
#     validation images, as in the hands-on (train_digits.py).
#   - Made-up data from stated rules: a long, narrow 2-D valley, f(x, y) = 0.02 x^2 + 2 y^2, for the optimizers' paths
#     (section 2); AI09's two rings (make_circles(n_samples=1000, noise=0.08, factor=0.5, random_state=0), the same 700 /
#     300 split) for normalization (section 6).
# The network is AI10's larger digit reader: 64 -> 512 (ReLU) -> 512 (ReLU) -> 10, 301,066 weights and biases, PyTorch's
# default start from torch.manual_seed(seed). The digits runs are float32 (how networks are trained); the valley and the
# rings are float64 (as in AI10). Seeds are fixed and everything runs on one CPU thread, so reruns match, except the
# timings in section 1, which are measured on this machine and vary a little run to run.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn torch)

import copy
import json
import math
import time

import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits, make_circles
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)                                   # reproducible float32 sums, and steadier timings


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=4):
    """Round a number or array for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def g3(v):
    """3 significant figures, keeping inf and nan as strings for JSON."""
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float(f"{v:.3g}")


# ---------------------------------------------------------------------------------------------------------
X, y = load_digits(return_X_y=True)
X_tr_all, X_te, y_tr_all, y_te = train_test_split(X / 16, y, test_size=0.25, random_state=0)       # AI08 / AI09's split
X_tr, X_va, y_tr, y_va = train_test_split(X_tr_all, y_tr_all, test_size=0.2, random_state=0)       # + a validation set
Xtr, Xva, Xte = (torch.tensor(a, dtype=torch.float32) for a in (X_tr, X_va, X_te))
ytr, yva, yte = (torch.tensor(a) for a in (y_tr, y_va, y_te))
lossf = nn.CrossEntropyLoss()
SIZES = (64, 512, 512, 10)


def make_net(sizes=SIZES, seed=0, drop=0.0):
    torch.manual_seed(seed)
    mods = []
    for i, (fi, fo) in enumerate(zip(sizes[:-1], sizes[1:])):
        mods.append(nn.Linear(fi, fo))
        if i < len(sizes) - 2:
            mods.append(nn.ReLU())
            if drop:
                mods.append(nn.Dropout(drop))
    return nn.Sequential(*mods)


def evaluate(model, Xs, ys):
    model.eval()
    with torch.no_grad():
        out = model(Xs)
        return lossf(out, ys).item(), (out.argmax(1) == ys).float().mean().item()


def train(model, opt, bs, epochs, Xs=Xtr, ys=ytr, data_seed=0, sched=None, clip=None):
    """Shuffled mini-batches. Returns per-epoch (train loss, train acc, val loss, val acc) measured after each epoch in
    eval mode (index 0 = before training), the loss of every update, and the time of each epoch's batch loop."""
    g = torch.Generator().manual_seed(data_seed)
    hist = [evaluate(model, Xs, ys) + evaluate(model, Xva, yva)]
    steps, times, t = [], [], 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xs), generator=g)
        t0 = time.perf_counter()
        for idx in perm.split(bs):
            if sched is not None:
                for pg in opt.param_groups:
                    pg["lr"] = sched(t)
            opt.zero_grad()
            loss = lossf(model(Xs[idx]), ys[idx])
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            steps.append(loss.item())
            t += 1
        times.append(time.perf_counter() - t0)
        hist.append(evaluate(model, Xs, ys) + evaluate(model, Xva, yva))
    return hist, steps, times


def first_bad(values):
    return next((i + 1 for i, v in enumerate(values) if not math.isfinite(v)), None)


# ---------------------------------------------------------------------------------------------------------
print("== 0. the data and the network ==")
print(f"digits: {len(X)} images of 8 x 8 pixels; AI08 / AI09's split: {len(X_tr_all):,} training + {len(X_te)} test; "
      f"the 1,347 split again: {len(X_tr):,} training + {len(X_va)} validation (the test set stays locked away)")
net0 = make_net()
n_knobs = sum(p.numel() for p in net0.parameters())
print(f"network 64 -> 512 -> 512 -> 10 (ReLU; AI10's larger digit reader): {n_knobs:,} weights and biases "
      f"(64 x 512 + 512 = 33,280; 512 x 512 + 512 = 262,656; 512 x 10 + 10 = 5,130)")
print(f"one epoch = one pass over all {len(X_tr):,} training images; with mini-batches of 32 that is "
      f"{math.ceil(len(X_tr) / 32)} steps (iterations): {len(X_tr) // 32} batches of 32 and one of {len(X_tr) % 32}")
l0, a0 = evaluate(net0, Xtr, ytr)
print(f"random start (torch.manual_seed(0), PyTorch's default nn.Linear start): training loss {l0:.4f} "
      f"(a uniform guess over 10 digits scores ln 10 = {math.log(10):.4f}); validation accuracy {evaluate(net0, Xva, yva)[1]:.1%}")
print("a batch is a tensor: images (32, 64) -> layer 1 weights (64 x 512) -> (32, 512) -> (32, 512) -> scores (32, 10)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 1. epochs, steps and batch size: plain SGD, learning rate 0.1, 10 epochs, the same random start ==")
print("training loss per epoch = loss on all 1,077 training images after each epoch (index 0 = the start); "
      "times: the batch loop only, one CPU thread, median of the 10 epochs")
bs_runs = {}
for bs in (1077, 32, 1):
    model = make_net()
    hist, steps, times = train(model, torch.optim.SGD(model.parameters(), lr=0.1), bs, 10)
    bs_runs[bs] = (hist, steps)
    name = {1077: "full batch (1,077)", 32: "mini-batch of 32", 1: "batch of 1"}[bs]
    print(f"{name}: {len(steps) // 10:,} step{'s' if len(steps) > 10 else ''} per epoch, {len(steps):,} steps in all; time per epoch {np.median(times) * 1000:.1f} ms "
          f"({np.median(times) / len(X_tr) * 1e6:.1f} microseconds per image)")
    print(f"  training loss per epoch {dumps(r([h[0] for h in hist]))}")
    print(f"  validation accuracy per epoch {dumps(r([h[3] for h in hist]))}")
print("loss of each update (the mini-batch's own loss, before its step), for the 'noisy steps' picture:")
print(f"  mini-batch of 32, all 340 updates (10 epochs): {dumps(r(bs_runs[32][1], 3))}")
print(f"  batch of 1, the first 340 updates (a third of epoch 1): {dumps(r(bs_runs[1][1][:340], 3))}")
print(f"  full batch, all 10 updates: {dumps(r(bs_runs[1077][1], 4))}")
s1 = np.array(bs_runs[1][1])
print(f"  batch of 1, mean update loss per epoch: {dumps(r(s1.reshape(10, -1).mean(1), 3))}; "
      f"its updates in epoch 10 range from {s1[-1077:].min():.5f} to {s1[-1077:].max():.2f}")
# how well a mini-batch's gradient points the same way as the full gradient, at the start
model = make_net()


def flat_grad(idx):
    model.zero_grad()
    lossf(model(Xtr[idx]), ytr[idx]).backward()
    return torch.cat([p.grad.ravel() for p in model.parameters()]).clone()


full_g = flat_grad(torch.arange(len(Xtr)))
perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))
agree = {}
for bs in (1, 8, 32, 128):
    idxs = list(perm.split(bs))[:min(32, len(Xtr) // bs)]
    agree[bs] = [nn.functional.cosine_similarity(flat_grad(i), full_g, dim=0).item() for i in idxs]
print("at the start: how closely a mini-batch's gradient points the same way as the full 1,077-image gradient "
      "(cosine similarity, 1 = the same direction; mean over the first batches of a shuffle):")
print("  " + "; ".join(f"batch of {bs}: {np.mean(v):.2f} (over {len(v)} batches)" for bs, v in agree.items()))
print()

# ---------------------------------------------------------------------------------------------------------
print("== 2. optimizers on a made-up valley: f(x, y) = 0.02 x^2 + 2 y^2, start (-8, 2), the bottom at (0, 0) ==")
torch.set_default_dtype(torch.float64)


def valley(p):
    return 0.02 * p[0] ** 2 + 2 * p[1] ** 2


print("across the valley (y) it curves 100 x more sharply than along it (x): slopes at the start "
      "(-0.32, 8.00), 25 x steeper across; plain gradient descent blows up across it for any learning rate above 0.5")


def valley_run(make_opt, steps=300):
    p = torch.tensor([-8.0, 2.0], requires_grad=True)
    opt = make_opt([p])
    pts, ls = [r(p.tolist(), 3)], [valley(p).item()]
    for _ in range(steps):
        opt.zero_grad()
        valley(p).backward()
        opt.step()
        pts.append(r(p.tolist(), 3))
        ls.append(valley(p).item())
    return pts, ls


def settle(ls, th=0.01):
    """The first step from which the loss stays below th (None: never within the run)."""
    if not all(math.isfinite(v) for v in ls):
        return None
    for i in range(len(ls)):
        if max(ls[i:]) < th:
            return i
    return None


OPTS = {
    "plain gradient descent (SGD)": lambda lr: (lambda ps: torch.optim.SGD(ps, lr=lr)),
    "momentum 0.9": lambda lr: (lambda ps: torch.optim.SGD(ps, lr=lr, momentum=0.9)),
    "Adam (default betas 0.9, 0.999)": lambda lr: (lambda ps: torch.optim.Adam(ps, lr=lr)),
}
GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0]
print("steps until the loss stays below 0.01 (the bottom), for each learning rate in a grid, 300 steps max "
      "(None = never: too slow, or bounced or blew up):")
best_lr = {}
for name, mk in OPTS.items():
    res = [(lr, settle(valley_run(mk(lr))[1])) for lr in GRID]
    ok = [(s, lr) for lr, s in res if s is not None]
    best_lr[name] = min(ok)[1]
    print(f"  {name}: {dumps([[lr, s] for lr, s in res])}; best: learning rate {best_lr[name]}, {min(ok)[0]} steps; "
          f"works for learning rates {min(l_ for _, l_ in ok)} to {max(l_ for _, l_ in ok)}")
print("the paths at each optimizer's best learning rate, [x, y] after every step (step 0 = the start):")
for name, mk in OPTS.items():
    pts, ls = valley_run(mk(best_lr[name]), 150)
    print(f"  {name}, learning rate {best_lr[name]}: settles at step {settle(valley_run(mk(best_lr[name]))[1])}; "
          f"at step 30: ({pts[30][0]}, {pts[30][1]}), loss {ls[30]:.4f}; at step 60: ({pts[60][0]}, {pts[60][1]}), loss {ls[60]:.4f}")
    print(f"    path, steps 0-150: {dumps(pts)}")
    print(f"    loss, steps 0-150: {dumps([g3(v) for v in ls])}")
pts, ls = valley_run(OPTS["plain gradient descent (SGD)"](0.55), 15)
print(f"  plain gradient descent, learning rate 0.55 (just past its limit): flies out across the valley: "
      f"path {dumps(pts)}; loss {dumps([g3(v) for v in ls])}")
pts, _ = valley_run(OPTS["Adam (default betas 0.9, 0.999)"](0.5), 3)
print(f"  Adam's first steps at learning rate 0.5: {dumps(pts)} (its first step moves each knob by exactly the "
      f"learning rate, whatever its slope: it divides by the slope's own size)")
torch.set_default_dtype(torch.float32)
print()

# ---------------------------------------------------------------------------------------------------------
print("== 3. optimizers on the digits: same network, same start, same shuffles, mini-batches of 32, 20 epochs ==")
OPT3 = [("SGD, learning rate 0.01", lambda ps: torch.optim.SGD(ps, lr=0.01)),
        ("momentum 0.9, learning rate 0.01", lambda ps: torch.optim.SGD(ps, lr=0.01, momentum=0.9)),
        ("Adam, learning rate 0.001 (its default)", lambda ps: torch.optim.Adam(ps, lr=0.001))]
for name, mk in OPT3:
    model = make_net()
    hist, steps, _ = train(model, mk(model.parameters()), 32, 20)
    print(f"{name}:")
    print(f"  training loss per epoch (0-20) {dumps(r([h[0] for h in hist]))}")
    print(f"  validation accuracy per epoch (0-20) {dumps(r([h[3] for h in hist]))}")
    print(f"  after 20 epochs: training loss {hist[-1][0]:.4f}, validation accuracy {hist[-1][3]:.1%}")
print("each optimizer tuned: a grid of learning rates, 20 epochs each (validation accuracy after epoch 20):")
GRID3 = [("SGD", lambda lr: (lambda ps: torch.optim.SGD(ps, lr=lr)), (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)),
         ("momentum 0.9", lambda lr: (lambda ps: torch.optim.SGD(ps, lr=lr, momentum=0.9)), (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)),
         ("Adam", lambda lr: (lambda ps: torch.optim.Adam(ps, lr=lr)), (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03))]
for name, mk, lrs in GRID3:
    res = []
    for lr in lrs:
        model = make_net()
        hist, _, _ = train(model, mk(lr)(model.parameters()), 32, 20)
        res.append((lr, hist[-1][0], hist[-1][3]))
    top = max(res, key=lambda t_: t_[2])
    print(f"  {name}: " + "; ".join(f"lr {lr}: loss {lo:.4f}, {ac:.1%}" for lr, lo, ac in res)
          + f"  -> best: lr {top[0]}, {top[2]:.1%}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 4. the learning rate: plain SGD, mini-batches of 32, the same start and shuffles, 10 epochs (340 steps) ==")
print("first step whose loss is not a number (inf or nan), training loss after epoch 10, validation accuracy:")
lr_runs = {}
for lr in (0.001, 0.01, 0.1, 1.0, 2.0, 3.0, 5.0, 10.0):
    model = make_net()
    hist, steps, _ = train(model, torch.optim.SGD(model.parameters(), lr=lr), 32, 10)
    lr_runs[lr] = (hist, steps)
    bad = first_bad(steps)
    print(f"  lr {lr}: breaks at step {bad}; training loss {hist[-1][0]:.4f}, validation accuracy {hist[-1][3]:.1%}")
print("loss of the first 40 updates:")
for lr in (0.01, 0.1, 5.0):
    print(f"  lr {lr}: {dumps([g3(v) for v in lr_runs[lr][1][:40]])}")
print("training loss per epoch (0-10):")
for lr in (0.01, 0.1, 1.0):
    print(f"  lr {lr}: {dumps(r([h[0] for h in lr_runs[lr][0]]))}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 5. warmup and decay: Adam at a learning rate of 0.1 (100 x its default), mini-batches of 32, 20 epochs (680 steps) ==")
EPOCHS5, SPE = 20, math.ceil(len(X_tr) / 32)
TOTAL, WARM, PEAK = EPOCHS5 * SPE, SPE, 0.1


def schedule(kind):
    def lr_at(t):                                          # t = 0 for the first step
        if kind == "constant":
            return PEAK
        if kind == "cosine decay only":
            return PEAK * 0.5 * (1 + math.cos(math.pi * t / TOTAL))
        if t < WARM:                                       # linear warmup over the first epoch (34 steps)
            return PEAK * (t + 1) / WARM
        return PEAK * 0.5 * (1 + math.cos(math.pi * (t - WARM) / (TOTAL - WARM)))   # then cosine decay to 0
    return lr_at


f = schedule("warmup + cosine")
print(f"schedule: linear warmup over the first {WARM} steps (one epoch) up to {PEAK}, then cosine decay to 0 at step {TOTAL}")
print("  learning rate at steps 1, 2, 3, 10, 17, 34, 35, 100, 200, 357, 500, 600, 680: "
      + dumps([float(f"{f(t - 1):.5f}") for t in (1, 2, 3, 10, 17, 34, 35, 100, 200, 357, 500, 600, 680)]))
print(f"  every 10th step (steps 1, 11, 21, ..., 671, then 680): {dumps([float(f'{f(t):.5f}') for t in list(range(0, TOTAL, 10)) + [TOTAL - 1]])}")
for kind in ("constant", "cosine decay only", "warmup + cosine"):
    model = make_net()
    hist, steps, _ = train(model, torch.optim.Adam(model.parameters(), lr=PEAK), 32, EPOCHS5, sched=schedule(kind))
    print(f"{kind}: largest update loss {max(steps):.2f} (at step {int(np.argmax(steps)) + 1}); "
          f"after 20 epochs: training loss {hist[-1][0]:.4f}, validation accuracy {hist[-1][3]:.1%}")
    print(f"  loss of the first 40 updates {dumps(r(steps[:40], 2))}")
    print(f"  training loss per epoch (0-20) {dumps(r([h[0] for h in hist]))}")
    print(f"  validation accuracy per epoch (0-20) {dumps(r([h[3] for h in hist]))}")
print("for reference, Adam at its default 0.001 with no schedule: section 3")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 6. starting weights and normalization ==")
model = make_net()
with torch.no_grad():
    for p in model.parameters():
        p.fill_(0.01)                                      # every weight and bias the same: no randomness at all
hist, _, _ = train(model, torch.optim.Adam(model.parameters(), lr=0.001), 32, 10)
W1 = model[0].weight.detach()
print(f"the digits network started with every weight and bias = 0.01 (Adam 0.001, 10 epochs): training loss per epoch "
      f"{dumps(r([h[0] for h in hist], 3))}; validation accuracy {hist[-1][3]:.1%}; its 512 first-layer neurons are still "
      f"identical (largest difference between any two: {(W1 - W1[0]).abs().max().item():.1e}): they all get the same gradient, so they never split up")
print("the random start (section 3, Adam): 98.9% after 20 epochs")
print("AI09's ten-layer sigmoid ring network (2 -> 8 x 10 -> 1), AI09's exact starting weights (scikit-learn's Glorot start, "
      "RandomState(0)), trained in PyTorch with Adam 0.001, batches of 200, 2,000 passes, float64; with and without a "
      "normalization layer after each hidden layer's weighted sum:")
torch.set_default_dtype(torch.float64)
Xr, yr = make_circles(n_samples=1000, noise=0.08, factor=0.5, random_state=0)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.3, random_state=0, stratify=yr)
Xr_tr, Xr_te = torch.tensor(Xr_tr), torch.tensor(Xr_te)
yr_tr, yr_te = torch.tensor(yr_tr, dtype=torch.float64), torch.tensor(yr_te, dtype=torch.float64)
RSIZES = [2] + [8] * 10 + [1]


def ring_net(norm):
    rs = np.random.RandomState(0)
    mods, lins = [], []
    for i, (fi, fo) in enumerate(zip(RSIZES[:-1], RSIZES[1:])):
        bound = np.sqrt(2.0 / (fi + fo))                   # scikit-learn's start for the logistic activation
        W, b = rs.uniform(-bound, bound, (fi, fo)), rs.uniform(-bound, bound, fo)
        lin = nn.Linear(fi, fo)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(W.T))
            lin.bias.copy_(torch.tensor(b))
        mods.append(lin)
        lins.append(lin)
        if i < len(RSIZES) - 2:
            if norm == "batch norm":
                mods.append(nn.BatchNorm1d(fo))
            if norm == "layer norm":
                mods.append(nn.LayerNorm(fo))
            mods.append(nn.Sigmoid())
    return nn.Sequential(*mods), lins


blossf = nn.BCEWithLogitsLoss()
CHECK = (1, 10, 50, 100, 200, 500, 1000, 2000)
for norm in ("none", "batch norm", "layer norm"):
    model, lins = ring_net(norm)
    zs = []

    def keep(mod, inp, out):
        out.retain_grad()
        zs.append(out)

    hooks = [lin.register_forward_hook(keep) for lin in lins]
    model.train()
    l_start = blossf(model(Xr_tr)[:, 0], yr_tr)
    l_start.backward()
    for h_ in hooks:
        h_.remove()
    blame = np.array([z.grad.abs().mean().item() for z in zs])
    print(f"{norm}: starting loss {l_start.item():.4f}; blame reaching each layer at the start, relative to the output's "
          f"(hidden 1-10, output; AI10's measure): {dumps([g3(v) for v in blame / blame[-1]])}")
    model, _ = ring_net(norm)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(0)
    curve, accs = [], []
    for ep in range(1, 2001):
        model.train()
        for idx in torch.randperm(700, generator=g).split(200):
            opt.zero_grad()
            blossf(model(Xr_tr[idx])[:, 0], yr_tr[idx]).backward()
            opt.step()
        if ep == 1 or ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                curve.append(blossf(model(Xr_tr)[:, 0], yr_tr).item())
                if ep in CHECK:
                    accs.append((ep, (((model(Xr_te)[:, 0] > 0).double() == yr_te).double().mean().item())))
    print(f"  training loss at pass 1, then every 10 passes to 2,000: {dumps(r(curve))}")
    print(f"  test accuracy (300 points) at passes {dumps([e for e, _ in accs])}: {dumps(r([a for _, a in accs], 4))}")
torch.set_default_dtype(torch.float32)
print()

# ---------------------------------------------------------------------------------------------------------
print("== 7. overfitting, early stopping and dropout: the digits network on only 200 training images, Adam 0.001, "
      "mini-batches of 32, 200 epochs ==")
X200, y200 = Xtr[:200], ytr[:200]
print(f"200 training images (the first 200 of the 1,077; digits 0-9: {dumps(np.bincount(y200.numpy()).tolist())}), "
      f"the same 270 validation images")
drop_runs = {}
for drop in (0.0, 0.5):
    model = make_net(drop=drop)
    hist, _, _ = train(model, torch.optim.Adam(model.parameters(), lr=0.001), 32, 200, Xs=X200, ys=y200)
    drop_runs[drop] = (model, hist)
    va = [h[2] for h in hist]
    b = int(np.argmin(va))
    label = "no dropout" if drop == 0 else f"dropout {drop} after each hidden layer"
    print(f"{label}: validation loss lowest at epoch {b} ({va[b]:.4f}, validation accuracy {hist[b][3]:.1%}); "
          f"at epoch 200: validation loss {va[-1]:.4f} ({va[-1] / va[b] - 1:+.0%}), validation accuracy {hist[-1][3]:.1%}, "
          f"training loss {hist[-1][0]:.4f}, training accuracy {hist[-1][1]:.1%}")
    print(f"  training loss per epoch (0-200) {dumps(r([h[0] for h in hist]))}")
    print(f"  validation loss per epoch (0-200) {dumps(r([h[2] for h in hist]))}")
    print(f"  validation accuracy per epoch (0-200) {dumps(r([h[3] for h in hist]))}")
print("the same comparison from seeds 0, 1, 2 (start and shuffles): lowest validation loss (epoch)")
for drop in (0.0, 0.5):
    res = []
    for seed in (0, 1, 2):
        model = make_net(seed=seed, drop=drop)
        hist, _, _ = train(model, torch.optim.Adam(model.parameters(), lr=0.001), 32, 200, Xs=X200, ys=y200, data_seed=seed)
        va = [h[2] for h in hist]
        res.append(f"{min(va):.4f} ({int(np.argmin(va))})")
    print(f"  {'no dropout' if drop == 0 else 'dropout 0.5'}: {'; '.join(res)}")
model = drop_runs[0.5][0]
with torch.no_grad():
    model.eval()
    k = int(torch.softmax(model(Xva), 1).max(1).values.argmin())     # the validation image it is least sure about
    img, lab = Xva[k:k + 1], yva[k].item()

    def answer():
        pr = torch.softmax(model(img), 1)[0]
        return [int(pr.argmax()), round(pr.max().item(), 4)]

    model.train()
    tr_a = [answer() for _ in range(3)]
    model.eval()
    ev_a = [answer() for _ in range(2)]
print(f"dropout is only for training: the dropout network after 200 epochs, on the validation image it is least sure about "
      f"(validation image {k}, a {lab}), [its answer, that answer's probability]: model.train() three times {dumps(tr_a)} "
      f"(different neurons dropped each time); model.eval() twice {dumps(ev_a)} (dropout off: the same answer every time)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 8. what can go wrong: the anatomy of a NaN (plain SGD at learning rate 5, section 4) ==")
print(f"float32's largest number: {torch.finfo(torch.float32).max:.7g}; past it, a result becomes inf")
inf = torch.tensor(float("inf"))
print(f"IEEE 754 rules: inf - inf = {(inf - inf).item()}; 0 x inf = {(torch.tensor(0.0) * inf).item()}; "
      f"log(0) = {torch.log(torch.tensor(0.0)).item()}; exp(88) = {torch.exp(torch.tensor(88.0)).item():.4g}, exp(89) = {torch.exp(torch.tensor(89.0)).item()} (float32)")
model = make_net()
opt = torch.optim.SGD(model.parameters(), lr=5.0)
perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))      # the same shuffle as section 4
print("step: update loss | largest |weight| | largest |score| (logit), and how many of the 32 x 10 scores are inf | "
      "gradient values that are nan (of 301,066)")
for t, idx in enumerate(perm.split(32)[:20], start=1):
    opt.zero_grad()
    logits = model(Xtr[idx])
    loss = lossf(logits, ytr[idx])
    if t == 17:
        row = logits[0].detach()
        print(f"  step 17, first image's 10 scores: {[g3(v) for v in row.tolist()]}; the loss's first move subtracts the "
              f"largest score: {[g3(v) for v in (row - row.max()).tolist()]}")
        try:
            with torch.autograd.detect_anomaly():
                lossf(model(Xtr[idx]), ytr[idx]).backward()
        except RuntimeError as err:
            print(f"  torch.autograd.detect_anomaly() on step 17's backward pass: RuntimeError: {err}")
        opt.zero_grad()
    loss.backward()
    wmax = max(p.detach().abs()[torch.isfinite(p.detach())].max().item() if torch.isfinite(p.detach()).any() else float("nan")
               for p in model.parameters())
    finite = logits.detach()[torch.isfinite(logits.detach())]
    lmax = finite.abs().max().item() if finite.numel() else float("nan")
    n_inf = int(torch.isinf(logits).sum().item())
    n_nan_g = int(sum(torch.isnan(p.grad).sum().item() for p in model.parameters()))
    n_nan_w = int(sum(torch.isnan(p.detach()).sum().item() for p in model.parameters()))
    print(f"  {t}: {loss.item():.3g} | {wmax:.3g} | {lmax:.3g}, {n_inf} inf | {n_nan_g:,} nan gradients"
          + (f" (and {n_nan_w:,} weights already nan)" if n_nan_w else ""))
    opt.step()
print("the usual fixes, tried on this run (10 epochs):")
model = make_net()
_, steps, _ = train(model, torch.optim.SGD(model.parameters(), lr=5.0), 32, 10,
                    sched=lambda t: 5.0 * min(1.0, (t + 1) / SPE))
print(f"  warmup over the first 34 steps, then a constant 5: breaks at step {first_bad(steps)} instead of 17 (only delayed)")
model = make_net()
hist, steps, _ = train(model, torch.optim.SGD(model.parameters(), lr=5.0), 32, 10, clip=1.0)
print(f"  gradient clipping (clip_grad_norm_, max_norm 1.0): no inf or nan ({first_bad(steps)}), but it still doesn't learn: "
      f"training loss {hist[-1][0]:.4f}, validation accuracy {hist[-1][3]:.1%}")
h01 = lr_runs[0.1][0]
print(f"  the real fix, a smaller learning rate: 0.1 (section 4): training loss {h01[-1][0]:.4f}, validation accuracy {h01[-1][3]:.1%}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 9. it's all matrix multiplies (arithmetic, not timing) ==")
macs = 64 * 512 + 512 * 512 + 512 * 10
print(f"one image through the network: 64 x 512 + 512 x 512 + 512 x 10 = {macs:,} multiply-adds (one per weight)")
print(f"a mini-batch of 32: (32 x 64) times (64 x 512), and so on: {32 * macs:,} multiply-adds forward; "
      f"one epoch forward: {len(X_tr):,} x {macs:,} = {len(X_tr) * macs:,}")
print("the backward pass needs about twice the forward's multiply-adds (one matrix multiply for the blame going back, one for "
      "the weights' gradients, per layer)")
n = 8192
print(f"one {n:,} x {n:,} matrix multiply (gpu_timing.py): {n:,}^3 = {n ** 3:,} multiply-adds = {2 * n ** 3:,} floating-point "
      f"operations (FLOPs); TFLOPS = trillions of those per second")
