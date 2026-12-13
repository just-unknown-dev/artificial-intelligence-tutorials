# AI11 helper: step 17's whole 32 x 10 score grid for S13's NanCascade (visual_data.py section 8 prints only the first
# image's row and the count "320 inf"). It repeats section 8's first 20 steps exactly (the same network, start, shuffle and
# learning rate 5; float32 on one CPU thread, so it is deterministic: no timings involved) and prints:
#   - section 8's step table again, in the same format, so make_training_data.py can check it matches visual_data.txt
#     line for line before trusting the grid;
#   - step 17's 32 x 10 scores (logits), each as 'inf' / '-inf' / 'nan' or 3 significant figures, one image per line.
# Data: the handwritten digits bundled with scikit-learn (UCI, CC BY 4.0), the episode's split.
# Run:  python nan_grid.py > nan_grid.txt      (needs: pip install numpy scikit-learn torch)

import json
import math

import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)


def g3(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float(f"{v:.3g}")


X, y = load_digits(return_X_y=True)
X_tr_all, X_te, y_tr_all, y_te = train_test_split(X / 16, y, test_size=0.25, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr_all, y_tr_all, test_size=0.2, random_state=0)
Xtr = torch.tensor(X_tr, dtype=torch.float32)
ytr = torch.tensor(y_tr)
lossf = nn.CrossEntropyLoss()

torch.manual_seed(0)                                       # visual_data.py's make_net(): 64 -> 512 -> 512 -> 10, ReLU
model = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))
opt = torch.optim.SGD(model.parameters(), lr=5.0)
perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))      # the same shuffle as section 4
grid = None
print("section 8's step table, repeated:")
for t, idx in enumerate(perm.split(32)[:20], start=1):
    opt.zero_grad()
    logits = model(Xtr[idx])
    loss = lossf(logits, ytr[idx])
    if t == 17:
        grid = [[g3(v) for v in row] for row in logits.detach().tolist()]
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
print("step 17's scores, 32 images x 10 digits (row = image in the batch, column = digit 0-9):")
for i, row in enumerate(grid):
    print(f"  {i + 1}: {json.dumps(row)}")
