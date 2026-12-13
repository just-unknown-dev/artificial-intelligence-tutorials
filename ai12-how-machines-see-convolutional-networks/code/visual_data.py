# AI12 visual data: the real numbers behind the episode's pictures.
# Data (nothing is downloaded except ResNet-18's published weights, which torchvision caches after the first run):
#   - The handwritten digits bundled with scikit-learn (load_digits: 1,797 images, 8 x 8 pixels, ink 0-16; UCI Optical
#     Recognition of Handwritten Digits, CC BY 4.0). AI08-AI11's split: train_test_split(test_size=0.25, random_state=0)
#     gives 1,347 training and 450 test images; the 1,347 are split again (test_size=0.2, random_state=0) into 1,077
#     training and 270 validation images, exactly as AI11's hands-on.
#   - The two sample photos bundled with scikit-learn (load_sample_image("china.jpg") and ("flower.jpg"), 427 x 640 pixels,
#     RGB 0-255; CC BY 2.0, see sources.md).
#   - ResNet-18 with torchvision's ImageNet weights (ResNet18_Weights.IMAGENET1K_V1; 11,689,512 weights).
# The digit networks: AI11's hands-on network (64 -> 512 -> 512 -> 10 with dropout 0.2, 301,066 weights and biases) and a
# small convolutional network (two layers of 3 x 3 filters, 32 then 64 of them, a max over each whole map, then 64 -> 10:
# 19,466 weights and biases), both trained with AI11's recipe (Adam 0.001, shuffled batches of 32, 20 epochs, keep the best
# validation epoch). Seeds are fixed. PyTorch uses its default thread count (16 on our laptop), which reproduces AI11's
# 97.3% exactly; on this machine, reruns match.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn torch torchvision pillow)
#       It also writes china_crop224.png and china_panda224.png (the photo the network sees, before and after the attack).

import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from sklearn.datasets import load_digits, load_sample_image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

HERE = os.path.dirname(os.path.abspath(__file__))
T_START = time.time()


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=4):
    """Round a number or array for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def ints(a):
    return np.rint(np.asarray(a, dtype=float)).astype(int).tolist()


def to255(a):
    """Rescale a map to 0-255 for display: divide by its largest value (maps here are 0 or more)."""
    a = np.asarray(a, dtype=float)
    return ints(255 * a / max(a.max(), 1e-12))


def out_size(n, k, s=1, p=0):
    return (n + 2 * p - k) // s + 1


# ---------------------------------------------------------------------------------------------------------
X_raw, y = load_digits(return_X_y=True)                                       # ink 0-16
Xr_tr_all, Xr_te, y_tr_all, y_te = train_test_split(X_raw, y, test_size=0.25, random_state=0)
Xr_tr, Xr_va, y_tr, y_va = train_test_split(Xr_tr_all, y_tr_all, test_size=0.2, random_state=0)
X_tr, X_va, X_te = Xr_tr / 16, Xr_va / 16, Xr_te / 16                          # scaled to 0-1, as in AI11
Xtr, Xva, Xte = (torch.tensor(a, dtype=torch.float32) for a in (X_tr, X_va, X_te))
ytr, yva, yte = (torch.tensor(a) for a in (y_tr, y_va, y_te))
SEVEN = 5                                                                       # test image 5: a 7, our running example

weights = ResNet18_Weights.IMAGENET1K_V1
CLASSES = weights.meta["categories"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_resnet():
    m = resnet18(weights=weights).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


resnet = load_resnet()


def photo_crop(name):
    """The 224 x 224 photo ResNet-18 sees: weights.transforms() resizes the short side to 256 (bilinear, antialias) and
    center-crops 224, on the PIL image, before converting to numbers. Same steps here, kept as whole numbers 0-255."""
    pil = Image.fromarray(load_sample_image(name))
    small = TF.resize(pil, [256], interpolation=InterpolationMode.BILINEAR, antialias=True)
    crop = TF.center_crop(small, [224])
    return pil, small, np.array(crop)


def scores(u8):
    """ResNet-18's 1,000 scores for images given as float tensors (N, 3, 224, 224) of pixel values 0-255."""
    return resnet((u8 / 255 - MEAN) / STD)


def as_tensor(crop):
    return torch.tensor(crop, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)


def top5(u8):
    with torch.no_grad():
        p = scores(u8).softmax(1)[0]
    t = p.topk(5)
    return [(CLASSES[i], round(v.item(), 4)) for v, i in zip(t.values, t.indices)], p


def fmt_top(tops):
    return ", ".join(f"{c} {p:.2%}" for c, p in tops)


# ---------------------------------------------------------------------------------------------------------
print("== 0. the data, the photos and the networks ==")
print(f"torch threads: {torch.get_num_threads()} (PyTorch's default here); torch {torch.__version__}")
print(f"digits: {len(X_raw)} images of 8 x 8 pixels (ink 0-16); AI08-AI11's split: {len(Xr_tr_all):,} training + "
      f"{len(Xr_te)} test; the 1,347 split again: {len(Xr_tr):,} training + {len(Xr_va)} validation")
photos = {}
for name in ("china.jpg", "flower.jpg"):
    pil, small, crop = photo_crop(name)
    photos[name] = crop
    full = np.array(pil)
    sx, sy = full.shape[1] / small.size[0], full.shape[0] / small.size[1]
    # the exact box torchvision's center_crop takes: left = int(round((w - 224) / 2)), top = int(round((h - 224) / 2))
    left, top = int(round((small.size[0] - 224) / 2.0)), int(round((small.size[1] - 224) / 2.0))
    print(f"{name}: {full.shape[0]} x {full.shape[1]} pixels x 3 colors = {full.size:,} numbers (0-255); resized to "
          f"{small.size[1]} x {small.size[0]}, then the center 224 x 224 crop = {crop.size:,} numbers; the crop's box in the "
          f"original photo (x0, y0, x1, y1): {dumps(r([left * sx, top * sy, (left + 224) * sx, (top + 224) * sy], 1))}")
print(f"ResNet-18 (ImageNet weights IMAGENET1K_V1): {sum(p.numel() for p in resnet.parameters()):,} weights; "
      f"{len(CLASSES):,} classes; published ImageNet accuracy (torchvision): top-1 "
      f"{weights.meta['_metrics']['ImageNet-1K']['acc@1']}%, top-5 {weights.meta['_metrics']['ImageNet-1K']['acc@5']}%")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 1. images as numbers ==")
seven = Xr_te[SEVEN].reshape(8, 8)
print(f"test image {SEVEN} (label {y_te[SEVEN]}), the 8 x 8 grid of ink (0 = blank, 16 = darkest): {dumps(ints(seven))}")
print(f"the same image as AI09-AI11's networks read it, one flat row of 64 numbers: {dumps(ints(Xr_te[SEVEN]))}")
china = photos["china.jpg"]
P0, P1 = (56, 24), 64                                                          # the 64 x 64 tower patch (row, col) in the crop
gray = china.astype(float) @ np.array([0.299, 0.587, 0.114])                   # luminance (ITU-R 601), 0-255
patch_g = gray[P0[0]:P0[0] + P1, P0[1]:P0[1] + P1]
best, where = -1, None
for i in range(0, P1 - 5):
    for j in range(0, P1 - 5):
        s = patch_g[i:i + 6, j:j + 6].std()
        if s > best:
            best, where = s, (i, j)
R0, C0 = P0[0] + where[0], P0[1] + where[1]
print(f"a 6 x 6 corner of china.jpg's 224 x 224 crop (rows {R0}-{R0 + 5}, cols {C0}-{C0 + 5}; the 6 x 6 block of the tower "
      f"patch with the most contrast), as [red, green, blue] per pixel:")
print(f"  {dumps(china[R0:R0 + 6, C0:C0 + 6].tolist())}")
print(f"  the same block in gray (0.299 R + 0.587 G + 0.114 B): {dumps(ints(gray[R0:R0 + 6, C0:C0 + 6]))}")
flat_first = 224 * 224 * 3 * 512 + 512
print(f"a flat first layer of 512 neurons on the 224 x 224 color crop: {224 * 224 * 3:,} inputs x 512 + 512 = "
      f"{flat_first:,} weights and biases (AI11's first layer on 64 pixels: 64 x 512 + 512 = 33,280)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 2. convolution by hand: a 3 x 3 filter sliding over the 7 ==")
FILTERS = {
    "vertical edge": [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    "horizontal edge": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
    "blur": [[1 / 9] * 3] * 3,
}
img7 = torch.tensor(seven, dtype=torch.float64).view(1, 1, 8, 8)
maps7 = {}
for fname, k in FILTERS.items():
    kt = torch.tensor(k, dtype=torch.float64).view(1, 1, 3, 3)
    out = F.conv2d(img7, kt)[0, 0].numpy()                                     # no padding, stride 1: 8 - 3 + 1 = 6
    manual = np.array([[np.sum(seven[i:i + 3, j:j + 3] * np.array(k)) for j in range(6)] for i in range(6)])
    assert np.allclose(out, manual)                                            # PyTorch's conv2d = slide, multiply, add
    maps7[fname] = out
    print(f"{fname} filter {dumps(r(k, 4))}: output 6 x 6 {dumps(r(out, 2))}")
V = maps7["vertical edge"]
i, j = np.unravel_index(np.argmax(V), V.shape)
pat = seven[i:i + 3, j:j + 3]
prods = pat * np.array(FILTERS["vertical edge"])
print(f"worked cell (the vertical-edge map's largest value): output row {i}, col {j} = the 3 x 3 window at rows {i}-{i + 2}, "
      f"cols {j}-{j + 2}: {dumps(ints(pat))}")
print(f"  nine multiply-adds: {' + '.join(f'{int(a)} x {int(b)}' for a, b in zip(pat.ravel(), np.array(FILTERS['vertical edge']).ravel()))} "
      f"= {int(prods.sum())}  (the products {dumps(ints(prods))})")
print(f"  in words: the right column's ink {int(pat[:, 2].sum())} minus the left column's ink {int(pat[:, 0].sum())} = {int(prods.sum())}")
lo = np.unravel_index(np.argmin(V), V.shape)
print(f"  the most negative cell: row {lo[0]}, col {lo[1]} = {int(V[lo])} (ink on the left, blank on the right: the stroke's right edge)")
kt = torch.tensor(FILTERS["vertical edge"], dtype=torch.float64).view(1, 1, 3, 3)
print(f"with padding 1 (a border of zeros), the output stays 8 x 8: {dumps(r(F.conv2d(img7, kt, padding=1)[0, 0].numpy(), 2))}")
print(f"stride 2 with padding 1 gives 4 x 4: {dumps(r(F.conv2d(img7, kt, padding=1, stride=2)[0, 0].numpy(), 2))}")
flipped = torch.flip(kt, dims=(2, 3))
true_conv = F.conv2d(img7, flipped)[0, 0].numpy()
print(f"cross-correlation vs convolution: deep-learning 'convolution' doesn't flip the filter. True convolution (filter flipped "
      f"to {dumps(ints(flipped[0, 0]))}) gives the same map with the sign reversed: {dumps(r(true_conv, 2))}; "
      f"equal to minus the map above: {bool(np.allclose(true_conv, -V))}")
print("output size = (input + 2 x padding - filter) / stride + 1, rounded down:")
for (n, k, s, p, label) in [(8, 3, 1, 0, "the 7, 3 x 3, no padding"), (8, 3, 1, 1, "the 7, 3 x 3, padding 1"),
                            (8, 3, 2, 1, "the 7, 3 x 3, stride 2, padding 1"),
                            (224, 7, 2, 3, "ResNet-18's first layer: 224, 7 x 7, stride 2, padding 3"),
                            (112, 3, 2, 1, "ResNet-18's max-pool: 112, 3 x 3, stride 2, padding 1")]:
    print(f"  {label}: ({n} + 2 x {p} - {k}) / {s} + 1 = {out_size(n, k, s, p)}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 3. the same three filters on a 64 x 64 patch of the tower (china.jpg's crop, gray 0-255, padding 1) ==")
print(f"patch: rows {P0[0]}-{P0[0] + P1 - 1}, cols {P0[1]}-{P0[1] + P1 - 1} of the 224 x 224 crop")
print(f"  gray patch {dumps(ints(patch_g))}")
pg = torch.tensor(patch_g, dtype=torch.float64).view(1, 1, P1, P1)
for fname, k in FILTERS.items():
    out = F.conv2d(pg, torch.tensor(k, dtype=torch.float64).view(1, 1, 3, 3), padding=1)[0, 0].numpy()
    print(f"  {fname} (signed; range {int(np.rint(out.min()))} to {int(np.rint(out.max()))}) {dumps(ints(out))}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 4. ReLU and pooling: the 7's vertical-edge map ==")
relu7 = np.maximum(V, 0)
pool7 = relu7.reshape(3, 2, 3, 2).max(axis=(1, 3))
arg = [[int(np.argmax(relu7[2 * a:2 * a + 2, 2 * b:2 * b + 2])) for b in range(3)] for a in range(3)]
print(f"vertical-edge map (6 x 6): {dumps(r(V, 2))}")
print(f"after ReLU (negatives to 0): {dumps(r(relu7, 2))}")
print(f"after a 2 x 2 max-pool (keep the largest of each 2 x 2 block; 6 x 6 -> 3 x 3): {dumps(r(pool7, 2))}")
print(f"  which cell won in each block (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right): {dumps(arg)}")
shifted7 = np.zeros_like(seven)
shifted7[:, 1:] = seven[:, :-1]
Vs = F.conv2d(torch.tensor(shifted7, dtype=torch.float64).view(1, 1, 8, 8), kt)[0, 0].numpy()
print(f"the 7 moved one pixel right (ink in its last column: {int(seven[:, 7].sum())}): {dumps(ints(shifted7))}")
print(f"  its vertical-edge map: {dumps(r(Vs, 2))}")
print(f"  = the original map moved one column right, in columns 1-5: {bool(np.allclose(Vs[:, 1:], V[:, :-1]))} "
      f"(the same filter everywhere, so the map moves with the image: 'equivariance')")
pool7s = np.maximum(Vs, 0).reshape(3, 2, 3, 2).max(axis=(1, 3))
print(f"  its 2 x 2 max-pool: {dumps(r(pool7s, 2))} ({int(np.sum(np.isclose(pool7s, pool7)))} of 9 cells unchanged)")
print(f"  the largest value anywhere in the map (a 'global' max-pool): {r(V.max(), 2)} before, {r(Vs.max(), 2)} after")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 5. weight sharing: counting knobs and multiply-adds ==")
print("a convolution layer's knobs = (filter height x width x input channels + 1 bias) x number of filters; the same filter "
      "is reused at every position")
print("  small CNN layer 1: (3 x 3 x 1 + 1) x 32 = 320")
print("  small CNN layer 2: (3 x 3 x 32 + 1) x 64 = 18,496")
print("  small CNN output: 64 x 10 + 10 = 650;  total 19,466")
print("  AI11's flat network: 64 x 512 + 512 = 33,280; 512 x 512 + 512 = 262,656; 512 x 10 + 10 = 5,130; total 301,066 "
      f"({301066 / 19466:.1f} x more)")
print(f"  ResNet-18's first layer: 64 filters x 7 x 7 x 3 colors = {64 * 7 * 7 * 3:,} weights (no biases), against "
      f"{flat_first:,} for a flat layer of 512 on the same crop")
cnn_macs = 8 * 8 * 32 * 9 + 8 * 8 * 64 * 32 * 9 + 64 * 10
print(f"multiply-adds per digit: small CNN 8 x 8 x 32 x 9 + 8 x 8 x 64 x 32 x 9 + 64 x 10 = {cnn_macs:,}; flat network "
      f"64 x 512 + 512 x 512 + 512 x 10 = 300,032 (fewer knobs, more arithmetic: each knob is used at 64 positions)")
macs = []


def count_macs(mod, inp, out):
    if isinstance(mod, nn.Conv2d):
        macs.append(out.numel() * mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1])
    elif isinstance(mod, nn.Linear):
        macs.append(out.numel() * mod.in_features)


hooks = [m.register_forward_hook(count_macs) for m in resnet.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
with torch.no_grad():
    resnet(torch.zeros(1, 3, 224, 224))
for h in hooks:
    h.remove()
print(f"ResNet-18 on one 224 x 224 photo: {sum(macs):,} multiply-adds in its {len(macs)} convolution and linear layers "
      f"(torchvision lists 1.81 GFLOPS)")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 6. a small CNN vs AI11's flat network on the digits (same split, Adam 0.001, batches of 32, 20 epochs, keep the "
      "best validation epoch) ==")


def flat_net():
    torch.manual_seed(0)                                                       # exactly AI11's train_digits.py
    return nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 10))


def digit_cnn(pool2=False, seed=0):
    torch.manual_seed(seed)
    mods = [nn.Unflatten(1, (1, 8, 8)), nn.Conv2d(1, 32, 3, padding=1), nn.ReLU()]
    if pool2:
        mods.append(nn.MaxPool2d(2))                                           # 8 x 8 -> 4 x 4
    mods += [nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
             nn.AdaptiveMaxPool2d(1), nn.Flatten(),                            # each of the 64 maps -> its largest value
             nn.Linear(64, 10)]
    return nn.Sequential(*mods)


def train_ai11(model, Xs=Xtr, Xv=Xva):
    """AI11's hands-on loop: shuffled batches of 32 from the global RNG, Adam 0.001, 20 epochs, keep the best epoch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    accs = []
    for epoch in range(1, 21):
        model.train()
        for batch in torch.randperm(len(Xs)).split(32):
            optimizer.zero_grad()
            F.cross_entropy(model(Xs[batch]), ytr[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            accs.append((model(Xv).argmax(1) == yva).float().mean().item())
        if accs[-1] == max(accs):
            best, best_epoch = copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best)
    model.eval()
    return best_epoch, accs


def shift(Xs, dx, dy):
    """Move every 8 x 8 image dx pixels right and dy pixels down, filling with blank (0)."""
    img = Xs.reshape(-1, 8, 8)
    out = torch.zeros_like(img)
    out[:, max(dy, 0):8 + min(dy, 0), max(dx, 0):8 + min(dx, 0)] = img[:, max(-dy, 0):8 + min(-dy, 0), max(-dx, 0):8 + min(-dx, 0)]
    return out.reshape(-1, 64)


def acc(model, Xs, ys=yte):
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()


SHIFTS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
ink = Xte.reshape(-1, 8, 8)
tot = ink.sum().item()
lost = {"right": ink[:, :, 7].sum().item(), "left": ink[:, :, 0].sum().item(), "down": ink[:, 7, :].sum().item(), "up": ink[:, 0, :].sum().item()}
print("ink pushed off the edge by a one-pixel shift, as a share of all the test digits' ink: "
      + ", ".join(f"{k} {v / tot:.2%}" for k, v in lost.items())
      + " (the digits fill the box top to bottom, but rarely touch the left and right edges)")
models6 = {}
for label, make in [("AI11's flat network (64 -> 512 -> 512 -> 10, dropout 0.2)", flat_net),
                    ("small CNN (3 x 3 conv 32 -> 3 x 3 conv 64 -> max of each map -> 10)", digit_cnn),
                    ("the same CNN with a 2 x 2 max-pool after layer 1 (8 x 8 -> 4 x 4)", lambda: digit_cnn(pool2=True))]:
    model = make()
    n = sum(p.numel() for p in model.parameters())
    be, accs = train_ai11(model)
    models6[label] = model
    res = {k: acc(model, shift(Xte, *d)) for k, d in SHIFTS.items()}
    print(f"{label}: {n:,} weights and biases; best epoch {be} (validation {max(accs):.1%}); test accuracy {acc(model, Xte):.1%}")
    print(f"  validation accuracy per epoch: {dumps(r(accs))}")
    print(f"  every test digit moved one pixel: " + ", ".join(f"{k} {v:.1%}" for k, v in res.items()))
    with torch.no_grad():
        for tag, xs in [("the 7", Xte[SEVEN:SEVEN + 1]), ("the 7 moved right", shift(Xte[SEVEN:SEVEN + 1], 1, 0))]:
            p = model(xs).softmax(1)[0]
            print(f"  {tag}: answer {p.argmax().item()} (p {p.max().item():.4f}; p of 7: {p[7].item():.4f})")
flat_m, cnn_m = list(models6.values())[0], list(models6.values())[1]
with torch.no_grad():
    moved = shift(Xte, 1, 0)
    fb, fa = flat_m(Xte).argmax(1), flat_m(moved).argmax(1)
    cb, ca = cnn_m(Xte).argmax(1), cnn_m(moved).argmax(1)
    ok = (fb == yte) & (fa != yte) & (cb == yte) & (ca == yte)
    print(f"test digits the flat network gets right, then wrong after the move right, while the CNN gets both right: "
          f"{int(ok.sum())} of 450; the first three:")
    for k in torch.where(ok)[0][:3].tolist():
        pf, pc = flat_m(moved[k:k + 1]).softmax(1)[0], cnn_m(moved[k:k + 1]).softmax(1)[0]
        print(f"  test image {k} (label {y_te[k]}), ink {dumps(ints(Xr_te[k].reshape(8, 8)))}: moved right, the flat network "
              f"answers {int(fa[k])} (p {pf.max().item():.4f}), the CNN {int(ca[k])} (p {pc.max().item():.4f})")
with torch.no_grad():
    feats = cnn_m[:-1](Xte[SEVEN:SEVEN + 1])[0]
    feats_s = cnn_m[:-1](shift(Xte[SEVEN:SEVEN + 1], 1, 0))[0]
print(f"the small CNN's 64 'max of each map' values for the 7 vs the 7 moved right: {int((feats - feats_s).abs().lt(1e-6).sum())} of 64 "
      f"identical, largest difference {(feats - feats_s).abs().max().item():.4f}")
w1 = cnn_m[1].weight.detach()[:, 0]
print(f"the small CNN's 32 learned first-layer filters (3 x 3 each, rounded): {dumps(r(w1.numpy(), 2))}")
# pixel order: shuffle the 64 pixels the same way in every image
perm = torch.tensor(np.random.RandomState(0).permutation(64))
print(f"pixel order test: the same random reordering of the 64 pixels (RandomState(0)) in every image, both networks retrained:")
print(f"  new pixel i takes old pixel perm[i] (row-major 0-63): {dumps(perm.tolist())}")
print(f"  the 7 scrambled (8 x 8, ink 0-16): {dumps(ints(Xr_te[SEVEN][perm.numpy()].reshape(8, 8)))}")
for label, make in [("flat network", flat_net), ("small CNN", digit_cnn)]:
    model = make()
    be, accs = train_ai11(model, Xtr[:, perm], Xva[:, perm])
    print(f"  {label}: test accuracy {acc(model, Xte[:, perm]):.1%} (best epoch {be})")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 7. ResNet-18's top-5 guesses for the two photos (the same numbers as the hands-on) ==")
for name in ("china.jpg", "flower.jpg"):
    tops, _ = top5(as_tensor(photos[name]))
    x_hands_on = weights.transforms()(Image.fromarray(load_sample_image(name))).unsqueeze(0)
    with torch.no_grad():
        same = torch.allclose(resnet(x_hands_on), scores(as_tensor(photos[name])), atol=1e-4)
    print(f"{name}: {fmt_top(tops)}  (matches weights.transforms(): {same})")
for word in ("dahlia", "flower", "daisy", "temple", "pagoda", "palace", "bell cote", "giant panda", "gibbon"):
    hits = [f"{c} ({i})" for i, c in enumerate(CLASSES) if word in c.lower()]
    print(f"  ImageNet classes containing '{word}': {', '.join(hits) if hits else 'none'}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 8. the feature hierarchy: inside ResNet-18 on china.jpg ==")
x_china = as_tensor(china)
acts = {}
with torch.no_grad():
    h = resnet.relu(resnet.bn1(resnet.conv1((x_china / 255 - MEAN) / STD)))
    acts["conv1"] = h
    h = resnet.maxpool(h)
    acts["maxpool"] = h
    for n in ("layer1", "layer2", "layer3", "layer4"):
        h = getattr(resnet, n)(h)
        acts[n] = h
    pooled = h.mean((2, 3))[0]
rf, jump = 1, 1
rfs = {}
stage_mods = {"conv1": [resnet.conv1], "maxpool": [resnet.maxpool]}
for n in ("layer1", "layer2", "layer3", "layer4"):
    stage_mods[n] = [c for blk in getattr(resnet, n) for c in (blk.conv1, blk.conv2)]
for n, mods in stage_mods.items():
    for mod in mods:
        k = mod.kernel_size if isinstance(mod.kernel_size, int) else mod.kernel_size[0]
        s = mod.stride if isinstance(mod.stride, int) else mod.stride[0]
        rf += (k - 1) * jump
        jump *= s
    rfs[n] = rf
params = {"conv1": sum(p.numel() for p in list(resnet.conv1.parameters()) + list(resnet.bn1.parameters())), "maxpool": 0}
for n in ("layer1", "layer2", "layer3", "layer4"):
    params[n] = sum(p.numel() for p in getattr(resnet, n).parameters())
print("stage: output channels x height x width; how many input pixels one output cell can see (receptive field); knobs")
print(f"  input: 3 x 224 x 224")
for n in ("conv1", "maxpool", "layer1", "layer2", "layer3", "layer4"):
    c, hh, ww = acts[n].shape[1:]
    print(f"  {n}: {c} x {hh} x {ww}; sees {rfs[n]} x {rfs[n]} pixels; {params[n]:,} knobs")
print(f"  average pool: 512 numbers; fc: 512 x 1,000 + 1,000 = {sum(p.numel() for p in resnet.fc.parameters()):,} knobs -> 1,000 scores")
blocks = [b for n in ("layer1", "layer2", "layer3", "layer4") for b in getattr(resnet, n)]
print(f"  {len(blocks)} residual blocks of two 3 x 3 convolutions, each with a skip connection; "
      f"{sum(b.downsample is not None for b in blocks)} of the skips use a 1 x 1 convolution to change size; "
      f"layers with weights: 1 + {2 * len(blocks)} + 1 = {2 + 2 * len(blocks)} (the 18 in ResNet-18)")
# first-layer filters, rescaled per filter for display (as torchvision's save_image(normalize=True, scale_each=True))
W1 = resnet.conv1.weight.detach()                                              # (64, 3, 7, 7)
disp = []
for f_ in W1:
    a, b = f_.min(), f_.max()
    disp.append(ints(((f_ - a) / max((b - a).item(), 1e-5) * 255).permute(1, 2, 0).numpy()))
mx = W1.abs().amax(dim=(1, 2, 3))
print(f"first-layer filters: {tuple(W1.shape)} (64 filters x 3 colors x 7 x 7); largest |weight| per filter: {dumps(r(mx.numpy(), 3))}")
print(f"  {int((mx < 0.01).sum())} of 64 are nearly blank (largest |weight| under 0.01): {dumps([int(i) for i in torch.where(mx < 0.01)[0]])}")
print(f"  each filter rescaled to 0-255 for display, [filter][row][col][r, g, b]: {dumps(disp)}")
gmean = W1.mean(1)                                                             # gray version of each filter
gx = (gmean[:, :, 1:] - gmean[:, :, :-1]).pow(2).sum((1, 2))                   # change from column to column
gy = (gmean[:, 1:, :] - gmean[:, :-1, :]).pow(2).sum((1, 2))                   # change from row to row
colour = (W1 - W1.mean(1, keepdim=True)).pow(2).sum((1, 2, 3)) / W1.pow(2).sum((1, 2, 3)).clamp_min(1e-12)
pick = {"vertical edges": int(torch.argmax(gx - gy)), "horizontal edges": int(torch.argmax(gy - gx)),
        "color": int(torch.argmax(colour * W1.flatten(1).norm(dim=1)))}
print(f"three filters picked by rule: the most 'vertical-edge' (gray changes most across columns), the most 'horizontal-edge' "
      f"(across rows), the most colorful: {dumps(pick)}")
print("channel maps for china.jpg (after the layer's ReLU), each rescaled to 0-255 by its own largest value:")
c1 = F.avg_pool2d(acts["conv1"], 2)[0]                                         # 112 x 112 -> 56 x 56 for the data file
for what, ch in pick.items():
    print(f"  conv1 channel {ch} ({what}), 112 x 112 averaged to 56 x 56, largest {c1[ch].max().item():.3f}: {dumps(to255(c1[ch].numpy()))}")
for n, down in (("layer1", 2), ("layer2", 1), ("layer3", 1)):
    a = acts[n][0]
    top3 = a.mean((1, 2)).topk(3).indices.tolist()
    a = F.avg_pool2d(a.unsqueeze(0), down)[0] if down > 1 else a
    for ch in top3:
        print(f"  {n} channel {ch} (one of its 3 most active on this photo), {a.shape[1]} x {a.shape[2]}: {dumps(to255(a[ch].numpy()))}")
bell = CLASSES.index("bell cote")
contrib = resnet.fc.weight[bell] * pooled
top3 = contrib.topk(3).indices.tolist()
print(f"  layer4: the 3 channels (of 512) that add most to the 'bell cote' score (fc weight x average activation: "
      f"{dumps(r(contrib[top3].numpy(), 3))}; the score is {(contrib.sum() + resnet.fc.bias[bell]).item():.3f}):")
for ch in top3:
    print(f"    layer4 channel {ch}, 7 x 7: {dumps(to255(acts['layer4'][0, ch].numpy()))}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 9. skip connections: a 32-layer CNN on the digits, plain vs residual (Adam 0.001, batches of 32, 10 epochs) ==")
print("each net: a 3 x 3 conv (1 -> 16 channels), then 15 blocks of two 3 x 3 convs (16 channels), an average over each map, "
      "then 16 -> 10: 32 layers with weights. Residual blocks add their input back: output = ReLU(F(x) + x).")


class Block(nn.Module):
    def __init__(self, c, skip, bn):
        super().__init__()
        self.skip = skip
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        self.b1 = nn.BatchNorm2d(c) if bn else nn.Identity()
        self.b2 = nn.BatchNorm2d(c) if bn else nn.Identity()

    def forward(self, x):
        h = self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))
        return torch.relu(h + x) if self.skip else torch.relu(h)


def deep_cnn(blocks, skip, bn, c=16, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Unflatten(1, (1, 8, 8)), nn.Conv2d(1, c, 3, padding=1), nn.ReLU(),
                         *[Block(c, skip, bn) for _ in range(blocks)],
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))


def blame_per_layer(model):
    """AI10's measure: the average size of the loss's slope at each layer's output (here every convolution's output,
    before its ReLU or skip), relative to the network's output, on all 1,077 training images at the start."""
    outs = []

    def keep(mod, inp, out):
        out.retain_grad()
        outs.append(out)

    hooks = [m.register_forward_hook(keep) for m in model.modules() if isinstance(m, nn.Conv2d)]
    model.train()
    logits = model(Xtr)
    logits.retain_grad()
    F.cross_entropy(logits, ytr).backward()
    for h_ in hooks:
        h_.remove()
    b = [o.grad.abs().mean().item() for o in outs] + [logits.grad.abs().mean().item()]
    model.zero_grad()
    return [v / b[-1] for v in b]


def train_deep(model, epochs=10):
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(0)
    losses = []

    def train_loss():
        model.eval()
        with torch.no_grad():
            return F.cross_entropy(model(Xtr), ytr).item()

    losses.append(train_loss())
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), generator=g).split(32):
            opt.zero_grad()
            F.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        losses.append(train_loss())
    return losses, acc(model, Xte)


def g3(v):
    return float(f"{v:.3g}")


for label, blocks, skip, bn in [("plain, no normalization", 15, False, False), ("residual, no normalization", 15, True, False)]:
    model = deep_cnn(blocks, skip, bn)
    bl = blame_per_layer(model)
    losses, ta = train_deep(model)
    print(f"{label} (32 layers, {sum(p.numel() for p in model.parameters()):,} knobs):")
    print(f"  blame at the start, relative to the output's (conv 1-31, then the output): {dumps([g3(v) for v in bl])}")
    print(f"  training loss per epoch (index 0 = the start): {dumps(r(losses))}; test accuracy {ta:.1%}")
print(f"(a guess scores ln 10 = {math.log(10):.4f} and 10%)")
print("with batch normalization after every convolution (as in ResNet), depth 12 vs 32:")
for label, blocks, skip in [("plain, 12 layers", 5, False), ("plain, 32 layers", 15, False), ("residual, 32 layers", 15, True)]:
    model = deep_cnn(blocks, skip, True)
    losses, ta = train_deep(model)
    print(f"  {label}: training loss per epoch {dumps(r(losses))}; test accuracy {ta:.1%}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 10. transfer learning: ResNet-18's ImageNet features on the digits, from 10 labeled examples per digit ==")
idx100 = np.concatenate([np.random.RandomState(0).choice(np.where(y_tr == c)[0], 10, replace=False) for c in range(10)])
print(f"the 100 labeled examples: 10 of each digit from the 1,077 training images (RandomState(0)); tested on all 450 test images")


def digits_as_photos(Xs):
    """8 x 8 digits as 112 x 112 gray photos ResNet-18 can take: dark ink on white, each pixel blown up to a 14 x 14 block."""
    img = torch.tensor(1 - Xs, dtype=torch.float32).reshape(-1, 1, 8, 8)
    img = F.interpolate(img, size=(112, 112), mode="nearest").repeat(1, 3, 1, 1)
    return (img - MEAN) / STD


body = load_resnet()
body.fc = nn.Identity()                                                        # keep the 512 numbers before the last layer
with torch.no_grad():
    F_tr = torch.cat([body(b) for b in digits_as_photos(X_tr).split(128)]).numpy()
    F_te = torch.cat([body(b) for b in digits_as_photos(X_te).split(128)]).numpy()
lr_feat = LogisticRegression(max_iter=5000).fit(F_tr[idx100], y_tr[idx100])
print(f"frozen ResNet-18 (all 11.2 million ImageNet knobs fixed) -> its 512 features -> logistic regression (AI04) on the 100: "
      f"test accuracy {lr_feat.score(F_te, y_te):.1%}")
print(f"  the same, with all 1,077 training images labeled: "
      f"{LogisticRegression(max_iter=5000).fit(F_tr, y_tr).score(F_te, y_te):.1%}")
print(f"  for reference, logistic regression on the 64 raw pixels of the same 100: "
      f"{LogisticRegression(max_iter=5000).fit(X_tr[idx100], y_tr[idx100]).score(X_te, y_te):.1%}")
Xs100, ys100 = torch.tensor(X_tr[idx100], dtype=torch.float32), torch.tensor(y_tr[idx100])


def train_small(model, Xs, params, epochs, lr):
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(Xs), generator=g).split(32):
            opt.zero_grad()
            F.cross_entropy(model(Xs[b]), ys100[b]).backward()
            opt.step()
    model.eval()
    return model


t0 = time.time()
ft = load_resnet()
for p in ft.parameters():
    p.requires_grad_(True)
torch.manual_seed(0)
ft.fc = nn.Linear(512, 10)
train_small(ft, digits_as_photos(X_tr[idx100]), ft.parameters(), 75, 1e-4)
with torch.no_grad():
    ft_acc = np.mean(np.concatenate([ft(b).argmax(1).numpy() for b in digits_as_photos(X_te).split(128)]) == y_te)
print(f"fine-tuned ResNet-18 (a new 512 -> 10 last layer, then all {sum(p.numel() for p in ft.parameters()):,} knobs trained on "
      f"the 100: Adam 0.0001, batches of 32, 75 epochs): test accuracy {ft_acc:.1%}")
print(f"(fine-tuning took {time.time() - t0:.0f} s)", file=sys.stderr)
scratch = digit_cnn()
train_small(scratch, Xs100, scratch.parameters(), 75, 1e-3)
print(f"section 6's small CNN from scratch (19,466 knobs) on the same 100 (Adam 0.001, batches of 32, 75 epochs): "
      f"test accuracy {acc(scratch, Xte):.1%}")
print()

# ---------------------------------------------------------------------------------------------------------
print("== 11. what can go wrong: adversarial examples on china.jpg's 224 x 224 crop (whole numbers 0-255) ==")
x0 = as_tensor(china)
tops0, p0 = top5(x0)
own = int(p0.argmax())
print(f"before: {fmt_top(tops0)}")
# 1) Goodfellow et al.'s fast gradient sign method: one step, every value moved by eps in the direction that hurts
xg = x0.clone().requires_grad_(True)
grad, = torch.autograd.grad(F.cross_entropy(scores(xg), torch.tensor([own])), xg)
for eps in (1, 2):
    adv = (x0 + eps * grad.sign()).clamp(0, 255).round()
    tops, p = top5(adv)
    print(f"fast gradient sign (one step away from '{CLASSES[own]}'), every value changed by at most {eps}: {fmt_top(tops)}")


def targeted(x, target, eps, steps=20, step=0.25):
    """A few small steps toward a chosen class: move every value against the slope of that class's loss, stay within
    +-eps of the photo and inside 0-255, then round to whole numbers (a real 8-bit image)."""
    adv = x.clone()
    probs = []
    t = torch.tensor([target])
    for _ in range(steps):
        a = adv.clone().requires_grad_(True)
        out = scores(a)
        probs.append(out.softmax(1)[0, target].item())
        g_, = torch.autograd.grad(F.cross_entropy(out, t), a)
        adv = torch.min(torch.max(adv - step * g_.sign(), x - eps), x + eps).clamp(0, 255)
    return adv.round(), probs


panda, gibbon = CLASSES.index("giant panda"), CLASSES.index("gibbon")
adv, probs = targeted(x0, panda, 2)
tops, p = top5(adv)
d = (adv - x0)
print(f"targeted at 'giant panda', 20 steps of 0.25, every value within 2 of the original, rounded to whole numbers:")
print(f"  after: {fmt_top(tops)}  (giant panda: {p[panda].item():.6f}; bell cote: {p[CLASSES.index('bell cote')].item():.6f})")
print(f"  giant panda's probability before each step (on the unrounded image): {dumps([g3(v) for v in probs])}")
vals, cnts = torch.unique(d, return_counts=True)
print(f"  the change: largest {d.abs().max().item():.0f} of 255; average size {d.abs().mean().item():.3f}; "
      f"values changed by -2, -1, 0, +1, +2: {dumps({int(v): int(c) for v, c in zip(vals, cnts)})} of {d.numel():,}; "
      f"{(d != 0).float().mean().item():.1%} of the values changed")
noise = torch.randint(0, 2, x0.shape, generator=torch.Generator().manual_seed(0)).float() * 4 - 2
tops_n, _ = top5((x0 + noise).clamp(0, 255))
print(f"control: random noise of the same size (every value +2 or -2 at random, seed 0): {fmt_top(tops_n)}")
adv1, _ = targeted(x0, panda, 1)
tops1, p1 = top5(adv1)
print(f"the same attack with every value within 1: {fmt_top(tops1)}")
advg, _ = targeted(x0, gibbon, 2)
print(f"the same attack aimed at 'gibbon' (within 2): {fmt_top(top5(advg)[0])}")
xf = as_tensor(photos["flower.jpg"])
advf, _ = targeted(xf, panda, 2)
print(f"flower.jpg ({fmt_top(top5(xf)[0][:1])} before), aimed at 'giant panda' (within 2): {fmt_top(top5(advf)[0])}")
# save the before and after crops as lossless PNGs, reload, and check the attack survives as a real image file
img_before = x0[0].permute(1, 2, 0).numpy().astype(np.uint8)
img_after = adv[0].permute(1, 2, 0).numpy().astype(np.uint8)
Image.fromarray(img_before).save(os.path.join(HERE, "china_crop224.png"))
Image.fromarray(img_after).save(os.path.join(HERE, "china_panda224.png"))
re = as_tensor(np.array(Image.open(os.path.join(HERE, "china_panda224.png"))))
print(f"saved china_crop224.png and china_panda224.png; reloaded china_panda224.png: {fmt_top(top5(re)[0][:2])}")
nd = d[0, :, P0[0]:P0[0] + P1, P0[1]:P0[1] + P1].permute(1, 2, 0).numpy().astype(int)
print(f"the change on section 3's 64 x 64 tower patch (rows {P0[0]}-{P0[0] + P1 - 1}, cols {P0[1]}-{P0[1] + P1 - 1}), "
      f"[row][col][r, g, b], each -2 to +2 (amplify for display, e.g. 128 + 60 x change): {dumps(nd.tolist())}")
print(f"(total run time {time.time() - T_START:.0f} s)", file=sys.stderr)
