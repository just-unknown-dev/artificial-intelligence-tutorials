# AI12: convert the episode's real outputs into remotion/src/episodes/ai12/visionData.ts and the PNGs in remotion/public/ai12/.
# Parses visual_data.txt (sections 0-11), output_resnet.txt and the hands-on resnet_photos.py, and re-checks them against each
# other wherever a number appears twice: section 0's counts and crop box (re-derived from the resize / center-crop arithmetic);
# section 1's 7 and 6 x 6 block against the digits and china_crop224.png; section 2's three maps, worked cell, padding, stride
# and output sizes re-computed from the 7; section 3's gray patch and its three maps re-computed from china_crop224.png;
# section 4's ReLU, pool, winners and shifted map re-computed from section 2; section 5's knob counts against section 6
# (19,466 and 301,066), AI11's 301,066 and section 8's conv1 knobs; section 6's examples, scramble and pixel order against the
# digits; section 7's top-5 against output_resnet.txt and section 11's "before"; section 8's stage shapes against
# output_resnet.txt, its receptive fields re-computed, its knob total against section 0, its filter tiles against filters.png;
# section 9's knob count; section 10's fine-tuned knob count; section 11's change against china_panda224.png minus
# china_crop224.png (whole photo and the 64 x 64 patch, the counts, the average and the share changed), and every number the
# Short quotes. The test digits are checked pixel for pixel against AI08's DIGIT_IMAGES.
#
# Do NOT re-run visual_data.py: section 10's fine-tuned accuracy and section 11's attack aren't bit-reproducible on our
# laptop's CPU, and the narration was written against the saved run (the third). This script only reads the saved files.
#
#   python -I make_vision_data.py <episode code dir> <out .ts> <public/ai12 dir> [<script.long.md> <script.short.md>]
#
# With the two script files it also checks that the strings the scripts quote match the data, and lists (INFO) every decimal
# number the scripts quote that appears in none of the code outputs (published numbers show up there, as expected).
# Needs numpy, pillow, scikit-learn and torchvision (the series venv) for the digits and the photo crops.

import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits, load_sample_image
from sklearn.model_selection import train_test_split
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
PUB = Path(sys.argv[3])
SCRIPTS = [Path(p) for p in sys.argv[4:6]]
AI08_DATA = OUT.parent.parent / "ai08" / "clusterData.ts"
AI11_DATA = OUT.parent.parent / "ai11" / "trainingData.ts"
THEME = OUT.parent.parent.parent / "brand" / "theme.ts"
PUB_PREFIX = "ai12"


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
out_resnet = read("output_resnet.txt")
hands_py = read("resnet_photos.py")
info = []
warnings = []

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    if cur is not None and line.strip():
        sec[cur].append(line)
assert sorted(sec) == list(range(12)), sorted(sec)


def find(s, pattern):
    """The first line of section s matching `pattern` (regex) and its match."""
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def jtail(line, marker=None):
    """The JSON value at the end of a line (after `marker`, else from the first '[' or '{' after ': ')."""
    if marker is not None:
        i = line.index(marker) + len(marker)
    else:
        i = min(j for j in (line.find(": ["), line.find(": {")) if j >= 0) + 2
    return json.loads(line[i:])


def jafter(line, marker):
    """The JSON list or dict that starts right after `marker` (balanced brackets; the line may continue)."""
    i = line.index(marker) + len(marker)
    while line[i] == " ":
        i += 1
    depth, j = 0, i
    for j in range(i, len(line)):
        ch = line[j]
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                break
    return json.loads(line[i:j + 1]), line[i:j + 1]


def num(s):
    return float(s.replace(",", ""))


def inum(s):
    return int(s.replace(",", ""))


def strip0(v):
    """A printed float as shown in a typed grid: '9.0' -> '9', '-4.0' -> '-4', '8.67' stays (ASCII '-': pass through minus())."""
    t = repr(float(v))
    if t.endswith(".0"):
        t = t[:-2]
    return "0" if t == "-0" else t


def fmt_int(n):
    return f"{int(n):,}"


def sci_math(t):
    """A printed number in e-notation ('2.33e-15', '1.52e-07') -> MathText ('2.33 × 10^{−15}'). Others unchanged."""
    m = re.fullmatch(r"(-?[\d.]+)e([+-])0*(\d+)", t)
    if not m:
        return t.replace("-", "−")
    mant, sign, exp = m.groups()
    return f"{mant.replace('-', '−')} × 10^{{{'−' if sign == '-' else ''}{exp}}}"


def guesses(text):
    """'bell cote 53.60%, palace 30.86%, ...' -> [{label, pct, pctText}] (pctText as printed, without '%')."""
    out = []
    for part in text.split(", "):
        m = re.fullmatch(r"(.+) ([\d.]+)%", part.strip())
        assert m, part
        out.append({"label": m.group(1), "pct": float(m.group(2)), "pctText": m.group(2)})
    return out


# ── the digits (AI11's split) ──────────────────────────────────────────────────────────────────────────
Xd, yd = load_digits(return_X_y=True)
idx_all = np.arange(len(Xd))
i_trall, i_te = train_test_split(idx_all, test_size=0.25, random_state=0)
i_tr, i_va = train_test_split(i_trall, test_size=0.2, random_state=0)
assert (len(i_tr), len(i_va), len(i_te)) == (1077, 270, 450)


def test_pixels(k):
    return Xd[i_te[k]].astype(int).reshape(8, 8)


# ── photos ─────────────────────────────────────────────────────────────────────────────────────────────
def photo_crop(name):
    """visual_data.py's photo_crop: weights.transforms()'s resize (short side 256, bilinear, antialias) and center 224 crop on
    the PIL image, kept as whole numbers 0-255."""
    pil = Image.fromarray(load_sample_image(name))
    small = TF.resize(pil, [256], interpolation=InterpolationMode.BILINEAR, antialias=True)
    crop = TF.center_crop(small, [224])
    return pil, small, np.array(crop)


crop_png = np.array(Image.open(CODE / "china_crop224.png").convert("RGB"))
panda_png = np.array(Image.open(CODE / "china_panda224.png").convert("RGB"))
china_pil, china_small, china_crop = photo_crop("china.jpg")
flower_pil, flower_small, flower_crop = photo_crop("flower.jpg")
assert crop_png.shape == (224, 224, 3) and (china_crop == crop_png).all(), "our crop of china.jpg must equal china_crop224.png"
LUM = np.array([0.299, 0.587, 0.114])

# ── theme colors (the PNGs bake the kit's role colors; no new hex values) ───────────────────────────────
theme = THEME.read_text(encoding="utf-8")


def theme_color(key):
    m = re.search(rf"\b{key}: '(#[0-9A-Fa-f]{{6}})'", theme)
    assert m, key
    h = m.group(1)
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


AMBER, SLATE = theme_color("focus"), theme_color("muted")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the data, the photos and the networks
_, m = find(0, r"digits: (\d+) images of 8 x 8 pixels .*?split: ([\d,]+) training \+ (\d+) test; the [\d,]+ split again: ([\d,]+) training \+ (\d+) validation")
d_total, d_trall, d_test, d_train, d_val = (inum(g) for g in m.groups())
assert d_trall + d_test == d_total == len(Xd) and d_train + d_val == d_trall and (d_train, d_val, d_test) == (1077, 270, 450)
photos0 = {}
for name in ("china.jpg", "flower.jpg"):
    _, m = find(0, rf"^{re.escape(name)}: (\d+) x (\d+) pixels x 3 colors = ([\d,]+) numbers \(0-255\); resized to (\d+) x (\d+), then the center 224 x 224 crop = ([\d,]+) numbers; the crop's box in the original photo \(x0, y0, x1, y1\): (\[.*\])$")
    h, w, n, rh, rw, cn, box = int(m.group(1)), int(m.group(2)), inum(m.group(3)), int(m.group(4)), int(m.group(5)), inum(m.group(6)), json.loads(m.group(7))
    full = load_sample_image(name)
    assert full.shape == (h, w, 3) and n == h * w * 3 and cn == 224 * 224 * 3
    pil, small, _ = photo_crop(name)
    assert small.size == (rw, rh)
    left, top = int(round((rw - 224) / 2.0)), int(round((rh - 224) / 2.0))
    sx, sy = w / rw, h / rh
    assert [round(v, 1) for v in (left * sx, top * sy, (left + 224) * sx, (top + 224) * sy)] == box, (name, box)
    photos0[name] = {
        "h": h, "w": w, "numbers": n, "numbersText": fmt_int(n), "resized": [rh, rw], "cropNumbers": cn, "cropNumbersText": fmt_int(cn),
        "box": box, "boxTexts": [f"{v:.1f}" for v in box],
        "crop": {"left": left, "top": top, "scaleX": sx, "scaleY": sy},
    }
_, m = find(0, r"ResNet-18 \(ImageNet weights IMAGENET1K_V1\): ([\d,]+) weights; ([\d,]+) classes; .*top-1 ([\d.]+)%, top-5 ([\d.]+)%")
resnet_knobs, resnet_classes = inum(m.group(1)), inum(m.group(2))
top1_text, top5_text = m.group(3), m.group(4)
assert out_resnet.split("\n")[0] == f"ResNet-18: {fmt_int(resnet_knobs)} knobs, {fmt_int(resnet_classes)} classes"
DATA = {
    "digits": {"total": d_total, "trainAll": d_trall, "test": d_test, "train": d_train, "val": d_val,
               "trainAllText": fmt_int(d_trall), "totalText": fmt_int(d_total), "trainText": fmt_int(d_train)},
    "china": photos0["china.jpg"],
    "flower": photos0["flower.jpg"],
    "resnet": {"knobs": resnet_knobs, "knobsText": fmt_int(resnet_knobs), "classes": resnet_classes, "classesText": fmt_int(resnet_classes),
               "top1Text": top1_text, "top5Text": top5_text},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 images as numbers
line, m = find(1, r"^test image (\d+) \(label (\d+)\), the 8 x 8 grid of ink")
seven_k, seven_label = int(m.group(1)), int(m.group(2))
seven = jtail(line)
assert seven_k == 5 and seven_label == 7 and (np.array(seven) == test_pixels(seven_k)).all() and int(yd[i_te[seven_k]]) == 7
line, _ = find(1, r"one flat row of 64 numbers")
seven_flat = jtail(line)
assert seven_flat == np.array(seven).ravel().tolist()
_, m = find(1, r"a 6 x 6 corner of china.jpg's 224 x 224 crop \(rows (\d+)-(\d+), cols (\d+)-(\d+);")
br0, br1, bc0, bc1 = (int(g) for g in m.groups())
i_rgb = next(i for i, l in enumerate(sec[1]) if l.startswith("a 6 x 6 corner")) + 1
block_rgb = json.loads(sec[1][i_rgb].strip())
assert (np.array(block_rgb) == crop_png[br0:br1 + 1, bc0:bc1 + 1]).all(), "§1's block vs china_crop224.png"
line, _ = find(1, r"the same block in gray")
block_gray = jtail(line)
assert (np.array(block_gray) == np.rint(crop_png[br0:br1 + 1, bc0:bc1 + 1].astype(float) @ LUM)).all()
_, m = find(1, r"a flat first layer of 512 neurons on the 224 x 224 color crop: ([\d,]+) inputs x 512 \+ 512 = ([\d,]+) weights and biases \(AI11's first layer on 64 pixels: (64 x 512 \+ 512 = ([\d,]+))\)")
flat_inputs, flat_knobs, ai11_first_text, ai11_first = inum(m.group(1)), inum(m.group(2)), m.group(3), inum(m.group(4))
assert flat_inputs == 224 * 224 * 3 and flat_knobs == flat_inputs * 512 + 512 and ai11_first == 64 * 512 + 512
IMAGES = {
    "seven": {"testIndex": seven_k, "datasetIndex": int(i_te[seven_k]), "label": seven_label, "pixels": seven, "flat": seven_flat},
    "block": {"rows": [br0, br1], "cols": [bc0, bc1], "rgb": block_rgb, "gray": block_gray},
    "flatLayer": {"inputs": flat_inputs, "inputsText": fmt_int(flat_inputs), "knobs": flat_knobs, "knobsText": fmt_int(flat_knobs),
                  "text": f"{fmt_int(flat_inputs)} x 512 + 512 = {fmt_int(flat_knobs)}", "ai11Text": ai11_first_text, "ai11Knobs": ai11_first},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 convolution by hand


def xcorr(img, k, pad=0, stride=1):
    """Deep learning's 'convolution' (cross-correlation, no flip), zero padding, stride: float64."""
    img = np.pad(np.asarray(img, dtype=float), pad)
    k = np.asarray(k, dtype=float)
    kh, kw = k.shape
    oh, ow = (img.shape[0] - kh) // stride + 1, (img.shape[1] - kw) // stride + 1
    return np.array([[np.sum(img[i * stride:i * stride + kh, j * stride:j * stride + kw] * k) for j in range(ow)] for i in range(oh)])


S7 = np.array(seven, dtype=float)
FILTER_KEYS = {"vertical edge": "vertical", "horizontal edge": "horizontal", "blur": "blur"}
EXACT_FILTERS = {"vertical edge": [[-1, 0, 1]] * 3, "horizontal edge": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], "blur": [[1 / 9] * 3] * 3}
filters = {}
for name, key in FILTER_KEYS.items():
    line, _ = find(2, rf"^{name} filter \[")
    k_printed, _ = jafter(line, f"{name} filter")
    mp = jtail(line, "output 6 x 6 ")
    assert np.allclose(k_printed, np.round(EXACT_FILTERS[name], 4))
    assert np.allclose(np.round(xcorr(S7, EXACT_FILTERS[name]), 2), mp), name
    filters[key] = {
        "name": name,
        "weights": k_printed,
        "weightTexts": [["1/9" if key == "blur" else strip0(v) for v in row] for row in k_printed],
        "map": mp,
        "mapTexts": [[strip0(v) for v in row] for row in mp],
    }
V = np.array(filters["vertical"]["map"])
line, m = find(2, r"^worked cell \(the vertical-edge map's largest value\): output row (\d+), col (\d+) = the 3 x 3 window at rows (\d+)-(\d+), cols (\d+)-(\d+): ")
wr, wc, r0, r1, c0, c1 = (int(g) for g in m.groups())
window = jtail(line)
ai, aj = np.unravel_index(np.argmax(V), V.shape)
assert (wr, wc) == (ai, aj) == (r0, c0) and (r1, c1) == (r0 + 2, c0 + 2) and (np.array(window) == S7[r0:r1 + 1, c0:c1 + 1]).all()
line, m = find(2, r"^  nine multiply-adds: (.*) = (-?\d+)  \(the products (\[.*\])\)$")
terms_text, wsum, products = m.group(1), int(m.group(2)), json.loads(m.group(3))
terms = [tuple(int(x) for x in t.split(" x ")) for t in terms_text.split(" + ")]
assert len(terms) == 9 and [a for a, _ in terms] == np.array(window).ravel().tolist() and [b for _, b in terms] == np.array(EXACT_FILTERS["vertical edge"]).ravel().tolist()
assert [a * b for a, b in terms] == np.array(products).ravel().tolist() and sum(a * b for a, b in terms) == wsum == V[wr, wc] == 41
_, m = find(2, r"in words: the right column's ink (\d+) minus the left column's ink (\d+) = (-?\d+)")
right_ink, left_ink, words_sum = (int(g) for g in m.groups())
assert right_ink == S7[r0:r1 + 1, c1].sum() and left_ink == S7[r0:r1 + 1, c0].sum() and right_ink - left_ink == words_sum == wsum
_, m = find(2, r"the most negative cell: row (\d+), col (\d+) = (-?\d+)")
nr, nc, nv = (int(g) for g in m.groups())
assert (nr, nc) == np.unravel_index(np.argmin(V), V.shape) and nv == V[nr, nc]
line, _ = find(2, r"^with padding 1 \(a border of zeros\), the output stays 8 x 8: ")
padded = jtail(line)
assert np.allclose(xcorr(S7, EXACT_FILTERS["vertical edge"], pad=1), padded)
line, _ = find(2, r"^stride 2 with padding 1 gives 4 x 4: ")
strided = jtail(line)
assert np.allclose(xcorr(S7, EXACT_FILTERS["vertical edge"], pad=1, stride=2), strided)
line, m = find(2, r"True convolution \(filter flipped to (\[.*?\]\])\) gives the same map with the sign reversed: (\[.*?\]\]); equal to minus the map above: (True|False)")
flipped, true_conv, eq = json.loads(m.group(1)), json.loads(m.group(2)), m.group(3) == "True"
assert eq and np.allclose(true_conv, -V) and flipped == np.flip(np.array(EXACT_FILTERS["vertical edge"]), (0, 1)).astype(int).tolist()
out_sizes = []
for line in sec[2]:
    m = re.match(r"^  (.+): \((\d+) \+ 2 x (\d+) - (\d+)\) / (\d+) \+ 1 = (\d+)$", line)
    if not m:
        continue
    label, n, p, k, s, o = m.group(1), *(int(g) for g in m.groups()[1:])
    assert (n + 2 * p - k) // s + 1 == o
    exact = (n + 2 * p - k) / s + 1
    # DERIVED on-screen form (the script's): 2 x padding written out, ÷ and U+2212; `roundedDown` when the division isn't whole
    show = f"({n} + {2 * p} − {k}) ÷ {s} + 1 = {o}"
    out_sizes.append({"label": label, "n": n, "padding": p, "filter": k, "stride": s, "out": o, "roundedDown": exact != o, "text": line.strip(), "show": show})
assert [r["out"] for r in out_sizes] == [6, 8, 4, 112, 56]
CONV = {
    "filters": filters,
    "worked": {
        "row": wr, "col": wc, "rows": [r0, r1], "cols": [c0, c1], "window": window, "products": products, "sum": wsum,
        "termsText": terms_text + f" = {wsum}",
        "terms": [{"pixel": a, "weight": b, "product": a * b} for a, b in terms],
        "rightInk": right_ink, "leftInk": left_ink,
    },
    "mostNegative": {"row": nr, "col": nc, "value": nv},
    "padded": {"padding": 1, "stride": 1, "map": padded, "mapTexts": [[strip0(v) for v in row] for row in padded]},
    "strided": {"padding": 1, "stride": 2, "map": strided, "mapTexts": [[strip0(v) for v in row] for row in strided]},
    "trueConv": {"flipped": flipped, "map": true_conv, "equalsMinus": eq},
    "outSizes": out_sizes,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 the three filters on the 64 x 64 tower patch
_, m = find(3, r"^patch: rows (\d+)-(\d+), cols (\d+)-(\d+) of the 224 x 224 crop")
pr0, pr1, pc0, pc1 = (int(g) for g in m.groups())
assert pr1 - pr0 + 1 == 64 and pc1 - pc0 + 1 == 64
line, _ = find(3, r"^  gray patch ")
patch_gray = np.array(jtail(line, "gray patch "))
gray_f = crop_png.astype(float) @ LUM
patch_f = gray_f[pr0:pr1 + 1, pc0:pc1 + 1]
assert patch_gray.shape == (64, 64) and (patch_gray == np.rint(patch_f)).all(), "§3's gray patch vs china_crop224.png"
patch_maps = {}
for name, key in FILTER_KEYS.items():
    line, m = find(3, rf"^  {name} \(signed; range (-?\d+) to (-?\d+)\) ")
    lo, hi = int(m.group(1)), int(m.group(2))
    mp = np.array(jtail(line, f"to {m.group(2)}) "))
    re_mp = np.rint(xcorr(patch_f, EXACT_FILTERS[name], pad=1))
    assert mp.shape == (64, 64) and (mp == re_mp).all(), f"§3 {name}: re-computed from china_crop224.png"
    assert (int(mp.min()), int(mp.max())) == (lo, hi)
    patch_maps[key] = {"name": name, "min": lo, "max": hi, "minText": str(lo), "maxText": str(hi), "arr": mp}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 ReLU, pooling and shifting
line, _ = find(4, r"^vertical-edge map \(6 x 6\): ")
assert np.allclose(jtail(line), V)
line, _ = find(4, r"^after ReLU \(negatives to 0\): ")
relu = jtail(line)
assert np.allclose(relu, np.maximum(V, 0))
line, _ = find(4, r"^after a 2 x 2 max-pool .*: ")
pool = jtail(line)
R = np.maximum(V, 0)
assert np.allclose(pool, R.reshape(3, 2, 3, 2).max(axis=(1, 3)))
line, _ = find(4, r"which cell won in each block")
winners = jtail(line)
assert winners == [[int(np.argmax(R[2 * a:2 * a + 2, 2 * b:2 * b + 2])) for b in range(3)] for a in range(3)]
winner_cells = [[2 * a + winners[a][b] // 2, 2 * b + winners[a][b] % 2] for a in range(3) for b in range(3)]
line, m = find(4, r"^the 7 moved one pixel right \(ink in its last column: (\d+)\): ")
last_col_ink = int(m.group(1))
shifted7 = jtail(line)
S7s = np.zeros_like(S7)
S7s[:, 1:] = S7[:, :-1]
assert last_col_ink == S7[:, 7].sum() == 0 and (np.array(shifted7) == S7s).all()
line, _ = find(4, r"^  its vertical-edge map: ")
Vs_printed = jtail(line)
Vs = xcorr(S7s, EXACT_FILTERS["vertical edge"])
assert np.allclose(Vs, Vs_printed)
_, m = find(4, r"= the original map moved one column right, in columns 1-5: (True|False)")
assert m.group(1) == "True" and np.allclose(Vs[:, 1:], V[:, :-1])
line, m = find(4, r"^  its 2 x 2 max-pool: (\[.*\]) \((\d+) of 9 cells unchanged\)")
pool_s, unchanged = json.loads(m.group(1)), int(m.group(2))
assert np.allclose(pool_s, np.maximum(Vs, 0).reshape(3, 2, 3, 2).max(axis=(1, 3))) and unchanged == int(np.isclose(pool_s, pool).sum())
_, m = find(4, r"a 'global' max-pool\): ([\d.]+) before, ([\d.]+) after")
gmax0, gmax1 = float(m.group(1)), float(m.group(2))
assert gmax0 == V.max() and gmax1 == Vs.max()
POOL = {
    "relu": {"map": relu, "mapTexts": [[strip0(v) for v in row] for row in relu]},
    "pool": {"map": pool, "mapTexts": [[strip0(v) for v in row] for row in pool], "winners": winners, "winnerCells": winner_cells},
    "shift": {
        "seven": shifted7, "lastColInk": last_col_ink, "map": Vs_printed, "mapTexts": [[strip0(v) for v in row] for row in Vs_printed],
        "equal": True, "pool": pool_s, "poolTexts": [[strip0(v) for v in row] for row in pool_s], "poolUnchanged": unchanged,
        "globalMaxBefore": gmax0, "globalMaxAfter": gmax1, "globalMaxText": strip0(gmax0),
    },
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 weight sharing: knobs and multiply-adds
line, _ = find(5, r"^a convolution layer's knobs = ")
knob_rule = line.strip()
k_lines = {}
for key, pat in (("layer1", r"small CNN layer 1: (\(3 x 3 x 1 \+ 1\) x 32) = ([\d,]+)"), ("layer2", r"small CNN layer 2: (\(3 x 3 x 32 \+ 1\) x 64) = ([\d,]+)"),
                 ("output", r"small CNN output: (64 x 10 \+ 10) = ([\d,]+);  total ([\d,]+)")):
    _, m = find(5, pat)
    k_lines[key] = {"formula": m.group(1), "value": inum(m.group(2)), "valueText": m.group(2), "text": f"{m.group(1)} = {m.group(2)}"}
    if key == "output":
        cnn_total = inum(m.group(3))
assert k_lines["layer1"]["value"] == (3 * 3 * 1 + 1) * 32 == 320 and k_lines["layer2"]["value"] == (3 * 3 * 32 + 1) * 64 == 18496
assert k_lines["output"]["value"] == 64 * 10 + 10 and cnn_total == sum(v["value"] for v in k_lines.values()) == 19466
_, m = find(5, r"AI11's flat network: (64 x 512 \+ 512 = [\d,]+); (512 x 512 \+ 512 = [\d,]+); (512 x 10 \+ 10 = [\d,]+); total ([\d,]+) \(([\d.]+) x more\)")
flat_parts = [m.group(1), m.group(2), m.group(3)]
flat_total, ratio_text = inum(m.group(4)), m.group(5)
assert flat_total == 64 * 512 + 512 + 512 * 512 + 512 + 512 * 10 + 10 == 301066 and ratio_text == f"{flat_total / cnn_total:.1f}"
_, m = find(5, r"ResNet-18's first layer: (64 filters x 7 x 7 x 3 colors) = ([\d,]+) weights \(no biases\), against ([\d,]+)")
rn_first_text, rn_first = m.group(1), inum(m.group(2))
assert rn_first == 64 * 7 * 7 * 3 == 9408 and inum(m.group(3)) == flat_knobs
_, m = find(5, r"multiply-adds per digit: small CNN (.*) = ([\d,]+); flat network (.*) = ([\d,]+) \(")
cnn_macs, flat_macs = inum(m.group(2)), inum(m.group(4))
assert cnn_macs == 8 * 8 * 32 * 9 + 8 * 8 * 64 * 32 * 9 + 64 * 10 and flat_macs == 64 * 512 + 512 * 512 + 512 * 10
_, m = find(5, r"ResNet-18 on one 224 x 224 photo: ([\d,]+) multiply-adds in its (\d+) convolution and linear layers \(torchvision lists ([\d.]+) GFLOPS\)")
rn_macs, rn_layers, gflops = inum(m.group(1)), int(m.group(2)), m.group(3)
if AI11_DATA.exists():
    a11 = AI11_DATA.read_text(encoding="utf-8")
    assert re.search(r"\bknobs: 301066,", a11), "AI11's 301,066 knobs"
else:
    warnings.append(f"{AI11_DATA} not found: 301,066 vs AI11 not checked")
KNOBS = {
    "ruleText": knob_rule,
    "cnn": {**k_lines, "total": cnn_total, "totalText": fmt_int(cnn_total),
            "sumText": f"{k_lines['layer1']['valueText']} + {k_lines['layer2']['valueText']} + {k_lines['output']['valueText']} = {fmt_int(cnn_total)}"},
    "flat": {"parts": flat_parts, "total": flat_total, "totalText": fmt_int(flat_total), "ratioText": ratio_text},
    "resnetFirst": {"text": f"{rn_first_text} = {fmt_int(rn_first)}", "value": rn_first, "valueText": fmt_int(rn_first)},
    "macs": {"cnn": cnn_macs, "cnnText": fmt_int(cnn_macs), "flat": flat_macs, "flatText": fmt_int(flat_macs)},
    "resnetMacs": {"value": rn_macs, "text": fmt_int(rn_macs), "layers": rn_layers, "gflopsText": gflops},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 the small CNN vs AI11's flat network
_, m = find(6, r"ink pushed off the edge by a one-pixel shift, as a share of all the test digits' ink: right ([\d.]+)%, left ([\d.]+)%, down ([\d.]+)%, up ([\d.]+)%")
ink_off = dict(zip(("right", "left", "down", "up"), m.groups()))
Xte = Xd[i_te].reshape(-1, 8, 8) / 16
tot = Xte.sum()
for k_, v_ in (("right", Xte[:, :, 7]), ("left", Xte[:, :, 0]), ("down", Xte[:, 7, :]), ("up", Xte[:, 0, :])):
    assert f"{v_.sum() / tot:.2%}" == ink_off[k_] + "%", k_
nets = {}
starts = [i for i, l in enumerate(sec[6]) if re.match(r"^(AI11's flat network|small CNN \(|the same CNN with a 2 x 2 max-pool)", l)]
assert len(starts) == 3
for key, i0 in zip(("flat", "cnn", "pool"), starts):
    l0 = sec[6][i0]
    m = re.match(r"^(.*): ([\d,]+) weights and biases; best epoch (\d+) \(validation ([\d.]+)%\); test accuracy ([\d.]+)%$", l0)
    assert m, l0
    label, knobs_, be, val_t, test_t = m.group(1), inum(m.group(2)), int(m.group(3)), m.group(4), m.group(5)
    per_epoch = jtail(sec[6][i0 + 1])
    assert len(per_epoch) == 20 and f"{max(per_epoch):.1%}" == val_t + "%" and per_epoch[be - 1] == max(per_epoch)
    m2 = re.match(r"^  every test digit moved one pixel: right ([\d.]+)%, left ([\d.]+)%, down ([\d.]+)%, up ([\d.]+)%$", sec[6][i0 + 2])
    shifts = dict(zip(("right", "left", "down", "up"), m2.groups()))
    sv = []
    for j, tag in ((3, "the 7"), (4, "the 7 moved right")):
        m3 = re.match(rf"^  {tag}: answer (\d+) \(p ([\d.]+); p of 7: ([\d.]+)\)$", sec[6][i0 + j])
        assert m3, sec[6][i0 + j]
        sv.append({"answer": int(m3.group(1)), "pText": m3.group(2), "p7Text": m3.group(3)})
    nets[key] = {
        "label": label, "knobs": knobs_, "knobsText": fmt_int(knobs_), "bestEpoch": be, "valText": val_t, "testText": test_t,
        "test": float(test_t), "valPerEpoch": per_epoch,
        "shiftTexts": shifts, "shift": {k_: float(v_) for k_, v_ in shifts.items()},
        "seven": sv[0], "sevenMoved": sv[1],
    }
assert nets["flat"]["knobs"] == flat_total and nets["cnn"]["knobs"] == nets["pool"]["knobs"] == cnn_total
_, m = find(6, r"test digits the flat network gets right, then wrong after the move right, while the CNN gets both right: (\d+) of (\d+); the first three:")
n_both, n_of = int(m.group(1)), int(m.group(2))
assert n_of == d_test
examples = []
for line in sec[6]:
    m = re.match(r"^  test image (\d+) \(label (\d+)\), ink (\[.*\]): moved right, the flat network answers (\d+) \(p ([\d.]+)\), the CNN (\d+) \(p ([\d.]+)\)$", line)
    if not m:
        continue
    k_, lab = int(m.group(1)), int(m.group(2))
    px = json.loads(m.group(3))
    assert (np.array(px) == test_pixels(k_)).all() and int(yd[i_te[k_]]) == lab
    moved = np.zeros((8, 8), dtype=int)
    moved[:, 1:] = np.array(px)[:, :-1]
    examples.append({"testIndex": k_, "datasetIndex": int(i_te[k_]), "label": lab, "pixels": px, "moved": moved.tolist(),
                     "flat": {"answer": int(m.group(4)), "pText": m.group(5)}, "cnn": {"answer": int(m.group(6)), "pText": m.group(7)}})
assert [e["testIndex"] for e in examples] == [7, 9, 12]
_, m = find(6, r"the small CNN's 64 'max of each map' values for the 7 vs the 7 moved right: (\d+) of 64 identical, largest difference ([\d.]+)")
feats_same, feats_diff = int(m.group(1)), m.group(2)
line, _ = find(6, r"^the small CNN's 32 learned first-layer filters")
cnn_filters = jtail(line)
assert np.array(cnn_filters).shape == (32, 3, 3)
line, _ = find(6, r"new pixel i takes old pixel perm\[i\]")
perm = jtail(line)
assert sorted(perm) == list(range(64)) and perm == np.random.RandomState(0).permutation(64).tolist()
line, _ = find(6, r"the 7 scrambled \(8 x 8, ink 0-16\): ")
scrambled7 = jtail(line)
assert (np.array(scrambled7).ravel() == S7.ravel()[perm]).all()
_, m = find(6, r"^  flat network: test accuracy ([\d.]+)% \(best epoch (\d+)\)")
scr_flat, scr_flat_e = m.group(1), int(m.group(2))
_, m = find(6, r"^  small CNN: test accuracy ([\d.]+)% \(best epoch (\d+)\)")
scr_cnn, scr_cnn_e = m.group(1), int(m.group(2))
SHIFT_TEST = {
    "inkOffTexts": ink_off,
    "nets": nets,
    "both": {"count": n_both, "of": n_of},
    "examples": examples,
    "features": {"identical": feats_same, "of": 64, "largestDiffText": feats_diff},
    "cnnFilters": cnn_filters,
    "scramble": {"perm": perm, "seven": scrambled7, "flatText": scr_flat, "flatEpoch": scr_flat_e, "cnnText": scr_cnn, "cnnEpoch": scr_cnn_e},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 ResNet-18's top-5
top5 = {}
for name in ("china.jpg", "flower.jpg"):
    _, m = find(7, rf"^{re.escape(name)}: (.*)  \(matches weights.transforms\(\): (True|False)\)$")
    assert m.group(2) == "True"
    g2 = guesses(m.group(1))
    hands = re.search(rf"^{re.escape(name)}: (.*)$", out_resnet, re.M).group(1)
    g1 = guesses(hands)
    assert [a["label"] for a in g1] == [b["label"] for b in g2]
    for a, b in zip(g1, g2):
        assert abs(a["pct"] - b["pct"]) <= 0.05 + 1e-9, (name, a, b)
        b["handsOnText"] = a["pctText"]
    top5[name.split(".")[0]] = g2
class_index = {}
for line in sec[7]:
    m = re.match(r"^  ImageNet classes containing '(.+)': (.*)$", line)
    if m and m.group(2) != "none":
        for hit in m.group(2).split(", "):
            mm = re.fullmatch(r"(.+) \((\d+)\)", hit)
            class_index[mm.group(1)] = int(mm.group(2))
TOP5 = {**top5, "classIndex": class_index}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 the feature hierarchy
stages = []
_, m = find(8, r"^  input: (\d+) x (\d+) x (\d+)$")
stages.append({"key": "input", "channels": int(m.group(1)), "h": int(m.group(2)), "w": int(m.group(3)), "rf": 1, "knobs": 0})
for line in sec[8]:
    m = re.match(r"^  (conv1|maxpool|layer\d): (\d+) x (\d+) x (\d+); sees (\d+) x \5 pixels; ([\d,]+) knobs$", line)
    if m:
        stages.append({"key": m.group(1), "channels": int(m.group(2)), "h": int(m.group(3)), "w": int(m.group(4)), "rf": int(m.group(5)), "knobs": inum(m.group(6))})
assert [s_["key"] for s_ in stages] == ["input", "conv1", "maxpool", "layer1", "layer2", "layer3", "layer4"]
shapes_ho = dict(re.findall(r"^(input|conv1|layer\d) \((\d+, \d+, \d+)\)$", out_resnet, re.M))
for s_ in stages:
    if s_["key"] in shapes_ho:
        assert shapes_ho[s_["key"]] == f"{s_['channels']}, {s_['h']}, {s_['w']}", s_["key"]
    s_["shapeText"] = f"{s_['channels']} x {s_['h']} x {s_['w']}"
    s_["rfText"] = str(s_["rf"])
    s_["knobsText"] = fmt_int(s_["knobs"])
# receptive fields re-computed from ResNet-18's layout (k, s per conv along the main path)
rf_, jump = 1, 1
plan = {"conv1": [(7, 2)], "maxpool": [(3, 2)], "layer1": [(3, 1)] * 4, "layer2": [(3, 2)] + [(3, 1)] * 3, "layer3": [(3, 2)] + [(3, 1)] * 3, "layer4": [(3, 2)] + [(3, 1)] * 3}
for s_ in stages[1:]:
    for k_, st in plan[s_["key"]]:
        rf_ += (k_ - 1) * jump
        jump *= st
    assert rf_ == s_["rf"], s_["key"]
_, m = find(8, r"average pool: 512 numbers; fc: (512 x 1,000 \+ 1,000) = ([\d,]+) knobs -> 1,000 scores")
fc_text, fc_knobs = m.group(1), inum(m.group(2))
assert fc_knobs == 512 * 1000 + 1000 and sum(s_["knobs"] for s_ in stages) + fc_knobs == resnet_knobs
assert stages[1]["knobs"] == rn_first + 2 * 64, "conv1 knobs = §5's 9,408 weights + batch norm's 128"
_, m = find(8, r"(\d+) residual blocks of two 3 x 3 convolutions, each with a skip connection; (\d+) of the skips use a 1 x 1 convolution to change size; layers with weights: (1 \+ \d+ \+ 1 = \d+)")
n_blocks, n_down, layers_text = int(m.group(1)), int(m.group(2)), m.group(3)
assert layers_text == f"1 + {2 * n_blocks} + 1 = {2 + 2 * n_blocks}" and 2 + 2 * n_blocks == 18
line, _ = find(8, r"largest \|weight\| per filter: ")
max_abs_raw = jafter(line, "largest |weight| per filter:")[1]
max_abs = json.loads(max_abs_raw)
max_abs_texts = [t.strip() for t in max_abs_raw[1:-1].split(",")]
_, m = find(8, r"(\d+) of 64 are nearly blank \(largest \|weight\| under 0.01\): (\[.*\])")
blank = json.loads(m.group(2))
assert int(m.group(1)) == len(blank) == 8 and blank == [i for i, v in enumerate(max_abs) if v < 0.01]
line, _ = find(8, r"each filter rescaled to 0-255 for display")
disp = np.array(jtail(line), dtype=int)
assert disp.shape == (64, 7, 7, 3) and disp.min() >= 0 and disp.max() <= 255
fil_png = np.array(Image.open(CODE / "filters.png").convert("RGB")).astype(int)
assert fil_png.shape == (74, 74, 3)
worst = 0
for i in range(64):
    y0, x0 = 2 + (i // 8) * 9, 2 + (i % 8) * 9
    worst = max(worst, int(np.abs(fil_png[y0:y0 + 7, x0:x0 + 7] - disp[i]).max()))
assert worst <= 1, f"§8's filter tiles vs filters.png differ by {worst}"
info.append(f"§8's 64 filter tiles match filters.png within {worst} level (torchvision rounds with +0.5 and floor; the data file with rint)")
line, _ = find(8, r"three filters picked by rule")
picks_raw = jtail(line)
picks = {"vertical": picks_raw["vertical edges"], "horizontal": picks_raw["horizontal edges"], "color": picks_raw["color"]}
cmaps = []
for line in sec[8]:
    m = re.match(r"^  conv1 channel (\d+) \((.+?)\), 112 x 112 averaged to 56 x 56, largest ([\d.]+): ", line)
    if m:
        cmaps.append({"stage": "conv1", "channel": int(m.group(1)), "what": m.group(2), "largestText": m.group(3), "arr": np.array(jtail(line))})
        continue
    m = re.match(r"^  (layer[123]) channel (\d+) \(one of its 3 most active on this photo\), (\d+) x (\d+): ", line)
    if m:
        cmaps.append({"stage": m.group(1), "channel": int(m.group(2)), "what": "one of its 3 most active", "largestText": None, "arr": np.array(jtail(line))})
        continue
    m = re.match(r"^    layer4 channel (\d+), 7 x 7: ", line)
    if m:
        cmaps.append({"stage": "layer4", "channel": int(m.group(1)), "what": "bell cote", "largestText": None, "arr": np.array(jtail(line))})
size_of = {"conv1": 56, "layer1": 28, "layer2": 28, "layer3": 14, "layer4": 7}
for c_ in cmaps:
    assert c_["arr"].shape == (size_of[c_["stage"]],) * 2 and c_["arr"].min() >= 0 and c_["arr"].max() == 255, (c_["stage"], c_["channel"])
assert [c_["channel"] for c_ in cmaps if c_["stage"] == "conv1"] == [picks["vertical"], picks["horizontal"], picks["color"]]
_, m = find(8, r"layer4: the 3 channels \(of 512\) that add most to the 'bell cote' score \(fc weight x average activation: (\[.*\]); the score is ([\d.]+)\):")
contrib_raw, bell_score = m.group(1), m.group(2)
contrib = json.loads(contrib_raw)
contrib_texts = [t.strip() for t in contrib_raw[1:-1].split(",")]
l4 = [c_["channel"] for c_ in cmaps if c_["stage"] == "layer4"]
assert len(l4) == 3 and contrib == sorted(contrib, reverse=True)
HIER = {
    "stages": stages,
    "fc": {"text": f"{fc_text} = {fmt_int(fc_knobs)}", "knobs": fc_knobs, "knobsText": fmt_int(fc_knobs)},
    "blocks": n_blocks, "downsample": n_down, "layersText": layers_text,
    "filters": {"maxAbs": max_abs, "maxAbsTexts": max_abs_texts, "blank": blank, "picks": picks},
    "bell": {"channels": l4, "contrib": contrib, "contribTexts": contrib_texts, "contribShow": ["+" + t for t in contrib_texts], "scoreText": bell_score},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 skip connections


def g3list(raw):
    return [t.strip() for t in raw[1:-1].split(",")]


skip = {}
for key, label in (("plain", "plain, no normalization"), ("residual", "residual, no normalization")):
    i0 = next(i for i, l in enumerate(sec[9]) if l.startswith(label + " (32 layers"))
    m = re.match(rf"^{re.escape(label)} \(32 layers, ([\d,]+) knobs\):$", sec[9][i0])
    knobs9 = inum(m.group(1))
    bl_raw = jafter(sec[9][i0 + 1], "(conv 1-31, then the output):")[1]
    loss_raw = jafter(sec[9][i0 + 2], "(index 0 = the start):")[1]
    m2 = re.search(r"test accuracy ([\d.]+)%$", sec[9][i0 + 2])
    bl = json.loads(bl_raw)
    assert len(bl) == 32 and bl[-1] == 1.0
    skip[key] = {"blame": bl, "blameTexts": g3list(bl_raw), "blameShow": [sci_math(t) for t in g3list(bl_raw)],
                 "loss": json.loads(loss_raw), "lossTexts": g3list(loss_raw), "testText": m2.group(1)}
assert knobs9 == (9 * 1 * 16 + 16) + 30 * (9 * 16 * 16 + 16) + (16 * 10 + 10) == 69930
_, m = find(9, r"\(a guess scores ln 10 = ([\d.]+) and (\d+)%\)")
assert m.group(1) == f"{math.log(10):.4f}"
guess_loss, guess_acc = m.group(1), m.group(2)
bn = {}
for key, label in (("plain12", "plain, 12 layers"), ("plain32", "plain, 32 layers"), ("residual32", "residual, 32 layers")):
    line, m = find(9, rf"^  {re.escape(label)}: training loss per epoch (\[.*\]); test accuracy ([\d.]+)%$")
    bn[key] = {"label": label, "loss": json.loads(m.group(1)), "lossTexts": g3list(m.group(1)), "testText": m.group(2)}
SKIP = {"layers": 32, "knobs": knobs9, "knobsText": fmt_int(knobs9), **skip, "guessLossText": guess_loss, "guessAccText": guess_acc, "bn": bn}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 transfer learning
_, m = find(10, r"logistic regression \(AI04\) on the 100: test accuracy ([\d.]+)%")
frozen = m.group(1)
_, m = find(10, r"with all 1,077 training images labeled: ([\d.]+)%")
frozen_all = m.group(1)
_, m = find(10, r"logistic regression on the 64 raw pixels of the same 100: ([\d.]+)%")
raw_lr = m.group(1)
_, m = find(10, r"then all ([\d,]+) knobs trained on the 100: Adam ([\d.]+), batches of 32, (\d+) epochs\): test accuracy ([\d.]+)%")
ft_knobs, ft_lr, ft_epochs, ft_acc = inum(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
assert ft_knobs == resnet_knobs - fc_knobs + 512 * 10 + 10
_, m = find(10, r"small CNN from scratch \(([\d,]+) knobs\) on the same 100 .*: test accuracy ([\d.]+)%")
assert inum(m.group(1)) == cnn_total
scratch = m.group(2)
_, m = find(10, r"frozen ResNet-18 \(all ([\d.]+) million ImageNet knobs fixed\)")
frozen_millions = m.group(1)
assert f"{(resnet_knobs - fc_knobs) / 1e6:.1f}" == frozen_millions
TRANSFER = {"labeled": 100, "perDigit": 10, "frozenText": frozen, "frozenAllText": frozen_all, "rawText": raw_lr,
            "fineTunedText": ft_acc, "fineTunedKnobs": ft_knobs, "fineTunedKnobsText": fmt_int(ft_knobs), "fineTuneLrText": ft_lr,
            "epochs": ft_epochs, "scratchText": scratch, "scratchKnobsText": fmt_int(cnn_total), "frozenMillionsText": frozen_millions}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §11 adversarial examples
_, m = find(11, r"^before: (.*)$")
before = guesses(m.group(1))
assert [(g["label"], g["pctText"]) for g in before] == [(g["label"], g["pctText"]) for g in top5["china"]]
fgsm = {}
for eps in (1, 2):
    _, m = find(11, rf"^fast gradient sign \(one step away from 'bell cote'\), every value changed by at most {eps}: (.*)$")
    fgsm[str(eps)] = guesses(m.group(1))
_, m = find(11, r"^  after: (.*)  \(giant panda: ([\d.]+); bell cote: ([\d.]+)\)$")
after, panda_p, bell_p = guesses(m.group(1)), m.group(2), m.group(3)
assert after[0]["label"] == "giant panda" and f"{float(panda_p):.2%}" == after[0]["pctText"] + "%"
bell_pct_show = f"{float(bell_p) * 100:.4f}".rstrip("0").rstrip(".")
line, _ = find(11, r"giant panda's probability before each step")
steps_raw = jafter(line, "(on the unrounded image):")[1]
steps = json.loads(steps_raw)
step_texts = g3list(steps_raw)
assert len(steps) == 20 and all(b >= a for a, b in zip(steps, steps[1:]))
_, m = find(11, r"the change: largest (\d+) of 255; average size ([\d.]+); values changed by -2, -1, 0, \+1, \+2: (\{.*\}) of ([\d,]+); ([\d.]+)% of the values changed")
largest, avg_text, counts, total, changed_text = int(m.group(1)), m.group(2), json.loads(m.group(3)), inum(m.group(4)), m.group(5)
d_full = panda_png.astype(int) - crop_png.astype(int)
vals, cnts = np.unique(d_full, return_counts=True)
assert {str(int(v)): int(c) for v, c in zip(vals, cnts)} == counts, "§11's counts vs china_panda224.png - china_crop224.png"
assert total == d_full.size == 150528 and largest == np.abs(d_full).max() == 2 and f"{np.abs(d_full).mean():.3f}" == avg_text
assert f"{(d_full != 0).mean():.1%}" == changed_text + "%"
_, m = find(11, r"^control: random noise of the same size \(every value \+2 or -2 at random, seed 0\): (.*)$")
control = guesses(m.group(1))
_, m = find(11, r"^the same attack with every value within 1: (.*)$")
within1 = guesses(m.group(1))
_, m = find(11, r"^the same attack aimed at 'gibbon' \(within 2\): (.*)$")
gibbon = guesses(m.group(1))
_, m = find(11, r"^flower.jpg \(honeycomb ([\d.]+)% before\), aimed at 'giant panda' \(within 2\): (.*)$")
flower_before, flower_after = m.group(1), guesses(m.group(2))
assert flower_before == top5["flower"][0]["pctText"]
_, m = find(11, r"reloaded china_panda224.png: (.*)$")
reloaded = guesses(m.group(1))
assert reloaded[0]["label"] == "giant panda" and reloaded[0]["pctText"] == after[0]["pctText"]
line, m = find(11, r"the change on section 3's 64 x 64 tower patch \(rows (\d+)-(\d+), cols (\d+)-(\d+)\)")
assert tuple(int(g) for g in m.groups()) == (pr0, pr1, pc0, pc1)
change_patch = np.array(jtail(line, "128 + 60 x change): "))
assert change_patch.shape == (64, 64, 3) and (change_patch == d_full[pr0:pr1 + 1, pc0:pc1 + 1]).all(), "§11's patch vs the PNGs"
ATTACK = {
    "before": before, "fgsm": fgsm, "after": after, "pandaText": panda_p, "bellText": bell_p, "bellPctShow": bell_pct_show,
    "steps": steps, "stepTexts": step_texts, "stepShow": [sci_math(t) for t in step_texts],
    "change": {"largest": largest, "avgText": avg_text, "counts": counts, "total": total, "totalText": fmt_int(total), "changedText": changed_text,
               "patchRows": [pr0, pr1], "patchCols": [pc0, pc1], "gain": 60},
    "control": control, "within1": within1, "gibbon": gibbon, "flower": {"beforeText": flower_before, "after": flower_after}, "reloaded": reloaded,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the Short's numbers and the scripts' quoted strings
short_txt = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
long_txt = SCRIPTS[0].read_text(encoding="utf-8") if SCRIPTS else ""


def quoted(s, where="both"):
    hay = {"long": long_txt, "short": short_txt, "both": long_txt + "\n" + short_txt}[where]
    if hay and s not in hay:
        raise AssertionError(f"script ({where}) should quote {s!r}")


if SCRIPTS:
    pick = lambda gs, lab: next(g for g in gs if g["label"] == lab)  # noqa: E731
    quoted(f"bell cote {pick(before, 'bell cote')['pctText']}%", "short")
    quoted(f"palace {pick(before, 'palace')['pctText']}%", "short")
    quoted(f"giant panda {after[0]['pctText']}%", "short")
    quoted(f"bell cote {bell_pct_show}%", "short")
    quoted(f"bell cote {pick(control, 'bell cote')['pctText']}%", "short")
    quoted(ATTACK["stepShow"][0].replace("{", "").replace("}", ""), "short")
    quoted(f"{step_texts[8]} (step 9)", "short")
    quoted(f"{step_texts[16]} (step 17)", "short")
    quoted(f"{step_texts[4]} (step 5)", "long")
    quoted(f"{step_texts[11]} (step 12)", "long")
    quoted(f"`{panda_p}`", "long")
    quoted(f"average {avg_text}", "long")
    quoted(f"{changed_text}% of the values changed", "long")
    quoted(f"palace {fgsm['1'][0]['pctText']}%", "long")
    quoted(f"palace {pick(control, 'palace')['pctText']}%", "long")
    for k_ in ("flat", "cnn"):
        quoted(f"{nets[k_]['testText']}%", "long")
    quoted(f"moved right: {nets['flat']['shiftTexts']['right']}% · {nets['cnn']['shiftTexts']['right']}%", "long")
    quoted(f"moved left: {nets['flat']['shiftTexts']['left']}% · {nets['cnn']['shiftTexts']['left']}%", "long")
    quoted(f"{nets['pool']['testText']}% → {nets['pool']['shiftTexts']['right']}% (right) · {nets['pool']['shiftTexts']['left']}% (left)", "long")
    e9 = next(e for e in examples if e["testIndex"] == 9)
    quoted(f"`{e9['flat']['answer']} · p {e9['flat']['pText']}`", "long")
    quoted(f"`{e9['cnn']['answer']} · p {e9['cnn']['pText']}`", "long")
    quoted(f"{KNOBS['cnn']['sumText']}", "long")
    quoted(f"`{fmt_int(flat_total)}`", "long")
    quoted(f"150,528 × 512 + 512 = {fmt_int(flat_knobs)}", "long")
    quoted(f"427 × 640 × 3 = {fmt_int(DATA['china']['numbers'])}", "long")
    quoted(f"x {DATA['china']['boxTexts'][0]}–{DATA['china']['boxTexts'][2]}, y {DATA['china']['boxTexts'][1]}–{DATA['china']['boxTexts'][3]}", "long")
    quoted(f"[{', '.join(str(v) for v in block_rgb[4][0])}]", "long")
    quoted(f"flat network, scrambled pixels: {scr_flat}% · real images: {nets['flat']['testText']}%", "long")
    quoted(f"right column {right_ink} − left column {left_ink} = {wsum}", "long")
    quoted(" + ".join(f"{a} × {str(b).replace('-', '−')}" for a, b in terms) + f" = {wsum}", "long")
    quoted(f"from {str(patch_maps['vertical']['min']).replace('-', '−')} to {patch_maps['vertical']['max']}", "long")
    for r_ in out_sizes[:4]:
        quoted(r_["show"] + (" (rounded down)" if r_["n"] == 224 else ""), "long")
    quoted(f"`{' '.join(strip0(v) for v in filters['horizontal']['map'][2])}`", "long")
    quoted(f"row 0 `{' '.join(strip0(v).replace('-', '−') for v in V[0])}`", "long")
    quoted(f"row 4 `{' '.join(strip0(v).replace('-', '−') for v in V[4])}`", "long")
    quoted(" / ".join(" ".join(strip0(v) for v in row) for row in pool), "long")
    quoted(f"plain: loss {skip['plain']['lossTexts'][-1]} · {skip['plain']['testText']}%", "long")
    quoted(f"with skips: loss {skip['residual']['lossTexts'][-1]} · {skip['residual']['testText']}%", "long")
    quoted(f"plain, 12 layers: {bn['plain12']['lossTexts'][0]} → {bn['plain12']['lossTexts'][-1]}", "long")
    quoted(f"plain, 32 layers: {bn['plain32']['lossTexts'][0]} → {bn['plain32']['lossTexts'][-1]}", "long")
    quoted(f"`{skip['residual']['blameTexts'][0]}` at conv 1", "long")
    quoted(skip["plain"]["blameShow"][0].replace("{", "").replace("}", ""), "long")
    quoted(f"{frozen}%", "long")
    quoted(f"fine-tuned ResNet-18: {ft_acc}%", "long")
    quoted(f"({fmt_int(cnn_total)} knobs): {scratch}%", "long")
    quoted(f"logistic regression on the raw pixels: {raw_lr}%", "long")
    quoted(f"learning rate {ft_lr}", "long")
    quoted(" · ".join(c_ for c_ in HIER["bell"]["contribShow"]), "long")
    quoted(f"bell cote score {bell_score}", "long")
    quoted(" → ".join(str(s_["rf"]) for s_ in stages if s_["key"] not in ("input", "maxpool")) + " pixels", "long")
    quoted(", ".join(str(b) for b in blank), "long")
    quoted(f"top-1 {top1_text}% · top-5 {top5_text}%", "long")
    quoted(f"{fmt_int(resnet_knobs)} knobs", "long")
    quoted(f"{fc_text.replace(' x ', ' × ')} = {fmt_int(fc_knobs)}", "long")
    quoted(f"{fmt_int(rn_first)} weights", "long")
    quoted(f"{ink_off['right']}% right, {ink_off['left']}% left", "long")
    quoted(f"test image {seven_k}", "long")
    for name in ("china", "flower"):
        quoted(" · ".join(f"{g['label']} {g['handsOnText']}%" for g in top5[name]), "long")
    # every decimal number the scripts quote that appears in no code output
    corpus = vd + "\n" + out_resnet
    for txt in (long_txt, short_txt):
        for tok in sorted(set(re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", txt))):
            if tok not in corpus:
                info.append(f"script number {tok} is not in the code outputs (published or derived?)")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on code and output
src_lines = hands_py.rstrip("\n").split("\n")
code_lines = [l for l in src_lines if l.strip() and not l.startswith("#")]
assert code_lines[0].startswith("import torch")
out_lines = out_resnet.rstrip("\n").split("\n")


def line_of(pat):
    hits = [i for i, l in enumerate(code_lines) if re.search(pat, l)]
    assert len(hits) == 1, (pat, hits)
    return hits[0]


resnet_lines = {
    "weights": line_of(r"^weights = ResNet18_Weights.IMAGENET1K_V1"),
    "model": line_of(r"^model = resnet18\(weights=weights\)"),
    "transforms": line_of(r"weights.transforms\(\)\(photo\)"),
    "topk": line_of(r"probs.topk\(5\)"),
    "stageLoop": line_of(r"^    for stage in "),
    "filters": line_of(r"^filters = model.conv1.weight"),
    "saveImage": line_of(r"^save_image\(filters"),
}
out_index = {"knobs": 0, "china": 1, "flower": 2, "input": 3, "conv1": 4, "layer1": 5, "layer2": 6, "layer3": 7, "layer4": 8, "filters": 9}
assert out_lines[out_index["input"]].startswith("input (") and out_lines[out_index["layer4"]].startswith("layer4 (") and out_lines[out_index["filters"]].startswith("first-layer filters")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the test digits as dataset indices (AI08's DIGIT_IMAGES order)
if AI08_DATA.exists():
    a8 = AI08_DATA.read_text(encoding="utf-8")
    ink = re.search(r"export const INK_CODE = '([0-9a-g]+)';", a8).group(1)
    body = a8[a8.index("export const DIGIT_IMAGES"):]
    codes = re.findall(r"'([0-9a-g]{64})'", body[: body.index("];")])
    assert len(codes) == len(Xd)
    for i in i_te:
        assert [ink.index(ch) for ch in codes[i]] == Xd[i].astype(int).tolist(), i
else:
    warnings.append(f"{AI08_DATA} not found: digits vs AI08 not checked")
TEST_DIGITS = [int(v) for v in i_te]
test_labels = [int(yd[i]) for i in i_te]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# PNGs (public/ai12): photos copied or exported; data pictures one pixel per printed value, nearest-neighbor
PUB.mkdir(parents=True, exist_ok=True)
png = {}


def save(name, arr, mode):
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode).save(PUB / name, optimize=True)
    return f"{PUB_PREFIX}/{name}"


for src in ("china_crop224.png", "china_panda224.png", "filters.png"):
    shutil.copyfile(CODE / src, PUB / src)
    assert (PUB / src).read_bytes() == (CODE / src).read_bytes()
png["chinaCrop"] = f"{PUB_PREFIX}/china_crop224.png"
png["panda"] = f"{PUB_PREFIX}/china_panda224.png"
png["filtersGrid"] = f"{PUB_PREFIX}/filters.png"
png["chinaFull"] = save("china.png", load_sample_image("china.jpg"), "RGB")
png["flowerFull"] = save("flower.png", load_sample_image("flower.jpg"), "RGB")
png["flowerCrop"] = save("flower_crop224.png", flower_crop, "RGB")
assert (np.array(Image.open(PUB / "china.png")) == load_sample_image("china.jpg")).all()
china_full = load_sample_image("china.jpg")
for ci, cname in enumerate(("Red", "Green", "Blue")):
    layer = np.zeros_like(china_full)
    layer[..., ci] = china_full[..., ci]
    png[f"china{cname}"] = save(f"china_{cname.lower()}.png", layer, "RGB")
atlas = np.zeros((56, 56, 3), dtype=np.uint8)
for i in range(64):
    atlas[(i // 8) * 7:(i // 8) * 7 + 7, (i % 8) * 7:(i % 8) * 7 + 7] = disp[i]
png["filterAtlas"] = save("filter_atlas.png", atlas, "RGB")
png["patchGray"] = save("patch_gray.png", patch_gray, "L")


SIGNED_GAMMA = 0.6


def signed_rgba(arr, gamma=1.0):
    """A map as RGBA: positive amber, negative slate, alpha = (|value| / the map's largest |value|) ** gamma (one scale for both
    signs; gamma < 1 lifts the faint edges so a few strong ones don't leave the rest black; display only, no number shown)."""
    a = np.asarray(arr, dtype=float)
    m_ = max(abs(a.min()), abs(a.max()), 1e-9)
    out_ = np.zeros(a.shape + (4,), dtype=np.uint8)
    out_[a > 0, :3] = AMBER
    out_[a < 0, :3] = SLATE
    out_[..., 3] = np.rint((np.abs(a) / m_) ** gamma * 255).astype(np.uint8)
    return out_


def amber_rgba(arr255):
    out_ = np.zeros(np.asarray(arr255).shape + (4,), dtype=np.uint8)
    out_[..., :3] = AMBER
    out_[..., 3] = np.asarray(arr255, dtype=np.uint8)
    return out_


patch_png = {}
for key, pm in patch_maps.items():
    patch_png[key] = save(f"patch_{key}.png", signed_rgba(pm["arr"], 1.0 if key == "blur" else SIGNED_GAMMA), "RGBA")
cmap_png = []
for c_ in cmaps:
    cmap_png.append(save(f"{c_['stage']}_ch{c_['channel']}.png", amber_rgba(c_["arr"]), "RGBA"))
gain = 60
png["changePatch"] = save("change_patch_x60.png", 128 + gain * change_patch, "RGB")
png["changeFull"] = save("change_full_x60.png", 128 + gain * d_full, "RGB")
for name in ("change_patch_x60.png", "change_full_x60.png"):
    back = (np.array(Image.open(PUB / name)).astype(int) - 128) // gain
    assert set(np.unique(back)) <= {-2, -1, 0, 1, 2}
PATCH = {
    "rows": [pr0, pr1], "cols": [pc0, pc1], "size": 64,
    "grayMin": int(patch_gray.min()), "grayMax": int(patch_gray.max()), "png": png["patchGray"],
    "maps": {k_: {"name": v_["name"], "min": v_["min"], "max": v_["max"], "minText": v_["minText"], "maxText": v_["maxText"], "png": patch_png[k_]}
             for k_, v_ in patch_maps.items()},
}
CHANNEL_MAPS = [{"key": f"{c_['stage']}:{c_['channel']}", "stage": c_["stage"], "channel": c_["channel"], "what": c_["what"],
                 "size": int(c_["arr"].shape[0]), "largestText": c_["largestText"], "png": p_} for c_, p_ in zip(cmaps, cmap_png)]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI11's converters)


def qs(v):
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + json.dumps(v, ensure_ascii=False)[1:-1].replace('\\"', '"') + "'"


TAB, NL = chr(9), chr(10)


def scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def ts(v, indent=0, width=130):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v):
            return "NaN"
        r_ = repr(v)
        return r_[:-2] if r_.endswith(".0") else r_
    if isinstance(v, str):
        return qs(v)
    if isinstance(v, (list, tuple)):
        one = "[" + ", ".join(ts(x, indent + 1, 10**9) for x in v) + "]"
        rows = all(scalar(x) for x in v) or all(isinstance(x, (list, tuple)) and all(scalar(y) for y in x) for x in v)
        if rows or len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "[" + NL + "".join(pad + ts(x, indent + 1, width) + "," + NL for x in v) + TAB * indent + "]"
    if isinstance(v, dict):
        def key(k):
            return k if re.fullmatch(r"[A-Za-z_$][\w$]*|\d+", str(k)) else qs(str(k))

        one = "{" + ", ".join(f"{key(k)}: {ts(x, indent + 1, 10**9)}" for k, x in v.items()) + "}"
        if len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "{" + NL + "".join(f"{pad}{key(k)}: {ts(x, indent + 1, width)}," + NL for k, x in v.items()) + TAB * indent + "}"
    raise TypeError(type(v))


out = []


def emit(s=""):
    out.append(s)


def head(title):
    emit("// ── " + title + " " + "─" * max(4, 110 - len(title)))
    emit()


emit("// Real outputs used on screen in AI12, generated from")
emit("// series/02-artificial-intelligence/ai12-how-machines-see-convolutional-networks/code/{visual_data,output_resnet}.txt, resnet_photos.py,")
emit("// china_crop224.png, china_panda224.png and filters.png by the AI12 kit's converter (code/make_vision_data.py <code dir> <this file>")
emit("// <public/ai12 dir> [<script.long.md> <script.short.md>]), which parses the saved outputs and re-checks them against each other,")
emit("// against the digits and the two photos, and against the scripts' quoted strings. GENERATED: never edit a number by hand. Do NOT")
emit("// re-run visual_data.py: §10's fine-tuned accuracy and §11's attack aren't bit-reproducible, and the narration quotes the saved run.")
emit("// Data: the handwritten digits bundled with scikit-learn (load_digits; UCI, CC BY 4.0; AI11's split: 1,077 training, 270")
emit("// validation, 450 test images), tag `real data · handwritten digits`; the two sample photos bundled with scikit-learn (china.jpg,")
emit("// flower.jpg; CC BY 2.0), tag `sample photo · scikit-learn · CC BY 2.0`; ResNet-18 with torchvision's ImageNet weights, tag")
emit("// `real output · ResNet-18`. `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-'; show them with `minus()`")
emit("// from aiVision.tsx, which swaps in U+2212; percentages without the '%'). `…Show` fields are DERIVED on-screen forms of a printed")
emit("// number (U+2212 and × already in; powers as `^{…}` for MathText / SvgMath, e.g. '2.52 × 10^{−9}'). Map `…Texts` drop a printed")
emit("// '.0' ('9.0' → '9'). Pictures: IMG / PATCH / CHANNEL_MAPS name PNGs in public/ai12/ (pass them through `staticFile`), one pixel per")
emit("// printed value, to be drawn with `imageRendering: 'pixelated'`; signed maps are amber (positive) / slate (negative) with alpha =")
emit("// (|value| / the map's largest |value|)^0.6 (blur: linear), channel maps amber with alpha = the printed 0–255 value, the change patch")
emit("// 128 + 60 × change.")
emit()
emit("/** An 8 × 8 (or any) grid of numbers, row by row. */")
emit("export type Grid = number[][];")
emit("/** One guess as printed: the class name, its percentage (number) and the printed percentage text (no '%'). `handsOnText` = the")
emit(" * hands-on's 1-decimal print (output_resnet.txt), where there is one. */")
emit("export type Guess = {label: string; pct: number; pctText: string; handsOnText?: string};")
emit("/** One of the three hand filters of §2. */")
emit("export type FilterKey = 'vertical' | 'horizontal' | 'blur';")
emit("/** A digit network of §6: `flat` = AI11's 64 → 512 → 512 → 10; `cnn` = the small CNN; `pool` = the same CNN with a 2 × 2 pool. */")
emit("export type DigitNetKey = 'flat' | 'cnn' | 'pool';")
emit()
head("§0 the data, the photos and the networks")
emit("/** §0: the digits' split; each photo's size, its 224 × 224 crop and the crop's box in the full photo ([x0, y0, x1, y1], printed to")
emit(" * 1 decimal; `crop` = the exact mapping: full x = (crop.left + x) × crop.scaleX, full y = (crop.top + y) × crop.scaleY, checked); ResNet-18. */")
emit("export const DATA = " + ts(DATA) + " as const;")
emit()
head("§1 images as numbers")
emit("/** §1: the 7 (test image 5) as 8 × 8 ink 0–16 and its flat row of 64; the 6 × 6 block of the china crop (rows 62–67, cols 82–87) as")
emit(" * [R, G, B] per pixel and in gray; the flat 512-neuron layer on the 224 × 224 color crop (77,070,848 knobs) vs AI11's first layer. */")
emit("export const IMAGES = " + ts(IMAGES) + ";")
emit()
head("§2 convolution by hand")
emit("/** §2: the three 3 × 3 filters (weights as printed: blur 0.1111; `weightTexts` as shown: '-1', '0', '1', blur '1/9') and their 6 × 6")
emit(" * maps on the 7 (no padding, stride 1); the worked cell (the vertical-edge map's largest value, row 4 col 1: the window, its nine")
emit(" * terms and products, the sum 41 = right column 41 − left column 0); the most negative cell; the padded (8 × 8) and strided (4 × 4)")
emit(" * vertical-edge maps; true convolution (sign reversed); the output-size rows (`text` printed, `show` DERIVED with ÷ and U+2212). */")
emit("export const CONV: {")
emit("\tfilters: Record<FilterKey, {name: string; weights: Grid; weightTexts: string[][]; map: Grid; mapTexts: string[][]}>;")
emit("\tworked: {row: number; col: number; rows: number[]; cols: number[]; window: Grid; products: Grid; sum: number; termsText: string; terms: {pixel: number; weight: number; product: number}[]; rightInk: number; leftInk: number};")
emit("\tmostNegative: {row: number; col: number; value: number};")
emit("\tpadded: {padding: number; stride: number; map: Grid; mapTexts: string[][]};")
emit("\tstrided: {padding: number; stride: number; map: Grid; mapTexts: string[][]};")
emit("\ttrueConv: {flipped: Grid; map: Grid; equalsMinus: boolean};")
emit("\toutSizes: {label: string; n: number; padding: number; filter: number; stride: number; out: number; roundedDown: boolean; text: string; show: string}[];")
emit("} = " + ts(CONV) + ";")
emit()
head("§3 the filters on a 64 x 64 patch of the photo")
emit("/** §3: the 64 × 64 tower patch of the china crop (rows 56–119, cols 24–87), gray 0–255 (`png`, one pixel per value), and the three")
emit(" * filters' signed maps (padding 1, so 64 × 64; `min` / `max` as printed; `png` amber / slate, alpha = (|value| / the largest)^0.6, blur linear). */")
emit("export const PATCH: {rows: number[]; cols: number[]; size: number; grayMin: number; grayMax: number; png: string; maps: Record<FilterKey, {name: string; min: number; max: number; minText: string; maxText: string; png: string}>} = " + ts(PATCH) + ";")
emit()
head("§4 ReLU, pooling and shifting")
emit("/** §4: the 7's vertical-edge map after ReLU, its 2 × 2 max-pool (3 × 3) with each block's winner (0 top-left, 1 top-right, 2 bottom-")
emit(" * left, 3 bottom-right; `winnerCells` = [row, col] in the 6 × 6 map, block by block), and the 7 moved one pixel right: its image, its")
emit(" * map (= the original moved one column, checked), its pool (2 of 9 cells unchanged) and the global max (41 both). */")
emit("export const POOL = " + ts(POOL) + ";")
emit()
head("§5 weight sharing: knobs and multiply-adds")
emit("/** §5: knobs per layer of the small CNN (`text` = '(3 x 3 x 1 + 1) x 32 = 320' as printed; `sumText` DERIVED '320 + 18,496 + 650 =")
emit(" * 19,466'), AI11's flat network (301,066, 15.5 × more), ResNet-18's first layer (9,408 weights), multiply-adds. */")
emit("export const KNOBS = " + ts(KNOBS) + " as const;")
emit()
head("§6 the small CNN vs AI11's flat network (the shift test)")
emit("/** §6: share of ink pushed off the edge per shift; each network's knobs, best epoch, validation per epoch, test accuracy, accuracy")
emit(" * with every test digit moved one pixel (`shiftTexts` as printed, no '%'), and its answer for the 7 before / after the move; the 223")
emit(" * digits the flat network loses and the CNN keeps, and the first three (test images 7, 9, 12: ink, the moved ink (DERIVED: one")
emit(" * column right, blank fill), both answers); the CNN's 64 pooled features for the 7 (57 identical); its 32 learned 3 × 3 filters; the")
emit(" * pixel-order test (`perm`: new pixel i takes old pixel perm[i]; the 7 scrambled; both networks retrained). */")
emit("export const SHIFT_TEST: {")
emit("\tinkOffTexts: Record<'right' | 'left' | 'down' | 'up', string>;")
emit("\tnets: Record<DigitNetKey, {label: string; knobs: number; knobsText: string; bestEpoch: number; valText: string; testText: string; test: number; valPerEpoch: number[]; shiftTexts: Record<'right' | 'left' | 'down' | 'up', string>; shift: Record<'right' | 'left' | 'down' | 'up', number>; seven: {answer: number; pText: string; p7Text: string}; sevenMoved: {answer: number; pText: string; p7Text: string}}>;")
emit("\tboth: {count: number; of: number};")
emit("\texamples: {testIndex: number; datasetIndex: number; label: number; pixels: Grid; moved: Grid; flat: {answer: number; pText: string}; cnn: {answer: number; pText: string}}[];")
emit("\tfeatures: {identical: number; of: number; largestDiffText: string};")
emit("\tcnnFilters: number[][][];")
emit("\tscramble: {perm: number[]; seven: Grid; flatText: string; flatEpoch: number; cnnText: string; cnnEpoch: number};")
emit("} = " + ts(SHIFT_TEST) + ";")
emit()
head("§7 ResNet-18's top-5 guesses")
emit("/** §7: the top-5 for the two 224 × 224 crops (2 decimals; `handsOnText` = output_resnet.txt's 1 decimal, checked within rounding),")
emit(" * and the ImageNet class indices §7 looked up. */")
emit("export const TOP5: {china: Guess[]; flower: Guess[]; classIndex: Record<string, number>} = " + ts(TOP5) + ";")
emit()
head("§8 the feature hierarchy")
emit("/** §8: ResNet-18's stages on the china crop: channels × height × width (`shapeText` printed with ' x '), the receptive field (pixels")
emit(" * of the 224 crop one cell sees; re-computed) and knobs (they sum, with fc, to 11,689,512); the 8 residual blocks; the first layer's")
emit(" * largest |weight| per filter, the 8 nearly blank filters, the three picked by rule (vertical 8, horizontal 0, color 23); the three")
emit(" * layer4 channels that add most to the bell-cote score (fc weight × average activation) and the score. */")
emit("export const HIER: {")
emit("\tstages: {key: 'input' | 'conv1' | 'maxpool' | 'layer1' | 'layer2' | 'layer3' | 'layer4'; channels: number; h: number; w: number; rf: number; knobs: number; shapeText: string; rfText: string; knobsText: string}[];")
emit("\tfc: {text: string; knobs: number; knobsText: string};")
emit("\tblocks: number; downsample: number; layersText: string;")
emit("\tfilters: {maxAbs: number[]; maxAbsTexts: string[]; blank: number[]; picks: {vertical: number; horizontal: number; color: number}};")
emit("\tbell: {channels: number[]; contrib: number[]; contribTexts: string[]; contribShow: string[]; scoreText: string};")
emit("} = " + ts(HIER) + ";")
emit("/** §8's channel maps on the china crop (after the layer's ReLU, each rescaled 0–255 by its own largest value, as amber-alpha PNGs):")
emit(" * conv1 channels 8 (vertical edges), 0 (horizontal), 23 (color) averaged 112 → 56; layer1's three most active (56 averaged to 28);")
emit(" * layer2's (28) and layer3's (14) three most active; layer4's three bell-cote channels (7 × 7). `key` = 'stage:channel'. */")
emit("export const CHANNEL_MAPS: {key: string; stage: string; channel: number; what: string; size: number; largestText: string | null; png: string}[] = " + ts(CHANNEL_MAPS) + ";")
emit()
head("§9 skip connections")
emit("/** §9: the 32-layer digit CNN without normalization, plain vs residual: blame per layer at the start (conv 1–31, then the output;")
emit(" * relative to the output's; `blameShow` = MathText), training loss per epoch 0–10, test accuracy; a guess (ln 10, 10%); and with batch")
emit(" * norm, plain 12 / plain 32 / residual 32 layers. */")
emit("export const SKIP = " + ts(SKIP) + ";")
emit()
head("§10 transfer learning")
emit("/** §10: 100 labeled digits (10 of each), tested on the 450: frozen ResNet-18 + logistic regression, the same with all 1,077, logistic")
emit(" * regression on the raw pixels, fine-tuned ResNet-18 (Adam 0.0001, 75 epochs), the small CNN from scratch. */")
emit("export const TRANSFER = " + ts(TRANSFER) + " as const;")
emit()
head("§11 adversarial examples")
emit("/** §11: the top-5 before; one-step fast gradient sign (at most 1 / 2); the targeted attack's top-5 after (giant panda 0.999932, bell cote")
emit(" * 0.000001 → `bellPctShow` '0.0001' (DERIVED, %)); giant panda's probability printed before each of the 20 steps (`stepTexts` as printed,")
emit(" * `stepShow` MathText); the change (checked against china_panda224.png − china_crop224.png: largest 2, average 1.346, the counts, 82.5%")
emit(" * changed; the 64 × 64 tower patch shown as 128 + 60 × change); the random ±2 control; the attack within 1; aimed at gibbon; on the")
emit(" * flower; the reloaded PNG. */")
emit("export const ATTACK: {")
emit("\tbefore: Guess[]; fgsm: Record<'1' | '2', Guess[]>; after: Guess[]; pandaText: string; bellText: string; bellPctShow: string;")
emit("\tsteps: number[]; stepTexts: string[]; stepShow: string[];")
emit("\tchange: {largest: number; avgText: string; counts: Record<string, number>; total: number; totalText: string; changedText: string; patchRows: number[]; patchCols: number[]; gain: number};")
emit("\tcontrol: Guess[]; within1: Guess[]; gibbon: Guess[]; flower: {beforeText: string; after: Guess[]}; reloaded: Guess[];")
emit("} = " + ts(ATTACK) + ";")
emit()
head("pictures (public/ai12, pass through staticFile)")
emit("/** The photos and data pictures. chinaCrop / panda / filtersGrid are the episode's files byte for byte; chinaFull / flowerFull are")
emit(" * scikit-learn's photos (427 × 640); flowerCrop is made exactly as weights.transforms() (resize 256, center-crop 224; the same steps")
emit(" * reproduce china_crop224.png pixel for pixel); filterAtlas = §8's 64 filters as 7 × 7 tiles, 8 × 8, no gaps (56 × 56; filter i at")
emit(" * column i % 8, row ⌊i / 8⌋; checked against filters.png's tiles); changePatch / changeFull = 128 + 60 × change (64 × 64 /")
emit(" * 224 × 224); chinaRed / chinaGreen / chinaBlue = the full photo's three channels, each alone (the others 0), for S03's split. */")
emit("export const IMG = " + ts(png) + " as const;")
emit()
head("the hands-on: code/resnet_photos.py and its output")
emit("/** code/resnet_photos.py, every line verbatim (header comment included). */")
emit("export const RESNET_SOURCE = [")
for l in src_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** The lines shown on screen: header comment and blank lines dropped, the rest verbatim. */")
emit("export const RESNET_CODE = [")
for l in code_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into RESNET_CODE for S15's glows: the weights and resnet18(...) lines, weights.transforms(), probs.topk(5), the stage loop,")
emit(" * `filters = model.conv1.weight`, save_image(...). */")
emit("export const RESNET_LINES = " + ts(resnet_lines) + " as const;")
emit("/** code/output_resnet.txt, verbatim, one line each. */")
emit("export const RESNET_OUTPUT = [")
for l in out_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into RESNET_OUTPUT (the knob line, the two photos, the input / stage shapes, the filters line). */")
emit("export const RESNET_OUTPUT_LINES = " + ts(out_index) + " as const;")
emit()
head("the digits (AI11's split, as dataset indices)")
emit("/** The 450 test images (§0's split, AI11's) as indices into AI08's DIGIT_IMAGES (load_digits order, checked pixel for pixel):")
emit(" * `digitTiles(TEST_DIGITS)` (aiClusters.tsx) gives DigitWall tiles with true labels, `digitPixels(TEST_DIGITS[k])` test image k")
emit(" * (test image 5 = the 7; §6's examples are test images 7, 9, 12). */")
emit("export const TEST_DIGITS: number[] = " + ts(TEST_DIGITS) + ";")
emit("/** The 450 test labels, in the same order (checked). */")
emit("export const TEST_LABELS: number[] = " + ts(test_labels) + ";")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
print(f"wrote {len(list(PUB.glob('*.png')))} PNGs to {PUB}")
for s_ in info:
    print("INFO", s_)
for w_ in warnings:
    print("WARNING", w_)
