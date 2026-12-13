# AI11: convert the episode's real outputs (code/*.txt) into remotion/src/episodes/ai11/trainingData.ts.
# Parses visual_data.txt (sections 0-9), gpu_timing.txt (G0-G4), output_train.txt, export_digits.txt, nan_grid.txt and the
# hands-on script train_digits.py, and re-checks them against each other wherever a number appears twice: section 0's knob
# count from the layer sizes and the batch arithmetic; section 1's full-batch updates against its epoch losses, its batch-32
# curve against section 4's lr-0.1 run and its first 40 updates; section 2's three paths re-run from the update rules (plain
# gradient descent, momentum 0.9, Adam), the losses against f(x, y), the settle steps against the losses and the grids, the
# escape path and Adam's first steps; section 3 against section 4 (SGD at 0.01) and its tuned grids against its runs; section
# 4's lr-5 updates against section 8's step table; section 5's schedule re-computed from its stated formula; section 6's
# random start against section 3 and its "none" blame against AI10's (backpropData.ts); section 7's lowest points, rises and
# seed 0 against its curves; section 8's NaN counts step to step, its fix against section 4, the 34-digit weight and the
# whole 32 x 10 grid (nan_grid.txt, which repeats section 8's 20 steps: its step table must match section 8 line for line);
# section 9's arithmetic and G4's big multiply; G2's bandwidths, G3's knob counts and speed-ups, G4's TFLOPS, ratios and
# sweep lists; the hands-on output against section 0; the digits against digits_train.npz, export_digits.txt, section 7's
# 200-image counts and AI08's DIGIT_IMAGES. Timings are copied, never re-measured: do NOT re-run visual_data.py (section 1's
# epoch times) or gpu_timing.py (every G time): the narration quotes the saved ones.
#
#   python -I make_training_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# With the two script files it also checks that the strings the scripts quote match the data (S01 … S18 and the Short), and
# lists (INFO) every decimal number the scripts quote that appears in none of the code outputs, so a stale number shows up.
# Needs numpy and scikit-learn (the main venv) for the digit images.

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]
AI08_DATA = OUT.parent.parent / "ai08" / "clusterData.ts"
AI10_DATA = OUT.parent.parent / "ai10" / "backpropData.ts"
AI09_DATA = OUT.parent.parent / "ai09" / "neuronData.ts"


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
gt = read("gpu_timing.txt")
out_txt = read("output_train.txt")
exp_txt = read("export_digits.txt")
grid_txt = read("nan_grid.txt")
hands_py = read("train_digits.py")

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
assert sorted(sec) == list(range(10)), sorted(sec)
gsec = {}
cur = None
for line in gt.split("\n"):
    m = re.match(r"^== G(\d)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        gsec[cur] = []
        continue
    if cur is not None and line.strip():
        gsec[cur].append(line)
assert sorted(gsec) == list(range(5)), sorted(gsec)

NUM = r"-?\d+(?:\.\d+)?(?:e[-+]\d+)?"
INT = r"\d[\d,]*"


def find(lines, pattern):
    """First regex match in a list of lines (raises if missing)."""
    for line in lines:
        m = re.search(pattern, line)
        if m:
            return m
    raise ValueError(f"no line matches {pattern!r}")


def find_idx(lines, pattern):
    for i, line in enumerate(lines):
        if re.search(pattern, line):
            return i
    raise ValueError(f"no line matches {pattern!r}")


def raw_json(s):
    """JSON with every number kept as its printed text."""
    return json.loads(s, parse_float=str, parse_int=str)


def num(t):
    """Printed number text → int or float ('nan' / 'inf' → float)."""
    if t is None:
        return None
    t = str(t).replace(",", "")
    if t in ("nan", "inf", "-inf"):
        return float(t)
    return int(t) if re.fullmatch(r"[-+]?\d+", t) else float(t)


def nums(v):
    if isinstance(v, list):
        return [nums(x) for x in v]
    return num(v)


def close(a, b, tol):
    return abs(a - b) <= tol + 1e-12


def pct(v, nd=1):
    """A 0-1 fraction as printed by Python's :.1% (e.g. 0.93 → '93.0%')."""
    return f"{v * 100:.{nd}f}%"


def fmt_int(n):
    return f"{int(n):,}"


def m_(s):
    """ASCII '-' → U+2212 before digits (as minus() does in the kit)."""
    return re.sub(r"(^|[\s\[(,:={])-(?=\d|\.\d)", lambda mm: mm.group(1) + "−", s)


def sci_math(t):
    """A printed number in e-notation ('1.16e+10', '3e+08', '1.9e-09') → a MathText string ('1.16 × 10^10', '1.9 × 10^{−9}').
    DERIVED (display only)."""
    mm = re.fullmatch(r"(-?\d+(?:\.\d+)?)e([-+])(\d+)", t)
    assert mm, t
    mant, sign, ex = mm.groups()
    ex = int(ex)
    return f"{m_(mant)} × 10^{{−{ex}}}" if sign == "-" else f"{m_(mant)} × 10^{ex}"


def big_display(t):
    """A printed 3-significant-figure text (section 8's table / section 4's list) → its on-screen form: 'nan' → 'NaN', under
    1,000 as printed (trailing '.0' dropped), up to 999,999 with thousands separators ('3.87e+04' → '38,700'), above that a
    power of ten for MathText ('1.16e+10' → '1.16 × 10^10'). DERIVED (display only)."""
    if t == "nan":
        return "NaN"
    if t in ("inf", "-inf"):
        return t.replace("-", "−")
    v = float(t)
    if abs(v) < 1000:
        s = t[:-2] if t.endswith(".0") else t
        return m_(s)
    if abs(v) < 1e6:
        return f"{int(round(v)):,}"
    if "e" in t:
        return sci_math(t)
    return sci_math(f"{v:.3g}".replace("e+0", "e+").replace("e-0", "e-"))


def g3text(v):
    """Python's f'{v:.3g}' (section 8's format)."""
    return f"{v:.3g}"


# ── TS writer helpers (as AI08 / AI09 / AI10's converters) ─────────────────────────────────────────────
def qs(v):
    """A TS string literal: single quotes unless the text has one."""
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + json.dumps(v, ensure_ascii=False)[1:-1].replace('\\"', '"') + "'"


TAB, NL = chr(9), chr(10)


def scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def ts(v, indent=0, width=130):
    """A Python value as a TypeScript literal. Short values stay on one line; long lists and objects break one item per line,
    except lists of plain number rows (points, grids), which stay on one line."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Infinity" if v > 0 else "-Infinity"
        r = repr(v)
        return r[:-2] if r.endswith(".0") else r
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


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the data and the network
S0 = sec[0]
m = find(S0, rf"^digits: (\d+) images of 8 x 8 pixels; AI08 / AI09's split: ({INT}) training \+ (\d+) test; the ({INT}) split again: ({INT}) training \+ (\d+) validation")
n_all, n_trall, n_test, n_trall2, n_tr, n_val = (num(g) for g in m.groups())
assert n_trall == n_trall2 and n_trall + n_test == n_all and n_tr + n_val == n_trall
m = find(S0, rf"^network ([\d >-]+?) \(ReLU; AI10's larger digit reader\): ({INT}) weights and biases \((.*)\)$")
layers_text, knobs_t, parts_t = m.groups()
LAYERS = [int(v) for v in layers_text.split(" -> ")]
KNOBS = num(knobs_t)
parts = []
for part in parts_t.split("; "):
    pm = re.fullmatch(rf"(\d+) x (\d+) \+ (\d+) = ({INT})", part)
    a, b, c, s = (num(g) for g in pm.groups())
    assert a * b + c == s and c == b, part
    parts.append({"text": part, "params": s, "paramsText": pm.group(4)})
assert [p["params"] for p in parts] == [LAYERS[i] * LAYERS[i + 1] + LAYERS[i + 1] for i in range(len(LAYERS) - 1)]
assert sum(p["params"] for p in parts) == KNOBS
m = find(S0, rf"^one epoch = one pass over all ({INT}) training images; with mini-batches of (\d+) that is (\d+) steps \(iterations\): (\d+) batches of (\d+) and one of (\d+)$")
e_imgs, bs_, spe, nfull, bs2, last = (num(g) for g in m.groups())
assert e_imgs == n_tr and bs_ == bs2 == 32 and spe == math.ceil(n_tr / bs_) and nfull == n_tr // bs_ and last == n_tr % bs_
m = find(S0, rf"^random start \(torch.manual_seed\(0\), PyTorch's default nn.Linear start\): training loss ({NUM}) \(a uniform guess over 10 digits scores ln 10 = ({NUM})\); validation accuracy ({NUM}%)$")
start_loss_t, guess_t, start_acc_t = m.groups()
assert guess_t == f"{math.log(10):.4f}"
tensor_t = find(S0, r"^a batch is a tensor: (.*)$").group(1)
data0 = {
    "images": n_all,
    "trainAll": n_trall,
    "test": n_test,
    "train": n_tr,
    "val": n_val,
    "trainText": fmt_int(n_tr),
    "trainAllText": fmt_int(n_trall),
    "layers": LAYERS,
    "layersText": layers_text,
    "knobs": KNOBS,
    "knobsText": knobs_t,
    "knobParts": parts,
    "batchSize": bs_,
    "stepsPerEpoch": spe,
    "fullBatches": nfull,
    "lastBatch": last,
    "startLoss": float(start_loss_t),
    "startLossText": start_loss_t,
    "guessLossText": guess_t,
    "startValAccText": start_acc_t,
    "tensorText": tensor_t,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 epochs, steps and batch size
S1 = sec[1]
hdr1 = [l for l in vd.split("\n") if l.startswith("== 1.")][0]
m = re.search(rf"plain SGD, learning rate ({NUM}), (\d+) epochs", hdr1)
lr1_t, ep1 = m.group(1), int(m.group(2))
runs1 = {}
NAMES1 = {"full batch (1,077)": "full", "mini-batch of 32": "mini", "batch of 1": "one"}
for i, line in enumerate(S1):
    mm = re.match(rf"^(full batch \(1,077\)|mini-batch of 32|batch of 1): ({INT}) steps? per epoch, ({INT}) steps in all; time per epoch ({NUM}) ms \(({NUM}) microseconds per image\)$", line)
    if not mm:
        continue
    key = NAMES1[mm.group(1)]
    tl = re.match(r"^  training loss per epoch (\[.*\])$", S1[i + 1]).group(1)
    va = re.match(r"^  validation accuracy per epoch (\[.*\])$", S1[i + 2]).group(1)
    batch = {"full": n_tr, "mini": 32, "one": 1}[key]
    spe_ = num(mm.group(2))
    assert spe_ == math.ceil(n_tr / batch) and num(mm.group(3)) == spe_ * ep1
    runs1[key] = {
        "batch": batch,
        "batchText": fmt_int(batch),
        "stepsPerEpoch": spe_,
        "stepsPerEpochText": mm.group(2),
        "steps": num(mm.group(3)),
        "stepsText": mm.group(3),
        "msPerEpoch": float(mm.group(4)),
        "msPerEpochText": mm.group(4),
        "usPerImageText": mm.group(5),
        "trainLoss": nums(raw_json(tl)),
        "valAcc": nums(raw_json(va)),
    }
    assert len(runs1[key]["trainLoss"]) == len(runs1[key]["valAcc"]) == ep1 + 1
    # the microseconds per image are the ms per epoch over 1,077 (both printed from the same median)
    assert close(float(mm.group(4)) / n_tr * 1000, float(mm.group(5)), 0.06), key
assert sorted(runs1) == ["full", "mini", "one"]
u32 = nums(raw_json(find(S1, r"^  mini-batch of 32, all 340 updates \(10 epochs\): (\[.*\])$").group(1)))
u1 = nums(raw_json(find(S1, r"^  batch of 1, the first 340 updates \(a third of epoch 1\): (\[.*\])$").group(1)))
ufull = nums(raw_json(find(S1, r"^  full batch, all 10 updates: (\[.*\])$").group(1)))
m = find(S1, rf"^  batch of 1, mean update loss per epoch: (\[.*\]); its updates in epoch 10 range from ({NUM}) to ({NUM})$")
mean1 = nums(raw_json(m.group(1)))
lo1_t, hi1_t = m.group(2), m.group(3)
assert len(u32) == 340 and len(u1) == 340 and len(ufull) == 10 and len(mean1) == 10
# a full-batch update's loss (the loss on all 1,077 before the step) is the epoch-start training loss
assert ufull == runs1["full"]["trainLoss"][:10], (ufull, runs1["full"]["trainLoss"])
assert u32[0] == 2.313 and close(u1[0], u32[0], 0.05)
runs1["full"]["updates"] = ufull
runs1["mini"]["updates"] = u32
runs1["one"]["updates"] = u1
runs1["one"]["updatesNote"] = "the first 340 updates (a third of epoch 1)"
runs1["one"]["meanPerEpoch"] = mean1
runs1["one"]["epoch10Range"] = {"loText": lo1_t, "hiText": hi1_t}
m = find(S1, r"^  (batch of 1: .*)$")
cos = []
for part in m.group(1).split("; "):
    pm = re.fullmatch(rf"batch of (\d+): ({NUM}) \(over (\d+) batches\)", part)
    cos.append({"batch": int(pm.group(1)), "value": float(pm.group(2)), "text": pm.group(2), "over": int(pm.group(3))})
assert [c["batch"] for c in cos] == [1, 8, 32, 128]
assert all(cos[i]["value"] < cos[i + 1]["value"] for i in range(3))
batch1 = {"lr": float(lr1_t), "lrText": lr1_t, "epochs": ep1, "timedOnText": "timed on our CPU · one thread", **runs1, "cosine": cos}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 optimizers on a made-up valley
S2 = sec[2]
hdr2 = [l for l in vd.split("\n") if l.startswith("== 2.")][0]
m = re.search(rf"f\(x, y\) = ({NUM}) x\^2 \+ ({NUM}) y\^2, start \(({NUM}), ({NUM})\), the bottom at \(0, 0\)", hdr2)
A2, B2, X0, Y0 = (float(g) for g in m.groups())
f2 = lambda x, y: A2 * x * x + B2 * y * y  # noqa: E731
m = find(S2, rf"^across the valley \(y\) it curves ({NUM}) x more sharply than along it \(x\): slopes at the start \(({NUM}), ({NUM})\), ({NUM}) x steeper across; plain gradient descent blows up across it for any learning rate above ({NUM})$")
curv_t, sx_t, sy_t, steep_t, limit_t = m.groups()
assert close(B2 / A2, float(curv_t), 1e-9)
assert close(2 * A2 * X0, float(sx_t), 1e-9) and close(2 * B2 * Y0, float(sy_t), 1e-9)
assert close(abs(float(sy_t) / float(sx_t)), float(steep_t), 1e-9)
assert close(float(limit_t), 2 / (2 * B2) * 1, 1e-9)  # plain GD on b·y² diverges for lr > 2 / (2b) = 0.5
m = find(S2, rf"^steps until the loss stays below ({NUM}) \(the bottom\), for each learning rate in a grid, (\d+) steps max")
below, max_steps = float(m.group(1)), int(m.group(2))
grids = {}
for key, label, pat in (("sgd", "plain gradient descent (SGD)", r"plain gradient descent \(SGD\)"), ("momentum", "momentum 0.9", r"momentum 0\.9"), ("adam", "Adam (default betas 0.9, 0.999)", r"Adam \(default betas 0\.9, 0\.999\)")):
    mm = find(S2, rf"^  {pat}: (\[\[.*\]\]); best: learning rate ({NUM}), (\d+) steps; works for learning rates ({NUM}) to ({NUM})$")
    rows = raw_json(mm.group(1))
    rows = [{"lr": float(a), "lrText": a, "steps": num(b)} for a, b in rows]
    ok = [r for r in rows if r["steps"] is not None]
    best = min(ok, key=lambda r: (r["steps"], r["lr"]))
    assert best["lrText"] == mm.group(2) and best["steps"] == int(mm.group(3)), key
    assert ok[0]["lrText"] == mm.group(4) and ok[-1]["lrText"] == mm.group(5), key
    grids[key] = {"label": label, "rows": rows, "best": {"lr": best["lr"], "lrText": best["lrText"], "steps": best["steps"]}, "worksText": f"{mm.group(4)} to {mm.group(5)}"}
paths = {}
for key, pat in (("sgd", r"plain gradient descent \(SGD\), learning rate"), ("momentum", r"momentum 0\.9, learning rate"), ("adam", r"Adam \(default betas 0\.9, 0\.999\), learning rate")):
    i = find_idx(S2, rf"^  {pat} ({NUM}): settles at step (\d+); ")
    mm = re.match(rf"^  {pat} ({NUM}): settles at step (\d+); at step 30: \(({NUM}), ({NUM})\), loss ({NUM}); at step 60: \(({NUM}), ({NUM})\), loss ({NUM})$", S2[i])
    lr_t, settle = mm.group(1), int(mm.group(2))
    p_raw = raw_json(re.match(r"^    path, steps 0-150: (\[\[.*\]\])$", S2[i + 1]).group(1))
    l_raw = raw_json(re.match(r"^    loss, steps 0-150: (\[.*\])$", S2[i + 2]).group(1))
    path = nums(p_raw)
    loss = nums(l_raw)
    assert len(path) == len(loss) == 151, key
    assert grids[key]["best"]["lrText"] == lr_t and grids[key]["best"]["steps"] == settle, key
    # at step 30 / 60 as printed
    assert close(path[30][0], float(mm.group(3)), 1e-9) and close(path[30][1], float(mm.group(4)), 1e-9), key
    assert close(path[60][0], float(mm.group(6)), 1e-9) and close(path[60][1], float(mm.group(7)), 1e-9), key
    assert close(loss[30], float(mm.group(5)), 0.0006 * max(1, loss[30])) and close(loss[60], float(mm.group(8)), 0.00006 + 0.006 * loss[60]), key
    # the losses are f at the (rounded) points where the rounding can't matter
    for (x, y), l in zip(path, loss):
        if l > 0.05:
            assert close(f2(x, y), l, 0.01 * l + 0.002), (key, x, y, l)
    # settles = the first step from which every loss (to step 150) stays below 0.01
    first = next(s for s in range(151) if all(v < below for v in loss[s:]))
    assert first == settle, (key, first, settle)
    paths[key] = {
        "lr": float(lr_t),
        "lrText": lr_t,
        "settle": settle,
        "at30": {"xText": mm.group(3), "yText": mm.group(4), "lossText": mm.group(5)},
        "at60": {"xText": mm.group(6), "yText": mm.group(7), "lossText": mm.group(8)},
        "path": path,
        "loss": loss,
    }


# re-run the three update rules in float64 from the stated start and compare with the printed (3-decimal) points
def rerun(kind, lr, steps=150):
    x, y = X0, Y0
    vx = vy = 0.0
    mx = my = sx = sy = 0.0
    pts = [(x, y)]
    for t in range(1, steps + 1):
        gx, gy = 2 * A2 * x, 2 * B2 * y
        if kind == "sgd":
            x, y = x - lr * gx, y - lr * gy
        elif kind == "momentum":
            vx, vy = 0.9 * vx + gx, 0.9 * vy + gy
            x, y = x - lr * vx, y - lr * vy
        else:
            b1, b2, eps = 0.9, 0.999, 1e-8
            mx, my = b1 * mx + (1 - b1) * gx, b1 * my + (1 - b1) * gy
            sx, sy = b2 * sx + (1 - b2) * gx * gx, b2 * sy + (1 - b2) * gy * gy
            mhx, mhy = mx / (1 - b1**t), my / (1 - b1**t)
            shx, shy = sx / (1 - b2**t), sy / (1 - b2**t)
            x, y = x - lr * mhx / (math.sqrt(shx) + eps), y - lr * mhy / (math.sqrt(shy) + eps)
        pts.append((x, y))
    return pts


for key in paths:
    ref = rerun(key, paths[key]["lr"])
    for i, ((x, y), (rx, ry)) in enumerate(zip(paths[key]["path"], ref)):
        assert close(x, rx, 6e-4) and close(y, ry, 6e-4), (key, i, (x, y), (rx, ry))
m = find(S2, rf"^  plain gradient descent, learning rate ({NUM}) \(just past its limit\): flies out across the valley: path (\[\[.*\]\]); loss (\[.*\])$")
esc_lr_t = m.group(1)
esc_path = nums(raw_json(m.group(2)))
esc_loss = nums(raw_json(m.group(3)))
assert len(esc_path) == len(esc_loss) == 16
ref = rerun("sgd", float(esc_lr_t), 15)
for (x, y), (rx, ry), l in zip(esc_path, ref, esc_loss):
    assert close(x, rx, 6e-4) and close(y, ry, 6e-4 + 1e-6 * abs(ry)), ((x, y), (rx, ry))
    assert close(f2(x, y), l, 0.006 * l), (x, y, l)
assert float(esc_lr_t) > float(limit_t)
m = find(S2, r"^  Adam's first steps at learning rate ([\d.]+): (\[\[.*\]\]) \(its first step moves each knob by exactly the learning rate")
adam_first = nums(raw_json(m.group(2)))
assert m.group(1) == paths["adam"]["lrText"] and adam_first == paths["adam"]["path"][:4]
assert close(abs(adam_first[1][0] - adam_first[0][0]), paths["adam"]["lr"], 1e-9) and close(abs(adam_first[1][1] - adam_first[0][1]), paths["adam"]["lr"], 1e-9)
valley = {
    "formulaText": "f(x, y) = 0.02 x^2 + 2 y^2",
    "a": A2,
    "b": B2,
    "start": [X0, Y0],
    "xDomain": [-9, 3],
    "yDomain": [-3, 3],
    "curvedText": curv_t,
    "slopes": {"x": float(sx_t), "y": float(sy_t), "xText": sx_t, "yText": sy_t},
    "steeperText": steep_t,
    "limitLrText": limit_t,
    "settleBelowText": m_(str(below)),
    "maxSteps": max_steps,
    "grids": grids,
    "paths": paths,
    "escape": {"lr": float(esc_lr_t), "lrText": esc_lr_t, "path": esc_path, "loss": esc_loss},
    "adamFirst": adam_first,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 optimizers on the digits
S3 = sec[3]
runs3 = {}
for key, pat, label in (("sgd", r"^SGD, learning rate ({NUM}):$", "SGD"), ("momentum", r"^momentum 0\.9, learning rate ({NUM}):$", "momentum"), ("adam", r"^Adam, learning rate ({NUM}) \(its default\):$", "Adam")):
    i = find_idx(S3, pat.replace("{NUM}", NUM))
    lr_t = re.match(pat.replace("{NUM}", NUM), S3[i]).group(1)
    tl = nums(raw_json(re.match(r"^  training loss per epoch \(0-20\) (\[.*\])$", S3[i + 1]).group(1)))
    va = nums(raw_json(re.match(r"^  validation accuracy per epoch \(0-20\) (\[.*\])$", S3[i + 2]).group(1)))
    mm = re.match(rf"^  after 20 epochs: training loss ({NUM}), validation accuracy ({NUM}%)$", S3[i + 3])
    assert len(tl) == len(va) == 21 and close(tl[20], float(mm.group(1)), 0) and pct(va[20]) == mm.group(2), key
    runs3[key] = {"label": label, "lr": float(lr_t), "lrText": lr_t, "trainLoss": tl, "valAcc": va, "finalLossText": mm.group(1), "finalAccText": mm.group(2)}
tuned = {}
for key, pat in (("sgd", "SGD"), ("momentum", "momentum 0.9"), ("adam", "Adam")):
    mm = find(S3, rf"^  {re.escape(pat)}: (lr .*)  -> best: lr ({NUM}), ({NUM}%)$")
    rows = []
    for part in mm.group(1).split("; "):
        pm = re.fullmatch(rf"lr ({NUM}): loss ({NUM}), ({NUM}%)", part)
        rows.append({"lr": float(pm.group(1)), "lrText": pm.group(1), "lossText": pm.group(2), "accText": pm.group(3)})
    best = max(rows, key=lambda r: float(r["accText"][:-1]))
    assert best["lrText"] == mm.group(2) and best["accText"] == mm.group(3), key
    run = runs3[key]
    hit = [r for r in rows if r["lrText"] == run["lrText"]]
    assert hit and hit[0]["lossText"] == run["finalLossText"] and hit[0]["accText"] == run["finalAccText"], key
    tuned[key] = {"rows": rows, "best": {"lr": best["lr"], "lrText": best["lrText"], "accText": best["accText"]}}
optim3 = {"epochs": 20, "runs": runs3, "tuned": tuned}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 the learning rate
S4 = sec[4]
table4 = []
for line in S4:
    mm = re.match(rf"^  lr ({NUM}): breaks at step (None|\d+); training loss ({NUM}|nan), validation accuracy ({NUM}%)$", line)
    if mm:
        table4.append({"lr": float(mm.group(1)), "lrText": mm.group(1), "breaksAt": None if mm.group(2) == "None" else int(mm.group(2)), "lossText": mm.group(3), "accText": mm.group(4)})
assert [r["lrText"] for r in table4] == ["0.001", "0.01", "0.1", "1.0", "2.0", "3.0", "5.0", "10.0"]
i40 = find_idx(S4, r"^loss of the first 40 updates:$")
iep = find_idx(S4, r"^training loss per epoch \(0-10\):$")
upd4 = {}
for line in S4[i40 + 1:iep]:
    mm = re.match(rf"^  lr ({NUM}): (\[.*\])$", line)
    upd4[mm.group(1)] = raw_json(mm.group(2))
ep4 = {}
for line in S4[iep + 1:]:
    mm = re.match(rf"^  lr ({NUM}): (\[.*\])$", line)
    if mm:
        ep4[mm.group(1)] = nums(raw_json(mm.group(2)))
assert sorted(upd4) == ["0.01", "0.1", "5.0"] and sorted(ep4) == ["0.01", "0.1", "1.0"]
row = {r["lrText"]: r for r in table4}
for k, v in ep4.items():
    assert len(v) == 11 and f"{v[10]:.4f}" == row[k]["lossText"], k
# §4's lr 0.1 is §1's batch-32 run (the same start and shuffles), and §3's SGD at 0.01 starts as §4's lr 0.01
assert ep4["0.1"] == runs1["mini"]["trainLoss"], "§4 lr 0.1 vs §1 batch of 32"
assert ep4["0.01"] == runs3["sgd"]["trainLoss"][:11], "§4 lr 0.01 vs §3 SGD 0.01"
assert all(close(a, b, 0.0051) for a, b in zip(nums(upd4["0.1"]), u32[:40])), "§4 lr 0.1's first 40 updates vs §1's"
lr5 = upd4["5.0"]
bad = next(i + 1 for i, v in enumerate(lr5) if v == "nan")
assert bad == row["5.0"]["breaksAt"] == 17 and all(v == "nan" for v in lr5[bad - 1:])
assert row["0.1"]["breaksAt"] is None and row["3.0"]["breaksAt"] == 33
lr4 = {
    "epochs": 10,
    "table": table4,
    "updates": {
        "0.01": {"lrText": "0.01", "values": nums(upd4["0.01"])},
        "0.1": {"lrText": "0.1", "values": nums(upd4["0.1"])},
        "5": {"lrText": "5.0", "values": nums(lr5), "breaksAt": bad},
    },
    "epochLoss": {"0.01": {"lrText": "0.01", "values": ep4["0.01"]}, "0.1": {"lrText": "0.1", "values": ep4["0.1"]}, "1": {"lrText": "1.0", "values": ep4["1.0"]}},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 warmup and decay
S5 = sec[5]
hdr5 = [l for l in vd.split("\n") if l.startswith("== 5.")][0]
m = re.search(rf"Adam at a learning rate of ({NUM}) \((\d+) x its default\), mini-batches of 32, (\d+) epochs \((\d+) steps\)", hdr5)
peak_t, times_t, ep5, total5 = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
PEAK = float(peak_t)
assert total5 == ep5 * spe
m = find(S5, rf"^schedule: linear warmup over the first (\d+) steps \(one epoch\) up to ({NUM}), then cosine decay to 0 at step (\d+)$")
WARM = int(m.group(1))
assert WARM == spe and m.group(2) == peak_t and int(m.group(3)) == total5


def lr_at(t, kind="warmup"):
    """visual_data.py's schedule (t = 0 for the first step), re-implemented to check every printed value."""
    if kind == "constant":
        return PEAK
    if kind == "cosine":
        return PEAK * 0.5 * (1 + math.cos(math.pi * t / total5))
    if t < WARM:
        return PEAK * (t + 1) / WARM
    return PEAK * 0.5 * (1 + math.cos(math.pi * (t - WARM) / (total5 - WARM)))


m = find(S5, r"^  learning rate at steps ([\d, ]+): (\[.*\])$")
ksteps = [int(v) for v in m.group(1).split(", ")]
kraw = raw_json(m.group(2))
assert len(ksteps) == len(kraw)
key_steps = []
for s, t in zip(ksteps, kraw):
    assert float(t) == float(f"{lr_at(s - 1):.5f}"), (s, t)
    key_steps.append({"step": s, "lr": float(t), "text": t})
e10raw = raw_json(find(S5, r"^  every 10th step \(steps 1, 11, 21, \.\.\., 671, then 680\): (\[.*\])$").group(1))
e10steps = list(range(1, total5, 10)) + [total5]
assert len(e10raw) == len(e10steps) == 69
for s, t in zip(e10steps, e10raw):
    assert float(t) == float(f"{lr_at(s - 1):.5f}"), (s, t)
runs5 = {}
for key, label in (("constant", "constant"), ("cosine", "cosine decay only"), ("warmup", "warmup + cosine")):
    i = find_idx(S5, rf"^{re.escape(label)}: largest update loss")
    mm = re.match(rf"^{re.escape(label)}: largest update loss ({NUM}) \(at step (\d+)\); after 20 epochs: training loss ({NUM}), validation accuracy ({NUM}%)$", S5[i])
    f40 = nums(raw_json(re.match(r"^  loss of the first 40 updates (\[.*\])$", S5[i + 1]).group(1)))
    tl = nums(raw_json(re.match(r"^  training loss per epoch \(0-20\) (\[.*\])$", S5[i + 2]).group(1)))
    va = nums(raw_json(re.match(r"^  validation accuracy per epoch \(0-20\) (\[.*\])$", S5[i + 3]).group(1)))
    largest, at = float(mm.group(1)), int(mm.group(2))
    assert len(f40) == 40 and len(tl) == len(va) == 21
    assert f"{tl[20]:.4f}" == mm.group(3) and pct(va[20]) == mm.group(4), key
    if at <= 40:
        assert f40[at - 1] == largest and max(f40) == largest, key
    else:
        assert max(f40) < largest, key
    runs5[key] = {"label": label, "largest": largest, "largestText": mm.group(1), "largestStep": at, "finalLossText": mm.group(3), "finalAccText": mm.group(4), "first40": f40, "trainLoss": tl, "valAcc": va}
schedule5 = {
    "peak": PEAK,
    "peakText": peak_t,
    "defaultLrText": runs3["adam"]["lrText"],
    "timesDefaultText": times_t,
    "warmupSteps": WARM,
    "totalSteps": total5,
    "epochs": ep5,
    "keySteps": key_steps,
    "every10": {"steps": e10steps, "lr": nums(e10raw)},
    "cosineOnlyEvery10": [round(lr_at(s - 1, "cosine"), 5) for s in e10steps],
    "runs": runs5,
}
assert close(PEAK / float(runs3["adam"]["lrText"]), float(times_t), 1e-9)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 starting weights and normalization
S6 = sec[6]
m = find(S6, rf"^the digits network started with every weight and bias = ({NUM}) \(Adam ({NUM}), (\d+) epochs\): training loss per epoch (\[.*\]); validation accuracy ({NUM}%); its (\d+) first-layer neurons are still identical \(largest difference between any two: ({NUM})\)")
const_v, _, ep6, cl_raw, const_acc, neurons, diff_t = m.groups()
const_loss_raw = raw_json(cl_raw)
assert len(const_loss_raw) == int(ep6) + 1 and int(neurons) == LAYERS[1]
m = find(S6, rf"^the random start \(section 3, Adam\): ({NUM}%) after 20 epochs$")
assert m.group(1) == runs3["adam"]["finalAccText"]
rings_t = find(S6, r"^AI09's ten-layer sigmoid ring network \((.*?)\), ").group(1)
runs6 = {}
for key, label in (("none", "none"), ("batch", "batch norm"), ("layer", "layer norm")):
    i = find_idx(S6, rf"^{label}: starting loss")
    mm = re.match(rf"^{label}: starting loss ({NUM}); blame reaching each layer at the start, relative to the output's \(hidden 1-10, output; AI10's measure\): (\[.*\])$", S6[i])
    braw = raw_json(mm.group(2))
    lraw = raw_json(re.match(r"^  training loss at pass 1, then every 10 passes to 2,000: (\[.*\])$", S6[i + 1]).group(1))
    am = re.match(r"^  test accuracy \(300 points\) at passes (\[.*\]): (\[.*\])$", S6[i + 2])
    passes = nums(raw_json(am.group(1)))
    acc = nums(raw_json(am.group(2)))
    assert len(braw) == 11 and len(lraw) == 201 and len(acc) == len(passes) == 8
    assert nums(braw)[-1] == 1.0
    runs6[key] = {"label": label, "startLossText": mm.group(1), "blame": nums(braw), "blameTexts": braw, "loss": nums(lraw), "acc": acc, "accTexts": [pct(a) for a in acc]}
acc_passes = passes
loss_passes = [1] + list(range(10, 2001, 10))
assert len(loss_passes) == 201
# §6 "none" is AI10's sigmoid blame (the same network and start, AI10's measure)
if AI10_DATA.exists():
    a10 = AI10_DATA.read_text(encoding="utf-8")
    mm = re.search(r"sigmoid: \{\s*label: \"sigmoid, AI09's start\",\s*values: (\[[^\]]*\])", a10)
    assert mm, "AI10's VANISH.blame.sigmoid not found"
    assert json.loads(mm.group(1)) == runs6["none"]["blame"], "§6 none blame vs AI10 §5 sigmoid"
else:
    warnings.append(f"{AI10_DATA} not found: §6 vs AI10 not checked")
assert runs6["batch"]["accTexts"][acc_passes.index(50)] == "99.0%"
assert runs6["layer"]["accTexts"][acc_passes.index(100)] == "100.0%"
norm6 = {
    "constStart": {"valueText": const_v, "trainLoss": nums(const_loss_raw), "trainLossTexts": const_loss_raw, "valAccText": const_acc, "neurons": int(neurons), "largestDiffText": diff_t, "largestDiffMath": sci_math(diff_t)},
    "randomStartAccText": runs3["adam"]["finalAccText"],
    "rings": {"text": rings_t, "layers": [2] + [8] * 10 + [1], "train": 700, "test": 300, "batch": 200, "passes": 2000},
    "lossPasses": loss_passes,
    "accPasses": acc_passes,
    "runs": runs6,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 overfitting, early stopping and dropout
S7 = sec[7]
m = find(S7, r"^200 training images \(the first 200 of the 1,077; digits 0-9: (\[.*\])\), the same 270 validation images$")
counts200 = nums(raw_json(m.group(1)))
assert sum(counts200) == 200
runs7 = {}
for key, pat, label, drop in (("none", r"no dropout", "no dropout", 0.0), ("dropout", r"dropout 0\.5 after each hidden layer", "dropout 0.5", 0.5)):
    i = find_idx(S7, rf"^{pat}: validation loss lowest")
    mm = re.match(rf"^{pat}: validation loss lowest at epoch (\d+) \(({NUM}), validation accuracy ({NUM}%)\); at epoch 200: validation loss ({NUM}) \(([+-]\d+%)\), validation accuracy ({NUM}%), training loss ({NUM}), training accuracy ({NUM}%)$", S7[i])
    tl = nums(raw_json(re.match(r"^  training loss per epoch \(0-200\) (\[.*\])$", S7[i + 1]).group(1)))
    vl = nums(raw_json(re.match(r"^  validation loss per epoch \(0-200\) (\[.*\])$", S7[i + 2]).group(1)))
    va = nums(raw_json(re.match(r"^  validation accuracy per epoch \(0-200\) (\[.*\])$", S7[i + 3]).group(1)))
    assert len(tl) == len(vl) == len(va) == 201
    lo = int(mm.group(1))
    assert vl.index(min(vl)) == lo and f"{vl[lo]:.4f}" == mm.group(2) and pct(va[lo]) == mm.group(3), key
    assert f"{vl[200]:.4f}" == mm.group(4) and pct(va[200]) == mm.group(6) and f"{tl[200]:.4f}" == mm.group(7), key
    assert f"{vl[200] / vl[lo] - 1:+.0%}" == mm.group(5), key
    runs7[key] = {
        "label": label,
        "dropout": drop,
        "lowest": {"epoch": lo, "loss": vl[lo], "lossText": mm.group(2), "accText": mm.group(3)},
        "final": {"valLossText": mm.group(4), "riseText": mm.group(5), "accText": mm.group(6), "trainLossText": mm.group(7), "trainAccText": mm.group(8)},
        "trainLoss": tl,
        "valLoss": vl,
        "valAcc": va,
    }
seeds7 = {}
for key, pat in (("none", "no dropout"), ("dropout", "dropout 0.5")):
    mm = find(S7, rf"^  {re.escape(pat)}: (.*)$")
    items = []
    for part in mm.group(1).split("; "):
        pm = re.fullmatch(rf"({NUM}) \((\d+)\)", part)
        items.append({"loss": float(pm.group(1)), "lossText": pm.group(1), "epoch": int(pm.group(2))})
    assert len(items) == 3 and items[0]["lossText"] == runs7[key]["lowest"]["lossText"] and items[0]["epoch"] == runs7[key]["lowest"]["epoch"], key
    seeds7[key] = items
assert all(d["loss"] < n["loss"] for d, n in zip(seeds7["dropout"], seeds7["none"]))
m = find(S7, r"^dropout is only for training: .*\(validation image (\d+), a (\d)\), \[its answer, that answer's probability\]: model.train\(\) three times (\[\[.*?\]\]) \(.*?\); model.eval\(\) twice (\[\[.*?\]\]) \(")
val_k, val_label = int(m.group(1)), int(m.group(2))
tr_ans = [{"answer": int(a), "pText": p} for a, p in raw_json(m.group(3))]
ev_ans = [{"answer": int(a), "pText": p} for a, p in raw_json(m.group(4))]
assert len(tr_ans) == 3 and len(ev_ans) == 2 and ev_ans[0] == ev_ans[1]
overfit7 = {
    "images": 200,
    "digitCounts": counts200,
    "epochs": 200,
    "valImages": n_val,
    "runs": runs7,
    "seeds": seeds7,
    "trainEval": {"valIndex": val_k, "label": val_label, "train": tr_ans, "eval": ev_ans},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 the anatomy of a NaN
S8 = sec[8]
m = find(S8, rf"^float32's largest number: ({NUM}); past it, a result becomes inf$")
fmax_t = m.group(1)
assert close(float(fmax_t), float(np.finfo(np.float32).max), 1e32)
m = find(S8, rf"^IEEE 754 rules: inf - inf = (nan); 0 x inf = (nan); log\(0\) = (-inf); exp\(88\) = ({NUM}), exp\(89\) = (inf) \(float32\)$")
rules = {"infMinusInf": m.group(1), "zeroTimesInf": m.group(2), "logZero": m.group(3), "exp88Text": m.group(4), "exp89": m.group(5)}
STEP_RE = rf"^  (\d+): ({NUM}|nan) \| ({NUM}|nan) \| ({NUM}|nan), (\d+) inf \| ({INT}) nan gradients(?: \(and ({INT}) weights already nan\))?$"
steps8 = []
table_lines = []
for line in S8:
    mm = re.match(STEP_RE, line)
    if not mm:
        continue
    table_lines.append(line)
    st, lt, wt, sc, ninf, ng, nw = mm.groups()
    steps8.append({
        "step": int(st),
        "lossText": lt,
        "weightText": wt,
        "scoreText": sc,
        "loss": num(lt),
        "weight": num(wt),
        "score": num(sc),
        "lossShow": big_display(lt),
        "weightShow": big_display(wt),
        "scoreShow": big_display(sc),
        "inf": int(ninf),
        "nanGrads": num(ng),
        "nanGradsText": ng,
        "nanWeights": num(nw) if nw else 0,
        "nanWeightsText": nw or "0",
    })
assert [s["step"] for s in steps8] == list(range(1, 21))
# the loss column is §4's lr-5 list (the same run): 3 significant figures both ways
for s, v in zip(steps8, lr5[:20]):
    assert (v == "nan" and s["lossText"] == "nan") or close(float(v), float(s["lossText"]), 1e-9 * abs(float(v))), (s["step"], v, s["lossText"])
# NaN spreads: step k's NaN gradients become step k + 1's NaN weights
for a, b in zip(steps8, steps8[1:]):
    if b["nanWeights"]:
        assert b["nanWeights"] == a["nanGrads"], (a["step"], b["step"])
s17 = steps8[16]
assert s17["lossText"] == "nan" and s17["inf"] == 32 * 10 and steps8[15]["inf"] == 0
assert len(str(int(float(s17["weightText"])))) == 34, "the 34-digit weight"
assert all(s["nanGrads"] <= KNOBS for s in steps8)
m = find(S8, r"^  step 17, first image's 10 scores: (\[.*?\]); the loss's first move subtracts the largest score: (\[.*?\])$")
row17 = json.loads(m.group(1).replace("'", '"'))
shift17 = json.loads(m.group(2).replace("'", '"'))
assert len(row17) == len(shift17) == 10
# inf - inf = nan, -inf - inf = -inf
assert all((r == "inf" and s == "nan") or (r == "-inf" and s == "-inf") for r, s in zip(row17, shift17))
m = find(S8, r"^  torch.autograd.detect_anomaly\(\) on step 17's backward pass: (RuntimeError: (.*))$")
anomaly = {"codeText": "torch.autograd.detect_anomaly()", "errorText": m.group(1), "messageText": m.group(2), "opText": re.search(r"Function '(\w+)'", m.group(2)).group(1)}
m = find(S8, r"^  warmup over the first (\d+) steps, then a constant ([\d.]+): breaks at step (\d+) instead of (\d+) \(only delayed\)$")
assert int(m.group(1)) == spe and int(m.group(4)) == bad
fix_warm = {"warmupSteps": int(m.group(1)), "breaksAt": int(m.group(3)), "insteadOf": int(m.group(4))}
m = find(S8, rf"^  gradient clipping \(clip_grad_norm_, max_norm ({NUM})\): no inf or nan \(None\), but it still doesn't learn: training loss ({NUM}), validation accuracy ({NUM}%)$")
fix_clip = {"maxNormText": m.group(1), "lossText": m.group(2), "accText": m.group(3)}
m = find(S8, rf"^  the real fix, a smaller learning rate: ({NUM}) \(section 4\): training loss ({NUM}), validation accuracy ({NUM}%)$")
assert m.group(2) == row["0.1"]["lossText"] and m.group(3) == row["0.1"]["accText"]
fix_lr = {"lrText": m.group(1), "lossText": m.group(2), "accText": m.group(3)}
# nan_grid.txt: section 8's 20 steps again; its table must match line for line before its grid is used
glines = [l for l in grid_txt.split("\n") if l.strip()]
g_table = [l for l in glines if re.match(STEP_RE, l)]
assert g_table == table_lines, "nan_grid.txt's step table differs from visual_data.txt §8"
GRID = []
for l in glines:
    mm = re.match(r"^  (\d+): (\[\".*\"\])$", l)
    if mm:
        GRID.append(json.loads(mm.group(2)))
assert len(GRID) == 32 and all(len(r) == 10 for r in GRID)
assert GRID[0] == row17, "nan_grid.txt's first row vs §8's first image"
assert sum(v in ("inf", "-inf") for r in GRID for v in r) == s17["inf"]
nan8 = {
    "lr": 5.0,
    "lrText": "5.0",
    "float32MaxText": fmax_t,
    "float32MaxMath": sci_math(fmax_t),
    "rules": rules,
    "steps": steps8,
    "breaksAt": bad,
    "batch": 32,
    "classes": 10,
    "step17": {"rowTexts": row17, "shiftedTexts": shift17, "rowShow": [big_display(v) for v in row17], "shiftedShow": [big_display(v) for v in shift17]},
    "anomaly": anomaly,
    "fixes": {"warmup": fix_warm, "clip": fix_clip, "smallerLr": fix_lr},
    "knobs": KNOBS,
    "knobsText": knobs_t,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 it's all matrix multiplies
S9 = sec[9]
m = find(S9, rf"^one image through the network: (64 x 512 \+ 512 x 512 \+ 512 x 10) = ({INT}) multiply-adds \(one per weight\)$")
per_img_sum_t, per_img_t = m.groups()
PER_IMG = num(per_img_t)
assert PER_IMG == sum(LAYERS[i] * LAYERS[i + 1] for i in range(len(LAYERS) - 1))
m = find(S9, rf"^a mini-batch of 32: \(32 x 64\) times \(64 x 512\), and so on: ({INT}) multiply-adds forward; one epoch forward: ({INT}) x ({INT}) = ({INT})$")
batch_t, ep_imgs_t, ep_per_t, ep_t = m.groups()
assert num(batch_t) == 32 * PER_IMG and num(ep_imgs_t) == n_tr and num(ep_per_t) == PER_IMG and num(ep_t) == n_tr * PER_IMG
m = find(S9, rf"^one ({INT}) x ({INT}) matrix multiply \(gpu_timing.py\): ({INT})\^3 = ({INT}) multiply-adds = ({INT}) floating-point operations")
n9 = num(m.group(1))
assert num(m.group(4)) == n9**3 and num(m.group(5)) == 2 * n9**3
matmul9 = {
    "perImage": PER_IMG,
    "perImageText": per_img_t,
    "perImageSumText": per_img_sum_t,
    "batch": 32,
    "batchMacs": num(batch_t),
    "batchMacsText": batch_t,
    "epochForward": num(ep_t),
    "epochForwardText": ep_t,
    "bigN": n9,
    "bigNText": m.group(1),
    "bigMacs": num(m.group(4)),
    "bigMacsText": m.group(4),
    "bigFlopsText": m.group(5),
    "backwardText": "about twice the forward's multiply-adds",
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# G0 the machine
G0 = gsec[0]
m = find(G0, rf"^GPU: (NVIDIA GeForce (.*?)), ({NUM}) GB, (\d+) streaming multiprocessors, compute capability ({NUM}); NVIDIA driver ({NUM})$")
gpu = {"name": m.group(1), "shortName": m.group(2), "memoryText": f"{m.group(3)} GB", "sms": int(m.group(4)), "computeText": m.group(5), "driverText": m.group(6)}
m = find(G0, r"^CPU: (13th Gen Intel\(R\) Core\(TM\) (i7-\w+)); (\d+) hardware threads; PyTorch uses (\d+) threads by default \(one per core\)$")
cpu = {"name": m.group(1), "shortName": f"Core {m.group(2)}", "threads": int(m.group(3)), "torchThreads": int(m.group(4))}
versions = find(G0, r"^(PyTorch .*)$").group(1)
m = find(G0, r"^float32 matmul precision: (\w+) \(TF32 for matmuls: (\w+)\)$")
assert m.group(2) == "False"
# published specs (not measured; tag them): NVIDIA's CUDA-core count for the RTX 4060 Laptop GPU, Intel's core counts for the
# i7-13700HX (8 performance + 8 efficient cores, 24 threads). Typed here from the makers' spec pages (see sources.md); checked
# against G0 where it can be (24 threads; PyTorch's 16 threads = one per core).
SPECS = {
    "gpuCudaCores": 3072,
    "gpuCudaCoresText": "3,072",
    "gpuTag": "published spec · NVIDIA",
    "cpuCores": 16,
    "cpuCoresText": "16",
    "cpuBigCores": 8,
    "cpuSmallCores": 8,
    "cpuThreads": 24,
    "cpuTag": "published spec · Intel",
}
assert SPECS["cpuThreads"] == cpu["threads"] and SPECS["cpuCores"] == cpu["torchThreads"] == SPECS["cpuBigCores"] + SPECS["cpuSmallCores"]
assert gpu["shortName"] == "RTX 4060 Laptop GPU" and cpu["shortName"] == "Core i7-13700HX"
machine = {"gpu": gpu, "cpu": cpu, "versionsText": versions, "matmulPrecisionText": m.group(1), "tf32": False, "timedOnText": "timed on our machine"}

# G1 one tiny operation
G1 = gsec[1]
m = find(G1, rf"^  CPU: one tiny add ({NUM}) microseconds; one 64 x 64 multiply ({NUM}) microseconds$")
cpu1 = (m.group(1), m.group(2))
m = find(G1, rf"^  GPU: one tiny add ({NUM}) microseconds; one 64 x 64 multiply ({NUM}) microseconds$")
gpu1 = (m.group(1), m.group(2))
m = find(G1, rf"^  GPU, one tiny add and then reading the answer back \(.item\(\), waits for the GPU\): ({NUM}) microseconds$")
tiny = {"cpu": {"addUsText": cpu1[0], "mm64UsText": cpu1[1]}, "gpu": {"addUsText": gpu1[0], "mm64UsText": gpu1[1], "addReadUsText": m.group(1)}}
assert float(gpu1[0]) > float(cpu1[0])

# G2 moving data
G2 = gsec[2]
m = find(G2, rf"^  CPU memory -> GPU memory \(over PCIe, from ordinary memory\), the 1,077 training digits \(({INT}) bytes\): ({NUM}) ms \(({NUM}) GB/s\)$")
dig_b, dig_ms, dig_gbs = num(m.group(1)), m.group(2), m.group(3)
assert dig_b == n_tr * 64 * 4  # float32
assert close(dig_b / (float(dig_ms) / 1000) / 1e9, float(dig_gbs), 0.06)
m = find(G2, rf"^  CPU memory -> GPU memory \(over PCIe, from ordinary memory\), a 256 MiB tensor \(({INT}) bytes\): ({NUM}) ms \(({NUM}) GB/s\)$")
big_b, big_ms, big_gbs = num(m.group(1)), m.group(2), m.group(3)
assert big_b == 256 * 2**20 and close(big_b / (float(big_ms) / 1000) / 1e9, float(big_gbs), 0.06)
m = find(G2, rf"^  copying 256 MiB within CPU memory: ({NUM}) ms \(({NUM}) GB/s read \+ write\)$")
cc_ms, cc_gbs = m.groups()
assert close(2 * big_b / (float(cc_ms) / 1000) / 1e9, float(cc_gbs), 0.6)
m = find(G2, rf"^  copying 256 MiB within GPU memory: ({NUM}) ms \(({NUM}) GB/s read \+ write\)$")
gc_ms, gc_gbs = m.groups()
assert close(2 * big_b / (float(gc_ms) / 1000) / 1e9, float(gc_gbs), 0.6)
copy2 = {
    "digits": {"bytes": dig_b, "bytesText": m_(fmt_int(dig_b)), "msText": dig_ms, "gbsText": dig_gbs},
    "big": {"bytes": big_b, "bytesText": fmt_int(big_b), "msText": big_ms, "gbsText": big_gbs},
    "cpuCopy": {"msText": cc_ms, "gbsText": cc_gbs},
    "gpuCopy": {"msText": gc_ms, "gbsText": gc_gbs},
}

# G3 one training epoch
G3 = gsec[3]
nets3 = []
NET_KEYS = {"64 -> 16 -> 10": ("ai09", "AI09's digit reader"), "64 -> 512 -> 512 -> 10": ("ai10", "AI10's larger one"), "64 -> 4096 -> 4096 -> 10": ("wide", "a wide one")}
by_net = {}
for line in G3:
    mm = re.match(rf"^  ([\d >-]+?) \((.*?), ({INT}) knobs\), batches of ({INT}) \((\d+) steps?\): CPU, all cores ({NUM}) ms; GPU ({NUM}) ms; (?:CPU, 1 thread ({NUM}) ms; )?GPU vs all cores ({NUM}) x \(last batch's loss after 9 epochs: CPU ({NUM}), GPU ({NUM})\)$", line)
    if not mm:
        continue
    lt, desc, kn, bsz, st, ca, gp, c1, ratio, lc, lg = mm.groups()
    lay = [int(v) for v in lt.split(" -> ")]
    knobs = sum(lay[i] * lay[i + 1] + lay[i + 1] for i in range(len(lay) - 1))
    assert knobs == num(kn), lt
    assert num(st) == math.ceil(n_tr / num(bsz))
    assert close(float(ca) / float(gp), float(ratio), 0.006), (lt, bsz)
    assert lc == lg, (lt, bsz)
    key, name = NET_KEYS[lt]
    ent = by_net.setdefault(key, {"key": key, "name": name, "descText": desc, "layers": lay, "layersText": lt, "knobs": knobs, "knobsText": kn})
    times = {
        "batch": num(bsz),
        "steps": num(st),
        "cpuAll": float(ca),
        "cpuAllText": ca,
        "cpuAllShow": f"{float(ca):,.2f}" if "." in ca and float(ca) >= 1000 else ca,
        "gpu": float(gp),
        "gpuText": gp,
        "cpu1": float(c1) if c1 else None,
        "cpu1Text": c1,
        "ratioText": ratio,
        "lossText": lc,
    }
    ent["batch32" if num(bsz) == 32 else "full"] = times
assert sorted(by_net) == ["ai09", "ai10", "wide"]
assert by_net["ai10"]["knobs"] == KNOBS and by_net["ai09"]["knobs"] == 1210
for k in ("ai09", "ai10", "wide"):
    assert "batch32" in by_net[k] and "full" in by_net[k]
    nets3.append(by_net[k])
assert by_net["ai09"]["batch32"]["cpu1"] < by_net["ai09"]["batch32"]["cpuAll"] < by_net["ai09"]["batch32"]["gpu"]
if AI09_DATA.exists():
    a9 = AI09_DATA.read_text(encoding="utf-8")
    assert re.search(r"params: 1210,", a9), "AI09's DIGITS_NET params"
    acc9 = re.search(r"accuracy: \{networkText: '([\d.]+%)'", a9).group(1)
else:
    acc9 = None
    warnings.append(f"{AI09_DATA} not found")
epochs3 = {"images": n_tr, "optimizerText": "Adam 0.001", "medianOf": 7, "nets": nets3, "ai09TestAccText": acc9}

# G4 the matrix-multiply sweep
G4 = gsec[4]
lines4 = []
for line in G4:
    mm = re.match(rf"^\s+([\d,]+) x [\d,]+\s*: CPU, all cores ({NUM}) ms \(({NUM}) TFLOPS\) \[.*?\]; (?:CPU, 1 thread ({NUM}) ms \(({NUM}) TFLOPS\) \[.*?\]; )?GPU ({NUM}) ms \(({NUM}) TFLOPS\) \[.*?\]; GPU vs all cores: ({NUM}) x$", line)
    if mm:
        n, ca, cat, c1, c1t, gp, gpt, ratio = mm.groups()
        n = num(n)
        for t_, tf_ in ((ca, cat), (c1, c1t), (gp, gpt)):
            if t_:
                assert close(2 * n**3 / (float(t_) / 1000) / 1e12, float(tf_), 0.0006 + 0.002 * float(tf_)), (n, t_, tf_)
        assert close(float(ca) / float(gp), float(ratio), 0.006 + 0.001 * float(ratio)), (n, ratio)
        lines4.append({"n": n, "nText": fmt_int(n), "cpuAllText": ca, "cpuAllTflopsText": cat, "cpu1Text": c1, "cpu1TflopsText": c1t, "gpuText": gp, "gpuTflopsText": gpt, "ratioText": ratio})
sizes = nums(raw_json(find(G4, r"^for the sweep chart: sizes (\[.*\])$").group(1)))
assert sizes == [l["n"] for l in lines4] == [64 * 2**i for i in range(8)]
sweep_lists = {}
for key, pat in (("cpuAll", r"CPU, all cores"), ("cpu1", r"CPU, 1 thread"), ("gpu", r"GPU")):
    mm = find(G4, rf"^  {pat}: ms (\[.*\]); TFLOPS (\[.*\])$")
    ms_raw = raw_json(mm.group(1).replace("None", "null"))
    tf_raw = raw_json(mm.group(2).replace("None", "null"))
    assert len(ms_raw) == len(tf_raw) == 8
    per = {"cpuAll": "cpuAllText", "cpu1": "cpu1Text", "gpu": "gpuText"}[key]
    for v, l in zip(ms_raw, lines4):
        if v is None:
            assert l[per] is None
        else:
            assert close(float(v), float(l[per]), 0.00051 + 0.0006 * float(l[per])), (key, v, l[per])
    sweep_lists[key] = {"ms": nums(ms_raw), "msTexts": ms_raw, "tflops": nums(tf_raw), "tflopsTexts": tf_raw}
m = find(G4, rf"^same answer\? GPU vs CPU at n = 1,024: largest difference ({NUM}) of the largest value \(float32 rounding\)$")
same_t = m.group(1)
checks24 = []
for line in G4:
    mm = re.match(rf"^  check, CPU with all 24 hardware threads at n = ({INT}): ({NUM}) ms \(({NUM}) TFLOPS\)$", line)
    if mm:
        n = num(mm.group(1))
        assert close(2 * n**3 / (float(mm.group(2)) / 1000) / 1e12, float(mm.group(3)), 0.0006 + 0.002 * float(mm.group(3)))
        checks24.append({"n": n, "msText": mm.group(2), "tflopsText": mm.group(3)})
assert [c["n"] for c in checks24] == [2048, 8192]
m = find(G4, rf"^the big one, n = ({INT}) \(({INT}) multiply-adds\): CPU \(all cores\) ({NUM}) s, GPU ({NUM}) s, ({NUM}) x faster$")
assert num(m.group(1)) == n9 and m.group(2) == matmul9["bigMacsText"]
big_line = lines4[-1]
assert close(float(m.group(3)), float(big_line["cpuAllText"]) / 1000, 0.0005) and close(float(m.group(4)), float(big_line["gpuText"]) / 1000, 0.0005)
assert close(float(m.group(5)), float(big_line["ratioText"]), 0.05)
c24 = checks24[-1]
big4 = {
    "n": n9,
    "nText": matmul9["bigNText"],
    "macsText": matmul9["bigMacsText"],
    "cpuSText": m.group(3),
    "gpuSText": m.group(4),
    "fasterText": m.group(5),
    "cpuTflopsText": big_line["cpuAllTflopsText"],
    "gpuTflopsText": big_line["gpuTflopsText"],
    "cpu24SText": f"{float(c24['msText']) / 1000:.3f}",
}
assert big4["cpu24SText"] == "2.714"
sweep4 = {
    "sizes": sizes,
    "sizeTexts": [fmt_int(s) for s in sizes],
    "medianOfText": "the median of 3 full passes",
    "lines": lines4,
    **sweep_lists,
    "sameAnswerText": same_t,
    "check24": checks24,
    "big": big4,
}
# the crossover: the GPU is slower at 64, faster from 128
assert float(lines4[0]["ratioText"]) < 1 < float(lines4[1]["ratioText"])

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: train_digits.py and output_train.txt
out_lines = [l for l in out_txt.split("\n") if l.strip()]
m = re.fullmatch(rf"({INT}) training images, ({INT}) knobs", out_lines[0])
assert num(m.group(1)) == n_tr and m.group(2) == knobs_t
ep_lines = []
for l in out_lines[1:-1]:
    mm = re.fullmatch(rf"epoch (\d+): training loss ({NUM}), validation accuracy ({NUM}%)", l)
    ep_lines.append({"epoch": int(mm.group(1)), "lossText": mm.group(2), "accText": mm.group(3)})
assert [e["epoch"] for e in ep_lines] == [5, 10, 15, 20]
m = re.fullmatch(rf"best epoch: (\d+) \(validation ({NUM}%)\); test accuracy: ({NUM}%)", out_lines[-1])
train_result = {"images": n_tr, "knobsText": knobs_t, "epochs": ep_lines, "bestEpoch": int(m.group(1)), "bestValText": m.group(2), "testAccText": m.group(3)}
assert max(float(e["accText"][:-1]) for e in ep_lines) <= float(m.group(2)[:-1])
src_lines = hands_py.rstrip("\n").split("\n")
k0 = next(i for i, l in enumerate(src_lines) if l.strip() and not l.startswith("#"))
code_lines = [l for l in src_lines[k0:] if l.strip()]
assert not any(l.lstrip().startswith("#") for l in code_lines), "a comment-only line in the body"
assert not any("#" in re.sub(r"\s+#\s.*$", "", l) for l in code_lines), "a '#' that isn't a trailing comment"
bare_lines = [re.sub(r"\s+#\s.*$", "", l).rstrip() for l in code_lines]


def line_of(pat, nth=0):
    hits = [i for i, l in enumerate(code_lines) if re.search(pat, l)]
    assert len(hits) > nth, pat
    return hits[nth]


train_lines = {
    "imports": [line_of(r"^import copy$"), line_of(r"^from sklearn.model_selection")],
    "split": [line_of(r"train_test_split\(X / 16"), line_of(r"train_test_split\(X_train, y_train")],
    "model": [line_of(r"^model = nn.Sequential"), line_of(r"nn.Linear\(512, 512\)")],
    "dropout": [line_of(r"^model = nn.Sequential"), line_of(r"nn.Linear\(512, 512\)")],
    "optimizer": line_of(r"torch.optim.Adam"),
    "lossFn": line_of(r"nn.CrossEntropyLoss"),
    "epochLoop": line_of(r"^for epoch in range"),
    "train": line_of(r"model.train\(\)"),
    "batches": line_of(r"torch.randperm\(len\(X_train\)\).split\(32\)"),
    "zeroGrad": line_of(r"optimizer.zero_grad\(\)"),
    "lossLine": line_of(r"loss = loss_fn\(model\(X_train\[batch\]\)"),
    "backward": line_of(r"loss.backward\(\)"),
    "step": line_of(r"optimizer.step\(\)"),
    "eval": line_of(r"model.eval\(\)"),
    "bestCopy": line_of(r"best, best_epoch = copy.deepcopy"),
    "epochPrint": line_of(r'print\(f"epoch \{epoch\}'),
    "loadBest": line_of(r"model.load_state_dict\(best\)"),
    "test": line_of(r"test_acc = "),
    "finalPrint": line_of(r'print\(f"best epoch'),
}
assert "nn.Dropout(0.2)" in code_lines[train_lines["model"][0]] and "nn.Dropout(0.2)" in code_lines[train_lines["model"][1]]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the digits: the episode's split as dataset indices (AI08's DIGIT_IMAGES order), checked against the saved npz
Xd, yd = load_digits(return_X_y=True)
idx_all = np.arange(len(Xd))
i_trall, i_te = train_test_split(idx_all, test_size=0.25, random_state=0)
i_tr, i_va = train_test_split(i_trall, test_size=0.2, random_state=0)
npz = np.load(CODE / "digits_train.npz")
assert npz["X_train"].shape == (n_tr, 64) and (Xd[i_tr] == npz["X_train"]).all() and (yd[i_tr] == npz["y_train"]).all()
assert len(i_va) == n_val and len(i_te) == n_test
m = re.search(r"images per digit 0-9: (\[.*\])", exp_txt)
counts_tr = json.loads(m.group(1))
assert counts_tr == np.bincount(npz["y_train"]).tolist() and sum(counts_tr) == n_tr
assert np.bincount(yd[i_tr[:200]], minlength=10).tolist() == counts200, "§7's 200-image counts"
least_ds = int(i_va[val_k])
assert int(yd[least_ds]) == val_label
least_pixels = Xd[least_ds].astype(int).reshape(8, 8).tolist()
if AI08_DATA.exists():
    a8 = AI08_DATA.read_text(encoding="utf-8")
    ink = re.search(r"export const INK_CODE = '([0-9a-g]+)';", a8).group(1)
    body = a8[a8.index("export const DIGIT_IMAGES"):]
    codes = re.findall(r"'([0-9a-g]{64})'", body[: body.index("];")])
    assert len(codes) == len(Xd)
    for i in list(i_tr) + [least_ds]:
        assert [ink.index(ch) for ch in codes[i]] == Xd[i].astype(int).tolist(), i
else:
    warnings.append(f"{AI08_DATA} not found: digits vs AI08 not checked")
digits = {
    "train": [int(v) for v in i_tr],
    "val": [int(v) for v in i_va],
    "trainCounts": counts_tr,
    "leastSure": {"valIndex": val_k, "datasetIndex": least_ds, "label": val_label, "pixels": least_pixels},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the scripts: every quoted string below is built from the data and must appear verbatim
if len(SCRIPTS) == 2:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8")
    A = "→"
    X_ = "×"
    r5 = nan8["steps"]
    lr01 = row["0.1"]
    vp = valley["paths"]

    def pt(p):
        return m_(f"({fmt(p[0])}, {fmt(p[1])})")

    def fmt(v):
        s = repr(float(v))
        return s[:-2] if s.endswith(".0") else s

    L = [
        # S01
        f"after 10 epochs: loss {lr01['lossText']} · validation {lr01['accText']}",
        f"{lr4['updates']['0.1']['values'][0]} {A} {lr4['updates']['0.1']['values'][39]}",
        f"{r5[0]['lossShow']} {A} {r5[1]['lossShow']} {A} {r5[2]['lossShow']} … {r5[8]['lossShow']} (step 9) {A} {r5[9]['lossShow']} (step 10) {A} {r5[10]['lossShow']} (step 11) … {r5[15]['lossShow']} (step 16)",
        f"at `step {bad}`",
        f"{fmt_int(KNOBS)} knobs",
        # S03
        f"{nfull} of {bs_} and one of {last}",
        f"{n_tr:,} training images",
        f"10 epochs = {10 * spe} steps",
        # S04
        f"{runs1['full']['trainLoss'][0]} {A} {runs1['full']['trainLoss'][10]}",
        f"epoch 7 (`{runs1['one']['trainLoss'][7]}`)",
        f"falls to `{runs1['mini']['trainLoss'][10]}`",
        f"batch 1 {cos[0]['text']} · batch 32 {cos[2]['text']} · batch 128 {cos[3]['text']}",
        f"full batch {runs1['full']['msPerEpochText']} ms/epoch` · `batch of 1 {runs1['one']['msPerEpochText']} ms/epoch` · `batch of 32 {runs1['mini']['msPerEpochText']} ms/epoch",
        # S05
        f" {A} ".join(pt(p) for p in vp["sgd"]["path"][:4]) + "…",
        f"step 30: x = {m_(vp['sgd']['at30']['xText'])}",
        f"step 60: x = {m_(vp['sgd']['at60']['xText'])}",
        m_(f"y: {fmt(valley['escape']['path'][0][1])} {A} {fmt(valley['escape']['path'][1][1])} {A} {fmt(valley['escape']['path'][2][1])} {A} … {A} {fmt(valley['escape']['path'][15][1])} (step 15)"),
        f"settled at the bottom: step {vp['sgd']['settle']}",
        f"best learning rate from a grid: {vp['sgd']['lrText']}",
        f"step 30: x = {m_(vp['momentum']['at30']['xText'])}",
        f"settled: step {vp['momentum']['settle']}",
        f"settled after: {vp['sgd']['settle']} · {vp['momentum']['settle']} · {vp['adam']['settle']} steps",
        # S06
        f"knob x: slope {m_(valley['slopes']['xText'])}` · `knob y: slope {valley['slopes']['yText']}",
        f" {A} ".join(pt(p) for p in valley["adamFirst"][:3]),
        f"exactly {vp['adam']['lrText']} for both knobs",
        f"overshoots to `{pt(vp['adam']['path'][30])}` at step 30",
        f"steps to settle: SGD {vp['sgd']['settle']} · momentum {vp['momentum']['settle']} · Adam {vp['adam']['settle']}",
        f"SGD, lr {runs3['sgd']['lrText']}: {runs3['sgd']['finalLossText']}",
        f"momentum, lr {runs3['momentum']['lrText']}: {runs3['momentum']['finalLossText']}",
        f"Adam, lr {runs3['adam']['lrText']}: {runs3['adam']['finalLossText']}",
        f"{runs3['sgd']['finalAccText']} · {runs3['momentum']['finalAccText']} · {runs3['adam']['finalAccText']}",
        f"SGD (lr {tuned['sgd']['best']['lrText']}): {tuned['sgd']['best']['accText']} · momentum (lr {tuned['momentum']['best']['lrText']}): {tuned['momentum']['best']['accText']} · Adam (lr {tuned['adam']['best']['lrText']}): {tuned['adam']['best']['accText']}",
        # S07
        f"{ep4['0.01'][0]} {A} {ep4['0.01'][10]}",
        f"{A} {ep4['0.1'][10]}",
        f"lr 2: loss {row['2.0']['lossText']} · validation {row['2.0']['accText']}",
        f"step 9: {r5[8]['lossShow']}` · `step 11: {r5[10]['lossShow']}` · `step 16: {r5[15]['lossShow']}",
        # S08
        f"{key_steps[0]['text']} {A} {key_steps[ksteps.index(34)]['text']}",
        f"`{key_steps[ksteps.index(357)]['text']}` at step 357",
        f"{runs5['constant']['first40'][0]} {A} {runs5['constant']['largestText']}",
        f"after 20 epochs: {runs5['constant']['finalAccText']}",
        f"`{runs5['cosine']['largestText']}`), with an end chip `{runs5['cosine']['finalAccText']}`",
        f"largest update loss of `{runs5['warmup']['largestText']}` (at step {runs5['warmup']['largestStep']}",
        f"end chip `{runs5['warmup']['finalAccText']}`",
        f"peak learning rate {peak_t} (default {runs3['adam']['lrText']})",
        # S09
        f"largest difference {m_(diff_t).replace('-', chr(0x2212))}) · validation {const_acc}",
        f"hidden 1: {m_(runs6['none']['blameTexts'][0]).replace('-', chr(0x2212))}",
        f"hidden 1: {runs6['batch']['blameTexts'][0]} · hidden 2: {runs6['batch']['blameTexts'][1]}",
        f"flat at `{min(runs6['none']['loss'])}`",
        f"pass 50: {runs6['batch']['accTexts'][acc_passes.index(50)]}",
        f"layer norm: {runs6['layer']['accTexts'][acc_passes.index(100)]} by pass 100",
        # S10
        f"toward `{runs7['none']['final']['trainLossText']}`",
        f"lowest: epoch {runs7['none']['lowest']['epoch']} · {runs7['none']['lowest']['lossText']}",
        f"`{runs7['none']['final']['valLossText']}` at epoch 200 (`{runs7['none']['final']['riseText']}`)",
        f"epoch {runs7['dropout']['lowest']['epoch']} · {runs7['dropout']['lowest']['lossText']}",
        f"no dropout: {' · '.join(s['lossText'] for s in seeds7['none'])} · dropout: {' · '.join(s['lossText'] for s in seeds7['dropout'])}",
        f" {A} ".join(f"`answer {a['answer']} · p {a['pText']}`" for a in tr_ans) + f" (true label `{val_label}`)",
        " · ".join(f"`answer {a['answer']} · p {a['pText']}`" for a in ev_ans),
        # S11
        f"one image: {per_img_t} multiply-adds · a batch of 32: {batch_t} forward",
        f"copying within memory: CPU {cc_gbs} GB/s · GPU {gc_gbs} GB/s",
        f"{big4['nText']} {X_} {big4['nText']} times {big4['nText']} {X_} {big4['nText']} · {big4['macsText']} multiply-adds",
        f"fills to {big4['cpuSText']} s while the amber lane `GPU` finishes at {big4['gpuSText']} s",
        f"`{big4['fasterText']} {X_} faster` and `{big4['cpuTflopsText']} vs {big4['gpuTflopsText']} TFLOPS`",
        f"all {cpu['threads']} CPU threads: {big4['cpu24SText']} s",
        f"{gpu['shortName']} · {SPECS['gpuCudaCoresText']} CUDA cores",
        f"{cpu['shortName']} · {SPECS['cpuCores']} cores, {SPECS['cpuThreads']} threads",
        # S12
        f"GPU {tiny['gpu']['addUsText']} microseconds · CPU {tiny['cpu']['addUsText']} microseconds",
        f"copying the {n_tr:,} digits to the GPU: {dig_ms} ms",
        f"64 {X_} 64: CPU {sweep4['cpuAll']['msTexts'][0]} ms · GPU {sweep4['gpu']['msTexts'][0]} ms",
        f"128 {X_} 128: GPU {lines4[1]['ratioText']} {X_} faster` · `256 {X_} 256: {lines4[2]['ratioText']} {X_}",
        f"`CPU, 1 thread {by_net['ai09']['batch32']['cpu1Text']} ms` (green) · `CPU, 16 cores {by_net['ai09']['batch32']['cpuAllText']} ms` · `GPU {by_net['ai09']['batch32']['gpuText']} ms`",
        f"`CPU, 16 cores {by_net['ai10']['batch32']['cpuAllText']} ms` · `GPU {by_net['ai10']['batch32']['gpuText']} ms` · `{by_net['ai10']['batch32']['ratioText']} {X_} faster`",
        f"{by_net['wide']['knobsText']} knobs",
        f"`CPU, 16 cores {by_net['wide']['batch32']['cpuAllShow']} ms` · `GPU {by_net['wide']['batch32']['gpuText']} ms` · `{by_net['wide']['batch32']['ratioText']} {X_} faster`",
        f"last-batch loss {by_net['ai09']['batch32']['lossText']} · {by_net['ai10']['batch32']['lossText']} · {by_net['wide']['batch32']['lossText']}",
        # S13
        f"{r5[0]['weightShow']} (step 1) {A} {r5[8]['weightShow']} (step 9) {A} {r5[16]['weightShow']} (step 17)",
        f"{r5[0]['scoreShow']} {A} {r5[8]['scoreShow']} {A} {r5[15]['scoreShow']} (step 16)",
        f"{r5[0]['lossShow']} {A} {r5[8]['lossShow']} {A} {r5[15]['lossShow']} (step 16)",
        f"{r5[16]['weightShow']} · a 34-digit number",
        f"float32's largest: {nan8['float32MaxMath']}",
        f"{s17['inf']} of {32 * 10} scores",
        "scores: " + " ".join(nan8["step17"]["rowShow"]),
        " ".join(nan8["step17"]["shiftedShow"]),
        f"`{steps8[16]['nanGradsText']} gradients` (step 17)",
        f"`{steps8[18]['nanWeightsText']} of {knobs_t} weights` (step 19",
        # S14
        anomaly["messageText"],
        f"lr {fix_lr['lrText']}: loss {fix_lr['lossText']} · {fix_lr['accText']}",
        f"NaN at step {fix_warm['breaksAt']} instead of {fix_warm['insteadOf']}",
        f"no NaN, but {fix_clip['accText']}",
        # S15
        *out_lines,
        f"{by_net['ai09']['layersText'].replace(' -> ', f' {A} ')}: {acc9}",
        f"{big4['nText']} {X_} {big4['nText']}: CPU {big4['cpuSText']} s · GPU {big4['gpuSText']} s",
    ]
    S = [
        f"{batch_t} multiply-adds",
        f"{big4['nText']} {X_} {big4['nText']} multiply · {big4['macsText']} multiply-adds",
        f"finishes at {big4['gpuSText']} s",
        f"stops at {big4['cpuSText']} s",
        f"{big4['fasterText']} {X_} faster",
        f"{SPECS['gpuCudaCoresText']} CUDA cores",
        f"{SPECS['cpuCores']} cores",
        f"({by_net['ai09']['knobsText']} knobs)",
        f"CPU, 1 thread: {by_net['ai09']['batch32']['cpu1Text']} ms` (cyan, done first) · `CPU, 16 cores: {by_net['ai09']['batch32']['cpuAllText']} ms` · `GPU: {by_net['ai09']['batch32']['gpuText']} ms",
    ]
    missing = [s for s in L if s not in long_md] + [s for s in S if s not in short_md]
    for s in missing:
        print("MISSING in the scripts:", s)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    # INFO: decimals quoted in the scripts that appear in none of the outputs
    outputs = "\n".join([vd, gt, out_txt, exp_txt]).replace(",", "")
    seen = set()
    for txt in (long_md, short_md):
        for mm in re.finditer(r"(?<![\w.])(\d[\d,]*\.\d+)(?![\w.])", txt):
            v = mm.group(1).replace(",", "")
            if v in seen:
                continue
            seen.add(v)
            if v not in outputs and v.rstrip("0").rstrip(".") not in outputs:
                info.append(f"script decimal {mm.group(1)} not found verbatim in the outputs")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# write the TS file
emit("// Real outputs used on screen in AI11, generated from")
emit("// series/02-artificial-intelligence/ai11-training-deep-networks-and-why-gpus/code/{visual_data,gpu_timing,output_train,export_digits,")
emit("// nan_grid}.txt, train_digits.py and digits_train.npz by the AI11 kit's converter (code/make_training_data.py <code dir> <this")
emit("// file> [<script.long.md> <script.short.md>]), which parses the saved outputs and re-checks them against each other and against")
emit("// the scripts' quoted strings. GENERATED: never edit a number by hand. Do NOT re-run visual_data.py (section 1's epoch times) or")
emit("// gpu_timing.py (every G time): those are measurements on our laptop (RTX 4060 Laptop GPU, Core i7-13700HX) that change every run,")
emit("// and the narration quotes the saved ones. Tag G times `timed on our machine` and section 1's `timed on our CPU · one thread`.")
emit("// Data: the handwritten digits bundled with scikit-learn (load_digits; UCI, CC BY 4.0): 1,077 training, 270 validation and 450")
emit("// test images. Made-up data: the valley f(x, y) = 0.02x² + 2y² (§2) and AI09's two rings (§6). Published specs (not measured):")
emit("// SPECS (NVIDIA's CUDA-core count, Intel's core counts). `…Text` / `…Texts` fields are display strings exactly as printed (ASCII")
emit("// '-'; show them with `minus()` from aiNeurons.tsx / aiTraining.tsx, which swaps in U+2212). `…Show` and `…Math` fields are")
emit("// DERIVED on-screen forms of a printed number (U+2212 already in; 'nan' → 'NaN'; powers as `^` for MathText / SvgMath, e.g.")
emit("// '1.16 × 10^10'). Numeric lists keep the printed rounding; NaN marks a value printed as 'nan'. Fields marked DERIVED are")
emit("// computed here from printed numbers or stated formulas (positions only, never quoted as measurements).")
emit()
emit("/** A point [x, y]. */")
emit("export type XY = [number, number];")
emit("/** One batch-size run of §1 (plain SGD, learning rate 0.1, 10 epochs, the same start). `trainLoss` / `valAcc`: after each")
emit(" * epoch on all 1,077 training / 270 validation images (index 0 = the start); `updates`: each update's own mini-batch loss. */")
emit("export type BatchRun = {batch: number; batchText: string; stepsPerEpoch: number; stepsPerEpochText: string; steps: number; stepsText: string; msPerEpoch: number; msPerEpochText: string; usPerImageText: string; trainLoss: number[]; valAcc: number[]; updates: number[]};")
emit("/** An optimizer's path on the valley (§2): [x, y] after every step 0–150 (3 decimals) and f there (3 significant figures). */")
emit("export type ValleyPath = {lr: number; lrText: string; settle: number; at30: {xText: string; yText: string; lossText: string}; at60: {xText: string; yText: string; lossText: string}; path: XY[]; loss: number[]};")
emit("/** §2's learning-rate grid for one optimizer: steps until the loss stays below 0.01 (null = never within 300). */")
emit("export type ValleyGrid = {label: string; rows: {lr: number; lrText: string; steps: number | null}[]; best: {lr: number; lrText: string; steps: number}; worksText: string};")
emit("/** One optimizer on the digits (§3): training loss and validation accuracy per epoch 0–20. */")
emit("export type OptimRun = {label: string; lr: number; lrText: string; trainLoss: number[]; valAcc: number[]; finalLossText: string; finalAccText: string};")
emit("/** §3: each optimizer at six learning rates (20 epochs; validation accuracy after epoch 20). */")
emit("export type TunedGrid = {rows: {lr: number; lrText: string; lossText: string; accText: string}[]; best: {lr: number; lrText: string; accText: string}};")
emit("/** One schedule of §5 (Adam, peak 0.1, 20 epochs = 680 steps). */")
emit("export type ScheduleRun = {label: string; largest: number; largestText: string; largestStep: number; finalLossText: string; finalAccText: string; first40: number[]; trainLoss: number[]; valAcc: number[]};")
emit("/** One normalization run of §6 on AI09's ten-layer sigmoid ring network: blame per layer at the start (hidden 1–10, output;")
emit(" * relative to the output's), training loss at NORM.lossPasses (201), test accuracy at NORM.accPasses (8). */")
emit("export type NormRun = {label: string; startLossText: string; blame: number[]; blameTexts: string[]; loss: number[]; acc: number[]; accTexts: string[]};")
emit("/** One run of §7 (200 training images, Adam 0.001, 200 epochs): curves per epoch 0–200. */")
emit("export type OverfitRun = {label: string; dropout: number; lowest: {epoch: number; loss: number; lossText: string; accText: string}; final: {valLossText: string; riseText: string; accText: string; trainLossText: string; trainAccText: string}; trainLoss: number[]; valLoss: number[]; valAcc: number[]};")
emit("/** One row of §8's step table (plain SGD at learning rate 5): the update loss, the largest |weight| and the largest |score| as")
emit(" * printed (3 significant figures; NaN where 'nan'), how many of the 32 × 10 scores are ±inf, and the NaN gradient / weight")
emit(" * counts (of 301,066). `…Show` = the on-screen form (DERIVED: '38,700', '1.16 × 10^10', 'NaN'). */")
emit("export type NanStep = {step: number; lossText: string; weightText: string; scoreText: string; loss: number; weight: number; score: number; lossShow: string; weightShow: string; scoreShow: string; inf: number; nanGrads: number; nanGradsText: string; nanWeights: number; nanWeightsText: string};")
emit("/** One G3 row: an epoch's time (ms, median of 7) on all 16 CPU cores, the GPU and (small nets) one CPU thread; `ratioText` =")
emit(" * all cores / GPU as printed; `lossText` = the last batch's loss after 9 epochs (identical on CPU and GPU). `cpuAllShow` adds")
emit(" * thousands separators (DERIVED: '3,614.82'). */")
emit("export type EpochTimes = {batch: number; steps: number; cpuAll: number; cpuAllText: string; cpuAllShow: string; gpu: number; gpuText: string; cpu1: number | null; cpu1Text: string | null; ratioText: string; lossText: string};")
emit("/** A G3 network. */")
emit("export type EpochNet = {key: 'ai09' | 'ai10' | 'wide'; name: string; descText: string; layers: number[]; layersText: string; knobs: number; knobsText: string; batch32: EpochTimes; full: EpochTimes};")
emit("/** A G4 device's sweep lists (sizes 64 … 8,192): ms per multiply (4 decimals; null = not run) and TFLOPS, as printed. */")
emit("export type SweepDevice = {ms: (number | null)[]; msTexts: (string | null)[]; tflops: (number | null)[]; tflopsTexts: (string | null)[]};")
emit()

head("§0 the data and the network")
emit("/** §0: the split (1,797 = 1,347 + 450; 1,347 = 1,077 training + 270 validation), the network (AI10's larger digit reader,")
emit(" * 301,066 knobs: `knobParts` per layer, checked), the batch arithmetic (34 steps per epoch: 33 batches of 32 and one of 21) and")
emit(" * the random start (loss 2.3072 vs a uniform guess's ln 10 = 2.3026; validation 10.0%). */")
emit("export const DATA = " + ts(data0) + " as const;")
emit()
head("§1 epochs, steps and batch size")
emit("/** §1: plain SGD at learning rate 0.1, 10 epochs, the same start, three batch sizes. `full` (1,077 per step; its 10 `updates`")
emit(" * = trainLoss[0..9], checked), `mini` (32; all 340 `updates`; its trainLoss = LR.epochLoss['0.1'], checked), `one` (1 per step;")
emit(" * the first 340 of its 10,770 `updates`, `meanPerEpoch`, epoch 10's range). Times: the batch loop only, ONE CPU thread, median of")
emit(" * 10 epochs; measured once (they vary run to run): tag `timed on our CPU · one thread`. `cosine`: how closely a batch's gradient")
emit(" * points the full data's way at the start (batch 1, 8, 32, 128). */")
emit("export const BATCH: {lr: number; lrText: string; epochs: number; timedOnText: string; full: BatchRun; mini: BatchRun; one: BatchRun & {updatesNote: string; meanPerEpoch: number[]; epoch10Range: {loText: string; hiText: string}}; cosine: {batch: number; value: number; text: string; over: number}[]} = " + ts(batch1) + ";")
emit()
head("§2 optimizers on a made-up valley")
emit("/** §2: f(x, y) = 0.02x² + 2y² (made-up; tag `made-up valley · f(x, y) = 0.02x² + 2y²`), start (−8, 2), bottom (0, 0); 100 ×")
emit(" * more curved across; slopes at the start (−0.32, 8.00). `grids`: steps to settle (loss below 0.01 for good) per learning rate.")
emit(" * `paths` at each one's best rate: plain gradient descent (sgd, 0.45, settles at 134), momentum 0.9 (0.1, 63), Adam (0.5, 56):")
emit(" * 151 points each (steps 0–150) and their losses. `escape`: plain gradient descent at 0.55 (16 points, flying out: y −30.814 at")
emit(" * step 15). `adamFirst`: Adam's first steps (each knob moves exactly 0.5). Checked: every path re-run from its update rule in")
emit(" * float64, the losses = f at the points, the settle steps from the losses and the grids. `xDomain` / `yDomain`: the picture's")
emit(" * window (x −9 … 3, y −3 … 3; the script's choice). */")
emit("export const VALLEY: {formulaText: string; a: number; b: number; start: XY; xDomain: XY; yDomain: XY; curvedText: string; slopes: {x: number; y: number; xText: string; yText: string}; steeperText: string; limitLrText: string; settleBelowText: string; maxSteps: number; grids: Record<'sgd' | 'momentum' | 'adam', ValleyGrid>; paths: Record<'sgd' | 'momentum' | 'adam', ValleyPath>; escape: {lr: number; lrText: string; path: XY[]; loss: number[]}; adamFirst: XY[]} = " + ts(valley) + ";")
emit()
head("§3 optimizers on the digits")
emit("/** §3: the same network, start and shuffles, batches of 32, 20 epochs: SGD lr 0.01 (1.0146, 90.0%), momentum 0.9 lr 0.01 (0.0561,")
emit(" * 97.4%), Adam lr 0.001 (0.0042, 98.9%). `tuned`: each over six learning rates (best: SGD 1.0 98.5%, momentum 0.1 98.1%, Adam")
emit(" * 0.001 98.9%). Checked: the runs against their grid rows, SGD's first 10 epochs against LR.epochLoss['0.01']. */")
emit("export const OPTIM: {epochs: number; runs: Record<'sgd' | 'momentum' | 'adam', OptimRun>; tuned: Record<'sgd' | 'momentum' | 'adam', TunedGrid>} = " + ts(optim3) + ";")
emit()
head("§4 the learning rate")
emit("/** §4: plain SGD, batches of 32, 10 epochs (340 steps), the same start and shuffles. `table`: per learning rate, the first step")
emit(" * whose loss is not a number (null = none), training loss after epoch 10 and validation accuracy. `updates`: the first 40 update")
emit(" * losses for 0.01, 0.1 (2.31 → 1.85) and 5 (NaN from step 17; `breaksAt` 17; quote §8's NAN.steps[k].lossShow for its")
emit(" * readouts). `epochLoss`: training loss per epoch 0–10 for 0.01, 0.1 (= BATCH.mini.trainLoss) and 1.0. */")
emit("export const LR: {epochs: number; table: {lr: number; lrText: string; breaksAt: number | null; lossText: string; accText: string}[]; updates: {'0.01': {lrText: string; values: number[]}; '0.1': {lrText: string; values: number[]}; '5': {lrText: string; values: number[]; breaksAt: number}}; epochLoss: {'0.01': {lrText: string; values: number[]}; '0.1': {lrText: string; values: number[]}; '1': {lrText: string; values: number[]}}} = " + ts(lr4) + ";")
emit()
head("§5 warmup and decay")
emit("/** §5: Adam at 0.1 (100 × its default 0.001), batches of 32, 20 epochs = 680 steps. The schedule: linear warmup over the first 34")
emit(" * steps (one epoch) to 0.1, then cosine decay to 0 at step 680 (`keySteps`, and `every10`: steps 1, 11, …, 671, 680 → 69 values;")
emit(" * all re-computed from the stated formula, checked). `cosineOnlyEvery10` is DERIVED from the same formula (decay from step 1, no")
emit(" * warmup), for an optional comparison curve. `runs`: constant (largest update loss 145.78 at step 2; 64.1%), cosine only (145.78;")
emit(" * 91.1%), warmup + cosine (6.01 at step 58, off the 40-update window; 97.0%). */")
emit("export const SCHEDULE: {peak: number; peakText: string; defaultLrText: string; timesDefaultText: string; warmupSteps: number; totalSteps: number; epochs: number; keySteps: {step: number; lr: number; text: string}[]; every10: {steps: number[]; lr: number[]}; cosineOnlyEvery10: number[]; runs: Record<'constant' | 'cosine' | 'warmup', ScheduleRun>} = " + ts(schedule5) + ";")
emit()
head("§6 starting weights and normalization")
emit("/** §6: `constStart`: every weight and bias = 0.01 (Adam 0.001, 10 epochs): loss stuck at 2.303 / 2.302, validation 8.1%, the")
emit(" * 512 first-layer neurons still identical (largest difference 1.9e-09). `randomStartAccText` = OPTIM.runs.adam (98.9%). `runs`:")
emit(" * AI09's ten-layer sigmoid ring network ([2, 8 × 10, 1], made-up data · two rings) with none / batch norm / layer norm after each")
emit(" * hidden layer's weighted sum: blame per layer (BlameChart lines; `none` = AI10's VANISH sigmoid line, checked), the training loss")
emit(" * at passes 1, 10, 20, …, 2,000 (`lossPasses`) and test accuracy at `accPasses` (batch norm 99.0% at pass 50; layer norm 100.0%")
emit(" * at 100). */")
emit("export const NORM: {constStart: {valueText: string; trainLoss: number[]; trainLossTexts: string[]; valAccText: string; neurons: number; largestDiffText: string; largestDiffMath: string}; randomStartAccText: string; rings: {text: string; layers: number[]; train: number; test: number; batch: number; passes: number}; lossPasses: number[]; accPasses: number[]; runs: Record<'none' | 'batch' | 'layer', NormRun>} = " + ts(norm6) + ";")
emit()
head("§7 overfitting, early stopping and dropout")
emit("/** §7: the digits network on the first 200 of the 1,077 training images (TRAIN_DIGITS.slice(0, 200); `digitCounts` checked),")
emit(" * Adam 0.001, 200 epochs. `runs.none`: validation loss lowest at epoch 24 (0.1923), 0.2515 at 200 (+31%), training loss 0.0002;")
emit(" * `runs.dropout` (0.5 after each hidden layer): lowest at epoch 51 (0.1610). 201-point curves (epochs 0–200). `seeds`: the")
emit(" * lowest validation loss from seeds 0, 1, 2 (dropout lower in 3 of 3). `trainEval`: the least-sure validation image (LEAST_SURE)")
emit(" * through the dropout network: model.train() three times (8 · 0.8821, 9 · 0.6917, 7 · 0.8531), model.eval() twice (7 · 0.4865). */")
emit("export const OVERFIT: {images: number; digitCounts: number[]; epochs: number; valImages: number; runs: Record<'none' | 'dropout', OverfitRun>; seeds: Record<'none' | 'dropout', {loss: number; lossText: string; epoch: number}[]>; trainEval: {valIndex: number; label: number; train: {answer: number; pText: string}[]; eval: {answer: number; pText: string}[]}} = " + ts(overfit7) + ";")
emit()
head("§8 the anatomy of a NaN")
emit("/** §8: plain SGD at learning rate 5 (§4's run), steps 1–20 (`steps`; the loss column = LR.updates['5'], checked; NaN gradients at")
emit(" * step k = NaN weights at step k + 1, checked), float32's largest number (3.402823e+38), the IEEE rules, step 17's first image")
emit(" * (`rowTexts` / `shiftedTexts` as printed; `…Show` with U+2212 and 'NaN'), detect_anomaly()'s message, and the three fixes")
emit(" * (warmup only delays it: step 46; clipping: no NaN but 11.5%; lr 0.1: 0.1813 · 93.0%). Step 17's weight 6.88e+33 has 34 digits. */")
emit("export const NAN: {lr: number; lrText: string; float32MaxText: string; float32MaxMath: string; rules: {infMinusInf: string; zeroTimesInf: string; logZero: string; exp88Text: string; exp89: string}; steps: NanStep[]; breaksAt: number; batch: number; classes: number; step17: {rowTexts: string[]; shiftedTexts: string[]; rowShow: string[]; shiftedShow: string[]}; anomaly: {codeText: string; errorText: string; messageText: string; opText: string}; fixes: {warmup: {warmupSteps: number; breaksAt: number; insteadOf: number}; clip: {maxNormText: string; lossText: string; accText: string}; smallerLr: {lrText: string; lossText: string; accText: string}}; knobs: number; knobsText: string} = " + ts(nan8) + ";")
emit("/** Step 17's whole 32 × 10 score grid (row = image in the batch, column = digit 0–9), each 'inf' or '-inf' as printed by")
emit(" * code/nan_grid.py, which repeats §8's 20 steps exactly (its step table matches §8 line for line, checked; row 1 = §8's first")
emit(" * image, checked; 320 of 320 are ±inf). Every row is the same: ±inf with digit 6 at −inf. */")
emit("export const NAN_GRID: string[][] = " + ts(GRID) + ";")
emit()
head("§9 it's all matrix multiplies (arithmetic)")
emit("/** §9 (arithmetic, not timing): one image = 300,032 multiply-adds (one per weight), a batch of 32 = 9,601,024 forward, one epoch")
emit(" * forward = 323,134,464; backward about twice that; one 8,192 × 8,192 multiply = 8,192³ = 549,755,813,888 multiply-adds (= G4's big")
emit(" * one, checked). */")
emit("export const MATMUL = " + ts(matmul9) + " as const;")
emit()
head("G0–G4 CPU vs GPU (timed on our machine)")
emit("/** G0: the laptop the G times were measured on. */")
emit("export const MACHINE = " + ts(machine) + " as const;")
emit("/** Published specs (NOT measured; tag `published spec · NVIDIA` / `published spec · Intel`): 3,072 CUDA cores on the RTX 4060")
emit(" * Laptop GPU; 16 cores (8 performance + 8 efficient), 24 threads on the Core i7-13700HX (24 = G0's hardware threads, 16 = PyTorch's")
emit(" * one-per-core default; checked). */")
emit("export const SPECS = " + ts(SPECS) + " as const;")
emit("/** G1: one tiny operation (adding 1 to a single number) and one 64 × 64 multiply, in microseconds: the GPU's fixed start-up cost. */")
emit("export const TINY_OP = " + ts(tiny) + " as const;")
emit("/** G2: moving data (ms and GB/s; checked from the byte counts): the 1,077 digits CPU → GPU, a 256 MiB tensor CPU → GPU, and")
emit(" * copying 256 MiB within CPU memory (18 GB/s) and within GPU memory (211 GB/s), read + write. */")
emit("export const COPY = " + ts(copy2) + " as const;")
emit("/** G3: one training epoch on the 1,077 digits (already on the device), Adam 0.001, the same start and shuffles, median of 7: AI09's")
emit(" * 64 → 16 → 10 (1,210 knobs), AI10's 64 → 512 → 512 → 10 (301,066) and a wide 64 → 4,096 → 4,096 → 10 (17,088,522), each with")
emit(" * batches of 32 (34 steps) and of 1,077 (1 step). Checked: knob counts from the layers, the ratios, CPU and GPU losses equal.")
emit(" * `ai09TestAccText` is AI09's own test accuracy (episodes/ai09/neuronData.ts), for S15's chip. */")
emit("export const EPOCH_TIMES: {images: number; optimizerText: string; medianOf: number; nets: EpochNet[]; ai09TestAccText: string | null} = " + ts(epochs3) + ";")
emit("/** G4: one n × n times n × n multiply in float32, n = 64 … 8,192: `lines` as printed per size (4 significant figures, TFLOPS,")
emit(" * the GPU-vs-all-cores ratio), and the chart lists per device (`cpuAll`, `cpu1` (no 8,192 run), `gpu`; ms with 4 decimals).")
emit(" * The crossover: the GPU is 0.35 × at 64 and 2.10 × at 128. `big`: n = 8,192: CPU 2.874 s, GPU 0.187 s, 15.4 × faster (0.383 vs")
emit(" * 5.877 TFLOPS); `cpu24SText` = the all-24-threads check (2,714 ms → 2.714 s, DERIVED). Checked: TFLOPS = 2n³ / time, the ratios,")
emit(" * the lists against the lines, the big one against §9. */")
emit("export const SWEEP: {sizes: number[]; sizeTexts: string[]; medianOfText: string; lines: {n: number; nText: string; cpuAllText: string; cpuAllTflopsText: string; cpu1Text: string | null; cpu1TflopsText: string | null; gpuText: string; gpuTflopsText: string; ratioText: string}[]; cpuAll: SweepDevice; cpu1: SweepDevice; gpu: SweepDevice; sameAnswerText: string; check24: {n: number; msText: string; tflopsText: string}[]; big: {n: number; nText: string; macsText: string; cpuSText: string; gpuSText: string; fasterText: string; cpuTflopsText: string; gpuTflopsText: string; cpu24SText: string}} = " + ts(sweep4) + ";")
emit()
head("hands-on (S15): train_digits.py and output_train.txt")
emit("/** output_train.txt, parsed: 1,077 images, 301,066 knobs (= DATA, checked), epochs 5 / 10 / 15 / 20, best epoch 18 (validation")
emit(" * 98.9%), test accuracy 97.3%. */")
emit("export const TRAIN_RESULT = " + ts(train_result) + " as const;")
emit("/** code/output_train.txt, verbatim. */")
emit("export const TRAIN_OUTPUT = [")
for l in out_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** code/train_digits.py, every line verbatim (header comment and blank lines included). */")
emit("export const TRAIN_SOURCE = [")
for l in src_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** The lines shown on screen: header comment and blank lines dropped, the rest verbatim. */")
emit("export const TRAIN_CODE = [")
for l in code_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** TRAIN_CODE with the trailing `# …` comments removed (shorter lines for the Notebook; the code itself is verbatim). */")
emit("export const TRAIN_CODE_BARE = [")
for l in bare_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into TRAIN_CODE / TRAIN_CODE_BARE for S15's glows (pairs = two lines): the split, the model (its two nn.Dropout(0.2)")
emit(" * lines), Adam, the epoch loop, model.train(), the shuffled batches (`torch.randperm(...).split(32)`), zero_grad / loss /")
emit(" * backward / step, model.eval(), keeping the best epoch's weights, the epoch print, load_state_dict(best), the test. */")
emit("export const TRAIN_LINES = " + ts(train_lines) + " as const;")
emit()
head("the digits (the episode's split, as dataset indices)")
emit("/** The 1,077 training images (§0's split; the hands-on's and digits_train.npz's order, checked) as indices into AI08's")
emit(" * DIGIT_IMAGES (load_digits order, checked pixel for pixel): `digitTiles(TRAIN_DIGITS)` (aiClusters.tsx) gives DigitWall tiles,")
emit(" * `digitPixels(TRAIN_DIGITS[i])` one PixelDigit. §7's 200 images = TRAIN_DIGITS.slice(0, 200). */")
emit("export const TRAIN_DIGITS: number[] = " + ts(digits["train"]) + ";")
emit("/** The 270 validation images, the same way (§7's `valIndex` k is VAL_DIGITS[k]). */")
emit("export const VAL_DIGITS: number[] = " + ts(digits["val"]) + ";")
emit("/** export_digits.txt: training images per digit 0–9 (checked against the npz). */")
emit("export const TRAIN_DIGIT_COUNTS: number[] = " + ts(digits["trainCounts"]) + ";")
emit("/** §7's least-sure validation image (validation image 204, a true 8; dataset image 1542): its 8 × 8 ink (0–16) for PixelDigit. */")
emit("export const LEAST_SURE = " + ts(digits["leastSure"]) + " as const;")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
for s_ in info:
    print("INFO", s_)
for w_ in warnings:
    print("WARNING", w_)
