# AI09: convert the episode's real outputs (code/*.txt) into remotion/src/episodes/ai09/neuronData.ts.
# Parses visual_data.txt (sections 0-10), output_forward.txt and the hands-on script xor_forward_pass.py. Plain Python (no
# numpy needed): it only reads the printed numbers and re-checks them against each other (the spam neuron's arithmetic, the
# perceptron rule re-run, the XOR network and its grid, the activation values against their formulas, the collapsed
# identity network's line, the 100-layer collapse on the rings' first test points, zero counts, dead-neuron totals,
# histogram totals, the hinge fits' errors, the digits network's softmax, the hands-on output against section 2) and recomputes
# section 9's test accuracy, section 7's dead neurons, section 4's traces / field / collapsed line from section 10's printed weights.
#
#   python make_neuron_data.py <episode code dir> <out .ts>

import json
import math
import re
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])

vd = (CODE / "visual_data.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
out_txt = (CODE / "output_forward.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
hands_py = (CODE / "xor_forward_pass.py").read_text(encoding="utf-8").replace("\r\n", "\n")

warnings = []
info = []

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    if cur is not None:
        sec[cur].append(line)
assert sorted(sec) == list(range(11)), sorted(sec)


def find(n, pattern, flags=0):
    """First regex match in section n (raises if missing)."""
    for line in sec[n]:
        m = re.search(pattern, line, flags)
        if m:
            return m
    raise ValueError(f"§{n}: no line matches {pattern!r}")


def find_all(n, pattern):
    return [m for m in (re.search(pattern, line) for line in sec[n]) if m]


def line_after(n, header_start):
    lines = sec[n]
    for i, line in enumerate(lines):
        if line.strip().startswith(header_start):
            return lines[i + 1].strip()
    raise ValueError(f"§{n}: no header {header_start!r}")


def raw_json(s):
    """JSON with every number kept as its printed text."""
    return json.loads(s, parse_float=str, parse_int=str)


def num(t):
    """Printed number text → int or float (the value, not the text)."""
    return int(t) if re.fullmatch(r"-?\d+", t) else float(t)


def nums(v):
    """Nested printed-number texts → numbers."""
    if isinstance(v, list):
        return [nums(x) for x in v]
    return num(v)


def close(a, b, tol):
    return abs(a - b) <= tol + 1e-12


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def pct(t):
    """'11.6%' → 11.6"""
    return float(t.rstrip("%"))


# ── TS writer helpers (as AI08's converter) ───────────────────────────────────────────────────────────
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


# ── §0 the spam neuron ──────────────────────────────────────────────────────────────────────────────────
m = find(0, r"^messages (\d+), spam (\d+)$")
n_msgs, n_spam = int(m.group(1)), int(m.group(2))
m = find(0, r"^learned weights: digits (-?[\d.]+), length (-?[\d.]+); bias (-?[\d.]+)$")
w_d_t, w_l_t, b_s_t = m.groups()
w_d, w_l, b_s = float(w_d_t), float(w_l_t), float(b_s_t)
examples = []
lines0 = sec[0]
for i, line in enumerate(lines0):
    mm = re.match(r"^a message with (\d+) digits and (\d+) characters:$", line)
    if not mm:
        continue
    d, L = int(mm.group(1)), int(mm.group(2))
    a = re.match(r"^  weighted sum: (-?[\d.]+) x (\d+) \+ (-?[\d.]+) x (\d+) = (-?[\d.]+); plus bias (-?[\d.]+) = score (-?[\d.]+)$", lines0[i + 1])
    b = re.match(r"^  sigmoid\(score\) by hand ([\d.]+); scikit-learn predict_proba ([\d.]+); equal: (True|False)$", lines0[i + 2])
    c = re.match(r"^  the same neuron with its bias deleted: score (-?[\d.]+), sigmoid ([\d.]+)$", lines0[i + 3])
    assert a and b and c, (line, lines0[i + 1:i + 4])
    assert (a.group(1), a.group(3), a.group(6)) == (w_d_t, w_l_t, b_s_t)
    assert int(a.group(2)) == d and int(a.group(4)) == L
    sum_t, score_t = a.group(5), a.group(7)
    hand_t, sk_t, equal = b.group(1), b.group(2), b.group(3) == "True"
    nob_score_t, nob_sig_t = c.groups()
    # re-check the arithmetic from the printed (rounded) weights
    assert close(w_d * d + w_l * L, float(sum_t), 0.002), (d, L)
    assert close(float(sum_t) + b_s, float(score_t), 0.0015), (d, L)
    assert close(sigmoid(float(score_t)), float(hand_t), 0.0005), (d, L)
    assert hand_t == sk_t and equal
    assert nob_score_t == sum_t
    assert close(sigmoid(float(sum_t)), float(nob_sig_t), 0.0006)
    p = float(hand_t)
    examples.append({
        "digits": d, "length": L,
        "sum": float(sum_t), "sumText": sum_t,
        "score": float(score_t), "scoreText": score_t,
        "p": p, "byHandText": hand_t, "predictProbaText": sk_t, "equal": equal,
        "pctText": f"{p * 100:.2f}%",
        "noBias": {"score": float(nob_score_t), "scoreText": nob_score_t, "p": float(nob_sig_t), "pText": nob_sig_t,
                   "pctText": f"{float(nob_sig_t) * 100:.1f}%"},
    })
assert [(e["digits"], e["length"]) for e in examples] == [(10, 120), (0, 20)]
m = find(0, r"^messages scored above 50% spam: with the bias (\d+) of (\d+) \(([\d.]+%)\), bias deleted (\d+) of (\d+) \(([\d.]+%)\); shortest message: (\d+) characters$")
fl_with, fl_n1, fl_with_pct, fl_without, fl_n2, fl_without_pct, shortest = m.groups()
assert int(fl_n1) == int(fl_n2) == n_msgs
assert close(int(fl_with) / n_msgs * 100, pct(fl_with_pct), 0.05)
assert close(int(fl_without) / n_msgs * 100, pct(fl_without_pct), 0.05)
m = find(0, r"^with the bias, the 50% line for a 0-character message sits at ([\d.]+) digits; without it, at (\d+) digits$")
line50_t, line50_nob_t = m.groups()
assert close(-b_s / w_d, float(line50_t), 0.01)
spam = {
    "messages": n_msgs, "spam": n_spam,
    "weights": [w_d, w_l], "weightTexts": [w_d_t, w_l_t], "inputs": ["digits", "length"],
    "bias": b_s, "biasText": b_s_t,
    "flagged": {"withBias": int(fl_with), "withBiasPctText": fl_with_pct, "biasDeleted": int(fl_without),
                "biasDeletedPctText": fl_without_pct, "of": n_msgs, "shortestMessage": int(shortest)},
    "line50": {"digits": float(line50_t), "digitsText": line50_t, "withoutBiasText": line50_nob_t},
}

# ── §1 the perceptron rule ──────────────────────────────────────────────────────────────────────────────
rule_text = find(1, r"^rule: (.*)$").group(1)
X4 = [[0, 0], [0, 1], [1, 0], [1, 1]]
perceptron = {}
lines1 = sec[1]
cur_gate = None
for line in lines1:
    mm = re.match(r"^(AND|OR|XOR): targets (\[.*\])$", line)
    if mm:
        cur_gate = mm.group(1)
        perceptron[cur_gate] = {"targets": json.loads(mm.group(2)), "passes": [], "converged": False}
        continue
    mm = re.match(r"^  pass (\d+): mistakes during the pass (\d+); after it w = \[(-?[\d.]+), (-?[\d.]+)\], b = (-?\d+), right (\d) of 4$", line)
    if mm:
        p_, mis, w1, w2, b_, right = mm.groups()
        perceptron[cur_gate]["passes"].append({"pass": int(p_), "mistakes": int(mis), "w": [int(float(w1)), int(float(w2))], "b": int(b_), "right": int(right)})
        continue
    if line.strip() == "converged: a pass with no mistakes":
        perceptron[cur_gate]["converged"] = True
assert list(perceptron) == ["AND", "OR", "XOR"]
# re-run the rule (start at 0, in the order of X4) and compare every pass
for gate, run in perceptron.items():
    t = run["targets"]
    w, b = [0, 0], 0
    for ps in run["passes"]:
        mistakes = 0
        for xi, ti in zip(X4, t):
            o = 1 if xi[0] * w[0] + xi[1] * w[1] + b > 0 else 0
            mistakes += int(o != ti)
            w = [w[0] + (ti - o) * xi[0], w[1] + (ti - o) * xi[1]]
            b += ti - o
        right = sum(int((1 if xi[0] * w[0] + xi[1] * w[1] + b > 0 else 0) == ti) for xi, ti in zip(X4, t))
        assert (ps["mistakes"], ps["w"], ps["b"], ps["right"]) == (mistakes, w, b, right), (gate, ps)
    first_all = next((ps["pass"] for ps in run["passes"] if ps["right"] == 4), None)
    run["allRightAfter"] = first_all
assert perceptron["AND"]["allRightAfter"] == 5 and perceptron["OR"]["allRightAfter"] == 3
assert perceptron["XOR"]["allRightAfter"] is None and not perceptron["XOR"]["converged"]
xor_settle = perceptron["XOR"]["passes"][1]
assert all((ps["w"], ps["b"], ps["right"]) == (xor_settle["w"], xor_settle["b"], 2) for ps in perceptron["XOR"]["passes"][1:])
assert all(ps["mistakes"] == 4 for ps in perceptron["XOR"]["passes"][2:])

# ── §2 XOR ──────────────────────────────────────────────────────────────────────────────────────────────
m = find(2, r"^straight lines tried: ([\d,]+) \(([\d,]+) directions x ([\d,]+) offsets\)$")
lines_t, dirs_t, offs_t = m.groups()
n_lines = int(lines_t.replace(",", ""))
assert n_lines == int(dirs_t.replace(",", "")) * int(offs_t.replace(",", ""))
m = find(2, r"^best: (\d) of 4 right \((\d+%)\); lines getting 4 of 4: (\d+)$")
best_lines, best_pct, perfect_lines = int(m.group(1)), m.group(2), int(m.group(3))
m = find(2, r"^logistic regression \(one sigmoid neuron\) trained on XOR: probabilities (\[.*\]), weights (\[.*\]), bias (-?[\d.]+)$")
lr_probs_t, lr_w_t, lr_b_t = raw_json(m.group(1)), raw_json(m.group(2)), m.group(3)
m = find(2, r"^two layers, hand-set weights \(same as xor_forward_pass.py\): W1 = (\[\[.*\]\]), b1 = (\[.*\]), W2 = (\[.*\]), b2 = (-?\d+)$")
W1, b1, W2, b2 = json.loads(m.group(1)), json.loads(m.group(2)), json.loads(m.group(3)), int(m.group(4))


def relu(v):
    return max(0, v)


def xor_forward(x):
    sums = [x[0] * W1[0][j] + x[1] * W1[1][j] + b1[j] for j in range(2)]
    hid = [relu(s) for s in sums]
    return sums, hid, hid[0] * W2[0] + hid[1] * W2[1] + b2


xor_rows = []
for mm in find_all(2, r"^  input \[(\d), (\d)\]: hidden sums \[(-?\d+), (-?\d+)\], hidden after ReLU \(the point's new position\) \[(\d+), (\d+)\], output (-?\d+)$"):
    g = list(map(int, mm.groups()))
    row = {"input": g[0:2], "sums": g[2:4], "hidden": g[4:6], "output": g[6]}
    sums, hid, o = xor_forward(row["input"])
    assert (sums, hid, o) == (row["sums"], row["hidden"], row["output"]), row
    xor_rows.append(row)
assert [r["input"] for r in xor_rows] == X4
xor_targets = perceptron["XOR"]["targets"]
assert [r["output"] for r in xor_rows] == xor_targets
hidden_line_t = find(2, r"the output neuron's 0.5 line is (h1 - 2 x h2 = 0.5):").group(1)
roles = find(2, r"^  hidden neuron 1 = (ReLU\(x1 \+ x2\)) counts the inputs that are on; neuron 2 = (ReLU\(x1 \+ x2 - 1\)) only fires when both are on$").groups()
m = find(2, r"output = 0.5 on two parallel lines, x1 \+ x2 = ([\d.]+) and x1 \+ x2 = ([\d.]+);")
band = [float(m.group(1)), float(m.group(2))]
grid_hdr = find(2, r"output over the input square, x1 and x2 from (-?[\d.]+) to (-?[\d.]+) in steps of ([\d.]+) \(rows: x2 from")
g_lo, g_hi, g_step = map(float, grid_hdr.groups())
xor_grid = nums(raw_json(line_after(2, "output over the input square")))
n_g = round((g_hi - g_lo) / g_step) + 1
assert len(xor_grid) == n_g and all(len(r) == n_g for r in xor_grid)
for iy, row in enumerate(xor_grid):
    for ix, v in enumerate(row):
        x1, x2 = g_lo + ix * g_step, g_lo + iy * g_step
        _, _, o = (None, None, relu(x1 + x2) * W2[0] + relu(x1 + x2 - 1) * W2[1] + b2)
        assert close(o, v, 0.006), (ix, iy, o, v)
        s = round(x1 + x2, 6)
        inside = band[0] - 1e-9 <= s <= band[1] + 1e-9
        assert (v >= 0.5 - 1e-9) == inside, (ix, iy, v, s)
# the hidden-space line separates the hidden points (output 1 above 0.5, output 0 below)
for r in xor_rows:
    h1, h2 = r["hidden"]
    assert (h1 - 2 * h2 > 0.5) == (r["output"] == 1)

# ── §3 activation functions ─────────────────────────────────────────────────────────────────────────────
def arr_line(n, label):
    m = find(n, r"^" + re.escape(label) + r"\s+(\[[^\]]*\])")
    return raw_json(m.group(1))


z_t = arr_line(3, "z:")
act_t = {
    "sigmoid": arr_line(3, "sigmoid(z):"),
    "tanh": arr_line(3, "tanh(z):"),
    "relu": arr_line(3, "ReLU(z):"),
    "leaky": arr_line(3, "leaky ReLU(z):"),
}
slope_t = {
    "sigmoid": arr_line(3, "slope of sigmoid:"),
    "tanh": arr_line(3, "slope of tanh:"),
    "relu": arr_line(3, "slope of ReLU:"),
}
zs = nums(z_t)
fns = {
    "sigmoid": sigmoid,
    "tanh": math.tanh,
    "relu": lambda z: max(0.0, z),
    "leaky": lambda z: z if z > 0 else 0.01 * z,
}
dfns = {
    "sigmoid": lambda z: sigmoid(z) * (1 - sigmoid(z)),
    "tanh": lambda z: 1 - math.tanh(z) ** 2,
    "relu": lambda z: 1.0 if z > 0 else 0.0,
}
for k, f in fns.items():
    assert len(act_t[k]) == len(zs)
    for z, t in zip(zs, act_t[k]):
        assert close(f(z), float(t), 0.0006), (k, z, t)
for k, f in dfns.items():
    for z, t in zip(zs, slope_t[k]):
        assert close(f(z), float(t), 0.0006), (k, z, t)
m = find(3, r"^ten sigmoid slopes at their best, multiplied: (0\.25\^10) = ([\d.e+-]+) \(about one millionth\)$")
ten_expr, ten_t = m.groups()
assert close(0.25 ** 10, float(ten_t), 0.005e-6)
m = find(3, r"^curves for drawing, z from (-?[\d.]+) to (-?[\d.]+) in steps of ([\d.]+):$")
cz_lo, cz_hi, cz_step = map(float, m.groups())
n_cz = round((cz_hi - cz_lo) / cz_step) + 1
curves = {}
for k in ("sigmoid", "tanh", "relu"):
    curves[k] = nums(raw_json(find(3, r"^  " + k + r"\s+(\[.*\])$").group(1)))
    assert len(curves[k]) == n_cz
    for i, v in enumerate(curves[k]):
        assert close(fns[k](cz_lo + i * cz_step), v, 0.0006), (k, i, v)
curve_z = [round(cz_lo + i * cz_step, 4) + 0.0 for i in range(n_cz)]
activations = {"z": zs, **{k: nums(v) for k, v in act_t.items()}, "texts": {k: v for k, v in act_t.items()}, "leakySlopeText": "0.01"}
slopes = {"z": zs, **{k: nums(v) for k, v in slope_t.items()}, "texts": slope_t,
          "maxText": {"sigmoid": "0.25", "tanh": "1"}, "tenSigmoid": {"exprText": ten_expr, "valueText": ten_t, "value": float(ten_t)}}

# ── §4 two rings ────────────────────────────────────────────────────────────────────────────────────────
m = find(4, r"^data: (\d+) made-up points \((.*)\), (\d+) training / (\d+) test; inner ring = class 1$")
r_n, r_recipe, r_train, r_test = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
m = find(4, r"^network: 2 inputs, (\d+) hidden layers of (\d+) neurons, 1 output; (\d+) weights and biases; (.*)$")
r_depth, r_width, r_params, r_how = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
assert r_params == 2 * r_width + r_width + (r_depth - 1) * (r_width * r_width + r_width) + r_width + 1
ring_acc = {}
for mm in find_all(4, r"^  (relu|identity)\s*: training accuracy ([\d.]+%), test accuracy ([\d.]+%)$"):
    ring_acc[mm.group(1)] = {"trainText": mm.group(2), "testText": mm.group(3), "test": pct(mm.group(3)) / 100}
assert set(ring_acc) == {"relu", "identity"}
m = find(4, r"^  the identity network, multiplied out: score = (-?[\d.]+) x x1 \+ (-?[\d.]+) x x2 \+ (-?[\d.]+), then the sigmoid$")
id_w1_t, id_w2_t, id_c_t = m.groups()
id_w1, id_w2, id_c = float(id_w1_t), float(id_w2_t), float(id_c_t)
id_diff_t = find(4, r"max difference from the 10-layer network's predict_proba on the test set: ([\d.e+-]+)$").group(1)
m = find(4, r"its boundary \(score = 0\) is the straight line x2 = (-?[\d.]+) x x1 \+ (-?[\d.]+): from \((-?[\d.]+), (-?[\d.]+)\) to \((-?[\d.]+), (-?[\d.]+)\)$")
ln_slope_t, ln_icpt_t, ax_t, ay_t, bx_t, by_t = m.groups()
assert close(-id_w1 / id_w2, float(ln_slope_t), 0.0015)
assert close(-id_c / id_w2, float(ln_icpt_t), 0.0015)
for xt, yt in ((ax_t, ay_t), (bx_t, by_t)):
    assert close(float(ln_slope_t) * float(xt) + float(ln_icpt_t), float(yt), 0.0012)
    assert close(-(id_w1 * float(xt) + id_c) / id_w2, float(yt), 0.002)
inner_share_t = find(4, r"it calls ([\d.]+%) of the test points 'inner ring'$").group(1)
ring_points = nums(raw_json(line_after(4, "all 1,000 points as")))
assert len(ring_points) == r_n
assert sum(p[3] for p in ring_points) == r_test
assert sum(p[2] for p in ring_points) == r_n // 2
assert sum(p[2] for p in ring_points if p[3]) == r_test // 2      # stratified
fields = {}
for act in ("relu", "identity"):
    mm = find(4, r"^decision field, " + act + r": P\(inner ring\) on a (\d+) x (\d+) grid, x1 and x2 from (-?[\d.]+) to (-?[\d.]+) in steps of ([\d.]+) \(rows: x2 from")
    fn, _, f_lo, f_hi, f_step = mm.groups()
    fn = int(fn)
    f_lo, f_hi, f_step = float(f_lo), float(f_hi), float(f_step)
    assert close(f_lo + (fn - 1) * f_step, f_hi, 1e-9)
    grid = nums(raw_json(line_after(4, f"decision field, {act}:")))
    assert len(grid) == fn and all(len(r) == fn for r in grid)
    fields[act] = grid
field_axis = {"lo": f_lo, "hi": f_hi, "step": f_step, "n": fn}
# the identity field is the sigmoid of the multiplied-out score (2-decimal grid, 4-decimal coefficients)
worst = 0.0
for iy, row in enumerate(fields["identity"]):
    for ix, v in enumerate(row):
        x1, x2 = f_lo + ix * f_step, f_lo + iy * f_step
        worst = max(worst, abs(sigmoid(id_w1 * x1 + id_w2 * x2 + id_c) - v))
assert worst <= 0.0065, worst
info.append(f"§4 identity field vs sigmoid(score) from the printed coefficients: worst {worst:.4f}")
# the ReLU field vs the test points: nearest grid cell's P on the right side of 0.5
def field_at(grid, x1, x2):
    ix = min(fn - 1, max(0, round((x1 - f_lo) / f_step)))
    iy = min(fn - 1, max(0, round((x2 - f_lo) / f_step)))
    return grid[iy][ix]


agree = sum(int((field_at(fields["relu"], p[0], p[1]) > 0.5) == (p[2] == 1)) for p in ring_points if p[3])
info.append(f"§4 ReLU field, nearest grid cell vs the true class: {agree} of {r_test} test points agree (the model itself: {ring_acc['relu']['testText']})")
traces = []
lines4 = sec[4]
for i, line in enumerate(lines4):
    mm = re.match(r"^test point (\d+)'s forward pass through the ReLU network: input \[(-?[\d.]+), (-?[\d.]+)\], class (\d)$", line)
    if not mm:
        continue
    k, xa, xb, cls = int(mm.group(1)), mm.group(2), mm.group(3), int(mm.group(4))
    layers, layer_texts, zeros = [], [], []
    for j in range(r_depth):
        lm = re.match(r"^  layer\s+(\d+): (\[.*\])  \((\d+) of (\d+) zero\)$", lines4[i + 1 + j])
        assert lm and int(lm.group(1)) == j + 1, lines4[i + 1 + j]
        vals_t = raw_json(lm.group(2))
        vals = nums(vals_t)
        assert len(vals) == r_width == int(lm.group(4))
        assert sum(1 for v in vals if v == 0) == int(lm.group(3))
        layers.append(vals)
        layer_texts.append(vals_t)
        zeros.append(int(lm.group(3)))
    om = re.match(r"^  output  : score (-?[\d.]+), P\(inner ring\) ([\d.]+)  \(check, predict_proba: ([\d.]+)\)$", lines4[i + 1 + r_depth])
    assert om, lines4[i + 1 + r_depth]
    sc_t, p_t, chk_t = om.groups()
    assert p_t == chk_t and close(sigmoid(float(sc_t)), float(p_t), 0.00006)
    # find the point among the 1,000 (a test point, same printed coordinates)
    idx = [n for n, p in enumerate(ring_points) if p[3] == 1 and close(p[0], float(xa), 1e-9) and close(p[1], float(xb), 1e-9)]
    assert len(idx) == 1 and ring_points[idx[0]][2] == cls, (k, idx)
    traces.append({
        "testIndex": k, "index": idx[0], "input": [float(xa), float(xb)], "inputTexts": [xa, xb], "cls": cls,
        "layers": layers, "layerTexts": layer_texts, "zeros": zeros,
        "score": float(sc_t), "scoreText": sc_t, "p": float(p_t), "pText": p_t,
    })
assert [t["testIndex"] for t in traces] == [0, 4]
rings = {
    "points": r_n, "train": r_train, "test": r_test, "recipeText": r_recipe,
    "depth": r_depth, "width": r_width, "params": r_params, "trainingText": r_how,
    "accuracy": ring_acc, "innerShareText": inner_share_t,
}
identity_collapse = {
    "w": [id_w1, id_w2], "wTexts": [id_w1_t, id_w2_t], "bias": id_c, "biasText": id_c_t,
    "maxDiffText": id_diff_t,
    "line": {"slopeText": ln_slope_t, "interceptText": ln_icpt_t,
             "from": [float(ax_t), float(ay_t)], "to": [float(bx_t), float(by_t)],
             "fromText": f"({ax_t}, {ay_t})", "toText": f"({bx_t}, {by_t})"},
}

# ── §5 the 100-layer collapse ───────────────────────────────────────────────────────────────────────────
m = find(5, r"^layers: (\d+) \((\d+) inputs, (\d+) hidden layers of (\d+), (\d+) output\); weights and biases: ([\d,]+)$")
c_layers, c_in, c_hidden, c_width, c_out, c_params_t = m.groups()
c_layers, c_in, c_hidden, c_width, c_out = map(int, (c_layers, c_in, c_hidden, c_width, c_out))
c_params = int(c_params_t.replace(",", ""))
sizes = [c_in] + [c_width] * c_hidden + [c_out]
assert len(sizes) - 1 == c_layers
assert c_params == sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(c_layers))
m = find(5, r"^multiplied out: one layer with weights \[(-?[\d.]+), (-?[\d.]+)\] and bias (-?[\d.]+)$")
cw1_t, cw2_t, cb_t = m.groups()
deep_t = raw_json(find(5, r"^5 test points through all 100 layers: (\[.*\])$").group(1))
one_t = raw_json(find(5, r"^the same 5 points through the single layer: (\[.*\])$").group(1))
c_diff_t = find(5, r"^largest difference: ([\d.e+-]+)$").group(1)
assert deep_t == one_t and len(deep_t) == 5
# the 5 points are the rings' first 5 test points: test points 0 and 4 are printed in §4, so check those two
for tr in traces:
    k = tr["testIndex"]
    y_one = float(cw1_t) * tr["input"][0] + float(cw2_t) * tr["input"][1] + float(cb_t)
    assert close(y_one, float(one_t[k]), 3e-6), (k, y_one, one_t[k])
collapse100 = {
    "layers": c_layers, "hidden": c_hidden, "width": c_width, "sizes": [c_in, c_width, c_out],
    "params": c_params, "paramsText": c_params_t,
    "w": [float(cw1_t), float(cw2_t)], "wTexts": [cw1_t, cw2_t], "bias": float(cb_t), "biasText": cb_t,
    "deep": nums(deep_t), "deepTexts": deep_t, "one": nums(one_t), "oneTexts": one_t, "maxDiffText": c_diff_t,
}

# ── §6 sigmoid vs tanh vs ReLU by depth ─────────────────────────────────────────────────────────────────
depth_runs = []
for mm in find_all(6, r"^\s+(\d+) hidden layers: test accuracy  sigmoid ([\d.]+%) \| tanh ([\d.]+%) \| relu ([\d.]+%)$"):
    d, s_, t_, r_ = mm.groups()
    depth_runs.append({"depth": int(d), "texts": {"sigmoid": s_, "tanh": t_, "relu": r_},
                       "sigmoid": pct(s_) / 100, "tanh": pct(t_) / 100, "relu": pct(r_) / 100})
assert [r["depth"] for r in depth_runs] == [1, 2, 3, 5, 10]
assert depth_runs[-1]["texts"]["relu"] == ring_acc["relu"]["testText"]       # the same 10-layer ReLU network as §4
loss = {}
for k in ("sigmoid", "tanh", "relu"):
    loss[k] = nums(raw_json(find(6, r"^  " + k + r"\s+(\[.*\])$").group(1)))
    assert len(loss[k]) == 21
loss_passes = [1] + list(range(100, 2001, 100))

# ── §7 dead ReLUs ───────────────────────────────────────────────────────────────────────────────────────
m = find(7, r"^the working ten-layer ReLU network \(learning rate ([\d.]+)\): dead per layer (\[.*\]), total (\d+) of (\d+); test accuracy ([\d.]+%)$")
ok_lr, ok_per, ok_total, ok_of, ok_acc = m.group(1), json.loads(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
ok_which = json.loads(find(7, r"^  which ones \(layer by layer, neurons numbered 1-8\): (\[.*\])$").group(1))
m = find(7, r"^the same network and start, learning rate ([\d.]+): dead per layer (\[.*\]), total (\d+) of (\d+); test accuracy ([\d.]+%)$")
hot_lr, hot_per, hot_total, hot_of, hot_acc = m.group(1), json.loads(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
hot_which = json.loads(find(7, r"^  which ones: (\[.*\])$").group(1))
m = find(7, r"^  whole layers dead: (\[.*\]); its answer for every test point: P\(inner ring\) between ([\d.]+) and ([\d.]+)$")
hot_whole, hot_pmin, hot_pmax = json.loads(m.group(1)), m.group(2), m.group(3)
for per, total, of, which in ((ok_per, ok_total, ok_of, ok_which), (hot_per, hot_total, hot_of, hot_which)):
    assert of == r_depth * r_width and len(per) == len(which) == r_depth
    assert [len(w) for w in which] == per and sum(per) == total
    assert all(1 <= u <= r_width for w in which for u in w)
assert hot_whole == [i + 1 for i, w in enumerate(hot_which) if len(w) == r_width]
assert ok_acc == ring_acc["relu"]["testText"]
m = find(7, r"^one dead neuron \(working network, layer (\d+), neuron (\d+)\): its weighted sum \+ bias over the (\d+) training points runs from (-?[\d.]+) to (-?[\d.]+), never above 0;")
one_layer, one_neuron, one_n, one_min_t, one_max_t = m.groups()
one_layer, one_neuron, one_n = int(one_layer), int(one_neuron), int(one_n)
assert one_n == r_train and one_neuron in ok_which[one_layer - 1] and float(one_max_t) < 0
m = find(7, r"^  its weighted sums, binned from (-?[\d.]+) to (-?[\d.]+) in steps of ([\d.]+): (\[.*\])$")
h_lo, h_hi, h_step, h_counts = float(m.group(1)), float(m.group(2)), float(m.group(3)), json.loads(m.group(4))
assert sum(h_counts) == one_n and len(h_counts) == round((h_hi - h_lo) / h_step)
nz = [i for i, c in enumerate(h_counts) if c]
assert close(h_lo + nz[0] * h_step, float(one_min_t), h_step) and float(one_min_t) >= h_lo + nz[0] * h_step - 1e-9
assert float(one_max_t) <= h_lo + (nz[-1] + 1) * h_step + 1e-9 and float(one_max_t) >= h_lo + nz[-1] * h_step - 1e-9
# dead on every training point → also 0 in the two printed test traces?
for tr in traces:
    for li, dead in enumerate(ok_which):
        for u in dead:
            if tr["layers"][li][u - 1] != 0:
                warnings.append(f"§7 dead neuron layer {li + 1} #{u} is {tr['layers'][li][u - 1]} for test point {tr['testIndex']}")
dead = {
    "working": {"lrText": ok_lr, "perLayer": ok_per, "total": ok_total, "of": ok_of, "testText": ok_acc, "which": ok_which},
    "hot": {"lrText": hot_lr, "perLayer": hot_per, "total": hot_total, "of": hot_of, "testText": hot_acc, "which": hot_which,
            "wholeLayers": hot_whole, "pText": hot_pmin, "pMaxText": hot_pmax},
    "one": {"layer": one_layer, "neuron": one_neuron, "points": one_n, "min": float(one_min_t), "minText": one_min_t,
            "max": float(one_max_t), "maxText": one_max_t, "hist": {"lo": h_lo, "hi": h_hi, "step": h_step, "counts": h_counts}},
}

# ── §8 universal approximation ──────────────────────────────────────────────────────────────────────────
m = find(8, r"^target: (y = sin\(2x\) \+ 0.3x), (\d+) points from x = (-?\d+) to (-?\d+) \(made-up data\)$")
formula, h_n, hx_lo, hx_hi = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
hx = [round(hx_lo + i * (hx_hi - hx_lo) / (h_n - 1), 6) + 0.0 for i in range(h_n)]
target = nums(raw_json(find(8, r"^  target curve: (\[.*\])$").group(1)))
assert len(target) == h_n
for x, y in zip(hx, target):
    assert close(math.sin(2 * x) + 0.3 * x, y, 0.0006), (x, y)
fits = []
lines8 = sec[8]
for i, line in enumerate(lines8):
    mm = re.match(r"^(\d+) hidden ReLU neurons, 5 random starts: error \(root mean square\) per start (\[.*\]); best ([\d.]+)$", line)
    if not mm:
        continue
    k, errs_t, best_t = int(mm.group(1)), raw_json(mm.group(2)), mm.group(3)
    hm = re.match(r"^  best fit's hinges inside -3\.\.3: (\d+) at (\[.*\])$", lines8[i + 1])
    cm = re.match(r"^  best fit curve: (\[.*\])$", lines8[i + 2])
    assert hm and cm
    hinges = nums(raw_json(hm.group(2)))
    curve = nums(raw_json(cm.group(1)))
    assert len(hinges) == int(hm.group(1)) and len(curve) == h_n and len(errs_t) == 5
    assert close(min(nums(errs_t)), float(best_t), 0.0005)
    rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(curve, target)) / h_n)
    assert close(rms, float(best_t), 0.0015), (k, rms, best_t)
    assert hinges == sorted(hinges) and all(hx_lo < h < hx_hi for h in hinges)
    errs = nums(errs_t)
    fits.append({
        "neurons": k, "errors": errs, "errorTexts": errs_t, "best": float(best_t), "bestText": best_t,
        "bestStart": errs.index(min(errs)),
        "hinges": hinges, "hingeTexts": raw_json(hm.group(2)), "curve": curve,
    })
assert [f["neurons"] for f in fits] == [1, 3, 10, 50]

# ── §9 the digits network ───────────────────────────────────────────────────────────────────────────────
m = find(9, r"^training images (\d+), test images (\d+)$")
d_train, d_test = int(m.group(1)), int(m.group(2))
m = find(9, r"^network 64 -> 16 \(ReLU\) -> 10 \((\w+) output\): ([\d,]+) weights and biases \((64 x 16 \+ 16 = ([\d,]+)); (16 x 10 \+ 10 = (\d+))\); (\d+) passes$")
d_out_act, d_params_t, d_l1_t, d_l1_n, d_l2_t, d_l2_n, d_passes = m.groups()
assert int(d_l1_n.replace(",", "")) == 64 * 16 + 16 and int(d_l2_n) == 16 * 10 + 10
assert int(d_params_t.replace(",", "")) == int(d_l1_n.replace(",", "")) + int(d_l2_n)
m = find(9, r"^test accuracy: network ([\d.]+%), logistic regression ([\d.]+%)$")
d_acc_net, d_acc_lr = m.groups()
d_never = find(9, r"^hidden neurons that never fire on any training image: (\d+) of 16$").group(1)
m = find(9, r"^the first test image \(true label (\d)\), 8 x 8 ink 0-16: (\[\[.*\]\])$")
d_label, d_img = int(m.group(1)), json.loads(m.group(2))
assert len(d_img) == 8 and all(len(r) == 8 and all(0 <= v <= 16 for v in r) for r in d_img)
m = find(9, r"^  hidden layer after ReLU: (\[.*\])  \((\d+) of 16 are zero for this image\)$")
d_hidden_t, d_hzero = raw_json(m.group(1)), int(m.group(2))
d_hidden = nums(d_hidden_t)
assert len(d_hidden) == 16 and sum(1 for v in d_hidden if v == 0) == d_hzero and min(d_hidden) >= 0
d_scores_t = raw_json(find(9, r"^  output scores: (\[.*\])$").group(1))
d_probs_t = raw_json(find(9, r"^  softmax probabilities: (\[.*\])$").group(1))
d_scores, d_probs = nums(d_scores_t), nums(d_probs_t)
mx = max(d_scores)
ex = [math.exp(s - mx) for s in d_scores]
sm = [e / sum(ex) for e in ex]
assert all(close(a, b, 0.00006) for a, b in zip(sm, d_probs)), (sm, d_probs)
m = find(9, r"^  prediction: (\d) with ([\d.]+%); by hand = predict_proba: (True|False)$")
d_pred, d_pred_pct, d_pred_eq = int(m.group(1)), m.group(2), m.group(3) == "True"
assert d_pred == d_label == d_scores.index(mx) and d_pred_eq
order = sorted(range(10), key=lambda i: -d_scores[i])
top_hidden = sorted(range(16), key=lambda i: -d_hidden[i])[:4]
digits_net = {
    "layers": [64, 16, 10], "train": d_train, "test": d_test, "outputActivation": d_out_act,
    "params": int(d_params_t.replace(",", "")), "paramsText": d_params_t,
    "layer1": {"params": int(d_l1_n.replace(",", "")), "paramsText": d_l1_n, "sumText": d_l1_t},
    "layer2": {"params": int(d_l2_n), "paramsText": d_l2_n, "sumText": d_l2_t},
    "passes": int(d_passes), "accuracy": {"networkText": d_acc_net, "logregText": d_acc_lr},
    "neverFire": int(d_never),
    "label": d_label, "pixels": d_img,
    "hidden": d_hidden, "hiddenTexts": d_hidden_t, "hiddenZeros": d_hzero, "hiddenTop": top_hidden,
    "scores": d_scores, "scoreTexts": d_scores_t, "scoreOrder": order,
    "probs": d_probs, "probTexts": [f"{p:.4f}" for p in d_probs], "prediction": d_pred, "predictionPctText": d_pred_pct,
}

# ── §10 the real weights behind the diagrams ────────────────────────────────────────────────────────────
def matmul_vec(x, W):
    """Row vector x (len n) times matrix W (n x m)."""
    return [sum(x[i] * W[i][j] for i in range(len(x))) for j in range(len(W[0]))]


def shape(M):
    return (len(M), len(M[0])) if M and isinstance(M[0], list) else (len(M),)


# digits network
dW1 = nums(raw_json(find(10, r"^  W1 \(64 x 16\): (\[\[.*\]\])$").group(1)))
db1 = nums(raw_json(find(10, r"^  b1 \(16\): (\[.*\])$").group(1)))
dW2 = nums(raw_json(find(10, r"^  W2 \(16 x 10\): (\[\[.*\]\])$").group(1)))
db2 = nums(raw_json(find(10, r"^  b2 \(10\): (\[.*\])$").group(1)))
assert shape(dW1) == (64, 16) and all(len(r) == 16 for r in dW1) and len(db1) == 16
assert shape(dW2) == (16, 10) and all(len(r) == 10 for r in dW2) and len(db2) == 10
assert 64 * 16 + 16 + 16 * 10 + 10 == digits_net["params"]
m = find(10, r"^  with these rounded weights: test accuracy ([\d.]+%); the first test image is predicted (\d)$")
d_rounded_acc_t, d_rounded_pred = m.group(1), int(m.group(2))
d_first_idx = int(find(10, r"^  the first test image is image (\d+) of load_digits \(dataset order\)$").group(1))
d_test_imgs = json.loads(line_after(10, "the 450 test images in test order"))
d_test_labels = find(10, r"^  their true labels, one character each: (\d+)$").group(1)
assert len(d_test_imgs) == len(d_test_labels) == d_test and all(len(s) == 64 for s in d_test_imgs)
INK = "0123456789abcdefg"
dec = [[INK.index(ch) for ch in s] for s in d_test_imgs]
# the first one is §9's image, a 2
assert [dec[0][r * 8:(r + 1) * 8] for r in range(8)] == d_img and int(d_test_labels[0]) == d_label


def digit_forward(px):
    h = [relu(v) for v in [a + b for a, b in zip(matmul_vec([p / 16 for p in px], dW1), db1)]]
    s = [a + b for a, b in zip(matmul_vec(h, dW2), db2)]
    return h, s


right = 0
for px, lab in zip(dec, d_test_labels):
    _, s = digit_forward(px)
    right += int(s.index(max(s)) == int(lab))
acc_txt = f"{right / d_test:.1%}"
assert acc_txt == d_acc_net == d_rounded_acc_t, (acc_txt, d_acc_net, d_rounded_acc_t)
h0, s0 = digit_forward(dec[0])
assert [v == 0 for v in h0] == [v == 0 for v in d_hidden], "zero pattern of the hidden layer"
h_err = max(abs(a - b) for a, b in zip(h0, d_hidden))
s_err = max(abs(a - b) for a, b in zip(s0, d_scores))
assert h_err <= 0.01 and s_err <= 0.05 and s0.index(max(s0)) == d_pred == d_rounded_pred, (h_err, s_err)
info.append(f"§10 digits: test accuracy from the printed weights and images {acc_txt} (= §9); first image hidden max diff {h_err:.4f}, scores {s_err:.4f}")
digits_net["testIndex"] = 0
digits_net["datasetIndex"] = d_first_idx
digits_weights = {"W": [dW1, dW2], "b": [db1, db2]}

# ring networks
ring_w = {}
lines10 = sec[10]
keys = {"ReLU, learning rate 0.001": "relu", "ReLU, learning rate 0.1": "hot", "identity": "identity"}
ring_checks = {}
for i, line in enumerate(lines10):
    mm = re.match(r"^ring network, (ReLU, learning rate [\d.]+|identity) \(.*\), 4 decimals, weight layer by weight layer", line)
    if not mm:
        continue
    key = keys[mm.group(1)]
    Ws, bs = [], []
    for j in range(r_depth + 1):
        lm = re.match(r"^  layer\s+(\d+): W (\[\[.*\]\]), b (\[.*\])$", lines10[i + 1 + j])
        assert lm and int(lm.group(1)) == j + 1, lines10[i + 1 + j][:60]
        Ws.append(nums(raw_json(lm.group(2))))
        bs.append(nums(raw_json(lm.group(3))))
    sizes_r = [2] + [r_width] * r_depth + [1]
    assert [shape(W) for W in Ws] == [(sizes_r[k], sizes_r[k + 1]) for k in range(r_depth + 1)]
    assert [len(b) for b in bs] == sizes_r[1:]
    assert sum(len(W) * len(W[0]) + len(b) for W, b in zip(Ws, bs)) == r_params
    ring_w[key] = {"W": Ws, "b": bs}
    ring_checks[key] = lines10[i + 2 + r_depth]
assert set(ring_w) == {"relu", "hot", "identity"}


def ring_forward(key, x, act):
    """Hidden layers (after the activation) and the output probability for one point."""
    a, hs = list(x), []
    W, b = ring_w[key]["W"], ring_w[key]["b"]
    for k in range(r_depth):
        a = [act(v + c) for v, c in zip(matmul_vec(a, W[k]), b[k])]
        hs.append(a)
    z = matmul_vec(a, W[-1])[0] + b[-1][0]
    return hs, z, sigmoid(z)


ident = lambda v: v
train_pts = [p for p in ring_points if not p[3]]
test_pts = [p for p in ring_points if p[3]]
for key, act, which_ok in (("relu", relu, dead["working"]["which"]), ("hot", relu, dead["hot"]["which"]), ("identity", ident, None)):
    ps = [ring_forward(key, p[:2], act)[2] for p in test_pts]
    acc = sum(int((pp > 0.5) == (p[2] == 1)) for pp, p in zip(ps, test_pts)) / len(test_pts)
    want = {"relu": ring_acc["relu"]["testText"], "hot": dead["hot"]["testText"], "identity": ring_acc["identity"]["testText"]}[key]
    assert f"{acc:.1%}" == want, (key, acc, want)
    assert f"test accuracy {acc:.1%}" in ring_checks[key]
    if which_ok is not None:
        mx = [[0.0] * r_width for _ in range(r_depth)]
        for p in train_pts:
            hs, _, _ = ring_forward(key, p[:2], act)
            for k in range(r_depth):
                for u in range(r_width):
                    mx[k][u] = max(mx[k][u], hs[k][u])
        which = [[u + 1 for u in range(r_width) if mx[k][u] <= 0] for k in range(r_depth)]
        assert which == which_ok, (key, which, which_ok)
        assert f"dead per layer {[len(w) for w in which]}" in ring_checks[key]
    if key == "hot":
        assert all(abs(pp - float(dead["hot"]["pText"])) <= 0.0002 for pp in ps), (min(ps), max(ps))
    if key == "identity":
        W, b = ring_w[key]["W"], ring_w[key]["b"]
        M = [row[:] for row in W[0]]
        c = b[0][:]
        for k in range(1, r_depth + 1):
            M = [matmul_vec(row, W[k]) for row in M]
            c = [a + bb for a, bb in zip(matmul_vec(c, W[k]), b[k])]
        assert close(M[0][0], id_w1, 0.0002) and close(M[1][0], id_w2, 0.0002) and close(c[0], id_c, 0.0002), (M, c)
        info.append(f"§10 identity net multiplied out from the printed weights: {M[0][0]:.4f}, {M[1][0]:.4f}, {c[0]:.4f} (§4: {id_w1_t}, {id_w2_t}, {id_c_t})")
    info.append(f"§10 ring {key}: test accuracy from the printed weights and points {acc:.1%} (= {want})" + (", dead neurons identical to §7" if which_ok else ""))
# the two printed traces through the ReLU network
worst = 0.0
for tr in traces:
    hs, z, pp = ring_forward("relu", tr["input"], relu)
    for k in range(r_depth):
        for u in range(r_width):
            worst = max(worst, abs(hs[k][u] - tr["layers"][k][u]))
            assert (hs[k][u] == 0) == (tr["layers"][k][u] == 0) or abs(hs[k][u] - tr["layers"][k][u]) < 0.002, (tr["testIndex"], k, u)
    assert close(z, tr["score"], 0.03) and close(pp, tr["p"], 0.0006), (z, tr["score"])
assert worst <= 0.01, worst
info.append(f"§10 ring traces (test points 0 and 4) recomputed from the printed weights: max layer diff {worst:.4f}")
# the ReLU field from the printed weights vs §4's printed field
fworst = 0.0
for iy in range(fn):
    for ix in range(fn):
        _, _, pp = ring_forward("relu", [f_lo + ix * f_step, f_lo + iy * f_step], relu)
        fworst = max(fworst, abs(pp - fields["relu"][iy][ix]))
assert fworst <= 0.02, fworst
info.append(f"§10 ReLU decision field recomputed from the printed weights: max diff {fworst:.4f} from §4's 2-decimal grid")

# ── hands-on ────────────────────────────────────────────────────────────────────────────────────────────
out_lines = [l for l in out_txt.split("\n")]
while out_lines and out_lines[-1] == "":
    out_lines.pop()
fw_rows = []
for l in out_lines[:4]:
    mm = re.match(r"^input \[(\d) (\d)\]   sums \[\s*(-?\d+)\s+(-?\d+)\]   hidden \[(\d+) (\d+)\]   output (-?\d+)$", l)
    assert mm, l
    g = list(map(int, mm.groups()))
    fw_rows.append({"input": g[0:2], "sums": g[2:4], "hidden": g[4:6], "output": g[6]})
assert fw_rows == xor_rows, "output_forward.txt disagrees with §2"
assert out_lines[4] == "XOR solved: True"
mm = re.match(r"^without ReLU: \[(-?\d+) (-?\d+) (-?\d+) (-?\d+)\]$", out_lines[5])
no_relu = list(map(int, mm.groups()))
assert no_relu == [r["sums"][0] * W2[0] + r["sums"][1] * W2[1] + b2 for r in xor_rows]
mm = re.match(r"^one neuron with weights \[(-?\d+) (-?\d+)\] and bias (-?\d+) gives \[(-?\d+) (-?\d+) (-?\d+) (-?\d+)\]$", out_lines[6])
g = list(map(int, mm.groups()))
one_w, one_b, one_out = g[0:2], g[2], g[3:7]
assert one_w == [W1[0][0] * W2[0] + W1[0][1] * W2[1], W1[1][0] * W2[0] + W1[1][1] * W2[1]]
assert one_b == b1[0] * W2[0] + b1[1] * W2[1] + b2 and one_out == no_relu
assert len(out_lines) == 7

src_lines = hands_py.split("\n")
while src_lines and src_lines[-1] == "":
    src_lines.pop()


def code_lines(lines):
    """The script's code as shown on screen: the header comment block and blank lines dropped, the rest verbatim."""
    i = 0
    while i < len(lines) and (lines[i].startswith("#") or lines[i].strip() == ""):
        i += 1
    return [l for l in lines[i:] if l.strip() != ""]


hands_code = code_lines(src_lines)
hands_bare = [re.sub(r"\s+# .*$", "", l) for l in hands_code]
# the hand-set weights in the script are §2's
assert "W1 = np.array([[1, 1], [1, 1]])" in hands_py and "b1 = np.array([0, -1])" in hands_py
assert "W2 = np.array([1, -2])" in hands_py and "b2 = 0" in hands_py
forward = {
    "rows": fw_rows, "solved": True, "noRelu": no_relu, "collapsed": {"w": one_w, "b": one_b, "out": one_out},
}

# ── write the TypeScript ────────────────────────────────────────────────────────────────────────────────
emit("// Real outputs used on screen in AI09, generated from")
emit("// series/02-artificial-intelligence/ai09-neurons-and-neural-networks/code/{visual_data,output_forward}.txt and")
emit("// xor_forward_pass.py by the AI09 kit's converter (code/make_neuron_data.py <code dir> <this file>), which parses the .txt")
emit("// outputs and re-checks them against each other. GENERATED: never edit a number by hand; re-run the Python scripts, then")
emit("// the converter.")
emit("// Data: AI04's SMS Spam Collection (§0; UCI, CC BY 4.0) and the handwritten digits bundled with scikit-learn (§9; UCI, CC BY")
emit("// 4.0). Made-up data (stated seeds): the four XOR inputs, the two rings (make_circles), the wiggly curve and the 100 random")
emit("// layers. `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-'; show them with `minus()` from")
emit("// aiNeurons.tsx, which swaps in U+2212). `pctText` fields marked DERIVED are formatted here from printed probabilities.")
emit()
emit("/** Rows of numbers as printed (a grid's rows run from the lowest x2 up). */")
emit("export type Grid = number[][];")
emit("/** A class: 1 = rose (spam, XOR's 1s, the inner ring), 0 = green. */")
emit("export type Cls = 0 | 1;")
emit("/** One perceptron pass (§1): mistakes during it, and the weights, bias and score after it. */")
emit("export type PerceptronPass = {pass: number; mistakes: number; w: [number, number]; b: number; right: number};")
emit("/** One row of the hand-set XOR network (§2 = output_forward.txt): hidden sums, hidden after ReLU, output. */")
emit("export type XorRow = {input: [number, number]; sums: [number, number]; hidden: [number, number]; output: number};")
emit("/** A test point's forward pass through the 10-layer ReLU ring network (§4). `index` = its row in RING_POINTS. */")
emit("export type RingTrace = {")
emit("\ttestIndex: number;")
emit("\tindex: number;")
emit("\tinput: [number, number];")
emit("\tinputTexts: [string, string];")
emit("\tcls: Cls;")
emit("\t/** The 10 hidden layers after ReLU (8 values each), and as printed. */")
emit("\tlayers: number[][];")
emit("\tlayerTexts: string[][];")
emit("\t/** Zeros per hidden layer (as printed). */")
emit("\tzeros: number[];")
emit("\tscore: number;")
emit("\tscoreText: string;")
emit("\tp: number;")
emit("\tpText: string;")
emit("};")
emit("/** One hinge fit (§8): the 5 starts' errors, the best start's hinges inside −3..3 and its 121-point curve. */")
emit("export type HingeFitData = {")
emit("\tneurons: number;")
emit("\terrors: number[];")
emit("\terrorTexts: string[];")
emit("\tbest: number;")
emit("\tbestText: string;")
emit("\t/** Which start (0–4) gave the best fit. */")
emit("\tbestStart: number;")
emit("\thinges: number[];")
emit("\thingeTexts: string[];")
emit("\tcurve: number[];")
emit("};")
emit()

head("§0 one neuron = logistic regression (AI04's spam filter on two clues)")
emit("/** §0: AI04's two-clue model as one neuron: weights [digits, length], bias, how many messages it flags with and without the")
emit(" * bias, and where its 50% line sits for a 0-character message (−bias / w_digits). */")
emit("export const SPAM_NEURON = " + ts(spam) + " as const;")
emit("/** §0: the two made-up messages through the real model: the weighted sum, the score (sum + bias), the sigmoid by hand and")
emit(" * predict_proba, and the same neuron with its bias deleted. `pctText` is DERIVED (2 decimals for the first, 1 for no-bias). */")
emit("export const SPAM_EXAMPLES = " + ts(examples) + " as const;")
emit()

head("§1 the perceptron rule")
emit("/** §1: Rosenblatt's rule, as printed (start at 0, the four inputs in order 00, 01, 10, 11). */")
emit("export const PERCEPTRON_RULE_TEXT = " + qs(rule_text) + ";")
emit("/** §1: every pass for AND, OR and XOR (re-run here: identical). `allRightAfter` = first pass with 4 of 4 (AND 5, OR 3,")
emit(" * XOR never); XOR ends every pass from pass 2 on w = [−1, 0], b = 1 (2 of 4 right, 4 mistakes per pass from pass 3). */")
emit("export const PERCEPTRON: Record<'AND' | 'OR' | 'XOR', {targets: Cls[]; passes: PerceptronPass[]; converged: boolean; allRightAfter: number | null}> = " + ts(perceptron) + ";")
emit()

head("§2 XOR")
emit("/** §2: the four possible inputs (00, 01, 10, 11) and XOR's answers. */")
emit("export const XOR_INPUTS: [number, number][] = " + ts(X4) + ";")
emit("export const XOR_TARGETS: Cls[] = " + ts(xor_targets) + ";")
emit("/** §2: the brute-force line search (1,000 directions × 1,000 offsets): best 3 of 4, none get 4 of 4. */")
emit("export const XOR_SEARCH = " + ts({"lines": n_lines, "linesText": lines_t, "directionsText": dirs_t, "offsetsText": offs_t,
                                     "best": best_lines, "bestPctText": best_pct, "perfect": perfect_lines}) + " as const;")
emit("/** §2: logistic regression (one sigmoid neuron) on XOR: 0.5 for every input. */")
emit("export const XOR_LOGREG = " + ts({"probs": nums(lr_probs_t), "probTexts": lr_probs_t, "w": nums(lr_w_t), "wTexts": lr_w_t,
                                     "bias": float(lr_b_t), "biasText": lr_b_t}) + " as const;")
emit("/** §2: the hand-set two-layer network (= xor_forward_pass.py). W1[i][j] = input i → hidden j (scikit-learn's coefs_ layout,")
emit(" * what NetworkDiagram `weights` takes); every row re-computed here. `band`: output ≥ 0.5 where band[0] ≤ x1 + x2 ≤ band[1]; in")
emit(" * the hidden space the 0.5 line is h1 − 2·h2 = 0.5 (output 1 on the (1, 0) side). */")
emit("export const XOR_NET = " + ts({
    "W1": W1, "b1": b1, "W2": [[w] for w in W2], "b2": [b2],
    "rows": xor_rows, "hiddenLineText": hidden_line_t, "hiddenRoles": list(roles), "band": band,
}) + " as const;")
emit("/** §2: the network's output over x1, x2 from −0.5 to 1.5 in steps of 0.1 (21 × 21; values[iy][ix], x2 = lo + iy·step).")
emit(" * Checked: ≥ 0.5 exactly inside the band. */")
emit("export const XOR_GRID = " + ts({"lo": g_lo, "hi": g_hi, "step": g_step, "n": n_g}) + " as const;")
emit("export const XOR_GRID_VALUES: Grid = " + ts(xor_grid) + ";")
emit()

head("§3 activation functions")
emit("/** §3: values at z = −4, −2, −1, 0, 1, 2, 4 (numbers, and `texts` as printed). Leaky ReLU uses 0.01 × z for negative z. */")
emit("export const ACT_POINTS = " + ts(activations) + " as const;")
emit("/** §3: slopes at the same z. Sigmoid's largest is 0.25 (at 0), tanh's 1; ten best sigmoid slopes multiply to 9.54e-07. */")
emit("export const ACT_SLOPES = " + ts(slopes) + " as const;")
emit("/** §3: the curves for drawing, z from −6 to 6 in steps of 0.25 (49 points). */")
emit("export const ACT_CURVES = " + ts({"z": curve_z, **curves}) + ";")
emit()

head("§4 two rings: the ten-layer network with and without its activation")
emit("/** §4: the data, the network ([2, 8 × 10, 1], 681 weights and biases) and its accuracies with ReLU and with identity. */")
emit("export const RINGS = " + ts(rings) + " as const;")
emit("/** §4: the hidden layer sizes as a NetworkDiagram `layers` prop. */")
emit("export const RING_NET_LAYERS: number[] = " + ts([2] + [r_width] * r_depth + [1]) + ";")
emit("/** §4: all 1,000 points [x1, x2, class (1 = inner ring), test? (1 = one of the 300 test points)]. */")
emit("export const RING_POINTS: [number, number, Cls, 0 | 1][] = " + ts(ring_points) + ";")
emit("/** §4: the decision fields' grid: x1 and x2 from −1.5 to 1.5 in steps of 0.075 (41 × 41; rows from the lowest x2 up). */")
emit("export const FIELD_AXIS = " + ts(field_axis) + " as const;")
emit("/** §4: P(inner ring) on that grid, 2 decimals: the ReLU network (a closed loop) and the identity network (one straight line). */")
emit("export const RELU_FIELD: Grid = " + ts(fields["relu"]) + ";")
emit("export const IDENTITY_FIELD: Grid = " + ts(fields["identity"]) + ";")
emit("/** §4: the identity network multiplied out: score = w[0]·x1 + w[1]·x2 + bias, then the sigmoid (max difference from the")
emit(" * 10-layer network 1.1e-16); its boundary line from (−1.5, −0.330) to (1.5, 0.305); it calls 55.3% of test points inner. */")
emit("export const IDENTITY_COLLAPSE = " + ts(identity_collapse) + " as const;")
emit("/** §4: test point 0 (outer ring, P 0.0085) and test point 4 (inner ring, P 1.0000) through the ReLU network, layer by layer. */")
emit("export const RING_TRACES: RingTrace[] = " + ts(traces) + ";")
emit()

head("§5 the collapse: 100 random layers with no activation")
emit("/** §5: [2, 8 × 99, 1] with random weights (7,089 numbers), multiplied out into one layer (2 weights + 1 bias); the rings'")
emit(" * first 5 test points through both (identical to 15 decimals: largest difference 3.9e-16). Checked on test points 0 and 4. */")
emit("export const COLLAPSE_100 = " + ts(collapse100) + " as const;")
emit("/** §5: the 100 weight layers as a NetworkDiagram `layers` prop (101 columns: 2 inputs, 99 hidden, 1 output). */")
emit("export const COLLAPSE_LAYERS: number[] = " + ts(sizes) + ";")
emit()

head("§6 sigmoid vs tanh vs ReLU by depth (the rings, 8 per layer, 2,000 passes)")
emit("/** §6: test accuracy per depth and activation (fractions, and as printed). Depth 10 ReLU is §4's network. */")
emit("export const DEPTH_RUNS: {depth: number; texts: {sigmoid: string; tanh: string; relu: string}; sigmoid: number; tanh: number; relu: number}[] = " + ts(depth_runs) + ";")
emit("/** §6: ten hidden layers, training log loss at pass 1, 100, 200, …, 2,000 (21 values). */")
emit("export const LOSS_CURVES = " + ts({"passes": loss_passes, **loss}) + ";")
emit()

head("§7 dead ReLUs")
emit("/** §7: dead neurons (0 for every training point) in the working network (lr 0.001: 28 of 80, test 100.0%) and the same start at")
emit(" * lr 0.1 (63 of 80, layers 4, 8, 10 entirely dead, every test point 0.4985, test 50.0%). `which[l]` = hidden layer l + 1's dead")
emit(" * neurons, numbered 1–8 as printed (deadNodes() in aiNeurons.tsx turns them into NetworkDiagram [layer, node] pairs). `one` =")
emit(" * layer 3, neuron 8: its 700 weighted sums, all between −0.343 and −0.135, binned in steps of 0.05 from −0.4. */")
emit("export const DEAD_RELUS = " + ts(dead) + " as const;")
emit()

head("§8 universal approximation (one hidden layer of ReLUs on a made-up curve)")
emit("/** §8: the target y = sin(2x) + 0.3x at 121 points x = −3, −2.95, …, 3 (x DERIVED from the printed range). */")
emit("export const HINGE_TARGET = " + ts({"formulaText": formula, "x": hx, "y": target}) + ";")
emit("/** §8: the best of 5 starts for 1, 3, 10 and 50 neurons (error = root mean square, re-checked from the curves). */")
emit("export const HINGE_FITS: HingeFitData[] = [")
for f in fits:
    emit("\t" + ts(f, 1, 10**9) + ",")
emit("];")
emit()

head("§9 a real forward pass: 64 pixels → 16 hidden → 10 scores")
emit("/** §9: the digits network (AI08's 1,347 / 450 split), its first test image (a 2: ink 0–16, 8 rows of 8) and its forward")
emit(" * pass: hidden after ReLU (6 of 16 zero; `hiddenTop` = the 4 brightest), the 10 scores (`scoreOrder` high to low) and softmax")
emit(" * (re-checked from the scores; `probTexts` DERIVED, 4 decimals). Params 64 × 16 + 16 = 1,040 and 16 × 10 + 10 = 170.")
emit(f" * `testIndex` 0 = the first of the 450 test images; `datasetIndex` {d_first_idx} = its place in load_digits (§10; AI08's DIGIT_IMAGES order). */")
emit("export const DIGITS_NET = " + ts(digits_net) + ";")
emit()

head("§10 the real weights behind the diagrams (rounded as printed)")
emit("/** §10: a network's weights as printed (rounded). `W[l][i][j]` = weight layer l, neuron i → neuron j of the next layer (pass `W`")
emit(" * to NetworkDiagram `weights`); `b[l][j]` = the bias of neuron j in layer l + 1. */")
emit("export type NetWeights = {W: number[][][]; b: number[][]};")
emit("/** §10: the digits network (64 → 16 → 10), 3 decimals. Checked here: with these weights the 450 printed test images score")
emit(f" * {acc_txt} (= §9), and the first test image (DIGITS_NET.pixels, load_digits image {d_first_idx}) gives §9's hidden zeros and its scores. */")
emit("export const DIGITS_WEIGHTS: NetWeights = " + ts(digits_weights) + ";")
emit("/** §10: the ring networks ([2, 8 × 10, 1]), 4 decimals: `relu` = the working network (§4, §6, §7), `hot` = learning rate 0.1")
emit(" * (§7: 63 dead), `identity` = no activation (§4). Checked here on RING_POINTS: test accuracies 100.0% / 50.0% / 47.3%, §7's dead")
emit(" * neurons exactly, the hot net's 0.4985 on every test point, the identity net multiplied out to §4's line, both printed traces,")
emit(" * and §4's ReLU field. */")
emit("export const RING_WEIGHTS: Record<'relu' | 'hot' | 'identity', NetWeights> = {")
for k in ("relu", "hot", "identity"):
    emit(f"	{k}: " + ts(ring_w[k], 1) + ",")
emit("};")
emit()

head("hands-on (S15): xor_forward_pass.py and output_forward.txt")
emit("/** output_forward.txt, parsed (identical to §2's rows): without ReLU the outputs are [2, 1, 1, 0], and the two layers collapse into")
emit(" * one neuron with weights [−1, −1] and bias 2. */")
emit("export const FORWARD = " + ts(forward) + " as const;")
emit("/** code/output_forward.txt, verbatim. */")
emit("export const FORWARD_OUTPUT = [")
for l in out_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** code/xor_forward_pass.py, every line verbatim (header comment and blank lines included). */")
emit("export const FORWARD_SOURCE = [")
for l in src_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** The lines shown on screen: header comment and blank lines dropped, the rest verbatim. */")
emit("export const FORWARD_CODE = [")
for l in hands_code:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** FORWARD_CODE with the trailing `# …` comments removed (shorter lines for the Notebook; the code itself is verbatim). */")
emit("export const FORWARD_CODE_BARE = [")
for l in hands_bare:
    emit("\t" + qs(l) + ",")
emit("];")
emit()

OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
for s in info:
    print("INFO", s)
for w in warnings:
    print("WARNING", w)
