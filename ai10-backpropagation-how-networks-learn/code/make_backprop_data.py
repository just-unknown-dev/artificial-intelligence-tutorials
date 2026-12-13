# AI10: convert the episode's real outputs (code/*.txt) into remotion/src/episodes/ai10/backpropData.ts.
# Parses visual_data.txt (sections 0-8), output_backprop.txt and the hands-on script backprop_check.py. Plain Python (no
# numpy needed): it only reads the printed numbers and re-checks them against each other wherever a number appears twice
# (the one-neuron chain's arithmetic, its nudge ripple and gradient step, both loss-vs-w curves re-computed point by point,
# the XOR start's forward pass from its printed knobs, section 2's backward pass by hand, the four examples' gradients
# averaged into section 3's, section 3's update and its outputs after, section 4's checkpoints against the 201-point curve,
# section 1 and section 3, the dials at steps 0 and 5,000 against the knobs, the final network's outputs, hidden positions and
# 21 x 21 grid re-computed from its printed knobs, the plateau and the stuck-seed counts, section 5's ratios, section 6 against
# section 5, section 7's knob counts and extrapolation, section 8 against section 0, and the hands-on output against
# sections 0 and 8). Section 7's timings are copied, never re-measured: do NOT re-run visual_data.py (the narration was
# written against the saved timings).
#
#   python -I make_backprop_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# With the two script files it also lists (INFO) every decimal number the scripts quote that appears in none of the code
# outputs, so a stale number in the script shows up.

import json
import math
import re
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]

vd = (CODE / "visual_data.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
out_txt = (CODE / "output_backprop.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
hands_py = (CODE / "backprop_check.py").read_text(encoding="utf-8").replace("\r\n", "\n")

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
assert sorted(sec) == list(range(9)), sorted(sec)

NUM = r"-?\d+(?:\.\d+)?(?:e[-+]\d+)?"


def find(n, pattern, flags=0):
    """First regex match in section n (raises if missing)."""
    for line in sec[n]:
        m = re.search(pattern, line, flags)
        if m:
            return m
    raise ValueError(f"§{n}: no line matches {pattern!r}")


def find_all(n, pattern):
    return [m for m in (re.search(pattern, line) for line in sec[n]) if m]


def raw_json(s):
    """JSON with every number kept as its printed text."""
    return json.loads(s, parse_float=str, parse_int=str)


def num(t):
    """Printed number text → int or float (the value, not the text)."""
    t = t.replace(",", "")
    return int(t) if re.fullmatch(r"[-+]?\d+", t) else float(t)


def nums(v):
    if isinstance(v, list):
        return [nums(x) for x in v]
    return num(v)


def close(a, b, tol):
    return abs(a - b) <= tol + 1e-12


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def fixed(v, nd=4):
    """A 4-decimal display string (DERIVED from a printed, already-rounded value); exact zeros as '0'."""
    if v == 0:
        return "0"
    s = f"{v:.{nd}f}"
    return "0" if float(s) == 0 else s


def fixed_nested(v, nd=4):
    if isinstance(v, list):
        return [fixed_nested(x, nd) for x in v]
    return fixed(v, nd)


def log_loss(ps, ts_):
    return -sum(t * math.log(p) + (1 - t) * math.log(1 - p) for p, t in zip(ps, ts_)) / len(ps)


def xor_forward(W1, b1, W2, b2, x):
    zs = [x[0] * W1[0][j] + x[1] * W1[1][j] + b1[j] for j in range(2)]
    hs = [sigmoid(z) for z in zs]
    p = sigmoid(hs[0] * W2[0][0] + hs[1] * W2[1][0] + b2[0])
    return zs, hs, p


# ── TS writer helpers (as AI08's / AI09's converters) ─────────────────────────────────────────────────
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


# ── §0 one neuron as a computational graph ─────────────────────────────────────────────────────────────
m = find(0, rf"^inputs: x = ({NUM}), right answer y = (\d+); knobs: w = ({NUM}), b = ({NUM})$")
x_t, y_t, w_t, b_t = m.groups()
X, Y, Wn, Bn = float(x_t), int(y_t), float(w_t), float(b_t)
m = find(0, rf"^forward, node by node: w x x = ({NUM}); z = w x x \+ b = ({NUM}); p = sigmoid\(z\) = ({NUM}); loss = -log\(p\) = ({NUM})$")
wx_t, z_t, p_t, loss_t = m.groups()
assert close(Wn * X, float(wx_t), 5e-5) and close(Wn * X + Bn, float(z_t), 5e-5)
P0 = sigmoid(Wn * X + Bn)
assert close(P0, float(p_t), 5e-5) and close(-math.log(P0), float(loss_t), 5e-5)
s_lp_t = find(0, rf"^  loss per p \(slope of -log p\) = -1/p = ({NUM})$").group(1)
s_pz_t = find(0, rf"^  p per z \(slope of the sigmoid\) = p x \(1 - p\) = ({NUM})").group(1)
m = find(0, rf"^  z per w = x = ({NUM});  z per b = ({NUM})$")
s_zw_t, s_zb_t = m.groups()
assert close(-1 / P0, float(s_lp_t), 5e-5) and close(P0 * (1 - P0), float(s_pz_t), 5e-5)
assert close(float(s_zw_t), X, 0) and close(float(s_zb_t), 1, 0)
bw_p_t = find(0, rf"^  loss per p = ({NUM})$").group(1)
m = find(0, rf"^  loss per z = ({NUM}) x ({NUM}) = ({NUM})$")
assert m.group(1) == s_lp_t and m.group(2) == s_pz_t
bw_z_t = m.group(3)
m = find(0, rf"^  loss per w = ({NUM}) x ({NUM}) = ({NUM})$")
assert m.group(1) == bw_z_t and m.group(2) == s_zw_t
bw_w_t = m.group(3)
m = find(0, rf"^  loss per b = ({NUM}) x ({NUM}) = ({NUM})$")
assert m.group(1) == bw_z_t and m.group(2) == s_zb_t
bw_b_t = m.group(3)
assert bw_p_t == s_lp_t
assert close(float(s_lp_t) * float(s_pz_t), float(bw_z_t), 5e-5)
assert close(float(bw_z_t) * float(s_zw_t), float(bw_w_t), 5e-5) and close(float(bw_z_t) * float(s_zb_t), float(bw_b_t), 5e-5)
m = find(0, rf"^AI04's shortcut: loss per z = p - y = ({NUM}); loss per w = \(p - y\) x x = ({NUM})")
sc_z_t, sc_w_t = m.groups()
assert sc_z_t == bw_z_t and sc_w_t == bw_w_t and close(P0 - Y, float(sc_z_t), 5e-5)
m = find(0, rf"^PyTorch loss.backward\(\): w.grad = ({NUM}), b.grad = ({NUM})$")
pt_w_t, pt_b_t = m.groups()
assert pt_w_t == bw_w_t and pt_b_t == bw_b_t
m = find(0, rf"^nudge test, w \+ ({NUM}): \(loss\(w \+ h\) - loss\(w\)\) / h = ({NUM}); centered \(loss\(w \+ h\) - loss\(w - h\)\) / 2h = ({NUM})$")
h_t, nw_f_t, nw_c_t = m.groups()
m = find(0, rf"^nudge test, b \+ ({NUM}): ({NUM}); centered ({NUM})$")
assert m.group(1) == h_t
nb_f_t, nb_c_t = m.group(2), m.group(3)
H = float(h_t)


def nloss(w_, b_):
    return -math.log(sigmoid(w_ * X + b_))


assert close((nloss(Wn + H, Bn) - nloss(Wn, Bn)) / H, float(nw_f_t), 5e-7)
assert close((nloss(Wn + H, Bn) - nloss(Wn - H, Bn)) / (2 * H), float(nw_c_t), 5e-7)
assert close((nloss(Wn, Bn + H) - nloss(Wn, Bn)) / H, float(nb_f_t), 5e-7)
m = find(0, rf"^the chain, felt directly: nudge w by ({NUM}): z moves (\+{NUM}) \(x ({NUM})\), p moves (\+{NUM}) \(x ({NUM}) of z's move\), "
         rf"loss moves ({NUM}) \(x ({NUM}) of p's move\); in all, x ({NUM}) of w's nudge$")
dw_t, rz_t, rzk_t, rp_t, rpk_t, rl_t, rlk_t, rall_t = m.groups()
DW = float(dw_t)
z1 = (Wn + DW) * X + Bn
p1 = sigmoid(z1)
assert close(z1 - (Wn * X + Bn), float(rz_t), 5e-7)
assert close(p1 - P0, float(rp_t), 5e-9)
assert close(nloss(Wn + DW, Bn) - nloss(Wn, Bn), float(rl_t), 5e-8)
assert close(float(rl_t) / DW, float(rall_t), 2e-3)
m = find(0, rf"^one gradient-descent step \(AI03\), learning rate ({NUM}): w ({NUM}) - ({NUM}) x \(({NUM})\) = ({NUM}); "
         rf"b ({NUM}) - ({NUM}) x \(({NUM})\) = ({NUM}); loss ({NUM}) -> ({NUM}); p ({NUM}) -> ({NUM})$")
lr0_t, sw0, lr_a, gw_t, w1_t, sb0, lr_b, gb_t, b1_t, l_before_t, l_after_t, p_before_t, p_after_t = m.groups()
assert lr0_t == lr_a == lr_b and sw0 == w_t and sb0 == b_t and gw_t == bw_w_t and gb_t == bw_b_t
LR0 = float(lr0_t)
W1n, B1n = Wn - LR0 * float(gw_t), Bn - LR0 * float(gb_t)
assert close(W1n, float(w1_t), 5e-5) and close(B1n, float(b1_t), 5e-5)
assert l_before_t == loss_t and p_before_t == p_t
assert close(nloss(W1n, B1n), float(l_after_t), 5e-5) and close(sigmoid(W1n * X + B1n), float(p_after_t), 5e-5)
ws_raw = raw_json(find(0, r"^  w                (\[.*\])$").group(1))
lb_raw = raw_json(find(0, r"^  loss, b = -1.5   (\[.*\])$").group(1))
la_raw = raw_json(find(0, r"^  loss, b = -1.45  (\[.*\])$").group(1))
ws, lb, la = nums(ws_raw), nums(lb_raw), nums(la_raw)
assert len(ws) == len(lb) == len(la) == 61 and close(ws[0], -1, 0) and close(ws[-1], 2, 0)
for i, wv in enumerate(ws):
    assert close(wv, round(-1 + 0.05 * i, 2), 1e-9), (i, wv)
    assert close(nloss(wv, Bn), lb[i], 5.1e-5), (i, wv, lb[i])
    assert close(nloss(wv, B1n), la[i], 5.1e-5), (i, wv, la[i])
m = find(0, rf"^  the tangent at w = ({NUM}) on the first curve has slope ({NUM}); the ball sits at \(({NUM}), ({NUM})\) before and \(({NUM}), ({NUM})\) on the second curve after$")
tw_t, tslope_t, bb_w, bb_l, ba_w, ba_l = m.groups()
assert tslope_t == bw_w_t and float(tw_t) == Wn and float(bb_w) == Wn and bb_l == loss_t
assert close(float(ba_w), W1n, 1e-9) and ba_l == l_after_t
assert lb[ws.index(Wn)] == float(loss_t) and la[ws.index(0.65)] == float(l_after_t)

chain = {
    "input": {"x": X, "y": Y, "xText": x_t, "yText": y_t},
    "knobs": {"w": Wn, "b": Bn, "wText": w_t, "bText": b_t},
    "forward": {"wx": float(wx_t), "z": float(z_t), "p": float(p_t), "loss": float(loss_t),
                "wxText": wx_t, "zText": z_t, "pText": p_t, "lossText": loss_t},
    "slopes": {"lossPerP": float(s_lp_t), "pPerZ": float(s_pz_t), "zPerW": float(s_zw_t), "zPerB": float(s_zb_t),
               "lossPerPText": s_lp_t, "pPerZText": s_pz_t, "zPerWText": s_zw_t, "zPerBText": s_zb_t},
    "slopeChipTexts": {"lossPerP": f"{float(s_lp_t):.2f}", "pPerZ": f"{float(s_pz_t):.2f}", "zPerW": f"{float(s_zw_t):g}", "zPerB": f"{float(s_zb_t):g}"},
    "backward": {"p": float(bw_p_t), "z": float(bw_z_t), "w": float(bw_w_t), "b": float(bw_b_t),
                 "pText": bw_p_t, "zText": bw_z_t, "wText": bw_w_t, "bText": bw_b_t},
    "blameChipTexts": {"loss": "1", "p": f"{float(bw_p_t):.2f}", "z": f"{float(bw_z_t):.2f}", "w": f"{float(bw_w_t):.2f}", "b": f"{float(bw_b_t):.2f}"},
    "shortcut": {"pMinusYText": sc_z_t, "wText": sc_w_t},
    "pytorch": {"wGradText": pt_w_t, "bGradText": pt_b_t},
    "nudgeTest": {"h": H, "hText": h_t, "wForwardText": nw_f_t, "wCenteredText": nw_c_t, "bForwardText": nb_f_t, "bCenteredText": nb_c_t},
    "ripple": {"dw": DW, "dwText": dw_t, "zText": rz_t, "pText": rp_t, "lossText": rl_t, "zPerWText": rzk_t, "pPerZText": rpk_t,
               "lossPerPText": rlk_t, "totalText": rall_t},
    "step": {"lr": LR0, "lrText": lr0_t, "w": float(w1_t), "b": float(b1_t), "wText": w1_t, "bText": b1_t,
             "lossBeforeText": l_before_t, "lossAfterText": l_after_t, "pBeforeText": p_before_t, "pAfterText": p_after_t},
    "curves": {"w": ws, "before": lb, "after": la, "bBefore": Bn, "bAfter": float(b1_t), "bBeforeText": b_t, "bAfterText": "-1.45",
               "tangentSlopeText": tslope_t, "ballBefore": [float(bb_w), float(bb_l)], "ballAfter": [float(ba_w), float(ba_l)]},
}

# ── §1 the XOR network's random start ──────────────────────────────────────────────────────────────────
start_txt = {}
for nm in ("W1", "b1", "W2", "b2"):
    start_txt[nm] = raw_json(find(1, rf"^  {nm}: (\[.*\])$").group(1))
S = {k: nums(v) for k, v in start_txt.items()}
assert find(1, r"^seed (\d+) \(the first seed that solves XOR").group(1) == "0"
XOR_IN = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_T = [0, 1, 1, 0]
rows = []
for mm in find_all(1, rf"^  input \[({NUM}), ({NUM})\] \(right answer (\d)\): hidden sums (\[.*?\]), hidden outputs (\[.*?\]), output p ({NUM}), its log loss ({NUM})$"):
    x1, x2, t_, sums_s, hid_s, pp_t, ll_t = mm.groups()
    inp = [int(float(x1)), int(float(x2))]
    sums_r, hid_r = raw_json(sums_s), raw_json(hid_s)
    zs, hs, pp = xor_forward(S["W1"], S["b1"], S["W2"], S["b2"], inp)
    for a, b_ in zip(zs, nums(sums_r)):
        assert close(a, b_, 2.1e-4), (inp, zs, sums_r)
    for a, b_ in zip(hs, nums(hid_r)):
        assert close(a, b_, 1.1e-4), (inp, hs, hid_r)
    assert close(pp, float(pp_t), 1.1e-4), (inp, pp, pp_t)
    t_i = int(t_)
    assert close(log_loss([float(pp_t)], [t_i]), float(ll_t), 3e-4)
    rows.append({"input": inp, "target": t_i, "sums": nums(sums_r), "sumTexts": sums_r, "hidden": nums(hid_r), "hiddenTexts": hid_r,
                 "p": float(pp_t), "pText": pp_t, "loss": float(ll_t), "lossText": ll_t})
assert [r_["input"] for r_ in rows] == XOR_IN and [r_["target"] for r_ in rows] == XOR_T
m = find(1, rf"^  mean log loss ({NUM}); right \(p on the correct side of 0.5\): (\d) of 4$")
mean_loss_t, right_t = m.groups()
assert close(sum(r_["loss"] for r_ in rows) / 4, float(mean_loss_t), 2e-4)
assert int(right_t) == sum(int((r_["p"] > 0.5) == (r_["target"] == 1)) for r_ in rows)
xor_start = {
    "seed": 0,
    "W1": S["W1"], "b1": S["b1"], "W2": S["W2"], "b2": S["b2"],
    "texts": start_txt,
    "fixed4": {k: fixed_nested(v) for k, v in S.items()},
    "rows": rows,
    "meanLoss": float(mean_loss_t), "meanLossText": mean_loss_t, "right": int(right_t),
}

# ── §2 blame flowing backward for one example: [1, 0] ─────────────────────────────────────────────────
m = find(2, rf"^forward: inputs \[1, 0\]; hidden outputs (\[.*?\]); output p = ({NUM}); loss ({NUM})$")
b_hid_r, b_p_t, b_loss_t = raw_json(m.group(1)), m.group(2), m.group(3)
row10 = rows[2]
assert b_hid_r == row10["hiddenTexts"] and b_p_t == row10["pText"] and b_loss_t == row10["lossText"]
m = find(2, rf"^output blame = p - y = ({NUM}) - 1 = ({NUM})  \(negative: the output should go up\)$")
assert m.group(1) == b_p_t
out_blame_t = m.group(2)
assert close(float(b_p_t) - 1, float(out_blame_t), 5e-5)
hidden_neurons = []
for j, mm in enumerate(find_all(2, rf"^hidden neuron (\d): weight to the output ({NUM}); blame arriving ({NUM}) x ({NUM}) = ({NUM}); its sigmoid slope h x \(1 - h\) = ({NUM}); its blame ({NUM}) x ({NUM}) = ({NUM})$")):
    k_, wt_t, ob_t, wt2_t, arr_t, sl_t, arr2_t, sl2_t, bl_t = mm.groups()
    assert int(k_) == j + 1 and ob_t == out_blame_t and wt_t == wt2_t and arr_t == arr2_t and sl_t == sl2_t
    assert wt_t == start_txt["W2"][j][0]
    assert close(float(out_blame_t) * float(wt_t), float(arr_t), 1.1e-4)
    hj = row10["hidden"][j]
    assert close(hj * (1 - hj), float(sl_t), 1.1e-4)
    assert close(float(arr_t) * float(sl_t), float(bl_t), 1.1e-4)
    hidden_neurons.append({"weight": float(wt_t), "weightText": wt_t, "arriving": float(arr_t), "arrivingText": arr_t,
                           "slope": float(sl_t), "slopeText": sl_t, "blame": float(bl_t), "blameText": bl_t})
assert len(hidden_neurons) == 2
m = find(2, rf"^  dW2 \(hidden -> output\): (\[.*?\]\])  = ({NUM}) x hidden outputs (\[.*?\])$")
dW2_r = raw_json(m.group(1))
assert m.group(2) == out_blame_t and raw_json(m.group(3)) == b_hid_r
for j in range(2):
    assert close(float(out_blame_t) * row10["hidden"][j], num(dW2_r[j][0]), 1.1e-4)
db2_r = raw_json(find(2, r"^  db2: (\[.*\])$").group(1))
dW1_r = raw_json(find(2, r"^  dW1 \(inputs -> hidden\): (\[.*?\]\])").group(1))
db1_r = raw_json(find(2, r"^  db1: (\[.*\])$").group(1))
assert num(db2_r[0]) == float(out_blame_t)
for j in range(2):
    assert close(num(db1_r[j]), hidden_neurons[j]["blame"], 1e-9)
    assert close(num(dW1_r[0][j]), hidden_neurons[j]["blame"], 1e-9) and num(dW1_r[1][j]) == 0
torch_diff_2 = find(2, rf"^  PyTorch loss.backward\(\) on the same example: max difference ({NUM})$").group(1)
signed_r = raw_json(find(2, r"^  signed (\[.*\])$").group(1))
sizes_r = raw_json(find(2, r"^  sizes  (\[.*\])$").group(1))
signed, sizes = nums(signed_r), nums(sizes_r)
for a, b_ in zip(sum(signed, []), sum(sizes, [])):
    assert close(abs(a), b_, 1e-9)
assert close(signed[2][0], float(out_blame_t), 1e-9) and close(signed[1][0], hidden_neurons[0]["blame"], 1e-9) and close(signed[1][1], hidden_neurons[1]["blame"], 1e-9)
# blame reaching the inputs: each input's blame = sum over hidden of hidden blame x W1[i][j]
for i in range(2):
    assert close(sum(hidden_neurons[j]["blame"] * S["W1"][i][j] for j in range(2)), signed[0][i], 1.1e-4)
dW1_2, dW2_2 = nums(dW1_r), nums(dW2_r)
blame_one = {
    "row": 2, "input": [1, 0], "target": 1,
    "hidden": row10["hidden"], "hiddenTexts": b_hid_r, "p": float(b_p_t), "pText": b_p_t, "loss": float(b_loss_t), "lossText": b_loss_t,
    "outputBlame": float(out_blame_t), "outputBlameText": out_blame_t,
    "hiddenNeurons": hidden_neurons,
    "dW1": dW1_2, "db1": nums(db1_r), "dW2": dW2_2, "db2": nums(db2_r),
    "texts": {"dW1": dW1_r, "db1": db1_r, "dW2": dW2_r, "db2": db2_r},
    "edgeGradients": [dW1_2, dW2_2],
    "edgeTexts": [fixed_nested(dW1_2), fixed_nested(dW2_2)],
    "biasGradTexts": [None, fixed_nested(nums(db1_r)), fixed_nested(nums(db2_r))],
    "torchDiffText": torch_diff_2,
    "nodeBlame": {"signed": signed, "sizes": sizes, "signedTexts": signed_r, "sizeTexts": sizes_r},
}
blame_all = []
for mm in find_all(2, rf"^  input \[({NUM}), ({NUM})\], y (\d): p ({NUM}), output blame ({NUM}), hidden blame (\[.*?\]), dW1 (\[.*?\]\]), db1 (\[.*?\]), dW2 (\[.*?\]\]), db2 (\[.*?\])$"):
    x1, x2, t_, pp_t, ob_t, hb_s, dw1_s, db1_s, dw2_s, db2_s = mm.groups()
    inp = [int(float(x1)), int(float(x2))]
    k = XOR_IN.index(inp)
    assert pp_t == rows[k]["pText"] and int(t_) == XOR_T[k]
    assert close(float(pp_t) - XOR_T[k], float(ob_t), 5e-5)
    hb, d1, b1g, d2, b2g = (nums(raw_json(s_)) for s_ in (hb_s, dw1_s, db1_s, dw2_s, db2_s))
    # re-check by hand from the printed values: hidden blame = output blame x weight x slope; dW = blame x value coming in
    for j in range(2):
        hj = rows[k]["hidden"][j]
        assert close(float(ob_t) * S["W2"][j][0] * hj * (1 - hj), hb[j], 2e-4), (inp, j)
        assert close(b1g[j], hb[j], 1e-9)
        for i in range(2):
            assert close(d1[i][j], inp[i] * hb[j], 1e-9)
        assert close(d2[j][0], float(ob_t) * hj, 1.1e-4)
    assert close(b2g[0], float(ob_t), 1e-9)
    if inp == [1, 0]:
        assert d1 == dW1_2 and d2 == dW2_2 and float(ob_t) == float(out_blame_t)
    blame_all.append({"input": inp, "target": XOR_T[k], "p": float(pp_t), "pText": pp_t, "outputBlame": float(ob_t), "outputBlameText": ob_t,
                      "hiddenBlame": hb, "dW1": d1, "db1": b1g, "dW2": d2, "db2": b2g,
                      "edgeGradients": [d1, d2], "edgeTexts": [fixed_nested(d1), fixed_nested(d2)],
                      "biasGradTexts": [None, fixed_nested(b1g), fixed_nested(b2g)]})
assert [b_["input"] for b_ in blame_all] == XOR_IN

# ── §3 one full training step ─────────────────────────────────────────────────────────────────────────
assert find(3, r"^knobs \(weights and biases\): (\d+);").group(1) == "9"
m = find(3, rf"^loss before the step: ({NUM}) \(PyTorch: ({NUM})\)$")
l3_before_t, l3_torch_t = m.groups()
assert l3_before_t == mean_loss_t == l3_torch_t
g3_txt = {nm: raw_json(find(3, rf"^  gradient d{nm}: (\[.*\])$").group(1)) for nm in ("W1", "b1", "W2", "b2")}
G3 = {k: nums(v) for k, v in g3_txt.items()}
# the mean of section 2's four per-example gradients = section 3's (the loss is the mean over the 4 inputs)
for i in range(2):
    for j in range(2):
        assert close(sum(b_["dW1"][i][j] for b_ in blame_all) / 4, G3["W1"][i][j], 1.1e-4), ("W1", i, j)
for j in range(2):
    assert close(sum(b_["db1"][j] for b_ in blame_all) / 4, G3["b1"][j], 1.1e-4)
    assert close(sum(b_["dW2"][j][0] for b_ in blame_all) / 4, G3["W2"][j][0], 1.1e-4)
assert close(sum(b_["db2"][0] for b_ in blame_all) / 4, G3["b2"][0], 1.1e-4)
torch_diff_3 = find(3, rf"^  check, PyTorch loss.backward\(\): max difference over all 9 knobs ({NUM})$").group(1)
m = find(3, rf"^  check, nudge test on each of the 9 knobs \(centered, nudge 1e-6\): max difference ({NUM}); forward passes needed: (\d+)$")
nudge_diff_3, nudge_passes_3 = m.group(1), int(m.group(2))
assert nudge_passes_3 == 2 * 9
lr3_t = find(3, rf"^update, learning rate ({NUM}): every knob -= ").group(1)
LR = float(lr3_t)
new_txt = {nm: raw_json(find(3, rf"^  new {nm}: (\[.*\])$").group(1)) for nm in ("W1", "b1", "W2", "b2")}
NEW = {k: nums(v) for k, v in new_txt.items()}


def flat9(d):
    return [d["W1"][0][0], d["W1"][0][1], d["W1"][1][0], d["W1"][1][1], d["b1"][0], d["b1"][1], d["W2"][0][0], d["W2"][1][0], d["b2"][0]]


for old, g, new in zip(flat9(S), flat9(G3), flat9(NEW)):
    assert close(old - LR * g, new, 1.6e-4), (old, g, new)
m = find(3, r"^outputs before (\[.*?\]) -> after (\[.*?\])$")
ob3_r, oa3_r = raw_json(m.group(1)), raw_json(m.group(2))
assert ob3_r == [r_["pText"] for r_ in rows]
for k, inp in enumerate(XOR_IN):
    assert close(xor_forward(NEW["W1"], NEW["b1"], NEW["W2"], NEW["b2"], inp)[2], num(oa3_r[k]), 2e-4), (inp,)
m = find(3, rf"^loss before ({NUM}) -> after ({NUM})$")
assert m.group(1) == l3_before_t
l3_after_t = m.group(2)
assert close(log_loss(nums(oa3_r), XOR_T), float(l3_after_t), 3e-4)
eg3_r = raw_json(find(3, r"^  edge gradients (\[.*\])$").group(1))
assert eg3_r == [g3_txt["W1"], g3_txt["W2"]]
nb3_r = raw_json(find(3, r"^  node blame, signed (\[.*\])$").group(1))
assert nb3_r[1] == g3_txt["b1"] and nb3_r[2] == g3_txt["b2"]
train_step = {
    "knobs": 9, "lossBefore": float(l3_before_t), "lossBeforeText": l3_before_t, "torchLossText": l3_torch_t,
    "grads": {"W1": G3["W1"], "b1": G3["b1"], "W2": G3["W2"], "b2": G3["b2"], "texts": g3_txt},
    "edgeGradients": [G3["W1"], G3["W2"]],
    "edgeTexts": [g3_txt["W1"], g3_txt["W2"]],
    "biasGradTexts": [None, g3_txt["b1"], g3_txt["b2"]],
    "nodeBlame": {"signed": nums(nb3_r), "texts": nb3_r},
    "torchDiffText": torch_diff_3, "nudgeDiffText": nudge_diff_3, "nudgePasses": nudge_passes_3,
    "lr": LR, "lrText": lr3_t,
    "newKnobs": {"W1": NEW["W1"], "b1": NEW["b1"], "W2": NEW["W2"], "b2": NEW["b2"], "texts": new_txt, "fixed4": {k: fixed_nested(v) for k, v in NEW.items()}},
    "outputsBefore": nums(ob3_r), "outputsBeforeTexts": ob3_r, "outputsAfter": nums(oa3_r), "outputsAfterTexts": oa3_r,
    "lossAfter": float(l3_after_t), "lossAfterText": l3_after_t,
}

# ── §4 training XOR from scratch ───────────────────────────────────────────────────────────────────────
assert find(4, r"^rule for the run shown: the first seed .* -> seed (\d+)$").group(1) == "0"
m = find(4, rf"^seed 0, learning rate ({NUM}), ([\d,]+) steps")
assert m.group(1) == lr3_t and num(m.group(2)) == 5000
checkpoints = []
for mm in find_all(4, rf"^  step +(\d+): loss ({NUM}); outputs (\[.*?\])$"):
    st, lt_, o_s = mm.groups()
    o_r = raw_json(o_s)
    checkpoints.append({"step": int(st), "loss": float(lt_), "lossText": lt_, "outputs": nums(o_r), "outputTexts": o_r})
assert [c["step"] for c in checkpoints] == [0, 1, 10, 100, 200, 300, 400, 500, 600, 700, 800, 1000, 1500, 2000, 3000, 5000]
curve_r = raw_json(find(4, r"^  loss every 25 steps, 0 to 5,000 \(201 values\): (\[.*\])$").group(1))
curve = nums(curve_r)
assert len(curve) == 201
for c in checkpoints:
    if c["step"] % 25 == 0:
        assert curve_r[c["step"] // 25] == c["lossText"] or close(curve[c["step"] // 25], c["loss"], 1e-9), c["step"]
assert checkpoints[0]["lossText"] == l3_before_t and checkpoints[1]["lossText"] == l3_after_t
for a, b_ in zip(checkpoints[0]["outputs"], [r_["p"] for r_ in rows]):
    assert close(a, b_, 6e-4)
for a, b_ in zip(checkpoints[1]["outputs"], nums(oa3_r)):
    assert close(a, b_, 6e-4)
m = find(4, rf"^  the plateau: from step (\d+) to step (\d+) the loss stays between ({NUM}) and ({NUM}); it first drops below 0.68 at step (\d+); first step with all 4 right: (\d+)$")
pl_from, pl_to, pl_min_t, pl_max_t, pl_leave, first_ok = m.groups()
pl_from, pl_to, pl_leave, first_ok = int(pl_from), int(pl_to), int(pl_leave), int(first_ok)
assert pl_leave == pl_to + 1
for i in range(1, pl_to // 25 + 1):
    assert float(pl_min_t) - 1e-9 <= curve[i] <= float(pl_max_t) + 1e-9, (i, curve[i])
assert curve[pl_to // 25 + 1] < 0.68 and checkpoints[2]["lossText"] == pl_max_t
knob_cps = []
for mm in find_all(4, rf"^    step +(\d+): (\[.*\])$"):
    st, v_s = mm.groups()
    v_r = raw_json(v_s)
    assert len(v_r) == 9
    knob_cps.append({"step": int(st), "values": nums(v_r), "texts": v_r})
assert [k_["step"] for k_ in knob_cps] == [0, 100, 500, 750, 1000, 2000, 5000]
for a, b_ in zip(knob_cps[0]["values"], flat9(S)):
    assert close(a, b_, 5.1e-4)
final_txt = {}
for nm in ("W1", "b1", "W2", "b2"):
    final_txt[nm] = raw_json(find(4, rf"^    {nm}: (\[.*\])$").group(1))
F = {k: nums(v) for k, v in final_txt.items()}
for a, b_ in zip(knob_cps[-1]["values"], flat9(F)):
    assert close(a, b_, 5.1e-4)
final_rows = []
for mm in find_all(4, rf"^  input \[({NUM}), ({NUM})\] \(right answer (\d)\): hidden outputs \(the point's new position\) (\[.*?\]), output ({NUM})$"):
    x1, x2, t_, h_s, o_t = mm.groups()
    inp = [int(float(x1)), int(float(x2))]
    h_r = raw_json(h_s)
    zs, hs, pp = xor_forward(F["W1"], F["b1"], F["W2"], F["b2"], inp)
    for a, b_ in zip(hs, nums(h_r)):
        assert close(a, b_, 6e-4), (inp, hs, h_r)
    assert close(pp, float(o_t), 1e-4), (inp, pp, o_t)
    final_rows.append({"input": inp, "target": int(t_), "hidden": nums(h_r), "hiddenTexts": h_r, "output": float(o_t), "outputText": o_t})
assert [r_["input"] for r_ in final_rows] == XOR_IN
for c, r_ in zip(checkpoints[-1]["outputs"], final_rows):
    assert close(c, r_["output"], 6e-4)
m = find(4, rf"^  solved: (True|False); final loss ({NUM})$")
assert m.group(1) == "True" and m.group(2) == checkpoints[-1]["lossText"]
final_loss_t = m.group(2)
assert close(log_loss([r_["output"] for r_ in final_rows], XOR_T), float(final_loss_t), 2e-4)
m = find(4, r"^  its own rule: hidden neuron 1 switches off \(below 0.5\) only for (\[\[.*?\]\]), neuron 2 only for (\[\[.*?\]\]); the output fires when either one is off \(weights (\[.*?\]), bias (" + NUM + r")\)$")
off1, off2, rule_w_r, rule_b_t = nums(raw_json(m.group(1))), nums(raw_json(m.group(2))), raw_json(m.group(3)), m.group(4)
assert [[int(v) for v in q] for q in off1] == [[0, 1]] and [[int(v) for v in q] for q in off2] == [[1, 0]]
for r_ in final_rows:
    assert (r_["hidden"][0] < 0.5) == (r_["input"] == [0, 1]) and (r_["hidden"][1] < 0.5) == (r_["input"] == [1, 0])
m = find(4, rf"^  in the hidden space, the output's 0.5 line is ({NUM}) x h1 \+ ({NUM}) x h2 \+ ({NUM}) = 0, i.e. h1 \+ h2 = ({NUM}) \(using the mean weight ({NUM})\); compare AI09's hand-set line h1 - 2 x h2 = 0.5$")
hl_w1, hl_w2, hl_b, hl_sum, hl_mean = m.groups()
assert close(float(hl_w1), F["W2"][0][0], 5.1e-4) and close(float(hl_w2), F["W2"][1][0], 5.1e-4) and close(float(hl_b), F["b2"][0], 5.1e-4)
assert close((float(hl_w1) + float(hl_w2)) / 2, float(hl_mean), 6e-4) and close(-float(hl_b) / float(hl_mean), float(hl_sum), 6e-4)
grid_r = raw_json(find(4, r"^  (\[\[0\.0, 0\.0, 0\.01.*\]\])$").group(1))
grid = nums(grid_r)
assert len(grid) == 21 and all(len(r_) == 21 for r_ in grid)
gx = [round(-0.5 + 0.1 * i, 1) for i in range(21)]
worst = 0.0
for iy, x2v in enumerate(gx):
    for ix, x1v in enumerate(gx):
        pp = xor_forward(F["W1"], F["b1"], F["W2"], F["b2"], [x1v, x2v])[2]
        worst = max(worst, abs(pp - grid[iy][ix]))
assert worst <= 0.0051, worst
info.append(f"§4 grid re-computed from the printed final knobs: largest difference {worst:.4f} (printed to 2 decimals)")
torch_diff_4 = find(4, rf"^  check, the same run in PyTorch .*: max difference in the final knobs ({NUM})$").group(1)
m = find(4, r"^100 random starts \(seeds 0-99\), same learning rate and steps: (\d+) of 100 solve XOR; (\d+) get stuck: seeds (\[.*\])$")
n_ok, n_stuck, stuck_seeds = int(m.group(1)), int(m.group(2)), [int(v) for v in raw_json(m.group(3))]
assert n_ok + n_stuck == 100 and len(stuck_seeds) == n_stuck and 0 not in stuck_seeds
stuck = []
for mm in find_all(4, rf"^  stuck, seed +(\d+): outputs (\[.*?\]), loss ({NUM}); outputs within 0.05 of 0.5: (\d), within 0.05 of the right answer: (\d)$"):
    sd, o_s, l_t, nh, nr = mm.groups()
    o_r = raw_json(o_s)
    o = nums(o_r)
    assert int(nh) == sum(1 for v in o if abs(v - 0.5) < 0.05) and int(nr) == sum(1 for v, t in zip(o, XOR_T) if abs(v - t) < 0.05)
    stuck.append({"seed": int(sd), "outputs": o, "outputTexts": o_r, "loss": float(l_t), "lossText": l_t, "nearHalf": int(nh), "nearRight": int(nr)})
assert [s_["seed"] for s_ in stuck] == stuck_seeds
m = find(4, r"^  stuck runs with exactly two outputs right and two frozen near 0.5: (\d+) of (\d+) \(their loss is near log\(2\) / 2 = (" + NUM + r")\)$")
half_stuck = int(m.group(1))
assert int(m.group(2)) == n_stuck and half_stuck == sum(1 for s_ in stuck if s_["nearHalf"] == 2 and s_["nearRight"] == 2)
assert close(math.log(2) / 2, float(m.group(3)), 5e-5)
half_loss_t = m.group(3)
m = find(4, r"^the same 100 starts with ReLU hidden neurons \(AI09's activation\): (\d+) of 100 solve XOR; of the (\d+) stuck, (\d+) end with a dead hidden neuron")
relu_ok, relu_stuck, relu_dead = (int(v) for v in m.groups())
assert relu_ok + relu_stuck == 100

knob_names = ["x1·h1", "x1·h2", "x2·h1", "x2·h2", "h1", "h2", "h1·out", "h2·out", "out"]
xor_train = {
    "seed": 0, "lr": LR, "lrText": lr3_t, "steps": 5000,
    "checkpoints": checkpoints,
    "lossCurve": {"every": 25, "loss": curve, "lossTexts": curve_r},
    "plateau": {"from": pl_from, "to": pl_to, "min": float(pl_min_t), "max": float(pl_max_t), "minText": pl_min_t, "maxText": pl_max_t, "leavesAt": pl_leave},
    "firstSolved": first_ok,
    "knobs": {
        "order": ["W1[0][0]", "W1[0][1]", "W1[1][0]", "W1[1][1]", "b1[0]", "b1[1]", "W2[0][0]", "W2[1][0]", "b2[0]"],
        "names": knob_names,
        "groups": [{"label": "W1", "from": 0, "to": 3}, {"label": "b1", "from": 4, "to": 5}, {"label": "W2", "from": 6, "to": 7}, {"label": "b2", "from": 8, "to": 8}],
        "checkpoints": knob_cps,
    },
    "final": {"W1": F["W1"], "b1": F["b1"], "W2": F["W2"], "b2": F["b2"], "texts": final_txt},
    "finalRows": final_rows,
    "finalLoss": float(final_loss_t), "finalLossText": final_loss_t,
    "rule": {"offH1": [[0, 1]], "offH2": [[1, 0]], "outWeightTexts": rule_w_r, "outBiasText": rule_b_t},
    "hiddenLine": {"w": [float(hl_w1), float(hl_w2)], "b": float(hl_b), "wTexts": [hl_w1, hl_w2], "bText": hl_b, "sumText": hl_sum, "meanWeightText": hl_mean},
    "grid": {"x": gx, "rows": grid},
    "torchDiffText": torch_diff_4,
}
outcomes = ["stuck" if s_ in stuck_seeds else "solved" for s_ in range(100)]
seeds = {
    "sigmoid": {"solved": n_ok, "stuck": n_stuck, "of": 100, "stuckSeeds": stuck_seeds, "outcomes": outcomes, "stuckRuns": stuck,
                "halfStuck": half_stuck, "halfStuckLossText": half_loss_t},
    "relu": {"solved": relu_ok, "stuck": relu_stuck, "deadStuck": relu_dead, "otherStuck": relu_stuck - relu_dead, "of": 100},
}

# ── §5 vanishing gradients ─────────────────────────────────────────────────────────────────────────────
m = find(5, r"^data: AI09's two rings, the (\d+) training points; network: 2 inputs, 10 hidden layers of 8, 1 output")
n_pts = int(m.group(1))
chk_sig = find(5, rf"^check: these are AI09's starting weights \(sigmoid\): max difference from scikit-learn's ({NUM})$").group(1)
chk_relu = find(5, rf"^check: these are AI09's starting weights \(relu\): max difference from scikit-learn's ({NUM})$").group(1)
RUN_KEYS = {"sigmoid, AI09's start": "sigmoid", "ReLU, AI09's start": "reluAi09", "ReLU, He start (std = sqrt(2 / fan-in))": "reluHe",
            "ReLU, weights twice He's size (std = 2 x sqrt(2 / fan-in))": "reluDouble"}
blame5, grad5 = {}, {}
lines5 = sec[5]
i_b = next(i for i, l in enumerate(lines5) if l.startswith("blame reaching each layer"))
i_g = next(i for i, l in enumerate(lines5) if l.startswith("mean |gradient| of each weight layer"))
for l in lines5[i_b + 1:i_b + 5]:
    mm = re.match(r"^  (.*): (\[.*\])$", l)
    k = RUN_KEYS[mm.group(1)]
    v_r = raw_json(mm.group(2))
    assert len(v_r) == 11 and v_r[-1] == "1.0"
    blame5[k] = {"label": mm.group(1), "values": nums(v_r), "texts": v_r}
for l in lines5[i_g + 1:i_g + 5]:
    mm = re.match(rf"^  (.*): (\[.*\]); first / last = ({NUM})$", l)
    k = RUN_KEYS[mm.group(1)]
    v_r = raw_json(mm.group(2))
    v = nums(v_r)
    assert len(v) == 11
    assert close(v[0] / v[-1], float(mm.group(3)), abs(float(mm.group(3))) * 0.01), (k, v[0] / v[-1], mm.group(3))
    grad5[k] = {"values": v, "texts": v_r, "firstOverLastText": mm.group(3)}
assert set(blame5) == set(grad5) == set(RUN_KEYS.values())
m = find(5, r"^sigmoid network: average sigmoid slope at each hidden layer (\[.*?\]) \(never above 0.25\)$")
slopes5_r = raw_json(m.group(1))
assert len(slopes5_r) == 10 and all(num(s_) <= 0.25 for s_ in slopes5_r)
m = find(5, rf"^  blame shrinks by about x ({NUM}) per layer \(slope times the small weights\); at hidden layer 1 it is ({NUM}) of the output's; 0.25\^10 = ({NUM})$")
shrink_t, h1_t, q10_t = m.groups()
assert close(blame5["sigmoid"]["values"][0], float(h1_t), 1e-15)
assert close(blame5["sigmoid"]["values"][0] ** 0.1, float(shrink_t), 6e-4) and close(0.25 ** 10, float(q10_t), 1e-8)
spread_r = raw_json(find(5, r"^  spread of each hidden layer's outputs across the 700 points \(mean std per neuron\): (\[.*\])$").group(1))
m = find(5, rf"^AI09's results for these networks \(AI09 code/visual_data.txt, section 6, ([\d,]+) passes\): 10 hidden layers: sigmoid ([\d.]+%), tanh ([\d.]+%), ReLU ([\d.]+%); sigmoid loss flat at ({NUM})$")
ai09_passes, ai09_sig, ai09_tanh, ai09_relu, ai09_loss = m.groups()
m = find(5, rf"^starting loss: sigmoid, AI09's start ({NUM}); ReLU, AI09's start ({NUM}); ReLU, He start \(std = sqrt\(2 / fan-in\)\) ({NUM}); ReLU, weights twice He's size \(std = 2 x sqrt\(2 / fan-in\)\) ({NUM})$")
sl_sig, sl_relu, sl_he, sl_dbl = m.groups()
avg_slope = sum(nums(slopes5_r)) / 10
vanish = {
    "points": n_pts, "layers": [2] + [8] * 10 + [1],
    "startCheckTexts": {"sigmoid": chk_sig, "relu": chk_relu},
    "blame": blame5,
    "weightGrad": grad5,
    "sigmoidSlopes": nums(slopes5_r), "sigmoidSlopeTexts": slopes5_r, "avgSigmoidSlopeText": f"{avg_slope:.2f}",
    "shrinkText": shrink_t, "hidden1Text": h1_t, "quarterPow10Text": q10_t,
    "spreadTexts": spread_r,
    "ai09": {"passes": num(ai09_passes), "sigmoidText": ai09_sig, "tanhText": ai09_tanh, "reluText": ai09_relu, "sigmoidLossText": ai09_loss},
    "startLossTexts": {"sigmoid": sl_sig, "reluAi09": sl_relu, "reluHe": sl_he, "reluDouble": sl_dbl},
}

# ── §6 exploding gradients and clipping ────────────────────────────────────────────────────────────────
m = find(6, rf"^ReLU with weights twice He's size: blame at hidden layer 1 is ({NUM}) x the output's; growth about x ({NUM}) per layer going backward; starting loss ({NUM}) \(a coin flip scores ({NUM})\)$")
ex_h1, ex_growth, ex_loss, coin_t = m.groups()
assert ex_h1 == blame5["reluDouble"]["texts"][0] and close(float(ex_h1) ** 0.1, float(ex_growth), 6e-3)
assert close(float(sl_dbl), float(ex_loss), 5e-3) and close(math.log(2), float(coin_t), 5e-5)
m = find(6, rf"^size \(norm\) of the whole gradient, all (\d+) knobs: sigmoid, AI09's start ({NUM}); ReLU, AI09's start ({NUM}); ReLU, He start \(std = sqrt\(2 / fan-in\)\) ({NUM}); ReLU, weights twice He's size \(std = 2 x sqrt\(2 / fan-in\)\) ({NUM})$")
n681, nm_sig, nm_relu, nm_he, nm_dbl = m.groups()
sizes5 = vanish["layers"]
assert int(n681) == sum(a * b_ + b_ for a, b_ in zip(sizes5[:-1], sizes5[1:]))
m = find(6, rf"^gradient clipping \(torch.nn.utils.clip_grad_norm_, max_norm=({NUM})\): norm ({NUM}) -> ({NUM}); same direction, smaller step$")
clip_max, clip_before, clip_after = m.groups()
assert close(float(clip_before), float(nm_dbl), 0.5) and close(float(clip_after), float(clip_max), 1e-4)
explode = {
    "hidden1Text": ex_h1, "growthText": ex_growth, "startLossText": ex_loss, "coinFlipText": coin_t,
    "knobs": int(n681),
    "normTexts": {"sigmoid": nm_sig, "reluAi09": nm_relu, "reluHe": nm_he, "reluDouble": nm_dbl},
    "clip": {"fn": "torch.nn.utils.clip_grad_norm_", "maxNormText": clip_max, "beforeText": clip_before, "afterText": clip_after,
             "before": float(clip_before), "after": float(clip_after)},
    "vsHeText": f"{float(ex_h1) / blame5['reluHe']['values'][0]:,.0f}",
}
info.append(f"§6: doubled vs He at hidden layer 1 = {float(ex_h1)} / {blame5['reluHe']['values'][0]} = {float(ex_h1) / blame5['reluHe']['values'][0]:.0f} (script: 'about 1,000 ×')")

# ── §7 why backprop is fast (timings copied, never re-measured) ───────────────────────────────────────
m = find(7, r"^data: ([\d,]+) training images of handwritten digits")
n_img = num(m.group(1))
nets = []
lines7 = sec[7]
for i, l in enumerate(lines7):
    mm = re.match(r"^network ([\d >-]+) \(ReLU\): ([\d,]+) weights and biases$", l)
    if mm:
        nets.append((i, [int(v) for v in mm.group(1).split(" -> ")], mm.group(2)))
assert len(nets) == 2
cost = {"images": n_img, "timedOnText": "timed on our CPU · one thread"}
for (i, layers, knobs_t), key in zip(nets, ("small", "large")):
    kn = num(knobs_t)
    assert kn == sum(a * b_ + b_ for a, b_ in zip(layers[:-1], layers[1:]))
    mm = re.match(rf"^  backprop: 1 forward \+ 1 backward pass for all ([\d,]+) gradients: ({NUM}) ms \(one forward alone: ({NUM}) ms; forward \+ backward = ({NUM}) forward passes' time\)$", lines7[i + 1])
    assert num(mm.group(1)) == kn
    bp_ms, f_ms, fb_ratio = mm.group(2), mm.group(3), mm.group(4)
    lo = (float(bp_ms) - 0.005) / (float(f_ms) + 0.005)
    hi = (float(bp_ms) + 0.005) / (float(f_ms) - 0.005)
    assert lo - 0.05 <= float(fb_ratio) <= hi + 0.05, (key, lo, hi, fb_ratio)
    entry = {"layers": layers, "layersText": " -> ".join(str(v) for v in layers), "knobs": kn, "knobsText": knobs_t,
             "backpropMs": float(bp_ms), "backpropMsText": bp_ms, "forwardMs": float(f_ms), "forwardMsText": f_ms, "fbOverFText": fb_ratio}
    if key == "small":
        mm = re.match(rf"^  nudge test: 1 \+ ([\d,]+) = ([\d,]+) forward passes, one per knob: (\d+) ms, ([\d,]+) x slower; largest difference from backprop's gradients ({NUM}) \(the nudge test is only approximate\)$", lines7[i + 2])
        assert num(mm.group(1)) == kn and num(mm.group(2)) == kn + 1
        nd_ms, slower, diff = mm.group(3), mm.group(4), mm.group(5)
        lo = (float(nd_ms) - 0.5) / (float(bp_ms) + 0.005)
        hi = (float(nd_ms) + 0.5) / (float(bp_ms) - 0.005)
        assert lo <= num(slower) <= hi, (lo, hi, slower)
        entry.update({"nudgePasses": kn + 1, "nudgePassesText": mm.group(2), "nudgeMs": float(nd_ms), "nudgeMsText": nd_ms,
                      "slowerText": slower, "maxDiffText": diff, "extrapolated": False})
    else:
        mm = re.match(rf"^  nudge test on ([\d,]+) randomly chosen knobs: (\d+) ms; largest difference from backprop ({NUM})$", lines7[i + 2])
        sample, sample_ms, sample_diff = num(mm.group(1)), mm.group(2), mm.group(3)
        mm2 = re.match(rf"^  EXTRAPOLATED to all ([\d,]+) knobs \(([\d,]+) forward passes\): about (\d+) s, about ([\d,]+) x slower than backprop$", lines7[i + 3])
        assert num(mm2.group(1)) == kn and num(mm2.group(2)) == kn + 1
        ext_s, ext_slower = mm2.group(3), mm2.group(4)
        assert close(float(sample_ms) / 1000 / sample * kn, float(ext_s), 1.0), (sample_ms, ext_s)
        assert close(float(ext_s) / (float(bp_ms) / 1000), num(ext_slower), num(ext_slower) * 0.002)
        entry.update({"nudgePasses": kn + 1, "nudgePassesText": mm2.group(2), "nudgeMs": float(ext_s) * 1000, "nudgeSeconds": float(ext_s),
                      "nudgeSecondsText": ext_s, "slowerText": ext_slower, "maxDiffText": sample_diff, "extrapolated": True,
                      "sample": {"knobs": sample, "knobsText": f"{sample:,}", "ms": float(sample_ms), "msText": sample_ms}})
    cost[key] = entry
m = find(7, r"^ARITHMETIC \(not a measurement\): a network with ([\d,]+) knobs would need ([\d,]+) forward passes")
assert num(m.group(2)) == num(m.group(1)) + 1
cost["arithmetic"] = {"knobsText": m.group(1), "passesText": m.group(2), "tag": "arithmetic"}

# ── §8 autograd ────────────────────────────────────────────────────────────────────────────────────────
names_line = next(l for l in sec[8] if "Backward0" in l and ";" in l)
recorded = [s_.strip() for s_ in names_line.strip().split(";")]
assert recorded == ["NegBackward0", "LogBackward0", "SigmoidBackward0", "AddBackward0", "MulBackward0"], recorded
grads8_r = raw_json(find(8, r"^w.grad after 1, 2, 3 backward calls without zeroing: (\[.*?\]) \(it adds up\)$").group(1))
g8 = nums(grads8_r)
assert close(g8[0], float(pt_w_t), 1e-9) and close(g8[1], 2 * g8[0], 1e-9) and close(g8[2], 3 * g8[0], 1e-9)
after_zero_t = find(8, rf"^after w.grad.zero_\(\) and one more backward: ({NUM})$").group(1)
assert after_zero_t == pt_w_t
step_line = find(8, r"^a training step in PyTorch: (optimizer.zero_grad\(\); loss.backward\(\); optimizer.step\(\))").group(1)
autograd = {
    "recordedFromLoss": recorded, "forwardOrder": list(reversed(recorded)),
    "ops": {"mul": "MulBackward0", "add": "AddBackward0", "sig": "SigmoidBackward0", "log": "LogBackward0", "neg": "NegBackward0"},
    "codeText": "loss = -torch.log(torch.sigmoid(w * 3 + b))",
    "wGrads": g8, "wGradTexts": grads8_r, "afterZeroText": after_zero_t,
    "stepText": step_line, "stepCalls": [s_.strip() for s_ in step_line.split(";")],
}

# ── hands-on: backprop_check.py and output_backprop.txt ────────────────────────────────────────────────
out_lines = [l for l in out_txt.split("\n") if l.strip()]
assert len(out_lines) == 5
mo = [re.match(p_, l) for p_, l in zip([
    rf"^forward:  p = ({NUM}), loss = ({NUM})$",
    rf"^by hand:  ({NUM}) x ({NUM}) x ({NUM}) = ({NUM})$",
    rf"^PyTorch:  w.grad = ({NUM}), b.grad = ({NUM})$",
    rf"^nudge:    ({NUM})$",
    rf"^again:    w.grad = ({NUM})  \(added up\)$",
], out_lines)]
assert all(mo), out_lines
assert mo[0].group(1) == p_t and mo[0].group(2) == loss_t
assert [float(v) for v in mo[1].groups()[:3]] == [float(s_lp_t), float(s_pz_t), float(s_zw_t)] and mo[1].group(4) == bw_w_t
assert mo[2].group(1) == pt_w_t and mo[2].group(2) == pt_b_t
assert close(float(mo[3].group(1)), float(nw_f_t), 5e-5)          # the hands-on nudge is §0's forward difference, 4 decimals
assert close(float(mo[4].group(1)), g8[1], 1e-9)
check = {
    "forward": {"pText": mo[0].group(1), "lossText": mo[0].group(2)},
    "byHand": {"slopeTexts": list(mo[1].groups()[:3]), "resultText": mo[1].group(4)},
    "pytorch": {"wGradText": mo[2].group(1), "bGradText": mo[2].group(2)},
    "nudgeText": mo[3].group(1),
    "againText": mo[4].group(1),
    "gradientTexts": [mo[1].group(4), mo[2].group(1), mo[3].group(1)],
}
src_lines = hands_py.rstrip("\n").split("\n")
hands_code = [l for l in src_lines if l.strip() and not l.startswith("#")]


def bare(l):
    """Drop a trailing `# …` comment (not inside a string)."""
    q = None
    for i, ch in enumerate(l):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#":
            return l[:i].rstrip()
    return l


hands_bare = [bare(l) for l in hands_code]


def line_of(pred):
    idx = [i for i, l in enumerate(hands_code) if pred(l)]
    assert idx, "no matching line"
    return idx


check_lines = {
    "knobs": line_of(lambda l: "requires_grad=True" in l),
    "forward": line_of(lambda l: l.startswith("def forward") or "torch.sigmoid(w * x + b)" in l or "return p, -torch.log(p)" in l),
    "slopes": line_of(lambda l: l.startswith("slopes = "))[0],
    "byHandPrint": line_of(lambda l: 'print(f"by hand:' in l)[0],
    "backward": line_of(lambda l: l.startswith("loss.backward()"))[0],
    "nudge": line_of(lambda l: l.startswith("nudge = ") or "torch.no_grad()" in l or "change = forward(w + nudge" in l or 'print(f"nudge:' in l),
    "again": line_of(lambda l: l.startswith("forward(w, b)[1].backward()"))[0],
    "zero": line_of(lambda l: l.startswith("w.grad.zero_()"))[0],
}

# ── script audit (INFO): decimals the scripts quote that appear in none of the code outputs ────────────
if SCRIPTS:
    pool = (vd + "\n" + out_txt).replace("−", "-")
    pool_nums = set(re.findall(r"\d+(?:\.\d+)?(?:e-?\d+)?", pool.replace(",", "")))
    missing = {}
    for sp in SCRIPTS:
        txt = sp.read_text(encoding="utf-8").replace("−", "-").replace(" ", " ")
        for mm in re.finditer(r"`([^`]*)`", txt):
            if "gemini" in mm.group(1):                     # the voice model's name, not a number
                continue
            for t in re.findall(r"\d[\d,]*\.\d+(?:e-?\d+)?", mm.group(1)):
                tt = t.replace(",", "")
                if tt in pool_nums:
                    continue
                # also accept the same value with fewer or more trailing zeros (0.0550 = 0.055)
                if any(close(float(tt), float(p_), 1e-12) for p_ in pool_nums if re.fullmatch(r"\d+(?:\.\d+)?(?:e-?\d+)?", p_)):
                    continue
                missing.setdefault(t, set()).add(sp.name)
    for t, where in sorted(missing.items()):
        warnings.append(f"script number not found in the code outputs: {t} ({', '.join(sorted(where))})")

# ── write the TS ───────────────────────────────────────────────────────────────────────────────────────
emit("// Real outputs used on screen in AI10, generated from")
emit("// series/02-artificial-intelligence/ai10-backpropagation-how-networks-learn/code/{visual_data,output_backprop}.txt and")
emit("// backprop_check.py by the AI10 kit's converter (code/make_backprop_data.py <code dir> <this file>), which parses the .txt")
emit("// outputs and re-checks them against each other. GENERATED: never edit a number by hand; re-run the Python scripts, then")
emit("// the converter. Exception: §7's timings were measured once on our CPU; do NOT re-run visual_data.py (they change every run")
emit("// and the narration quotes them). Tag them `timed on our CPU`.")
emit("// Data: the handwritten digits bundled with scikit-learn (§7; UCI, CC BY 4.0). Made-up data (stated seeds): the one neuron's")
emit("// input (x = 3, answer 1), the four XOR inputs, AI09's two rings (§5, §6). `…Text` / `…Texts` fields are display strings")
emit("// exactly as printed (ASCII '-'; show them with `minus()` from aiNeurons.tsx, which swaps in U+2212). Fields marked")
emit("// DERIVED are formatted here from printed numbers (e.g. 4 decimals where a printed list dropped trailing zeros).")
emit()
emit("/** Rows of numbers as printed (a grid's rows run from the lowest x2 up). */")
emit("export type Grid = number[][];")
emit("/** A 2-2-1 network's per-gap matrices in NetworkDiagram's `weights` layout: [W1 (2 × 2), W2 (2 × 1)], W[i][j] = node i → node j. */")
emit("export type GapMatrices = number[][][];")
emit("/** The same shape as display strings. */")
emit("export type GapTexts = string[][][];")
emit("/** One of the four XOR inputs through the random start (§1). */")
emit("export type StartRow = {input: number[]; target: number; sums: number[]; sumTexts: string[]; hidden: number[]; hiddenTexts: string[]; p: number; pText: string; loss: number; lossText: string};")
emit("/** One input's own backward pass (§2): blame at the output and hidden neurons, and every gradient. */")
emit("export type ExampleBlame = {input: number[]; target: number; p: number; pText: string; outputBlame: number; outputBlameText: string; hiddenBlame: number[];")
emit("\tdW1: number[][]; db1: number[]; dW2: number[][]; db2: number[]; edgeGradients: GapMatrices; edgeTexts: GapTexts; biasGradTexts: (string[] | null)[]};")
emit("/** One printed training checkpoint (§4): loss and the four outputs (3 decimals). */")
emit("export type Checkpoint = {step: number; loss: number; lossText: string; outputs: number[]; outputTexts: string[]};")
emit("/** The nine knobs at a checkpoint (§4, 3 decimals), in XOR_TRAIN.knobs.order. */")
emit("export type KnobCheckpoint = {step: number; values: number[]; texts: string[]};")
emit("/** One line of the blame chart (§5): blame reaching hidden layers 1–10 and the output, relative to the output's (= 1). */")
emit("export type BlameSeries = {label: string; values: number[]; texts: string[]};")
emit("/** One CostRace lane pair (§7). `layersText` as printed ('64 -> 16 -> 10'; on screen draw → with ArrowGlyph, as CostRace does). */")
emit("export type CostNet = {layers: number[]; layersText: string; knobs: number; knobsText: string; backpropMs: number; backpropMsText: string;")
emit("\tforwardMs: number; forwardMsText: string; fbOverFText: string; nudgePasses: number; nudgePassesText: string; nudgeMs: number;")
emit("\tnudgeMsText?: string; nudgeSeconds?: number; nudgeSecondsText?: string; slowerText: string; maxDiffText: string; extrapolated: boolean;")
emit("\tsample?: {knobs: number; knobsText: string; ms: number; msText: string}};")
emit()

head("§0 one neuron as a computational graph (made-up example · x = 3, answer 1)")
emit("/** §0: the hands-on neuron, node by node. `forward` (4 decimals), each node's local `slopes`, the running products of the")
emit(" * backward pass, AI04's shortcut p − y, PyTorch's gradients, the nudge test (h = 0.0001), the chain felt directly (`ripple`: nudge")
emit(" * w by 0.001), one gradient-descent `step` (learning rate 0.1) and the two loss-vs-w `curves` (w −1 to 2 in steps of 0.05; b = −1.5")
emit(" * before the step, −1.45 after). `slopeChipTexts` (−2.00, 0.25, 3, 1) and `blameChipTexts` (2 decimals) are DERIVED, as the")
emit(" * script writes them. Checked: every forward value, slope, product, nudge, the step and all 122 curve points re-computed. */")
emit("export const CHAIN = " + ts(chain) + " as const;")
emit()

head("§1 the XOR network's random start (2 → 2 sigmoid → 1 sigmoid, torch.manual_seed(0))")
emit("/** §1: seed 0's starting knobs (4 decimals; `texts` as printed, `fixed4` DERIVED with trailing zeros: b2 0.1150) and its")
emit(" * forward pass for the four inputs (rows in XOR order 00, 01, 10, 11; mean log loss 0.7072; 2 of 4 right). Checked: each row's")
emit(" * sums, hidden outputs and p re-computed from the printed knobs. */")
emit("export const XOR_START = " + ts(xor_start) + " as const;")
emit("/** §1 as NetworkDiagram `weights`: [W1, W2] (violet edges by |w|, negative dashed). */")
emit("export const XOR_START_WEIGHTS: GapMatrices = " + ts([S["W1"], S["W2"]]) + ";")
emit("/** §1's biases as NetworkDiagram `biases` (display strings as printed; pass each through `minus()`). */")
emit("export const XOR_START_BIASES: (string[] | null)[] = " + ts([None, start_txt["b1"], start_txt["b2"]]) + ";")
emit()

head("§2 blame flowing backward for one example: input [1, 0], right answer 1")
emit("/** §2: the backward pass for input [1, 0]: output blame p − y = −0.5815, each hidden neuron's blame (weight × arriving × its")
emit(" * sigmoid slope), and every gradient. `edgeGradients` / `edgeTexts` are in NetworkDiagram's `weights` layout (edgeTexts DERIVED")
emit(" * to 4 decimals, exact zeros '0': the two edges from x2 = 0). `nodeBlame.sizes` is NetworkDiagram's `gradients` prop")
emit(" * ([[0.0349, 0.0338], [0.055, 0.0297], [0.5815]]). Checked: the hidden blame, dW2 = blame × hidden outputs, dW1 row 1 = db1, and")
emit(" * the inputs' blame re-computed; the forward values equal §1's row [1, 0]. */")
emit("export const BLAME_ONE = " + ts(blame_one) + " as const;")
emit("/** §2: the same backward pass for each of the four inputs, one at a time (XOR order). Their mean is §3's gradient (checked). */")
emit("export const BLAME_ALL: ExampleBlame[] = " + ts(blame_all) + ";")
emit()

head("§3 one full training step: forward, loss, backward (all 9 knobs), update")
emit("/** §3: the mean gradient over the four inputs (`grads`; `edgeGradients` / `edgeTexts` in NetworkDiagram's layout), the PyTorch")
emit(" * (5.6e-17) and nudge-test (6.9e-11, 18 forward passes) checks, the update at learning rate 1.0 (`newKnobs`), the outputs before")
emit(" * and after, and the loss 0.7072 → 0.6976. Checked: new = old − 1.0 × gradient for all 9, the outputs after re-computed from the")
emit(" * new knobs, the loss after from those outputs, and the gradients = the mean of BLAME_ALL. */")
emit("export const TRAIN_STEP = " + ts(train_step) + " as const;")
emit()

head("§4 training XOR from scratch (5,000 steps, learning rate 1.0, seed 0)")
emit("/** §4: the printed `checkpoints` (16), the 201-point `lossCurve` (every 25 steps, 0–5,000), the `plateau` (steps 10–525, loss")
emit(" * 0.6802–0.6937), the first step with all 4 right (782), the nine `knobs` at steps 0, 100, 500, 750, 1,000, 2,000, 5,000 (3 decimals;")
emit(" * `names` DERIVED: edge x1·h1 = W1[0][0], …, bias h1 = b1[0], out = b2), the `final` knobs (4 decimals), the four points' hidden")
emit(" * positions (`finalRows`, for FoldPlane `hidden`), the output's 0.5 line in the hidden space (`hiddenLine`: −11.646·h1 − 11.607·h2")
emit(" * + 17.182 = 0, i.e. h1 + h2 = 1.478), and the output over the input square (`grid`: x1, x2 −0.5…1.5 in steps of 0.1, `x` DERIVED;")
emit(" * rows from x2 = −0.5 up). Checked: the checkpoints against the curve, steps 0 / 1 against §1 / §3, the dials against §1 and the")
emit(" * final knobs, the final outputs, hidden positions and the whole grid re-computed from the final knobs, the plateau bounds. */")
emit("export const XOR_TRAIN = " + ts(xor_train) + " as const;")
emit("/** §4 as NetworkDiagram `weights`: the trained network's [W1, W2]. */")
emit("export const XOR_FINAL_WEIGHTS: GapMatrices = " + ts([F["W1"], F["W2"]]) + ";")
emit("/** §4's trained biases as NetworkDiagram `biases` (as printed). */")
emit("export const XOR_FINAL_BIASES: (string[] | null)[] = " + ts([None, final_txt["b1"], final_txt["b2"]]) + ";")
emit("/** §4: 100 random starts. `sigmoid.outcomes[seed]` (seeds 0–99) is real per seed (88 solve; the 12 stuck seeds and their final")
emit(" * outputs; 11 of 12 have two right and two frozen near 0.5). `relu` has COUNTS only (24 solve, 76 stuck, 57 of those with a dead")
emit(" * hidden neuron; `otherStuck` 19 DERIVED): a tile grid of it must be grouped by outcome, not by seed (say so on screen). */")
emit("export const SEEDS = " + ts(seeds) + " as const;")
emit()

head("§5 vanishing gradients: blame per layer in AI09's ten-layer ring network, at the start")
emit("/** §5: AI09's two rings (700 training points), [2, 8 × 10, 1]. `blame[k].values` = mean |blame| at hidden layers 1–10 and the")
emit(" * output, relative to the output's (BlameChart lines: sigmoid rose, reluHe amber, reluDouble violet; reluAi09 is AI09's own ReLU")
emit(" * start). `weightGrad` = mean |gradient| per weight layer. `avgSigmoidSlopeText` (0.24) is DERIVED (the mean of the 10 printed")
emit(" * slopes). Checked: shrink ×0.109 = (2.46e-10)^(1/10), the first / last ratios, 0.25^10. */")
emit("export const VANISH = " + ts(vanish) + " as const;")
emit("/** §5's network as NetworkDiagram `layers` (the ribbon above the BlameChart). */")
emit("export const RING_LAYERS: number[] = " + ts(vanish["layers"]) + ";")
emit()

head("§6 exploding gradients, and gradient clipping")
emit("/** §6: ReLU with doubled He weights: blame at hidden layer 1 = 82.5 × the output's (growth ×1.55 per layer), starting loss 87.27;")
emit(" * gradient norms by start (681 knobs, checked from the layer sizes); clip_grad_norm_(max_norm=1.0): 545.6 → 1.0000. `vsHeText`")
emit(" * DERIVED (82.5 / 0.0801). */")
emit("export const EXPLODE = " + ts(explode) + " as const;")
emit()

head("§7 why backprop: one backward pass vs a nudge test per knob (timed on our CPU, one thread)")
emit("/** §7: AI09's digits network shape (1,347 real training images). `small` (64 → 16 → 10, 1,210 knobs) is fully measured;")
emit(" * `large` (64 → 512 → 512 → 10, 301,066 knobs) measured the nudge test on 1,000 knobs and EXTRAPOLATED it (`extrapolated: true`:")
emit(" * always show the dashed `EXTRAPOLATED from 1,000 knobs` tag). `arithmetic` is not a measurement. Timings vary run to run: these")
emit(" * are the saved ones the narration quotes. Checked: knob counts from the layer sizes, the ratios, and the extrapolation. */")
emit("export const COST: {images: number; timedOnText: string; small: CostNet; large: CostNet; arithmetic: {knobsText: string; passesText: string; tag: string}} = " + ts(cost) + ";")
emit()

head("§8 autograd: the recorded graph and accumulating gradients")
emit("/** §8: PyTorch's recorded node names for the hands-on neuron (from the loss back toward w, and in forward order), w.grad after 1,")
emit(" * 2, 3 backward calls without zeroing (−1.5, −3.0, −4.5), after zero_() and one more backward (−1.5000), and the training-step")
emit(" * line. `ops` maps GraphChain's op nodes to their names (the −log node is two ops: Log, then Neg). Checked against §0 and the")
emit(" * hands-on's `again`. */")
emit("export const AUTOGRAD = " + ts(autograd) + " as const;")
emit()

head("hands-on (S15): backprop_check.py and output_backprop.txt")
emit("/** output_backprop.txt, parsed: the gradient three ways (`gradientTexts`: by hand, PyTorch, nudge = −1.5000, −1.5000, −1.4999)")
emit(" * and the doubled w.grad. Checked against §0 (forward, slopes, PyTorch, the w + 0.0001 nudge) and §8 (−3.0). */")
emit("export const CHECK = " + ts(check) + " as const;")
emit("/** code/output_backprop.txt, verbatim. */")
emit("export const CHECK_OUTPUT = [")
for l in out_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** code/backprop_check.py, every line verbatim (header comment and blank lines included). */")
emit("export const CHECK_SOURCE = [")
for l in src_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** The lines shown on screen: header comment and blank lines dropped, the rest verbatim. */")
emit("export const CHECK_CODE = [")
for l in hands_code:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** CHECK_CODE with the trailing `# …` comments removed (shorter lines for the Notebook; the code itself is verbatim). */")
emit("export const CHECK_CODE_BARE = [")
for l in hands_bare:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into CHECK_CODE / CHECK_CODE_BARE for S15's glows: the knobs, the forward function, the by-hand `slopes` line, its")
emit(" * print, `loss.backward()`, the nudge lines, the second backward (`again`) and `w.grad.zero_()`. */")
emit("export const CHECK_LINES = " + ts(check_lines) + " as const;")
emit()

OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
for s_ in info:
    print("INFO", s_)
for w_ in warnings:
    print("WARNING", w_)
