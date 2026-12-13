"""AI05: convert the real script outputs into remotion/src/episodes/ai05/fitData.ts.

Parses code/visual_data.txt, code/output_sweep.txt, code/output_leakage.txt and the two hands-on scripts, cross-checks
the numbers that appear in more than one file, and writes typed TypeScript consts. Nothing is typed by hand.

Run:  python -I make_fit_data.py <episode code dir> <out .ts path>
"""

import json
import re
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])


def lines_of(name):
    return [ln.rstrip("\r\n").replace("\r", "") for ln in (CODE / name).read_text(encoding="utf-8").split("\n")]


def strip_trailing_empty(ls):
    while ls and ls[-1] == "":
        ls = ls[:-1]
    return ls


VD = strip_trailing_empty(lines_of("visual_data.txt"))
SW = strip_trailing_empty(lines_of("output_sweep.txt"))
LK = strip_trailing_empty(lines_of("output_leakage.txt"))
SWEEP_PY = strip_trailing_empty(lines_of("degree_sweep.py"))
LEAK_PY = strip_trailing_empty(lines_of("leakage.py"))


def num(text):
    """'4,965,042.9' -> 4965042.9 ; '-0.0' -> 0."""
    v = float(text.replace(",", ""))
    if v == 0:
        v = 0.0
    if v.is_integer() and "." not in text and "e" not in text.lower():
        return int(v)
    return v


def ts_num(v):
    if isinstance(v, bool):
        raise TypeError(v)
    if isinstance(v, int):
        return str(v)
    if v == 0:
        return "0"
    r = repr(float(v))
    if r.endswith(".0"):
        r = r[:-2]
    return r


def ts_str(s):
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def ts(v, indent=0):
    """Compact TS literal (one line for arrays of scalars)."""
    if isinstance(v, str):
        return ts_str(v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return ts_num(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(ts(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {ts(x)}" for k, x in v.items()) + "}"
    raise TypeError(type(v))


def section(n):
    """Lines of '== n. ... ==' up to the next section header."""
    start = next(i for i, ln in enumerate(VD) if ln.startswith(f"== {n}."))
    end = next((i for i in range(start + 1, len(VD)) if VD[i].startswith("== ")), len(VD))
    return VD[start + 1 : end]


def after(sec, prefix):
    """The JSON on the line after the line that starts with `prefix` (stripped)."""
    i = next(i for i, ln in enumerate(sec) if ln.strip().startswith(prefix))
    return json.loads(sec[i + 1].strip())


def json_after_colon(line):
    return json.loads(line.split(": ", 1)[1].strip() if not line.strip().startswith("[") else line.strip())


def must(pattern, text):
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"no match for {pattern!r} in {text!r}")
    return m


def find(sec, pattern):
    for ln in sec:
        m = re.search(pattern, ln)
        if m:
            return m
    raise SystemExit(f"no line matches {pattern!r}")


def clock_hour(c):
    hh, mm = c.split(":")
    return round(int(hh) + int(mm) / 60, 3)


out = []
w = out.append

# ---------------------------------------------------------------- 1. the hidden rule and the orders
s1 = section(1)
formula_line = s1[0].strip()
noise_sd = num(must(r"standard deviation ([\d.]+) minutes", formula_line).group(1))
formula_text = must(r"minutes = (.*) \(standard", formula_line).group(1).replace(" x ", " × ")
m = find(s1, r"lunch rush peak (\d+:\d+) \((\d+) min\), afternoon lull (\d+:\d+) \((\d+) min\), dinner rush peak (\d+:\d+) \((\d+) min\)")
rushes = {
    "lunch": {"clock": m.group(1), "hour": clock_hour(m.group(1)), "minutes": num(m.group(2)), "minutesText": m.group(2)},
    "lull": {"clock": m.group(3), "hour": clock_hour(m.group(3)), "minutes": num(m.group(4)), "minutesText": m.group(4)},
    "dinner": {"clock": m.group(5), "hour": clock_hour(m.group(5)), "minutes": num(m.group(6)), "minutesText": m.group(6)},
}
rule_pts = after(s1, "hidden rule at 0.25 h steps")
orders = after(s1, "the 40 orders")
assert len(orders) == 40
m = find(s1, r"training orders span ([\d.]+) to ([\d.]+) \((\d+:\d+) to (\d+:\d+)\)")
span = {"from": num(m.group(1)), "to": num(m.group(2)), "fromClock": m.group(3), "toClock": m.group(4)}
counts = {k: sum(1 for o in orders if o[2] == k) for k in ("train", "val", "test")}
assert counts == {"train": 16, "val": 12, "test": 12}, counts

# ---------------------------------------------------------------- 2. the sweep (+ output_sweep.txt display strings)
s2 = section(2)
sweep_json = json.loads(find(s2, r"as JSON \[degree, train, validation\]: (.*)$").group(1))
sweep_rows = []
for ln in SW:
    m = re.match(r"degree\s+(\d+)\s+train\s+([\d.]+)\s+validation\s+([\d.,]+)$", ln)
    if m:
        sweep_rows.append({"degree": int(m.group(1)), "train": num(m.group(2)), "val": num(m.group(3)), "trainText": m.group(2), "valText": m.group(3)})
assert len(sweep_rows) == 15
for r, j in zip(sweep_rows, sweep_json):
    assert r["degree"] == j[0] and abs(r["train"] - j[1]) < 1e-9 and abs(r["val"] - j[2]) < 1e-9, (r, j)
best_deg = int(must(r"best on validation: degree (\d+)", "\n".join(SW)).group(1))
test_text = must(r"test error, opened once: ([\d.]+) minutes", "\n".join(SW)).group(1)
m = find(s2, r"best on validation: degree (\d+); its test error: ([\d.]+) \(validation said ([\d.]+)\)")
assert int(m.group(1)) == best_deg and m.group(2) == test_text
best_val_text = m.group(3)
m = find(s2, r"knobs \(weights incl\. the constant\) at degree 15: (\d+), training orders: (\d+)")
knobs = {"degree15": int(m.group(1)), "trainOrders": int(m.group(2))}

# ---------------------------------------------------------------- 3. three fits, validation predictions
s3 = section(3)
G = after(s3, "hours (11.00 to 23.00, step 0.05)")
preds = {d: after(s3, f"degree {d} predictions on those hours") for d in (1, 6, 15)}
for d in preds:
    assert len(preds[d]) == len(G) == 241
m = find(s3, r"degree 1 line: minutes = (-?[\d.]+) x hour \+ ([\d.]+)")
line_d1 = {"w": num(m.group(1)), "b": num(m.group(2)), "wText": m.group(1), "bText": m.group(2), "printed": m.group(0).split(": ", 1)[1]}
val_preds = []
for ln in s3:
    m = re.match(r"^\s+([\d.]+)\s+(\d+:\d+)\s+actual\s+([\d.]+)\s+d1\s+(\S+)\s+d6\s+(\S+)\s+d15\s+(\S+)$", ln)
    if m:
        val_preds.append({
            "hour": num(m.group(1)), "clock": m.group(2), "actual": num(m.group(3)), "d1": num(m.group(4)), "d6": num(m.group(5)), "d15": num(m.group(6)),
            "actualText": m.group(3), "d1Text": m.group(4), "d6Text": m.group(5), "d15Text": m.group(6),
        })
assert len(val_preds) == 12
vals = sorted([o for o in orders if o[2] == "val"], key=lambda o: o[0])
for vp, o in zip(val_preds, vals):
    assert abs(vp["hour"] - o[0]) < 1e-9 and abs(vp["actual"] - o[1]) < 1e-9, (vp, o)
zoom_index = next(i for i, vp in enumerate(val_preds) if vp["clock"] == "15:18")

# ---------------------------------------------------------------- 4. bias and variance, ghosts
s4 = section(4)
noise2 = num(find(s4, r"noise\^2 = ([\d.]+);").group(1))
assert noise2 == noise_sd ** 2
bv = []
for ln in s4:
    m = re.match(r"^\s+(\d+): bias\^2 ([\d.,]+), variance ([\d.,]+), total ([\d.,]+) \(typical miss ([\d.,]+) min\)$", ln)
    if m:
        bv.append({"degree": int(m.group(1)), "bias2": num(m.group(2)), "variance": num(m.group(3)), "total": num(m.group(4)), "typicalMiss": num(m.group(5)),
                   "bias2Text": m.group(2), "varianceText": m.group(3), "totalText": m.group(4), "typicalMissText": m.group(5)})
assert len(bv) == 15
bv_json = json.loads(find(s4, r"as JSON \[degree, bias\^2, variance, total\]: (.*)$").group(1))
for r, j in zip(bv, bv_json):
    assert r["degree"] == j[0] and abs(r["bias2"] - j[1]) < 1e-6 and abs(r["variance"] - j[2]) < 1e-6 and abs(r["total"] - j[3]) < 1e-6, (r, j)
GG = json.loads(find(s4, r"^\s+hours: (.*)$").group(1))
assert len(GG) == 121
ghost_order_hours = json.loads(find(s4, r"order hours: (.*)$").group(1))
rolls, ghost = [], {1: [], 6: [], 15: []}
ctx = None
for ln in s4:
    if "re-rolled minutes" in ln:
        ctx = "rolls"
        continue
    m = re.match(r"^\s+degree (\d+), one curve per roll:", ln)
    if m:
        ctx = int(m.group(1))
        continue
    m = re.match(r"^\s+roll (\d+): (\[.*\])$", ln)
    if m and ctx is not None:
        arr = json.loads(m.group(2))
        if ctx == "rolls":
            assert len(arr) == 16
            rolls.append(arr)
        else:
            assert len(arr) == 121
            ghost[ctx].append(arr)
assert len(rolls) == 8 and all(len(v) == 8 for v in ghost.values())
train_sorted = sorted([o[0] for o in orders if o[2] == "train"])
assert all(abs(a - b) < 1e-9 for a, b in zip(train_sorted, ghost_order_hours))

# ---------------------------------------------------------------- 5. regularization
s5 = section(5)
m = find(s5, r"no penalty: validation ([\d.,]+), largest \|weight\| ([\d.,]+), exactly-zero weights (\d+) of 15")
no_pen = {"valText": m.group(1), "val": num(m.group(1)), "largestText": m.group(2), "largest": num(m.group(2)), "zeros": int(m.group(3))}
assert no_pen["valText"] == sweep_rows[14]["valText"]
no_pen["weights"] = json.loads(find(s5, r"no-penalty weights for x\^1\.\.x\^15: (.*)$").group(1))
ridge_loss = find(s5, r"Ridge \(L2\): (loss = .*)$").group(1)
ridge = []
for ln in s5:
    m = re.match(r"^\s+alpha (\S+): validation ([\d.,]+), largest \|weight\| ([\d.,]+), exactly-zero weights (\d+) of 15$", ln)
    if m:
        ridge.append({"alpha": float(m.group(1)), "alphaText": m.group(1), "val": num(m.group(2)), "valText": m.group(2), "largest": num(m.group(3)), "largestText": m.group(3), "zeros": int(m.group(4))})
assert len(ridge) == 5
ridge_w = json.loads(find(s5, r"ridge alpha 0\.01 weights for x\^1\.\.x\^15: (.*)$").group(1))
ridge_pred = after(s5, "ridge alpha 0.01 predictions")
ridge_tiny_pred = after(s5, "ridge alpha 0.0001 predictions")
ridge_strong_pred = after(s5, "ridge alpha 10 predictions")
lasso_loss = find(s5, r"Lasso \(L1\): (loss = .*)$").group(1)
lasso = []
for ln in s5:
    m = re.match(r"^\s+alpha (\S+): validation ([\d.]+), exactly-zero weights (\d+) of 15, kept powers (\[.*\])$", ln)
    if m:
        lasso.append({"alpha": float(m.group(1)), "alphaText": m.group(1), "val": num(m.group(2)), "valText": m.group(2), "zeros": int(m.group(3)), "kept": json.loads(m.group(4))})
assert len(lasso) == 4
warnings_n = int(find(s5, r"convergence warnings: (\d+)").group(1))
lasso_w = [0.0 if v == 0 else v for v in json.loads(find(s5, r"lasso alpha 0\.01 weights for x\^1\.\.x\^15: (.*)$").group(1))]
lasso_pred = after(s5, "lasso alpha 0.01 predictions")
assert len(ridge_pred) == len(lasso_pred) == len(ridge_tiny_pred) == len(ridge_strong_pred) == 241
lasso_best = min(range(len(lasso)), key=lambda i: lasso[i]["val"])
assert lasso[lasso_best]["alphaText"] == "0.01"
assert [i + 1 for i, v in enumerate(lasso_w) if v != 0] == lasso[lasso_best]["kept"]
ridge_best = next(i for i, r in enumerate(ridge) if r["alphaText"] == "0.01")

# ---------------------------------------------------------------- 6. cross-validation
s6 = section(6)
fold_sizes = [int(x) for x in find(s6, r"fold sizes \(held out\): (.*)$").group(1).split(", ")]
cv = []
for ln in s6:
    m = re.match(r"^\s+degree (\d+): folds (.*?)  mean (\S+)$", ln)
    if m:
        texts = m.group(2).split(", ")
        cv.append({"degree": int(m.group(1)), "folds": [num(t) for t in texts], "foldTexts": texts, "mean": num(m.group(3)), "meanText": m.group(3)})
assert len(cv) == 15 and all(len(r["folds"]) == 5 for r in cv)
cv_best = int(find(s6, r"best by cross-validation: degree (\d+)").group(1))

# ---------------------------------------------------------------- 7. more data vs a simpler model
s7 = section(7)
learning = []
for ln in s7:
    m = re.match(r"^\s+degree (\d+): (.*)$", ln)
    if m:
        stops = []
        for part in m.group(2).split(" | "):
            mm = must(r"^(\d+) orders: train ([\d.,]+), new ([\d.,]+)$", part)
            n = int(mm.group(1))
            stops.append({"n": n, "nText": f"{n:,}", "train": num(mm.group(2)), "trainText": mm.group(2), "fresh": num(mm.group(3)), "freshText": mm.group(3)})
        learning.append({"degree": int(m.group(1)), "stops": stops})
assert [r["degree"] for r in learning] == [1, 6, 15]
m = find(s7, r"the floor \(the noise itself\): ([\d.]+) minutes; the hidden rule on the 1,000 fresh orders: ([\d.]+)")
floor = {"noise": num(m.group(1)), "noiseText": m.group(1), "ruleText": m.group(2), "rule": num(m.group(2))}
m = find(s7, r"error measured on ([\d,]+) fresh orders")
fresh_n_text = m.group(1)

# ---------------------------------------------------------------- noise lab (leakage.py + output_leakage.txt)
src = "\n".join(LEAK_PY)
m = must(r"rng\.normal\(size=\((\d+), (\d+)\)\)", src)
rows_n, cols_n = int(m.group(1)), int(m.group(2))
train_rows = int(must(r"\.fit\(X\[:(\d+)\], y\[:\1\]\)", src).group(1))
k = int(must(r"SelectKBest\(k=(\d+)\)", src).group(1))
cv_k = int(must(r"cv=(\d+)", src).group(1))
out_l = "\n".join(LK)
train_acc = must(r"training accuracy: (\d+%)", out_l).group(1)
m = must(r"accuracy on (\d+) new rows: (\d+%)", out_l)
new_rows, new_acc = int(m.group(1)), m.group(2)
assert new_rows == rows_n - train_rows


def cv_line(name):
    m = must(rf"(?m)^{name} cross-validation: ([\d.]+%)\s+folds: (.*)$", out_l)
    texts = m.group(2).split(", ")
    return {"meanText": m.group(1), "mean": round(float(m.group(1)[:-1]) / 100, 6), "foldTexts": texts, "folds": [round(float(t[:-1]) / 100, 6) for t in texts]}


leaky, pipe = cv_line("leaky"), cv_line("pipeline")
assert len(leaky["folds"]) == cv_k == len(pipe["folds"])


def shown_code(lines):
    """Same convention as AI04's SPAM_CODE: drop the header comment block and blank lines; keep everything else verbatim."""
    first = next(i for i, ln in enumerate(lines) if ln and not ln.startswith("#"))
    return [ln for ln in lines[first:] if ln.strip() != ""]


# ================================================================ write TS
VDP = "series/02-artificial-intelligence/ai05-overfitting-bias-variance-regularization/code"
w("// Real outputs used on screen in AI05, converted mechanically (not hand-typed) from")
w(f"// {VDP}/{{visual_data,output_sweep,output_leakage}}.txt and the two hands-on scripts.")
w("// Never edit a number here by hand: re-run the Python scripts, then regenerate this file with the converter.")
w("// Display strings (`…Text`) are exactly as printed (ASCII '-' minus, thousands commas); use `uminus()` for an on-screen")
w("// minus sign (U+2212). Both datasets are MADE UP: the 40 delivery orders (tag \"made-up data\") and the noise lab")
w("// (tag \"made-up data · pure noise\").")
w("")
w("/** [hour, minutes]: a point on a curve (hour of day as a decimal, 13.5 = 13:30). */")
w("export type XY = [number, number];")
w("export type OrderKind = 'train' | 'val' | 'test';")
w("/** One made-up delivery order: when it was placed (decimal hour), how long it took, and which set it is in. */")
w("export type Order = {hour: number; minutes: number; kind: OrderKind};")
w("")
w("/** On-screen minus: '-3,795.0' → '−3,795.0' (U+2212, which the fonts cover). */")
w("export const uminus = (s: string) => s.replace(/-(?=[\\d.])/g, '\\u2212');")
w("const zip = (xs: readonly number[], ys: readonly number[]): XY[] => xs.map((x, i) => [x, ys[i]]);")
w("")
w("// ── §1 The hidden rule (made up) ───────────────────────────────────────────────────────────────────────────────")
w("")
w("/** visual_data.txt §1: `minutes = 30 + 10 x sin(hour + 0.6) + noise`, noise standard deviation 3 minutes.")
w(" *  `formulaText` is the printed formula with × for x; `noise2` = noise² (the floor no model can beat, in minutes²). */")
w("export const RULE = " + ts({"printed": formula_line, "formulaText": formula_text, "noiseSd": noise_sd, "noiseSdText": ts_num(noise_sd), "noise2": noise2, "noise2Text": ts_num(noise2)}) + " as const;")
w("/** visual_data.txt §1: the rule's peaks and lull. `hour` is the printed clock as a decimal (for placing labels). */")
w("export const RUSHES = {")
for key, r in rushes.items():
    w(f"\t{key}: {ts(r)},")
w("} as const;")
w("/** visual_data.txt §1: the hidden rule at 0.25 h steps, 11:00 to 23:00 (draw it as the dashed green curve). */")
w("export const RULE_POINTS: XY[] = " + ts(rule_pts) + ";")
w("")
w("/** visual_data.txt §1: the 40 orders, sorted by hour. 16 train (filled cyan), 12 val (hollow rings), 12 test (slate, locked). */")
w("export const ORDERS: Order[] = [")
for o in orders:
    w(f"\t{{hour: {ts_num(o[0])}, minutes: {ts_num(o[1])}, kind: {ts_str(o[2])}}},")
w("];")
w("/** The split (degree_sweep.py: `np.split(rng.permutation(40), [16, 28])`). */")
w("export const SPLIT = " + ts(counts) + " as const;")
w("/** visual_data.txt §1: the training orders span 11:20 to 22:58 (bias² and variance are measured over this span). */")
w("export const TRAIN_SPAN = " + ts(span) + " as const;")
w("")
w("// ── §2 The degree sweep ─────────────────────────────────────────────────────────────────────────────────────────")
w("")
w("export type SweepRow = {degree: number; train: number; val: number; trainText: string; valText: string};")
w("/** output_sweep.txt (= visual_data.txt §2): typical miss in minutes (RMSE) on the 16 training and 12 validation orders. */")
w("export const SWEEP: SweepRow[] = [")
for r in sweep_rows:
    w("\t" + ts(r) + ",")
w("];")
w("/** output_sweep.txt: best on validation, and the test error opened once (visual_data.txt §2: \"validation said 3.3\"). */")
w("export const BEST = " + ts({"degree": best_deg, "val": num(best_val_text), "valText": best_val_text, "test": num(test_text), "testText": test_text}) + " as const;")
w("/** visual_data.txt §2: knobs (weights incl. the constant) at degree 15, and the number of training orders. */")
w("export const KNOBS = " + ts(knobs) + " as const;")
w("")
w("// ── §3 Three fits to draw (degree 1, 6, 15) + the regularized fits on the same hours ──────────────────────────────")
w("")
w("/** visual_data.txt §3: the hours every fit is sampled on, 11.00 to 23.00 step 0.05 (241 values). */")
w("export const FIT_HOURS: number[] = " + ts(G) + ";")
w("/** Predictions (minutes) on FIT_HOURS: visual_data.txt §3 (d1, d6, d15) and §5 (ridge α 0.01 / 0.0001 / 10, lasso α 0.01). */")
w("export const FIT_PRED = {")
w("\td1: " + ts(preds[1]) + ",")
w("\td6: " + ts(preds[6]) + ",")
w("\td15: " + ts(preds[15]) + ",")
w("\tridge: " + ts(ridge_pred) + ",")
w("\tridgeTiny: " + ts(ridge_tiny_pred) + ",  // ridge alpha 0.0001")
w("\tridgeStrong: " + ts(ridge_strong_pred) + ",  // ridge alpha 10: too strong, underfits")
w("\tlasso: " + ts(lasso_pred) + ",")
w("};")
w("/** The same fits as [hour, minutes] point lists, ready for `FitPanel` curves. */")
w("export const FIT_CURVE: Record<keyof typeof FIT_PRED, XY[]> = {")
for key in ("d1", "d6", "d15", "ridge", "ridgeTiny", "ridgeStrong", "lasso"):
    w(f"\t{key}: zip(FIT_HOURS, FIT_PRED.{key}),")
w("};")
w("/** visual_data.txt §3: the degree-1 line. `printed` is verbatim. */")
w("export const LINE_D1 = " + ts(line_d1) + " as const;")
w("")
w("export type ValPrediction = {hour: number; clock: string; actual: number; d1: number; d6: number; d15: number; actualText: string; d1Text: string; d6Text: string; d15Text: string};")
w("/** visual_data.txt §3: each validation order (sorted by hour) and what degree 1 / 6 / 15 predict. Texts as printed. */")
w("export const VAL_PREDICTIONS: ValPrediction[] = [")
for vp in val_preds:
    w("\t" + ts(vp) + ",")
w("];")
w(f"/** The 15:18 order: actual 34.2 min, degree 15 predicts -3,795.0 (S05 zoom, Short S04). */")
w(f"export const ZOOM_ORDER = VAL_PREDICTIONS[{zoom_index}];")
w("")
w("// ── §4 Bias and variance (exact, over TRAIN_SPAN) + the ghost fits ───────────────────────────────────────────────")
w("")
w("export type BiasVarianceRow = {degree: number; bias2: number; variance: number; total: number; typicalMiss: number; bias2Text: string; varianceText: string; totalText: string; typicalMissText: string};")
w("/** visual_data.txt §4: bias², variance and total (= bias² + variance + noise², noise² = 9), minutes², per degree. */")
w("export const BIAS_VARIANCE: BiasVarianceRow[] = [")
for r in bv:
    w("\t" + ts(r) + ",")
w("];")
w("/** visual_data.txt §4: the ghost fits' hours, 11.0 to 23.0 step 0.1 (121 values). */")
w("export const GHOST_HOURS: number[] = " + ts(GG) + ";")
w("/** visual_data.txt §4: the 16 training order times, sorted (the same times in every re-roll). */")
w("export const GHOST_ORDER_HOURS: number[] = " + ts(ghost_order_hours) + ";")
w("/** visual_data.txt §4: 8 re-rolls of the random delays: minutes for GHOST_ORDER_HOURS, roll by roll. */")
w("export const GHOST_ROLLS: number[][] = [")
for r in rolls:
    w("\t" + ts(r) + ",")
w("];")
w("/** visual_data.txt §4: one fit per roll (8 each) for degree 1, 6 and 15, predictions on GHOST_HOURS. */")
w("export const GHOST_PRED: Record<1 | 6 | 15, number[][]> = {")
for d in (1, 6, 15):
    w(f"\t{d}: [")
    for arr in ghost[d]:
        w("\t\t" + ts(arr) + ",")
    w("\t],")
w("};")
w("/** GHOST_PRED as [hour, minutes] point lists, ready for `FitPanel` ghosts. */")
w("export const GHOST_CURVES: Record<1 | 6 | 15, XY[][]> = {")
for d in (1, 6, 15):
    w(f"\t{d}: GHOST_PRED[{d}].map((ys) => zip(GHOST_HOURS, ys)),")
w("};")
w("")
w("// ── §5 Regularization on the degree-15 model (hour rescaled to −1…1) ─────────────────────────────────────────────")
w("")
w("/** visual_data.txt §5: no penalty (α = 0). `weights` for x¹…x¹⁵ (x = (hour − 17) / 6), as printed. */")
w("export const NO_PENALTY = " + ts(no_pen) + " as const;")
w("/** visual_data.txt §5, verbatim. */")
w("export const RIDGE_LOSS_TEXT = " + ts_str(ridge_loss) + ";")
w("export type RidgeRow = {alpha: number; alphaText: string; val: number; valText: string; largest: number; largestText: string; zeros: number};")
w("/** visual_data.txt §5: Ridge (L2) at each α: validation error, largest |weight|, exactly-zero weights of 15. */")
w("export const RIDGE: RidgeRow[] = [")
for r in ridge:
    w("\t" + ts(r) + ",")
w("];")
w("/** visual_data.txt §5: the ridge α 0.01 weights for x¹…x¹⁵ (its curve is FIT_CURVE.ridge). */")
w(f"export const RIDGE_BEST = {{...RIDGE[{ridge_best}], weights: " + ts(ridge_w) + "};")
w("/** visual_data.txt §5, verbatim. */")
w("export const LASSO_LOSS_TEXT = " + ts_str(lasso_loss) + ";")
w("export type LassoRow = {alpha: number; alphaText: string; val: number; valText: string; zeros: number; kept: number[]};")
w("/** visual_data.txt §5: Lasso (L1) at each α: validation error, exactly-zero weights of 15, the powers it kept. */")
w("export const LASSO: LassoRow[] = [")
for r in lasso:
    w("\t" + ts(r) + ",")
w("];")
w("/** visual_data.txt §5: the best lasso setting of the four (α 0.01) with its weights for x¹…x¹⁵ (printed -0.0 → 0). */")
w(f"export const LASSO_BEST = {{...LASSO[{lasso_best}], weights: " + ts(lasso_w) + "};")
w("/** visual_data.txt §5: convergence warnings while fitting the lasso. */")
w(f"export const LASSO_WARNINGS = {warnings_n};")
w("")
w("// ── §6 Cross-validation: 5 folds over the 28 train + validation orders ───────────────────────────────────────────")
w("")
w("/** visual_data.txt §6: held-out fold sizes. */")
w("export const CV_FOLD_SIZES: number[] = " + ts(fold_sizes) + ";")
w("export type CvRow = {degree: number; folds: number[]; foldTexts: string[]; mean: number; meanText: string};")
w("/** visual_data.txt §6: the error on each held-out fold and the mean, per degree. Texts as printed. */")
w("export const CV: CvRow[] = [")
for r in cv:
    w("\t" + ts(r) + ",")
w("];")
w(f"/** visual_data.txt §6: best by cross-validation. */")
w(f"export const CV_BEST = {cv_best};")
w("")
w("// ── §7 More data vs a simpler model ─────────────────────────────────────────────────────────────────────────────")
w("")
w("export type LearningStop = {n: number; nText: string; train: number; trainText: string; fresh: number; freshText: string};")
w(f"/** visual_data.txt §7: trained on n orders, error on {fresh_n_text} fresh orders. `nText` adds a thousands comma. */")
w("export const LEARNING: {degree: 1 | 6 | 15; stops: LearningStop[]}[] = [")
for r in learning:
    w(f"\t{{degree: {r['degree']}, stops: [")
    for st in r["stops"]:
        w("\t\t" + ts(st) + ",")
    w("\t]},")
w("];")
w("/** visual_data.txt §7: the floor (the noise itself) and the hidden rule's own error on the fresh orders. */")
w("export const LEARNING_FLOOR = " + ts({**floor, "freshText": fresh_n_text}) + " as const;")
w("")
w("// ── The noise lab and the leak (leakage.py, output_leakage.txt) ─────────────────────────────────────────────────")
w("")
w("/** leakage.py: the made-up noise (rows × columns of random numbers, coin-flip labels), the 100/100 split, k and cv. */")
w("export const NOISE_LAB = " + ts({"rows": rows_n, "rowsText": f"{rows_n:,}", "cols": cols_n, "colsText": f"{cols_n:,}", "trainRows": train_rows, "newRows": new_rows, "k": k, "cv": cv_k, "trainAccText": train_acc, "newAccText": new_acc}) + " as const;")
w("/** output_leakage.txt: leaky cross-validation (selection on all rows) vs the pipeline (selection inside each fold). */")
w("export const LEAK = {")
w("\tleaky: " + ts(leaky) + ",")
w("\tpipeline: " + ts(pipe) + ",")
w("} as const;")
w("")
w("// ── Hands-on code and output ────────────────────────────────────────────────────────────────────────────────────")
w("")
w("/** code/output_sweep.txt, verbatim. */")
w("export const SWEEP_OUTPUT = [")
for ln in SW:
    w("\t" + json.dumps(ln, ensure_ascii=False) + ",")
w("];")
w("/** code/degree_sweep.py, the lines shown on screen (header comments and blank lines dropped, as AI04's SPAM_CODE). */")
w("export const SWEEP_CODE = [")
for ln in shown_code(SWEEP_PY):
    w("\t" + json.dumps(ln, ensure_ascii=False) + ",")
w("];")
w("/** code/degree_sweep.py, the whole file, verbatim (blank lines kept as ''). */")
w("export const SWEEP_SOURCE = [")
for ln in SWEEP_PY:
    w("\t" + json.dumps(ln, ensure_ascii=False) + ",")
w("];")
w("/** code/output_leakage.txt, verbatim. */")
w("export const LEAK_OUTPUT = [")
for ln in LK:
    w("\t" + json.dumps(ln, ensure_ascii=False) + ",")
w("];")
w("/** code/leakage.py, the lines shown on screen (header comments and blank lines dropped). */")
w("export const LEAK_CODE = [")
for ln in shown_code(LEAK_PY):
    w("\t" + json.dumps(ln, ensure_ascii=False) + ",")
w("];")
w("/** code/leakage.py, the whole file, verbatim. */")
w("export const LEAK_SOURCE = [")
for ln in LEAK_PY:
    w("\t" + json.dumps(ln, ensure_ascii=False) + ",")
w("];")
w("")

OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(out)} lines)")
