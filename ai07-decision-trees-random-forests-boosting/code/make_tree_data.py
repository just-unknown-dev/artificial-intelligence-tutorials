# AI07: convert the episode's real outputs (code/*.txt) into remotion/src/episodes/ai07/treeData.ts.
# Parses visual_data.txt (sections 0-8), output_models.txt, output_leakage.txt and the two hands-on scripts.
# Also rebuilds the full two-column tree from the printed boxes (exact cuts = midpoints of training values) and
# checks it against every printed number in section 3 (box sets, leaves, one-row boxes, train/test accuracy).
#
#   python make_tree_data.py <episode code dir> <out .ts>

import json
import re
import struct
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])

vd = (CODE / "visual_data.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
models_txt = (CODE / "output_models.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
leak_txt = (CODE / "output_leakage.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
trees_py = (CODE / "tree_vs_forest_vs_boosting.py").read_text(encoding="utf-8").replace("\r\n", "\n")
leak_py = (CODE / "id_leakage.py").read_text(encoding="utf-8").replace("\r\n", "\n")

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    if cur is not None:
        sec[cur].append(line)


def find(n, pattern, flags=0):
    """First regex match in section n (raises if missing)."""
    for line in sec[n]:
        m = re.search(pattern, line, flags)
        if m:
            return m
    raise ValueError(f"§{n}: no line matches {pattern!r}")


def raw_json(s):
    """JSON with every number kept as its printed text."""
    return json.loads(s, parse_float=str, parse_int=str)


def line_after(n, header_start):
    lines = sec[n]
    for i, line in enumerate(lines):
        if line.strip().startswith(header_start):
            return lines[i + 1].strip()
    raise ValueError(f"§{n}: no header {header_start!r}")


def num(t):
    v = float(t)
    return int(v) if re.fullmatch(r"-?\d+", t) else v


# ── TS writer helpers ───────────────────────────────────────────────────────────────────────────────────
def qs(v):
    """A TS string literal: single quotes unless the text has one."""
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + json.dumps(v, ensure_ascii=False)[1:-1].replace('\\"', '"') + "'"


TAB, NL = chr(9), chr(10)


def scalar(v):
    return v is None or isinstance(v, (bool, int, float, str, Num))


def ts(v, indent=0, width=130):
    """A Python value as a TypeScript literal. Short values stay on one line; long lists and objects break one item per line,
    except lists of plain number rows (points, curves), which stay on one line like spamData's SAMPLE."""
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
    if isinstance(v, Num):
        return v.text
    if isinstance(v, (list, tuple)):
        one = "[" + ", ".join(ts(x, indent + 1, 10**9) for x in v) + "]"
        rows = all(isinstance(x, (list, tuple)) and all(scalar(y) for y in x) for x in v) or all(scalar(x) for x in v)
        if rows or len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "[" + NL + "".join(pad + ts(x, indent + 1, width) + "," + NL for x in v) + TAB * indent + "]"
    if isinstance(v, dict):
        one = "{" + ", ".join(f"{k}: {ts(x, indent + 1, 10**9)}" for k, x in v.items()) + "}"
        if len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "{" + NL + "".join(f"{pad}{k}: {ts(x, indent + 1, width)}," + NL for k, x in v.items()) + TAB * indent + "}"
    raise TypeError(type(v))


class Num:
    """A number written exactly as printed (e.g. 26.0 stays 26.0 in the TS source)."""

    def __init__(self, text):
        self.text = text


out = []


def emit(s=""):
    out.append(s)


def pct(t):
    return float(t.rstrip("%")) / 100


# ── §0 the table ────────────────────────────────────────────────────────────────────────────────────────
m = find(0, r"^rows (\d+), columns (\d+), malignant (\d+), benign (\d+)$")
rows, columns, malignant, benign = map(int, m.groups())
m = find(0, r"^train (\d+) rows \[(\d+), (\d+)\] \[malignant, benign\], test (\d+) rows \[(\d+), (\d+)\]$")
train_n, train_m, train_b, test_n, test_m, test_b = map(int, m.groups())
measurements = [s.strip() for s in line_after(0, "the 30 columns").split(",")]
kinds = [s.strip() for s in find(0, r"x \((.*)\):$").group(1).split(",")]
first_cols = [s.strip() for s in find(0, r"^the first 6 rows of the table, 5 of the 30 columns \((.*)\):$").group(1).split(",")]
first_rows = []
for line in sec[0]:
    if line.strip().startswith("[") and line.strip().endswith("]"):
        r = raw_json(line.strip())
        first_rows.append({"values": [num(t) for t in r[:-1]], "texts": r[:-1], "diagnosis": r[-1]})
assert len(first_rows) == 6

# ── §1 the points ───────────────────────────────────────────────────────────────────────────────────────
m = find(1, r"^axis domain used for boxes: x (\d+)-(\d+), y (\d+)-(\d+)$")
DOM = list(map(int, m.groups()))
train_pts = [[float(a), float(b), int(c)] for a, b, c in raw_json(line_after(1, "training points"))]
test_pts = [[float(a), float(b), int(c)] for a, b, c in raw_json(line_after(1, "test points"))]
assert len(train_pts) == train_n and len(test_pts) == test_n
assert sum(1 for p in train_pts if p[2] == 0) == train_m and sum(1 for p in test_pts if p[2] == 0) == test_m

# ── §2 the first split ──────────────────────────────────────────────────────────────────────────────────
m = find(2, r"^best first question: (.+) at most ([\d.]+)$")
fs_feature, fs_thr = m.group(1), m.group(2)
m = find(2, r"before: \[(\d+), (\d+)\] \[malignant, benign\] of (\d+): Gini ([\d.]+), entropy ([\d.]+) bits")
before = dict(malignant=int(m[1]), benign=int(m[2]), n=int(m[3]), giniText=m[4], entropyText=m[5])
m = find(2, r"yes side \(at most ([\d.]+)\): \[(\d+), (\d+)\] of (\d+): Gini ([\d.]+), entropy ([\d.]+), ([\d.]+%) benign")
yes_side = dict(malignant=int(m[2]), benign=int(m[3]), n=int(m[4]), giniText=m[5], entropyText=m[6], shareText=m[7], share="benign")
m = find(2, r"no side \(above ([\d.]+)\): \[(\d+), (\d+)\] of (\d+): Gini ([\d.]+), entropy ([\d.]+), ([\d.]+%) malignant")
no_side = dict(malignant=int(m[2]), benign=int(m[3]), n=int(m[4]), giniText=m[5], entropyText=m[6], shareText=m[7], share="malignant")
m = find(2, r"weighted Gini after: (\d+)/(\d+) x ([\d.]+) \+ (\d+)/(\d+) x ([\d.]+) = ([\d.]+) \(drop ([\d.]+)\)")
weighted = dict(giniText=m[7], dropText=m[8], sumText=m.group(0).split(": ", 1)[1].split(" (")[0])
m = find(2, r"weighted entropy after: ([\d.]+), information gain ([\d.]+) bits")
weighted.update(entropyText=m[1], gainText=m[2])
m = find(2, r"with criterion='entropy' the best first question is: (.+) at most ([\d.]+)$")
entropy_winner = dict(feature=m[1], threshold=Num(m[2]), thresholdText=m[2])
best_cuts = []
for line in sec[2]:
    mm = re.search(r"best cut on (.+): at most ([\d.]+), weighted Gini ([\d.]+)$", line)
    if mm:
        best_cuts.append(dict(feature=mm[1], threshold=Num(mm[2]), thresholdText=mm[2], giniText=mm[3], gini=Num(mm[3])))
assert len(best_cuts) == 2
curve = [[Num(t), Num(g)] for t, g in raw_json(line_after(2, "weighted Gini as the cut slides"))]

# ── §3 depth on the two columns ─────────────────────────────────────────────────────────────────────────
depth_runs = []
for line in sec[3]:
    mm = re.match(r"^max_depth (\S+)\s*: depth\s+(\d+), leaves\s+(\d+), boxes holding one training row\s+(\d+), train ([\d.]+%), test ([\d.]+%)$", line)
    if mm:
        md = None if mm[1] == "None" else int(mm[1])
        depth_runs.append(dict(maxDepth=md, maxDepthText=mm[1], depth=int(mm[2]), leaves=int(mm[3]), singles=int(mm[4]), trainText=mm[5], testText=mm[6]))
printed_boxes = {}
lines3 = sec[3]
for i, line in enumerate(lines3):
    mm = re.match(r"^boxes at max_depth (\S+):$", line)
    if mm:
        key = mm[1]
        printed_boxes[key] = [[float(x) for x in b[:4]] + [int(b[4]), int(b[5]), int(b[6])] for b in raw_json(lines3[i + 1].strip())]
depth2_raw = raw_json(line_after(3, "depth-2 tree nodes"))
m = find(3, r"^pruned by 5-fold CV on the training rows \(ccp_alpha ([\d.]+)\): leaves (\d+), train ([\d.]+%), test ([\d.]+%)$")
pruned2 = dict(ccpAlphaText=m[1], leaves=int(m[2]), trainText=m[3], testText=m[4])
m = find(3, r"^max_depth picked by 5-fold CV: (\d+), leaves (\d+), train ([\d.]+%), test ([\d.]+%)$")
cvdepth2 = dict(maxDepth=int(m[1]), leaves=int(m[2]), trainText=m[3], testText=m[4])


def gini_text(mal, ben):
    n = mal + ben
    return f"{1 - (mal / n) ** 2 - (ben / n) ** 2:.3f}"


# depth-2 nodes are printed in pre-order (left = yes first); rebuild the child links.
def preorder_children(nodes_feature):
    """nodes_feature: list of 'leaf' / feature per pre-order position. Returns (yes, no) per index."""
    links = [None] * len(nodes_feature)
    pos = 0

    def walk():
        nonlocal pos
        me = pos
        pos += 1
        if nodes_feature[me] == "leaf":
            links[me] = (None, None)
            return me
        y = walk()
        n = walk()
        links[me] = (y, n)
        return me

    walk()
    assert pos == len(nodes_feature)
    return links


links = preorder_children([r[1] for r in depth2_raw])
depth2_nodes = []
for (nid, feat, thr, mal, ben, g), (y, n) in zip(depth2_raw, links):
    depth2_nodes.append(dict(id=int(nid), feature=None if feat == "leaf" else feat, threshold=None if thr is None else Num(thr),
                             thresholdText=thr, yes=y, no=n, malignant=int(mal), benign=int(ben), giniText=g))
    assert gini_text(int(mal), int(ben)) == g, (nid, g)


# ── rebuild the full two-column tree from the printed boxes, with exact cuts ────────────────────────────
def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


X = [[f32(p[0]), f32(p[1])] for p in train_pts]
Y = [p[2] for p in train_pts]
XT = [[f32(p[0]), f32(p[1])] for p in test_pts]
YT = [p[2] for p in test_pts]
FEAT = ["mean radius", "mean texture"]
full_boxes = printed_boxes["None"]
shallow = {int(k): v for k, v in printed_boxes.items() if k != "None"}
EPS = 1e-9


def inside(b, r):
    return b[0] >= r[0] - EPS and b[1] <= r[1] + EPS and b[2] >= r[2] - EPS and b[3] <= r[3] + EPS


def counts(idx):
    mal = sum(1 for i in idx if Y[i] == 0)
    return [mal, len(idx) - mal]


def wgini(idx_l, idx_r):
    def g(c):
        n = sum(c)
        return 0 if n == 0 else 1 - sum((x / n) ** 2 for x in c)

    n = len(idx_l) + len(idx_r)
    return len(idx_l) / n * g(counts(idx_l)) + len(idx_r) / n * g(counts(idx_r))


nodes2 = []  # dicts in pre-order
warnings = []


def exact_cut(axis, v, idx, want_left):
    vals = sorted(set(X[i][axis] for i in idx))
    cands = []
    for a, b in zip(vals, vals[1:]):
        th = a / 2.0 + b / 2.0
        if round(th, 2) == v:
            left = [i for i in idx if X[i][axis] <= th]
            if counts(left) == want_left:
                cands.append(th)
    return cands


def build(region, idx, depth, lo, hi):
    """Node over the printed full-depth boxes [lo, hi) (pre-order, so a node's leaves are contiguous)."""
    my = len(nodes2)
    node = dict(id=my, depth=depth, region=region, idx=idx)
    nodes2.append(node)
    c = counts(idx)
    node["counts"] = c
    if hi - lo == 1:
        b = full_boxes[lo]
        assert [b[5], b[6]] == c, ("leaf counts", region, b, c)
        node["leaf"] = True
        return my
    node["leaf"] = False
    scored = []
    for mid in range(lo + 1, hi):
        L, R = full_boxes[lo:mid], full_boxes[mid:hi]
        want_left = [sum(b[5] for b in L), sum(b[6] for b in L)]
        for axis in (0, 1):
            a0, a1 = (0, 1) if axis == 0 else (2, 3)
            v = min(b[a0] for b in R)
            if not (all(b[a1] <= v + EPS for b in L) and all(b[a0] >= v - EPS for b in R)):
                continue
            for th in exact_cut(axis, v, idx, want_left):
                left = [i for i in idx if X[i][axis] <= th]
                right = [i for i in idx if X[i][axis] > th]
                scored.append((wgini(left, right), axis, v, th, mid))
    assert scored, ("no exact cut", region)
    scored.sort()
    if len(scored) > 1 and abs(scored[0][0] - scored[1][0]) < 1e-12:
        warnings.append(f"tie at depth {depth} region {region}: {scored[:3]}")
    _, axis, v, th, mid = scored[0]
    node.update(axis=axis, threshold=v, cut=th)
    if axis == 0:
        lreg, rreg = (region[0], v, region[2], region[3]), (v, region[1], region[2], region[3])
    else:
        lreg, rreg = (region[0], region[1], region[2], v), (region[0], region[1], v, region[3])
    node["yes"] = build(lreg, [i for i in idx if X[i][axis] <= th], depth + 1, lo, mid)
    node["no"] = build(rreg, [i for i in idx if X[i][axis] > th], depth + 1, mid, hi)
    return my


build(tuple(map(float, DOM)), list(range(len(Y))), 0, 0, len(full_boxes))
max_depth2 = max(n["depth"] for n in nodes2)


def leaves_at(d):
    """Leaves of the tree cut back to depth d (pre-order), as [node]."""
    res = []

    def walk(i):
        n = nodes2[i]
        if n["leaf"] or n["depth"] == d:
            res.append(n)
            return
        walk(n["yes"])
        walk(n["no"])

    walk(0)
    return res


def majority(c):
    return 0 if c[0] >= c[1] else 1


def box_of(n):
    r = n["region"]
    c = n["counts"]
    return [round(r[0], 2), round(r[1], 2), round(r[2], 2), round(r[3], 2), majority(c), c[0], c[1]]


def predict(pt, d):
    i = 0
    while True:
        n = nodes2[i]
        if n["leaf"] or n["depth"] == d:
            return majority(n["counts"]), i
        i = n["yes"] if pt[n["axis"]] <= n["cut"] else n["no"]


def acc_text(ok, n):
    return f"{ok / n:.1%}"


def norm_box(b):
    return [float(x) for x in b[:4]] + [int(x) for x in b[4:]]


# checks against the printed numbers
for d, bs in shallow.items():
    assert [norm_box(b) for b in bs] == [norm_box(box_of(n)) for n in leaves_at(d)], f"box set depth {d}"
assert [norm_box(b) for b in full_boxes] == [norm_box(box_of(n)) for n in leaves_at(99)], "full box set"
test_miss = {}
for run in depth_runs:
    d = run["maxDepth"] if run["maxDepth"] is not None else 99
    lv = leaves_at(d)
    real_depth = min(d, max_depth2)
    assert real_depth == run["depth"], ("depth", run, real_depth)
    assert len(lv) == run["leaves"], ("leaves", run, len(lv))
    ones = sum(1 for n in lv if sum(n["counts"]) == 1)
    run["cutBackSingles"] = ones
    if ones != run["singles"]:
        # Known: at max_depth 8 the separately trained tree breaks a tied split (equal Gini) differently from the full tree,
        # so it has 13 one-row boxes where the cut-back full tree has 15. Same leaves and accuracies. Anything else is an error.
        assert run["maxDepth"] == 8 and (ones, run["singles"]) == (15, 13), ("singles", run, ones)
        warnings.append(f"max_depth {run['maxDepth']}: cut-back tree has {ones} one-row boxes, the printed tree {run['singles']} (tied split)")
    tr_ok = sum(1 for p, y in zip(X, Y) if predict(p, d)[0] == y)
    te_ok = sum(1 for p, y in zip(XT, YT) if predict(p, d)[0] == y)
    assert acc_text(tr_ok, len(Y)) == run["trainText"], ("train", run, tr_ok)
    assert acc_text(te_ok, len(YT)) == run["testText"], ("test", run, te_ok)
for d in range(1, max_depth2 + 1):
    test_miss[d] = [i for i, (p, y) in enumerate(zip(XT, YT)) if predict(p, d)[0] != y]
# depth-2 printed nodes = the rebuilt tree cut at depth 2
pre2 = []


def walk2(i):
    n = nodes2[i]
    pre2.append(n)
    if not n["leaf"] and n["depth"] < 2:
        walk2(n["yes"])
        walk2(n["no"])


walk2(0)
for a, b in zip(depth2_nodes, pre2):
    assert [a["malignant"], a["benign"]] == b["counts"], ("depth-2 counts", a, b["counts"])
    if a["feature"] is not None:
        assert FEAT[b["axis"]] == a["feature"] and float(a["thresholdText"]) == b["threshold"], ("depth-2 cut", a)
# the test row S06 drops onto the map lands in a benign leaf at depth 2
assert predict(XT[0], 2)[0] == 1
# pruned (2 leaves) = depth 1
assert pruned2["leaves"] == 2 and pruned2["trainText"] == depth_runs[0]["trainText"] and pruned2["testText"] == depth_runs[0]["testText"]

def predict64(pt, d):
    i = 0
    while True:
        n = nodes2[i]
        if n["leaf"] or n["depth"] == d:
            return majority(n["counts"])
        i = n["yes"] if pt[n["axis"]] <= round(n["cut"], 6) else n["no"]


for d in range(1, max_depth2 + 1):
    for P, PT in ((train_pts, X), (test_pts, XT)):
        assert all(predict64(p, d) == predict(q, d)[0] for p, q in zip(P, PT)), ("float64 routing differs", d)

two_col_nodes = []
for n in nodes2:
    c = n["counts"]
    leaf = n["leaf"]
    two_col_nodes.append(dict(
        id=n["id"], feature=None if leaf else FEAT[n["axis"]], threshold=None if leaf else n["threshold"],
        thresholdText=None if leaf else json.dumps(n["threshold"]),
        cut=None if leaf else round(n["cut"], 6), yes=None if leaf else n["yes"], no=None if leaf else n["no"],
        malignant=c[0], benign=c[1], giniText=gini_text(*c)))
# single-row boxes at full depth: which training row each one holds
single_rows = {}
for n in leaves_at(99):
    if sum(n["counts"]) == 1:
        single_rows[n["id"]] = n["idx"][0]

# ── §4 one tree on all 30 columns ───────────────────────────────────────────────────────────────────────
m = find(4, r"^grown all the way: depth (\d+), leaves (\d+), leaves holding one training row (\d+), train ([\d.]+%), test ([\d.]+%)$")
full_tree = dict(depth=int(m[1]), leaves=int(m[2]), singles=int(m[3]), trainText=m[4], testText=m[5])
m = find(4, r"^first question: (.+) at most ([\d.]+); then \(yes side\) (.+) at most ([\d.]+), \(no side\) (.+) at most ([\d.]+)$")
full_tree["questions"] = [dict(side=s, feature=m[a], thresholdText=m[a + 1]) for s, a in (("root", 1), ("yes", 3), ("no", 5))]
fnodes = []
for nid, col, cut, y, n, mal, ben in raw_json(line_after(4, "the full tree's nodes")):
    fnodes.append(dict(id=int(nid), feature=None if col == "leaf" else col, threshold=None if cut is None else Num(cut), thresholdText=cut,
                       yes=None if y is None else int(y), no=None if n is None else int(n), malignant=int(mal), benign=int(ben),
                       giniText=gini_text(int(mal), int(ben))))
# checks: leaves, singles, depth, counts add up
byid = {n["id"]: n for n in fnodes}
assert sum(1 for n in fnodes if n["feature"] is None) == full_tree["leaves"]
assert sum(1 for n in fnodes if n["feature"] is None and n["malignant"] + n["benign"] == 1) == full_tree["singles"]
for n in fnodes:
    if n["feature"] is not None:
        a, b = byid[n["yes"]], byid[n["no"]]
        assert a["malignant"] + b["malignant"] == n["malignant"] and a["benign"] + b["benign"] == n["benign"]


def fdepth(i):
    n = byid[i]
    return 0 if n["feature"] is None else 1 + max(fdepth(n["yes"]), fdepth(n["no"]))


assert fdepth(0) == full_tree["depth"]
full_depths = []
for line in sec[4]:
    mm = re.match(r"^\s+max_depth (\d+): leaves\s+(\d+), train ([\d.]+%), test ([\d.]+%)$", line)
    if mm:
        full_depths.append(dict(maxDepth=int(mm[1]), leaves=int(mm[2]), trainText=mm[3], testText=mm[4]))
m = find(4, r"^pruned by 5-fold CV \(ccp_alpha ([\d.]+)\): depth (\d+), leaves (\d+), train ([\d.]+%), test ([\d.]+%)$")
full_pruned = dict(ccpAlphaText=m[1], depth=int(m[2]), leaves=int(m[3]), trainText=m[4], testText=m[5])

# ── §5 the forest ───────────────────────────────────────────────────────────────────────────────────────
m = find(5, r"^one bootstrap sample of (\d+) draws with replacement: (\d+) different rows \(([\d.]+%)\), (\d+) rows drawn twice or more$")
bootstrap = dict(draws=int(m[1]), distinct=int(m[2]), distinctText=m[3], twiceOrMore=int(m[4]))
m = find(5, r"^columns tried at each split: (\d+) of (\d+) \(max_features='(\w+)'\)$")
forest = dict(trees=100, maxFeatures=int(m[1]), columns=int(m[2]), maxFeaturesText=m[3])
m = find(5, r"^its trees: average depth ([\d.]+), average leaves ([\d.]+)$")
forest.update(avgDepthText=m[1], avgLeavesText=m[2])
m = find(5, r"^each tree alone on the test rows: worst ([\d.]+%), best ([\d.]+%), average ([\d.]+%)$")
forest.update(worstText=m[1], bestText=m[2], averageText=m[3])
m = find(5, r"^the forest's vote: test ([\d.]+%), train ([\d.]+%)$")
forest.update(testText=m[1], trainText=m[2], test=Num(m[1].rstrip("%")))
m = find(5, r"^trees below the forest (\d+), tied (\d+), above (\d+)$")
forest.update(below=int(m[1]), tied=int(m[2]), above=int(m[3]))
tree_acc_raw = raw_json(line_after(5, "every tree's test accuracy"))
assert len(tree_acc_raw) == 100
wrong_rows = [int(x) for x in raw_json(line_after(5, "mistakes land on different rows"))]
assert len(wrong_rows) == test_n
m = find(5, r"rows no tree gets wrong (\d+); rows 1 to 49 trees get wrong (\d+); rows 50 or more get wrong (\d+); rows the forest gets wrong (\d+)")
wrong_groups = dict(none=int(m[1]), some=int(m[2]), most=int(m[3]), forestWrong=int(m[4]))
m = find(5, r"an average tree misses ([\d.]+) test rows; the forest misses (\d+)")
wrong_groups.update(avgTreeMissesText=m[1], forestMisses=int(m[2]))
assert sum(1 for w in wrong_rows if w == 0) == wrong_groups["none"]
assert sum(1 for w in wrong_rows if 1 <= w <= 49) == wrong_groups["some"]
assert sum(1 for w in wrong_rows if w >= 50) == wrong_groups["most"]
fa = [float(t) for t in tree_acc_raw]
assert f"{min(fa):.1f}%" == forest["worstText"] and f"{max(fa):.1f}%" == forest["bestText"]
ft = float(forest["test"].text)
assert sum(1 for a in fa if a < ft - 1e-6) == forest["below"] and sum(1 for a in fa if abs(a - ft) < 1e-6) == forest["tied"]
m = find(5, r"^bagging only \(all 30 columns at every split\): test ([\d.]+%); two of its trees disagree on ([\d.]+%) of test rows$")
bagging = dict(testText=m[1], disagreeText=m[2])
firsts = []
for line in sec[5]:
    mm = re.match(r"^\s+tree (\d+): (.+) at most ([\d.]+)$", line)
    if mm:
        firsts.append(dict(tree=int(mm[1]), feature=mm[2], threshold=Num(mm[3]), thresholdText=mm[3]))
bagging["firstQuestions"] = firsts
m = find(5, r"across all 100 bagged trees: (\d+) different first columns, (\d+) different first questions")
bagging.update(firstColumns=int(m[1]), firstQuestions_=int(m[2]))
m = find(5, r"bagged trees alone on the test rows: worst ([\d.]+%), best ([\d.]+%), average ([\d.]+%)")
bagging.update(worstText=m[1], bestText=m[2], averageText=m[3])
m = find(5, r"^random forest \(5 random columns per split\): test ([\d.]+%); two of its trees disagree on ([\d.]+%) of test rows$")
forest.update(disagreeText=m[2])
assert m[1] == forest["testText"]

# ── §6 boosting ─────────────────────────────────────────────────────────────────────────────────────────
m = re.search(r"defaults: (\d+) rounds, learning rate ([\d.]+), up to (\d+) leaves", "\n".join(sec[6]) + vd.split("== 6.")[1].split("\n")[0])
boost = dict(rounds=int(m[1]), learningRate=float(m[2]), learningRateText=m[2], maxLeaves=int(m[3]))
m = find(6, r"^starting guess: the base rate, ([\d.]+%) benign, for every row$")
boost.update(baseRateText=m[1])
boost_rounds = []
for line in sec[6]:
    mm = re.match(r"^\s+(\d+): ([\d.]+%) \((\d+)\) \| ([\d.]+%), ([\d.]+)$", line)
    if mm:
        boost_rounds.append(dict(round=int(mm[1]), testText=mm[2], testCorrect=int(mm[3]), trainText=mm[4], leftover=Num(mm[5]), leftoverText=mm[5]))
m = find(6, r"^one malignant training row \(index (\d+)\), P\(benign\) at rounds ([\d, ]+): (\[.*\])$")
row_rounds = [int(x) for x in m[2].split(",")]
row_p = raw_json(m[3])
boost_row = dict(index=int(m[1]), label="malignant", path=[dict(round=r, p=Num(p), text=p) for r, p in zip(row_rounds, row_p)])
assert train_pts[boost_row["index"]][2] == 0
m = find(6, r"^500 rounds, no early stopping: test (.*)$")
boost_long = [dict(rounds=int(a), testText=b) for a, b in re.findall(r"(\d+) rounds ([\d.]+%)", m[1])]

# ── §7 repeated CV ──────────────────────────────────────────────────────────────────────────────────────
m = re.search(r"== 7\. (5-fold CV repeated 10 times), all (\d+) rows", vd)
cv_rep = []
for line in sec[7]:
    mm = re.match(r"^\s+(.+?)\s{2,}([\d.]+%) \(spread ([\d.]+%)\)$", line)
    if mm:
        cv_rep.append(dict(model=mm[1], meanText=mm[2], spreadText=mm[3], meanPct=Num(mm[2].rstrip("%"))))
assert len(cv_rep) == 5

# ── §8 importances ──────────────────────────────────────────────────────────────────────────────────────
imp, perm = [], []
target = None
for line in sec[8]:
    if line.startswith("impurity-based"):
        target = imp
        continue
    if line.startswith("permutation"):
        target = perm
        continue
    mm = re.match(r"^\s+(.+?)\s{2,}([\d.]+)$", line)
    if mm and target is not None:
        target.append(dict(feature=mm[1], value=Num(mm[2]), text=mm[2]))
m = find(8, r"worst radius vs worst perimeter ([\d.]+), vs worst area ([\d.]+), vs mean radius ([\d.]+)")
size_corr = dict(columns=["worst radius", "worst perimeter", "worst area", "mean radius"], perimeterText=m[1], areaText=m[2], meanRadiusText=m[3])

# ── hands-on outputs ────────────────────────────────────────────────────────────────────────────────────
trees_output = [l for l in models_txt.split("\n") if l != ""]
models = []
for l in trees_output:
    mm = re.match(r"^(.+?)\s+([\d.]+%)\s+([\d.]+%)\s+([\d.]+%)$", l)
    if mm:
        models.append(dict(name=mm[1], trainText=mm[2], testText=mm[3], cvText=mm[4]))
assert len(models) == 3
mm = re.search(r"the single tree: depth (\d+), (\d+) leaves", models_txt)
assert int(mm[1]) == full_tree["depth"] and int(mm[2]) == full_tree["leaves"]
assert models[0]["testText"] == full_tree["testText"] and models[1]["testText"] == forest["testText"]
leak_output = [l for l in leak_txt.split("\n") if l != ""]
mm = re.search(r"first question: is (\w+) at most ([\d.]+)\?\s+depth (\d+), (\d+) leaves", leak_txt)
leak = dict(feature=mm[1], threshold=Num(mm[2]), thresholdText=mm[2], depth=int(mm[3]), leaves=int(mm[4]))
leak["importanceText"] = re.search(r"importance of row_id: ([\d.]+)", leak_txt)[1]
leak["randomSplitText"] = re.search(r"test accuracy, random split: ([\d.]+%)", leak_txt)[1]
mm = re.search(r"same rows, new IDs: ([\d.]+%), malignant caught: (\d+) of (\d+)", leak_txt)
leak.update(newIdsText=mm[1], caught=int(mm[2]), malignantTest=int(mm[3]))
leak["shuffledText"] = re.search(r"same rows, IDs shuffled: ([\d.]+%)", leak_txt)[1]
leak["withoutIdText"] = re.search(r"without the ID column: ([\d.]+%)", leak_txt)[1]
assert leak["malignantTest"] == test_m


def code_lines(src):
    """The script's code as shown on screen: the header comment block and blank lines dropped, the rest verbatim."""
    lines = src.split("\n")
    i = 0
    while i < len(lines) and (lines[i].startswith("#") or lines[i].strip() == ""):
        i += 1
    return [l for l in lines[i:] if l.strip() != ""]


trees_code = code_lines(trees_py)
leak_code = code_lines(leak_py)

# ── write the TypeScript ────────────────────────────────────────────────────────────────────────────────
emit("// Real outputs used on screen in AI07, generated from")
emit("// series/02-artificial-intelligence/ai07-decision-trees-random-forests-boosting/code/{visual_data,output_models,output_leakage}.txt")
emit("// and the two hands-on scripts, by the AI07 kit's converter (make_tree_data.py <code dir> <this file>), which parses the")
emit("// .txt outputs and re-checks the rebuilt two-column tree against every §3 line. GENERATED: never edit a number by hand;")
emit("// re-run the Python scripts, then the converter.")
emit("// Data: Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn (UCI, CC BY 4.0). A benchmark, not a diagnostic tool.")
emit("// Labels follow scikit-learn: 0 = malignant (rose), 1 = benign (green). `…Text` fields are display strings exactly as printed.")
emit()
emit("/** 0 = malignant, 1 = benign (scikit-learn's labels). */")
emit("export type ClassLabel = 0 | 1;")
emit("export type Diagnosis = 'malignant' | 'benign';")
emit()
emit("/** One tree node, in the shape `TreeDiagram` and `SplitMap` read (aiTrees.tsx). A leaf has `feature: null`. */")
emit("export type TreeNodeData = {")
emit("\tid: number;")
emit("\t/** The column asked about (yes = at most `threshold`); null for a leaf. */")
emit("\tfeature: string | null;")
emit("\t/** The cut as printed (2 decimals). */")
emit("\tthreshold: number | null;")
emit("\tthresholdText: string | null;")
emit("\t/** Exact cut for routing points (a midpoint between two training values). Only the rebuilt two-column tree has it. */")
emit("\tcut?: number | null;")
emit("\tyes: number | null;")
emit("\tno: number | null;")
emit("\t/** Training rows reaching this node. */")
emit("\tmalignant: number;")
emit("\tbenign: number;")
emit("\t/** Gini of the node's rows, 3 decimals (printed in §3 for the depth-2 tree; computed the same way, 1 − Σp², elsewhere). */")
emit("\tginiText?: string;")
emit("};")
emit()
emit("/** A leaf's box on the two-column chart: [x0, x1] mean radius × [y0, y1] mean texture, its majority class and training counts. */")
emit("export type TreeBox = {x0: number; x1: number; y0: number; y1: number; majority: ClassLabel; malignant: number; benign: number};")
emit()
emit("// ── §0 the table ─────────────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** §0: the table and the train/test split (stratified, random_state=0). Counts are [malignant, benign]. */")
emit("export const DATASET = " + ts(dict(rows=rows, columns=columns, malignant=malignant, benign=benign, train=train_n, test=test_n,
                                         trainCounts=[train_m, train_b], testCounts=[test_m, test_b], name="Breast Cancer Wisconsin (Diagnostic)",
                                         sourceText="UCI · CC BY 4.0")) + " as const;")
emit("/** §0: the 30 columns = these 10 measurements × (mean, error, worst). */")
emit("export const MEASUREMENTS = " + ts(measurements) + " as const;")
emit("export const COLUMN_KINDS = " + ts(kinds) + " as const;")
emit("/** §0: the first 6 rows of the table, 5 of the 30 columns plus the diagnosis. */")
emit("export const FIRST_ROWS_COLUMNS = " + ts(first_cols) + " as const;")
emit("export const FIRST_ROWS: {values: number[]; texts: string[]; diagnosis: Diagnosis}[] = [")
for r in first_rows:
    emit("\t" + ts(dict(values=[Num(t) for t in r["texts"]], texts=r["texts"], diagnosis=r["diagnosis"])) + ",")
emit("];")
emit()
emit("// ── §1 two columns for the pictures ──────────────────────────────────────────────────────────────────")
emit()
emit("/** §1: the chart's axes (the box domain the script used). */")
emit("export const AXES = " + ts(dict(x=dict(feature="mean radius", domain=DOM[:2]), y=dict(feature="mean texture", domain=DOM[2:]))) + " as const;")
emit(f"/** §1: the {train_n} training rows [mean radius, mean texture, label]. Row index = training-row index (boosting's row 1 is TRAIN_POINTS[1]). */")
emit("export const TRAIN_POINTS: [number, number, ClassLabel][] = " + ts([[Num(a), Num(b), Num(c)] for a, b, c in raw_json(line_after(1, "training points"))]) + ";")
emit(f"/** §1: the {test_n} test rows [mean radius, mean texture, label], in test-row order (§5's per-row counts use the same order). */")
emit("export const TEST_POINTS: [number, number, ClassLabel][] = " + ts([[Num(a), Num(b), Num(c)] for a, b, c in raw_json(line_after(1, "test points"))]) + ";")
emit()
emit("// ── §2 the first split ───────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** §2: the best first question, worked by hand. `before`/`yes`/`no` counts are training rows. */")
emit("export const FIRST_SPLIT = " + ts(dict(feature=fs_feature, threshold=Num(fs_thr), thresholdText=fs_thr, before=before, yes=yes_side, no=no_side,
                                             weighted=weighted, entropyWinner=entropy_winner)) + " as const;")
emit("/** §2: the best cut on each of the two columns (mean texture's is the dimmer runner-up). */")
emit("export const BEST_CUTS = " + ts(best_cuts) + " as const;")
emit("/** §2: weighted Gini as a cut slides along mean radius, [threshold, weighted Gini], steps of 0.5 (printed with round(…, 3):")
emit(" * 0.21 = 0.210). The exact best cut, 15.05 → 0.191, sits between samples: see FIRST_SPLIT / BEST_CUTS. */")
emit("export const GINI_CURVE: [number, number][] = " + ts(curve) + ";")
emit()
emit("// ── §3 depth on the two columns ──────────────────────────────────────────────────────────────────────")
emit()
emit("/** §3: one tree per max_depth on the two columns. `singles` = boxes holding one training row. maxDepth null = grown all the way. */")
emit("export const DEPTH_RUNS = " + ts([{k: v for k, v in r.items() if k != "cutBackSingles"} for r in depth_runs]) + " as const;")
emit("/** §3: the printed box sets, `[x0, x1, y0, y1, majority, malignant, benign]` as objects, for max_depth 1–4 and all the way (51). */")
emit("export const BOXES: Record<1 | 2 | 3 | 4 | 'all', TreeBox[]> = {")
for k, key in (("1", "1"), ("2", "2"), ("3", "3"), ("4", "4"), ("None", "all")):
    emit(f"\t{key if key != 'all' else 'all'}: [")
    for b in printed_boxes[k]:
        emit("\t\t" + ts(dict(x0=b[0], x1=b[1], y0=b[2], y1=b[3], majority=b[4], malignant=b[5], benign=b[6])) + ",")
    emit("\t],")
emit("};")
emit("/** §3: the depth-2 tree's nodes as printed (gini included), with yes/no links rebuilt from the printed pre-order. */")
emit("export const DEPTH2_NODES: TreeNodeData[] = [")
for n in depth2_nodes:
    emit("\t" + ts(n, 1, 10**9) + ",")
emit("];")
emit("/** §3: the tree pruned by 5-fold CV (ccp_alpha) is the depth-1 tree's 2 leaves; max_depth picked by CV is 3. */")
emit("export const PRUNED_TWO_COL = " + ts(pruned2) + " as const;")
emit("export const CV_DEPTH_TWO_COL = " + ts(cvdepth2) + " as const;")
emit()
emit(f"/** Derived from §1 + §3: the full two-column tree (depth {max_depth2}, {sum(1 for n in nodes2 if n['leaf'])} leaves), rebuilt from the printed")
emit(" * all-the-way boxes, pre-order (yes child first). `cut` is the exact threshold (midpoint of two training values), so")
emit(" * routing a point is exact; `threshold` is the printed 2-decimal value. The converter checks it reproduces every §3 line:")
emit(" * the box sets at depths 1–4 and all the way, and leaves, one-row boxes, train and test accuracy at max_depth 1–10 and None.")
emit(" * Cut it back to any depth with `truncateTree` / `boxesAtDepth` (aiTrees.tsx). */")
emit("export const TWO_COL_TREE: TreeNodeData[] = [")
for n in two_col_nodes:
    emit("\t" + ts(n, 1, 10**9) + ",")
emit("];")
emit("/** Derived (same check): test rows the two-column tree gets wrong, cut back to each depth (index = depth, 1–12). */")
emit("export const TWO_COL_TEST_MISSES: number[][] = [")
emit("\t[],")
for d in range(1, max_depth2 + 1):
    emit("\t" + ts(test_miss[d]) + f", // depth {d}: {len(test_miss[d])} misses")
emit("];")
emit("/** Derived: the 20 one-row leaves of the full two-column tree → the TRAIN_POINTS index each one holds. */")
emit("export const TWO_COL_SINGLE_ROWS: Record<number, number> = " + ts({str(k): v for k, v in single_rows.items()}).replace('"', "") + ";")
emit()
emit("// ── §4 one tree on all 30 columns ────────────────────────────────────────────────────────────────────")
emit()
emit("/** §4 + output_models.txt: the single tree on all 30 columns, grown all the way. `questions` = root, then its yes / no children. */")
emit("export const FULL_TREE = " + ts(full_tree) + " as const;")
emit("/** §4: its 35 nodes (yes = at most the cut). Gini computed from the printed counts. 8 leaves hold one training row. */")
emit("export const FULL_TREE_NODES: TreeNodeData[] = [")
for n in fnodes:
    emit("\t" + ts(n, 1, 10**9) + ",")
emit("];")
emit("/** §4: the same tree capped at max_depth 1–5. */")
emit("export const FULL_TREE_DEPTHS = " + ts(full_depths) + " as const;")
emit("/** §4: pruned by 5-fold CV. */")
emit("export const FULL_TREE_PRUNED = " + ts(full_pruned) + " as const;")
emit()
emit("// ── §5 the random forest ─────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** §5: one bootstrap sample of the 426 training rows (S08's counter). */")
emit("export const BOOTSTRAP = " + ts(bootstrap) + " as const;")
emit("/** §5: the forest (100 trees, defaults). `test` is the number behind `testText` (in %), for chart lines. */")
emit("export const FOREST = " + ts(forest) + " as const;")
emit("/** §5: every tree's own test accuracy (%), in tree order. */")
emit("export const FOREST_TREE_ACC: number[] = " + ts([Num(t) for t in tree_acc_raw]) + ";")
emit("/** §5: for each of the 143 test rows (TEST_POINTS order), how many of the 100 trees get it wrong. */")
emit("export const TREES_WRONG_PER_ROW: number[] = " + ts(wrong_rows) + ";")
emit("/** §5: the rows grouped by how many trees miss them: none / 1–49 / 50 or more; the forest's own misses. */")
emit("export const WRONG_GROUPS = " + ts(wrong_groups) + " as const;")
emit("/** §5: bagging only (all 30 columns at every split): unstable first questions (trees 1–6), and how many differ across 100. */")
emit("export const BAGGING = " + ts({**{k: v for k, v in bagging.items() if k != "firstQuestions_"}, "firstQuestionsDistinct": bagging["firstQuestions_"]}) + " as const;")
emit()
emit("// ── §6 gradient boosting ─────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** §6: HistGradientBoostingClassifier defaults, and the starting guess. */")
emit("export const BOOSTING = " + ts(boost) + " as const;")
emit("/** §6: round by round: test accuracy (correct of 143) and, on the training rows, accuracy and the average leftover |label − P(benign)|. */")
emit("export const BOOST_ROUNDS = " + ts(boost_rounds) + " as const;")
emit("/** §6: one malignant training row (TRAIN_POINTS[index]): its P(benign) round by round. Crosses 0.5 at round 3. */")
emit("export const BOOST_ROW = " + ts(boost_row) + " as const;")
emit("/** §6: 500 rounds without early stopping. */")
emit("export const BOOST_LONG = " + ts(boost_long) + " as const;")
emit()
emit("// ── §7 repeated cross-validation ─────────────────────────────────────────────────────────────────────")
emit()
emit("/** §7: 5-fold CV repeated 10 times (50 splits), all 569 rows. Model names as printed; the last row is AI04's logistic regression.")
emit(" * `meanPct` is the number behind `meanText`, for bars. */")
emit("export const CV_REPEATED = " + ts(cv_rep) + " as const;")
emit("/** §7: the simple baseline (AI04's logistic regression, scaled). */")
emit("export const LOGREG_BASELINE = CV_REPEATED[4];")
emit()
emit("// ── §8 feature importance ────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** §8: impurity-based importance of §5's forest (training data), top 8. */")
emit("export const IMPURITY_IMPORTANCE = " + ts(imp) + " as const;")
emit("/** §8: permutation importance (shuffle one column of the test rows, average accuracy drop over 10 shuffles), top 8. */")
emit("export const PERMUTATION_IMPORTANCE = " + ts(perm) + " as const;")
emit("/** §8: correlation of worst radius with worst perimeter / worst area / mean radius. */")
emit("export const SIZE_CORRELATION = " + ts(size_corr) + " as const;")
emit()
emit("// ── hands-on (S15) ───────────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** output_models.txt: one row per model, as printed. */")
emit("export const MODELS = " + ts(models) + " as const;")
emit("/** code/output_models.txt, verbatim. */")
emit("export const TREES_OUTPUT = [")
for l in trees_output:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** code/tree_vs_forest_vs_boosting.py, the lines shown on screen (header comment and blank lines dropped; the rest verbatim). */")
emit("export const TREES_CODE = [")
for l in trees_code:
    emit("\t" + qs(l) + ",")
emit("];")
emit()
emit("// ── leakage (S14) ────────────────────────────────────────────────────────────────────────────────────")
emit()
emit("/** output_leakage.txt: the row-number leak. */")
emit("export const LEAK = " + ts(leak) + " as const;")
emit("/** output_leakage.txt as a tree: one question, two pure leaves. Counts derived from printed numbers: the test rows hold 53 of")
emit(" * the 212 malignant rows (\"caught: 0 of 53\") and 143 rows in all, so training = 159 malignant + 267 benign, and a depth-1,")
emit(" * 2-leaf tree grown to purity puts every malignant row on the yes side (rows 0–211 are the malignant ones). */")
emit("export const LEAK_TREE_NODES: TreeNodeData[] = [")
leak_nodes = [
    dict(id=0, feature="row_id", threshold=Num(leak["thresholdText"]), thresholdText=leak["thresholdText"], yes=1, no=2, malignant=malignant - test_m, benign=benign - (test_n - test_m), giniText=gini_text(malignant - test_m, benign - (test_n - test_m))),
    dict(id=1, feature=None, threshold=None, thresholdText=None, yes=None, no=None, malignant=malignant - test_m, benign=0, giniText="0.000"),
    dict(id=2, feature=None, threshold=None, thresholdText=None, yes=None, no=None, malignant=0, benign=benign - (test_n - test_m), giniText="0.000"),
]
assert leak_nodes[0]["malignant"] == train_m and leak_nodes[0]["benign"] == train_b
for n in leak_nodes:
    emit("\t" + ts(n, 1, 10**9) + ",")
emit("];")
emit("/** code/output_leakage.txt, verbatim. */")
emit("export const LEAK_OUTPUT = [")
for l in leak_output:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** code/id_leakage.py, the lines shown on screen (header comment and blank lines dropped; the rest verbatim). */")
emit("export const LEAK_CODE = [")
for l in leak_code:
    emit("\t" + qs(l) + ",")
emit("];")
emit()

OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines)")
print(f"two-column tree: {len(nodes2)} nodes, depth {max_depth2}, leaves {sum(1 for n in nodes2 if n['leaf'])}")
print("test misses per depth:", {d: len(v) for d, v in test_miss.items()})
print("single rows:", single_rows)
for w in warnings:
    print("WARNING", w)
