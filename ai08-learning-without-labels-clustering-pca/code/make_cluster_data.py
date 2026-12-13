# AI08: convert the episode's real outputs (code/*.txt) into remotion/src/episodes/ai08/clusterData.ts.
# Parses visual_data.txt (sections 0-13), output_clusters.txt and the hands-on script. Plain Python (no numpy needed):
# it only reads the printed numbers, re-checks them against each other (sizes vs assignments, table sums, centers vs
# member means, cumulative variance, histogram totals, ...) and derives two picture helpers from printed numbers only:
# the half-moons' k-means centers (member means) and DBSCAN's growth order (an illustration of how it spreads).
#
#   python make_cluster_data.py <episode code dir> <out .ts>

import json
import math
import re
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])

vd = (CODE / "visual_data.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
out_txt = (CODE / "output_clusters.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
hands_py = (CODE / "cluster_digits_vs_noise.py").read_text(encoding="utf-8").replace("\r\n", "\n")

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
assert sorted(sec) == list(range(14)), sorted(sec)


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
    if isinstance(v, dict):
        return {k: nums(x) for k, x in v.items()}
    return num(v)


def grid(s):
    """An 8 x 8 image as printed (8 rows of 8)."""
    g = nums(raw_json(s))
    assert len(g) == 8 and all(len(r) == 8 for r in g), s[:60]
    return g


def close(a, b, tol):
    return abs(a - b) <= tol + 1e-9


# ── TS writer helpers ───────────────────────────────────────────────────────────────────────────────────
def qs(v):
    """A TS string literal: single quotes unless the text has one."""
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + json.dumps(v, ensure_ascii=False)[1:-1].replace('\\"', '"') + "'"


TAB, NL = chr(9), chr(10)


class Num:
    """A number written exactly as printed (e.g. 26.0 stays 26.0 in the TS source)."""

    def __init__(self, text):
        self.text = text


def scalar(v):
    return v is None or isinstance(v, (bool, int, float, str, Num))


def ts(v, indent=0, width=130):
    """A Python value as a TypeScript literal. Short values stay on one line; long lists and objects break one item per line,
    except lists of plain number rows (points, images), which stay on one line."""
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


def mean(xs):
    return sum(xs) / len(xs)


# ── §0 the digits ───────────────────────────────────────────────────────────────────────────────────────
m = find(0, r"^images (\d+), numbers per image (\d+) \((\d+) x (\d+) pixels\), pixel values (\d+)-(\d+)$")
n_images, n_pixels, side, _, ink_min, ink_max = map(int, m.groups())
digit_counts = {int(k): v for k, v in json.loads(find(0, r"anomaly detector\): (\{.*\})$").group(1)).items()}
assert sum(digit_counts.values()) == n_images
first_images = []
for mm in find_all(0, r"^  image (\d+), label (\d): (\[\[.*\]\])$"):
    first_images.append({"index": int(mm.group(1)), "label": int(mm.group(2)), "pixels": grid(mm.group(3))})
assert [im["index"] for im in first_images] == list(range(40))
for im in first_images:
    assert all(ink_min <= v <= ink_max for r in im["pixels"] for v in r)
m = find(0, r"image 0 \(a 0\) to image 10 \(a 0\): ([\d.]+); image 0 to image 7 \(a 7\): ([\d.]+)$")
dist_text = m.groups()


def l2(a, b):
    return math.sqrt(sum((x - y) ** 2 for ra, rb in zip(a, b) for x, y in zip(ra, rb)))


# re-check the two printed distances from the printed images
assert close(l2(first_images[0]["pixels"], first_images[10]["pixels"]), float(dist_text[0]), 0.05)
assert close(l2(first_images[0]["pixels"], first_images[7]["pixels"]), float(dist_text[1]), 0.05)

# ── §1 k-means step by step ─────────────────────────────────────────────────────────────────────────────
m = find(1, r"^points: (\d+) images \(digit 0: (\d+), 3: (\d+), 4: (\d+), 7: (\d+)\)$")
km_n, *km_digit_n = map(int, m.groups())
m = find(1, r"^axis range: x (-?[\d.]+) to (-?[\d.]+), y (-?[\d.]+) to (-?[\d.]+)$")
km_range = [Num(t) for t in m.groups()]
km_points = nums(raw_json(line_after(1, "points [x, y, true digit]")))
assert len(km_points) == km_n
for d, c in zip([0, 3, 4, 7], km_digit_n):
    assert sum(1 for p in km_points if p[2] == d) == c
start_text = find(1, r"^start: (.*)$").group(1)
km_steps = []
lines1 = sec[1]
for i, line in enumerate(lines1):
    mm = re.match(r"^step (\d+): centers (\[\[.*\]\]), sizes (\[.*\]), inertia ([\d,]+)$", line)
    if not mm:
        continue
    assign = re.match(r"^  assignment per point \(same order as the points\): ([0-3]+)$", lines1[i + 1]).group(1)
    raw_c = raw_json(mm.group(2))
    km_steps.append(
        {
            "step": int(mm.group(1)),
            "centers": nums(raw_c),
            "centerTexts": [f"[{a}, {b}]" for a, b in raw_c],
            "sizes": nums(raw_json(mm.group(3))),
            "inertia": int(mm.group(4).replace(",", "")),
            "inertiaText": mm.group(4),
            "assign": assign,
        }
    )
assert [s["step"] for s in km_steps] == list(range(len(km_steps)))
converged_after = int(find(1, r"converged after (\d+) moves").group(1))
assert converged_after == len(km_steps) - 1
km_ari_text = find(1, r"^match with the true digits \(adjusted Rand index\): ([\d.]+)$").group(1)
km_mis = []
for s in km_steps:
    a = s["assign"]
    assert len(a) == km_n
    assert [a.count(str(k)) for k in range(4)] == s["sizes"], (s["step"], s["sizes"])
    # nearest printed center for every printed point (both rounded to 0.1): how many disagree with the real assignment?
    mis = 0
    for (x, y, _), c in zip(km_points, a):
        dd = [(x - cx) ** 2 + (y - cy) ** 2 for cx, cy in s["centers"]]
        if dd.index(min(dd)) != int(c):
            mis += 1
    km_mis.append(mis)
    # inertia from the printed numbers (rounding moves it a little)
    inert = sum((x - s["centers"][int(c)][0]) ** 2 + (y - s["centers"][int(c)][1]) ** 2 for (x, y, _), c in zip(km_points, a))
    if abs(inert - s["inertia"]) / s["inertia"] > 0.01:
        warnings.append(f"§1 step {s['step']}: inertia from printed numbers {inert:,.0f} vs printed {s['inertiaText']}")
for s0, s1 in zip(km_steps, km_steps[1:]):
    # each move puts a center on the mean of its points
    for k in range(4):
        mem = [p for p, c in zip(km_points, s0["assign"]) if int(c) == k]
        mx, my = mean([p[0] for p in mem]), mean([p[1] for p in mem])
        if not (close(mx, s1["centers"][k][0], 0.1) and close(my, s1["centers"][k][1], 0.1)):
            warnings.append(f"§1 move {s0['step']}→{s1['step']}: center {k} mean ({mx:.2f}, {my:.2f}) vs printed {s1['centers'][k]}")
assert km_steps[-1]["assign"] == km_steps[-2]["assign"]
info.append(f"§1 points whose nearest printed center differs from the printed assignment, per step: {km_mis}")

# ── §2 k-means, k = 10 ──────────────────────────────────────────────────────────────────────────────────
m = find(2, r"init='(.*?)', n_init='(.*?)', algorithm='(.*?)'; iterations to converge: (\d+); inertia .*?: ([\d,]+)$")
km10_info = {
    "init": m.group(1),
    "nInit": m.group(2),
    "algorithm": m.group(3),
    "iterations": int(m.group(4)),
    "inertia": int(m.group(5).replace(",", "")),
    "inertiaText": m.group(5),
}
clusters10 = []
for mm in find_all(2, r"^  cluster (\d+): size (\d+), most common digit (\d) \((\d+), ([\d.]+%)\); top digits (.*)$"):
    top = [{"digit": int(a), "count": int(b)} for a, b in re.findall(r"(\d): (\d+)", mm.group(6))]
    clusters10.append(
        {
            "id": int(mm.group(1)),
            "size": int(mm.group(2)),
            "majority": int(mm.group(3)),
            "majorityCount": int(mm.group(4)),
            "majorityPctText": mm.group(5),
            "top": top,
        }
    )
assert len(clusters10) == 10
centers10 = {int(mm.group(1)): (int(mm.group(2)), grid(mm.group(3))) for mm in find_all(2, r"^  cluster (\d+) \(mostly (\d)\): (\[\[.*\]\])$")}
for c in clusters10:
    assert centers10[c["id"]][0] == c["majority"]
    c["center"] = centers10[c["id"]][1]
table10 = [nums(raw_json(mm.group(2))) for mm in find_all(2, r"^  digit (\d): (\[.*\])$")]
assert len(table10) == 10
for j, c in enumerate(clusters10):
    col = [table10[d][j] for d in range(10)]
    assert sum(col) == c["size"], (j, sum(col), c["size"])
    assert max(col) == c["majorityCount"] and col.index(max(col)) == c["majority"]
for d in range(10):
    assert sum(table10[d]) == digit_counts[d]
m = find(2, r"^naming each cluster after its most common digit gets (\d+) of (\d+) images right \(([\d.]+%)\)$")
majority_right = {"correct": int(m.group(1)), "total": int(m.group(2)), "pctText": m.group(3)}
assert majority_right["correct"] == sum(c["majorityCount"] for c in clusters10)
no_cluster = nums(raw_json(find(2, r"^digits with no cluster of their own: (\[.*\])$").group(1)))
ari10_text = find(2, r"^match with the true digits \(adjusted Rand index; .*\): ([\d.]+)$").group(1)
starts = [{"seed": i, "ari": num(a), "ariText": a, "inertia": num(b)} for i, (a, b) in enumerate(raw_json(line_after(2, "different random starts")))]
assert len(starts) == 5 and starts[0]["ariText"] == ari10_text and starts[0]["inertia"] == km10_info["inertia"]

# ── §3 choosing k ───────────────────────────────────────────────────────────────────────────────────────
curves = {}
lines3 = sec[3]
for i, line in enumerate(lines3):
    mm = re.match(r"^(digits|noise|shuffled pixels):$", line)
    if not mm:
        continue
    inert = nums(raw_json(re.match(r"^  inertia, k = 1-15: (\[.*\])$", lines3[i + 1]).group(1)))
    pct_t = raw_json(re.match(r"^  inertia as % of k = 1: (\[.*\])$", lines3[i + 2]).group(1))
    sil_t = raw_json(re.match(r"^  silhouette, k = 2-15: (\[.*\])$", lines3[i + 3]).group(1))
    best = re.match(r"^  highest silhouette: k = (\d+) \(([\d.]+)\)$", lines3[i + 4])
    assert len(inert) == 15 and len(pct_t) == 15 and len(sil_t) == 14
    for v, t in zip(inert, pct_t):
        assert f"{100 * v / inert[0]:.1f}" == t, (mm.group(1), v, t)
    sil = [float(t) for t in sil_t]
    assert sil.index(max(sil)) + 2 == int(best.group(1)) and f"{max(sil):.3f}" == best.group(2)
    curves[mm.group(1)] = {
        "inertia": inert,
        "inertiaPct": [float(t) for t in pct_t],
        "inertiaPctTexts": pct_t,
        "silhouette": sil,
        "silhouetteTexts": sil_t,
        "best": {"k": int(best.group(1)), "value": float(best.group(2)), "text": best.group(2)},
    }
assert list(curves) == ["digits", "noise", "shuffled pixels"]
assert curves["digits"]["inertia"][9] == km10_info["inertia"]

# ── §4 clusters in pure noise ───────────────────────────────────────────────────────────────────────────
sq_points = nums(raw_json(find(4, r"^  points \[x, y, cluster\]: (\[\[.*\]\])$").group(1)))
sq_centers_raw = raw_json(find(4, r"^  centers: (\[\[.*\]\])$").group(1))
m = find(4, r"^  sizes (\[[\d, ]+\]), silhouette ([\d.]+) \((.*)\)$")
sq_sizes = nums(raw_json(m.group(1)))
sq_sil = m.group(2)
assert len(sq_points) == 400 and [sum(1 for p in sq_points if p[2] == k) for k in range(4)] == sq_sizes
for k, (cx, cy) in enumerate(nums(sq_centers_raw)):
    mem = [p for p in sq_points if p[2] == k]
    assert close(mean([p[0] for p in mem]), cx, 0.001) and close(mean([p[1] for p in mem]), cy, 0.001), k
sq_seed = find(4, r"^a\) 400 random points in a square \((.*)\), KMeans").group(1)

m = find(4, r"^  sizes (\[[\d, ]+\]), silhouette ([\d.]+), agreement with a rerun \(random_state=1\) ([\d.]+)$")
noise_sizes, noise_sil, noise_rerun = nums(raw_json(m.group(1))), m.group(2), m.group(3)
noise_images = nums(raw_json(find(4, r"^  three noise images: (\[.*\])$").group(1)))
noise_centers = nums(raw_json(find(4, r"^  the 10 noise cluster centers: (\[.*\])$").group(1)))
m = find(4, r"^  center pixel values range ([\d.]+)-([\d.]+) ")
noise_center_range = [m.group(1), m.group(2)]
assert len(noise_images) == 3 and len(noise_centers) == 10 and sum(noise_sizes) == n_images
lo, hi = float(m.group(1)), float(m.group(2))
assert close(min(v for c in noise_centers for r in c for v in r), lo, 0.05) and close(max(v for c in noise_centers for r in c for v in r), hi, 0.05)

m = find(4, r"^  sizes (\[[\d, ]+\]), silhouette ([\d.]+), agreement with a rerun ([\d.]+)$")
shuf_sizes, shuf_sil, shuf_rerun = nums(raw_json(m.group(1))), m.group(2), m.group(3)
shuf_images = nums(raw_json(find(4, r"^  three shuffled images: (\[.*\])$").group(1)))
assert sum(shuf_sizes) == n_images and len(shuf_images) == 3

baselines = []
for mm in find_all(4, r"^  (digits|noise|shuffled pixels)\s+silhouette ([\d.]+) \| inertia at k=10: ([\d.]+%) of k=1 \| agreement with a rerun ([\d.]+)$"):
    baselines.append({"name": mm.group(1), "silhouetteText": mm.group(2), "inertiaPctText": mm.group(3), "rerunText": mm.group(4)})
assert [b["name"] for b in baselines] == ["digits", "noise", "shuffled pixels"]
for b in baselines:
    cv = curves[b["name"]]
    assert cv["inertiaPctTexts"][9] + "%" == b["inertiaPctText"] and cv["silhouetteTexts"][8] == b["silhouetteText"], b
assert baselines[1]["silhouetteText"] == noise_sil and baselines[1]["rerunText"] == noise_rerun
assert baselines[2]["silhouetteText"] == shuf_sil and baselines[2]["rerunText"] == shuf_rerun

# ── §5 PCA ──────────────────────────────────────────────────────────────────────────────────────────────
ratio_t = raw_json(find(5, r"^share of the variance per component, all 64: (\[.*\])$").group(1))
cum_t = raw_json(find(5, r"^cumulative: (\[.*\])$").group(1))
assert len(ratio_t) == 64 and len(cum_t) == 64
run = 0.0
for i, (r, c) in enumerate(zip(ratio_t, cum_t)):
    run += float(r)
    if not close(run, float(c), 0.00005 * (i + 1) + 0.0001):  # each printed share is rounded to 4 decimals
        warnings.append(f"§5 cumulative {i + 1}: running sum {run:.4f} vs printed {c}")
needed = []
for mm in find_all(5, r"^  components needed to keep (\d+%): (\d+) \(they keep ([\d.]+%)\)$"):
    n = int(mm.group(2))
    target = int(mm.group(1).rstrip("%")) / 100
    assert float(cum_t[n - 1]) >= target - 1e-9 and (n == 1 or float(cum_t[n - 2]) < target), mm.group(0)
    assert f"{float(cum_t[n - 1]):.1%}" == mm.group(3)
    needed.append({"targetText": mm.group(1), "n": n, "keepsText": mm.group(3)})
m = find(5, r"^the first 2 components keep ([\d.]+%) \(component 1: ([\d.]+%), component 2: ([\d.]+%)\)$")
pca_first2 = {"bothText": m.group(1), "c1Text": m.group(2), "c2Text": m.group(3)}
pca_mean = grid(find(5, r"^  mean image: (\[\[.*\]\])$").group(1))
pca_c1 = grid(find(5, r"^  component 1: (\[\[.*\]\])$").group(1))
pca_c2 = grid(find(5, r"^  component 2: (\[\[.*\]\])$").group(1))
pca_points = nums(raw_json(line_after(5, "all 1,797 images as 2 numbers")))
assert len(pca_points) == n_images
m = find(5, r"^axis range: component 1 (-?[\d.]+) to (-?[\d.]+), component 2 (-?[\d.]+) to (-?[\d.]+)$")
pca_range = [Num(t) for t in m.groups()]
digit_centers = {int(k): v for k, v in nums(raw_json(find(5, r"^the center of each true digit in the 2-number map: (\{.*\})$").group(1))).items()}
for d in range(10):
    mem = [p for p in pca_points if p[2] == d]
    assert len(mem) == digit_counts[d]
    if not (close(mean([p[0] for p in mem]), digit_centers[d][0], 0.06) and close(mean([p[1] for p in mem]), digit_centers[d][1], 0.06)):
        warnings.append(f"§5 digit {d} center mismatch")
# the 1,797 points carry §2's cluster ids: rebuild §2's table from them
order10 = [c["id"] for c in clusters10]
for d in range(10):
    row = [sum(1 for p in pca_points if p[2] == d and p[3] == cid) for cid in order10]
    assert row == table10[d], (d, row, table10[d])
# §1's 721 points are the digits 0/3/4/7 of these, in the same order
sub = [p[:3] for p in pca_points if p[2] in (0, 3, 4, 7)]
assert sub == km_points, "§1 points != §5 points of digits 0/3/4/7"
probe_digit = int(find(5, r"^rebuilding one image \(the first test image of section 6, a (\d)\)").group(1))
rebuild_original = grid(find(5, r"^  original: (\[\[.*\]\])$").group(1))
rebuild = []
for mm in find_all(5, r"^  (\d+) components \(keep ([\d.]+%) of the variance\), typical pixel error ([\d.]+): (\[\[.*\]\])$"):
    rebuild.append({"n": int(mm.group(1)), "keepsText": mm.group(2), "errorText": mm.group(3), "pixels": grid(mm.group(4))})
assert [r["n"] for r in rebuild] == [1, 2, 5, 10, 21, 64]

# ── §6 k-nearest neighbors ──────────────────────────────────────────────────────────────────────────────
m = find(6, r"^split: (\d+) training images, (\d+) test images \((.*)\)$")
knn_train, knn_test, knn_split_how = int(m.group(1)), int(m.group(2)), m.group(3)
assert knn_train + knn_test == n_images
knn_acc = []
for mm in find_all(6, r"^  k = +(\d+): test accuracy ([\d.]+%) \((\d+) of (\d+)\)$"):
    k, t, c, n = int(mm.group(1)), mm.group(2), int(mm.group(3)), int(mm.group(4))
    assert n == knn_test and f"{c / n:.1%}" == t
    knn_acc.append({"k": k, "accText": t, "correct": c, "total": n})
m = find(6, r"^default KNeighborsClassifier\(\): n_neighbors=(\d+), distance = (.*?); wrong on (\d+) of (\d+)$")
knn_default = {"k": int(m.group(1)), "distanceText": m.group(2), "wrong": int(m.group(3)), "total": int(m.group(4))}
m5 = next(a for a in knn_acc if a["k"] == knn_default["k"])
assert m5["total"] - m5["correct"] == knn_default["wrong"]
m = find(6, r"^one test image \(test image 0, true digit (\d)\): (\[\[.*\]\])$")
probe = {"digit": int(m.group(1)), "pixels": grid(m.group(2))}
assert probe["digit"] == probe_digit and probe["pixels"] == rebuild_original
nbr_rows = nums(raw_json(find(6, r"^  its 5 nearest training images \[training index, digit, distance\]: (\[\[.*\]\])$").group(1)))
nbr_texts = [r[2] for r in raw_json(find(6, r"^  its 5 nearest training images \[training index, digit, distance\]: (\[\[.*\]\])$").group(1))]
nbr_pixels = {int(mm.group(1)): (int(mm.group(2)), grid(mm.group(3))) for mm in find_all(6, r"^  neighbor (\d+) \(digit (\d)\): (\[\[.*\]\])$")}
neighbors = []
for (idx, d, dist), t in zip(nbr_rows, nbr_texts):
    assert nbr_pixels[idx][0] == d
    px = nbr_pixels[idx][1]
    assert close(l2(px, probe["pixels"]), dist, 0.05), (idx, l2(px, probe["pixels"]), dist)
    neighbors.append({"index": idx, "digit": d, "distance": dist, "distanceText": t, "pixels": px})
m = find(6, r"^  the vote: (\{.*\}) -> predicts (\d)$")
vote = {int(k): v for k, v in json.loads(m.group(1)).items()}
predicts = int(m.group(2))
m = find(6, r"measured (\d+) distances over (\d+) numbers each; farthest training image: ([\d.]+), median: ([\d.]+)$")
knn_scan = {"distances": int(m.group(1)), "numbers": int(m.group(2)), "farthestText": m.group(3), "medianText": m.group(4)}
assert knn_scan["distances"] == knn_train
knn_pca = [{"n": int(mm.group(1)), "accText": mm.group(2)} for mm in find_all(6, r"^ +(\d+) numbers per image: test accuracy ([\d.]+%)$")]
assert [r["n"] for r in knn_pca] == [2, 5, 10, 21, 64]

# ── §7 the wine table ───────────────────────────────────────────────────────────────────────────────────
m = find(7, r"^rows (\d+), columns (\d+), wines per cultivar (\[.*\])$")
wine = {"rows": int(m.group(1)), "columns": int(m.group(2)), "perCultivar": nums(raw_json(m.group(3)))}
assert sum(wine["perCultivar"]) == wine["rows"]
wine_cols = {}
for mm in find_all(7, r"^  (\w+): ([\d.]+) to ([\d.]+) \(spread ([\d.]+)\)$"):
    wine_cols[mm.group(1)] = {"min": num(mm.group(2)), "max": num(mm.group(3)), "minText": mm.group(2), "maxText": mm.group(3), "spreadText": mm.group(4)}
assert list(wine_cols) == ["proline", "magnesium", "alcohol", "hue"]
m = find(7, r"^k-NN \(k = 5\), (\d+) test wines: raw columns ([\d.]+%), standardized columns ([\d.]+%)$")
wine.update({"testWines": int(m.group(1)), "knnRawText": m.group(2), "knnScaledText": m.group(3)})
m = find(7, r"^k-means \(k = 3\) vs the true cultivars \(adjusted Rand index\): raw ([\d.]+), standardized ([\d.]+)$")
wine.update({"kmeansRawText": m.group(1), "kmeansScaledText": m.group(2)})
wine["prolineShareText"] = find(7, r"^share of the raw variance in the proline column alone: ([\d.]+%)$").group(1)

# ── §8 the curse of dimensionality ──────────────────────────────────────────────────────────────────────
curse = []
for mm in find_all(8, r"^ +(\d+) dimensions: nearest / farthest = ([\d.]+) on average \(first query: nearest ([\d.]+), farthest ([\d.]+)\); .*: (\[.*\])$"):
    hist = nums(raw_json(mm.group(5)))
    assert len(hist) == 10 and sum(hist) == 1000
    curse.append({"dim": int(mm.group(1)), "ratio": float(mm.group(2)), "ratioText": mm.group(2), "nearestText": mm.group(3), "farthestText": mm.group(4), "hist": hist})
assert [c["dim"] for c in curse] == [2, 10, 100, 1000]
curse_real = {mm.group(1): mm.group(2) for mm in find_all(8, r"^  (digits|noise): nearest / farthest = ([\d.]+) on average$")}
assert list(curse_real) == ["digits", "noise"]

# ── §9 anomalies ────────────────────────────────────────────────────────────────────────────────────────
m = find(9, r"^distance: median ([\d.]+), 99th percentile ([\d.]+), largest ([\d.]+); images above the 99th percentile: (\d+)$")
anom = {"medianText": m.group(1), "p99Text": m.group(2), "largestText": m.group(3), "flagged": int(m.group(4))}
m = find(9, r"^histogram of the 1,797 distances, bins of (\d+) from (\d+) to (\d+): (\[.*\])$")
anom_hist = nums(raw_json(m.group(4)))
anom_bins = {"width": int(m.group(1)), "from": int(m.group(2)), "to": int(m.group(3))}
assert sum(anom_hist) == n_images and len(anom_hist) == (anom_bins["to"] - anom_bins["from"]) // anom_bins["width"]
# the flagged images all sit in the bins at or beyond the threshold
p99 = float(anom["p99Text"])
beyond = sum(c for i, c in enumerate(anom_hist) if anom_bins["from"] + (i + 1) * anom_bins["width"] > p99)
assert beyond >= anom["flagged"], (beyond, anom["flagged"])
top_rows_t = raw_json(line_after(9, "the 5 most unusual images"))
typical_line = find(9, r"^the 3 most typical images \[image index, true digit, distance\]: (\[\[.*\]\])$").group(1)
typ_rows_t = raw_json(typical_line)
img9 = {int(mm.group(1)): (int(mm.group(2)), grid(mm.group(3))) for mm in find_all(9, r"^  image (\d+) \(digit (\d)\): (\[\[.*\]\])$")}
unusual = []
for idx, d, dist, maj in top_rows_t:
    assert img9[int(idx)][0] == int(d)
    unusual.append({"index": int(idx), "digit": int(d), "distance": float(dist), "distanceText": dist, "nearestMajority": int(maj), "pixels": img9[int(idx)][1]})
typical = []
for idx, d, dist in typ_rows_t:
    assert img9[int(idx)][0] == int(d)
    typical.append({"index": int(idx), "digit": int(d), "distance": float(dist), "distanceText": dist, "pixels": img9[int(idx)][1]})
assert unusual[0]["distanceText"] == anom["largestText"]
cross_check = [{"index": int(a), "digit": int(b), "distanceText": c} for a, b, c in raw_json(find(9, r"^cross-check, .*: (\[\[.*\]\])$").group(1))]
# image indices < 40 are in §0 too: check they match
for im in unusual + typical:
    if im["index"] < 40:
        assert first_images[im["index"]]["pixels"] == im["pixels"]

# ── §10 the half-moons ──────────────────────────────────────────────────────────────────────────────────
moons_recipe = re.search(r"made-up data: (.*)\) ==$", next(l for l in vd.split("\n") if l.startswith("== 10."))).group(1)
moons_km_ari = find(10, r"^k-means \(k = 2\) vs the true moons: adjusted Rand index ([\d.]+)$").group(1)
m = find(10, r"^DBSCAN \(eps = ([\d.]+), min_samples = (\d+), no k given\) vs the true moons: ([\d.]+), clusters found (\d+), points left as noise (\d+)$")
moons_db = {"epsText": m.group(1), "minSamples": int(m.group(2)), "ariText": m.group(3), "clusters": int(m.group(4)), "noisePoints": int(m.group(5))}
moon_points = nums(raw_json(find(10, r"^points \[x, y, true moon, k-means cluster, DBSCAN cluster\]: (\[\[.*\]\])$").group(1)))
assert len(moon_points) == 300
# derived (for drawing the straight boundary): k-means' two centers = the mean of each k-means cluster's printed points
moon_km_centers = []
for k in range(2):
    mem = [p for p in moon_points if p[3] == k]
    moon_km_centers.append([round(mean([p[0] for p in mem]), 3), round(mean([p[1] for p in mem]), 3)])
mis = 0
for p in moon_points:
    dd = [(p[0] - cx) ** 2 + (p[1] - cy) ** 2 for cx, cy in moon_km_centers]
    mis += dd.index(min(dd)) != p[3]
if mis:
    warnings.append(f"§10: {mis} points sit on the other side of the boundary drawn from the derived k-means centers")
# DBSCAN agrees with the true moons exactly (ARI 1.00): check the labels up to renaming
pairs = {(p[2], p[4]) for p in moon_points}
assert len(pairs) == 2 and moons_db["noisePoints"] == sum(1 for p in moon_points if p[4] == -1)
# derived (illustration): DBSCAN's growth order, a breadth-first spread through eps-neighbours from one end of each moon
eps = float(moons_db["epsText"])
nbrs = [[j for j, q in enumerate(moon_points) if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 <= eps * eps] for p in moon_points]
core = [len(nb) >= moons_db["minSamples"] for nb in nbrs]
hops = [-1] * len(moon_points)
for c in sorted({p[4] for p in moon_points}):
    mem = [i for i, p in enumerate(moon_points) if p[4] == c and core[i]]
    xs = [moon_points[i][0] for i in mem]
    # the upper moon starts at its left end, the lower at its right end (they sweep toward each other)
    upper = mean([moon_points[i][1] for i in mem]) > 0.25
    seed = mem[xs.index(min(xs))] if upper else mem[xs.index(max(xs))]
    hops[seed] = 0
    queue = [seed]
    while queue:
        i = queue.pop(0)
        if not core[i]:
            continue
        for j in nbrs[i]:
            if hops[j] < 0 and moon_points[j][4] == c:
                hops[j] = hops[i] + 1
                queue.append(j)
unreached = sum(1 for h in hops if h < 0)
max_hop = max(hops)
growth = [round(h / max_hop, 3) if h >= 0 else 1 for h in hops]
if unreached:
    warnings.append(f"§10 growth: {unreached} points not reached from the seeds (they get order 1)")
info.append(f"§10 derived k-means centers {moon_km_centers}; DBSCAN growth {max_hop} hops")

# ── §11 variance vs importance ──────────────────────────────────────────────────────────────────────────
v_recipe = re.search(r"\((made-up data, .*?)\) ==$", next(l for l in vd.split("\n") if l.startswith("== 11."))).group(1)
m = find(11, r"^spread \(std\): loud column ([\d.]+), quiet column ([\d.]+)$")
var_imp = {"loudStdText": m.group(1), "quietStdText": m.group(2)}
m = find(11, r"^PCA's first component keeps ([\d.]+%) of the variance; its direction \[loud, quiet\] = (\[.*\])$")
var_imp.update({"pc1KeepsText": m.group(1), "pc1Direction": nums(raw_json(m.group(2))), "pc1DirectionTexts": raw_json(m.group(2))})
m = find(11, r"^logistic regression, 5-fold CV accuracy: both columns ([\d.]+%), PCA's first component only ([\d.]+%)$")
var_imp.update({"bothText": m.group(1), "firstOnlyText": m.group(2)})

# ── §12 all 1,797 images (encoded) ─────────────────────────────────────────────────────────────────────
INK = "0123456789abcdefg"
assert "'0'-'9' then 'a'-'g' for ink 0-16 (64 characters per image)" in find(12, r"^encoding: ").string
all_labels = find(12, r"^labels \(.*\): (\d+)$").group(1)
all_images = json.loads(find(12, r"^images: (\[.*\])$").group(1))
assert len(all_labels) == n_images and len(all_images) == n_images
assert all(len(im) == n_pixels and set(im) <= set(INK) for im in all_images)


def decode(code):
    return [[INK.index(ch) for ch in code[r * 8:(r + 1) * 8]] for r in range(8)]


assert [int(c) for c in all_labels] == [p[2] for p in pca_points], "§12 labels != §5's true digits"
assert {d: all_labels.count(str(d)) for d in range(10)} == digit_counts
for im in first_images:
    assert decode(all_images[im["index"]]) == im["pixels"] and int(all_labels[im["index"]]) == im["label"]
for im in unusual + typical:
    assert decode(all_images[im["index"]]) == im["pixels"] and int(all_labels[im["index"]]) == im["digit"]
# where §6's test image and its training neighbours sit in the dataset (unique pixel matches)
by_code = {}
for i, code in enumerate(all_images):
    by_code.setdefault(code, []).append(i)


def dataset_index(pixels):
    code = "".join(INK[v] for r in pixels for v in r)
    hits = by_code.get(code, [])
    if len(hits) != 1:
        warnings.append(f"§12: {len(hits)} dataset images match one of §6's images")
        return None
    return hits[0]


probe["datasetIndex"] = dataset_index(probe["pixels"])
for nb in neighbors:
    nb["datasetIndex"] = dataset_index(nb["pixels"])
dup_codes = sum(1 for v in by_code.values() if len(v) > 1)
info.append(f"§12: {len(all_images)} images, {dup_codes} pixel patterns appear more than once; §6 probe = dataset image {probe['datasetIndex']}, "
            f"neighbours {[nb['datasetIndex'] for nb in neighbors]}")

# ── §13 the made-up points behind two pictures ─────────────────────────────────────────────────────────
m = find(13, r"^  query (\[.*\]); nearest: point (\d+) at ([\d.]+); farthest: point (\d+) at ([\d.]+)$")
sq_query = nums(raw_json(m.group(1)))
sq_near = {"index": int(m.group(2)), "distanceText": m.group(3)}
sq_far = {"index": int(m.group(4)), "distanceText": m.group(5)}
square_pts = nums(raw_json(find(13, r"^  points \[x, y\]: (\[\[.*\]\])$").group(1)))
assert len(square_pts) == 1000
c2 = next(c for c in curse if c["dim"] == 2)
assert sq_near["distanceText"] == c2["nearestText"] and sq_far["distanceText"] == c2["farthestText"], "§13a != §8's first query"
d_sq = [math.hypot(x - sq_query[0], y - sq_query[1]) for x, y in square_pts]
if d_sq.index(min(d_sq)) != sq_near["index"] or d_sq.index(max(d_sq)) != sq_far["index"]:
    warnings.append("§13a: nearest / farthest from the printed (rounded) points differ from the printed indices")
hist_sq = [0] * 10
for d in d_sq:
    hist_sq[min(9, int(d / max(d_sq) * 10))] += 1
if hist_sq != c2["hist"]:
    # expected: rounding to 3 decimals moves a few distances across bin edges; pictures use §8's printed histogram
    info.append(f"§13a: histogram from the rounded points {hist_sq} vs §8's printed {c2['hist']} (draw §8's)")
var_points = nums(raw_json(find(13, r"^  points: (\[\[.*\]\])$").group(1)))
assert len(var_points) == 400


def pstd(xs):
    mu = mean(xs)
    return math.sqrt(mean([(x - mu) ** 2 for x in xs]))


assert close(pstd([p[0] for p in var_points]), float(var_imp["loudStdText"]), 0.01)
assert close(pstd([p[1] for p in var_points]), float(var_imp["quietStdText"]), 0.01)
info.append(f"§13: square query {sq_query}, nearest {sq_near}, farthest {sq_far}; 400 variance points, {sum(p[2] for p in var_points)} with label 1")

# ── hands-on (output_clusters.txt + the script) ─────────────────────────────────────────────────────────
out_lines = [l for l in out_txt.split("\n")]
while out_lines and out_lines[-1] == "":
    out_lines.pop()
m = re.search(r"^images: (\d+), numbers per image: (\d+)$", out_txt, re.M)
assert int(m.group(1)) == n_images and int(m.group(2)) == n_pixels
ho = {}
for name in ["digits", "noise"]:
    mm = re.search(rf"^{name}: 10 clusters, sizes (\[.*\])$", out_txt, re.M)
    ho[name] = {"sizesText": mm.group(1), "sizes": nums(raw_json(mm.group(1)))}
ho["digits"]["silhouetteText"], ho["digits"]["rerunText"] = re.search(r"^  silhouette ([\d.]+), agreement with a rerun ([\d.]+)\n  match", out_txt, re.M).groups()
ho["noise"]["silhouetteText"], ho["noise"]["rerunText"] = re.search(r"^noise: .*\n  silhouette ([\d.]+), agreement with a rerun ([\d.]+)$", out_txt, re.M).groups()
ho["digits"]["matchText"] = re.search(r"^  match with the hidden labels: ([\d.]+)$", out_txt, re.M).group(1)
ho["varianceText"] = re.search(r"^variance kept by each component: (\[.*\]) \.\.\.$", out_txt, re.M).group(1)
ho["first2Text"] = re.search(r"^the first 2 components keep ([\d.]+%)$", out_txt, re.M).group(1)
ho["n90"] = int(re.search(r"^components needed to keep 90%: (\d+)$", out_txt, re.M).group(1))
# the hands-on agrees with visual_data.txt
assert ho["noise"]["sizes"] == noise_sizes and sorted(c["size"] for c in clusters10) == ho["digits"]["sizes"]
assert ho["digits"]["silhouetteText"] == baselines[0]["silhouetteText"] and ho["noise"]["silhouetteText"] == noise_sil
assert close(float(ho["digits"]["matchText"]), float(ari10_text), 0.0051) and ho["first2Text"] == pca_first2["bothText"]
assert ho["n90"] == next(r["n"] for r in needed if r["targetText"] == "90%")
assert close(float(ho["digits"]["rerunText"]), float(baselines[0]["rerunText"]), 0.0051)
assert close(float(ho["noise"]["rerunText"]), float(noise_rerun), 0.0051)


def code_lines(src):
    """The script's code as shown on screen: the header comment block and blank lines dropped, the rest verbatim."""
    lines = src.split("\n")
    i = 0
    while i < len(lines) and (lines[i].startswith("#") or lines[i].strip() == ""):
        i += 1
    return [l for l in lines[i:] if l.strip() != ""]


hands_code = code_lines(hands_py)
hands_bare = [re.sub(r"\s+# .*$", "", l) for l in hands_code]

# ── write the TypeScript ────────────────────────────────────────────────────────────────────────────────
def head(title):
    emit("// ── " + title + " " + "─" * max(4, 110 - len(title)))
    emit()


emit("// Real outputs used on screen in AI08, generated from")
emit("// series/02-artificial-intelligence/ai08-learning-without-labels-clustering-pca/code/{visual_data,output_clusters}.txt and")
emit("// cluster_digits_vs_noise.py by the AI08 kit's converter (code/make_cluster_data.py <code dir> <this file>), which parses the")
emit("// .txt outputs and re-checks them against each other. GENERATED: never edit a number by hand; re-run the Python scripts,")
emit("// then the converter.")
emit("// Data: the handwritten digits bundled with scikit-learn (load_digits; UCI Optical Recognition of Handwritten Digits,")
emit("// Alpaydin & Kaynak, CC BY 4.0) and the Wine table (load_wine; UCI Wine, CC BY 4.0). The noise, the shuffled pixels, the")
emit("// random points, the half-moons and the loud/quiet columns are made-up data (stated seeds). `…Text` fields are display")
emit("// strings exactly as printed (ASCII '-'; swap in U+2212 with `minus()` from aiClusters.tsx when you show them).")
emit()
emit("/** An 8 × 8 image as printed: 8 rows of 8 pixel values (ink 0–16; centers and rebuilds have 1 decimal, PCA directions 2). */")
emit("export type Grid = number[][];")
emit("/** A labelled image. */")
emit("export type DigitImage = {index: number; label: number; pixels: Grid};")
emit("/** One k-means state (§1): the centers, the assignment to the nearest of them, and its inertia. */")
emit("export type KMeansStep = {")
emit("\tstep: number;")
emit("\t/** The 4 centers [x, y], index = cluster id. */")
emit("\tcenters: [number, number][];")
emit("\t/** The centers as printed, e.g. '[21.3, 4.5]'. */")
emit("\tcenterTexts: string[];")
emit("\tsizes: number[];")
emit("\tinertia: number;")
emit("\tinertiaText: string;")
emit("\t/** One character per point ('0'–'3'), same order as KM_POINTS: the nearest of these centers. */")
emit("\tassign: string;")
emit("};")
emit("export type CurveSeries = 'digits' | 'noise' | 'shuffled pixels';")
emit("export type KCurve = {")
emit("\t/** Inertia for k = 1–15. */")
emit("\tinertia: number[];")
emit("\t/** Inertia as % of k = 1, k = 1–15 (and as printed). */")
emit("\tinertiaPct: number[];")
emit("\tinertiaPctTexts: string[];")
emit("\t/** Silhouette for k = 2–15 (index 0 = k 2), and as printed. */")
emit("\tsilhouette: number[];")
emit("\tsilhouetteTexts: string[];")
emit("\tbest: {k: number; value: number; text: string};")
emit("};")
emit()

head("§0 the digits")
emit("/** §0: the dataset. `digitCounts[d]` = how many images of digit d (hidden from k-means, PCA and the anomaly detector). */")
emit("export const DATASET = " + ts({
    "images": n_images, "pixels": n_pixels, "side": side, "inkMin": ink_min, "inkMax": ink_max,
    "digitCounts": digit_counts, "name": "handwritten digits", "sourceText": "UCI · CC BY 4.0",
}) + " as const;")
emit("/** §0: the first 40 images (index, true label, 8 × 8 pixels). FIRST_IMAGES[i].index === i. */")
emit("export const FIRST_IMAGES: DigitImage[] = [")
for im in first_images:
    emit("\t" + ts(im, 1, 10**9) + ",")
emit("];")
emit("/** §0: straight-line distance between two images (64 numbers each): image 0 (a 0) to image 10 (a 0), and to image 7 (a 7). */")
emit("export const PAIR_DISTANCES = " + ts({
    "sameDigit": {"from": 0, "to": 10, "value": float(dist_text[0]), "text": dist_text[0]},
    "otherDigit": {"from": 0, "to": 7, "value": float(dist_text[1]), "text": dist_text[1]},
}) + " as const;")
emit()

head("§1 k-means step by step (digits 0, 3, 4, 7 on PCA's two numbers, k = 4)")
emit("/** §1: the setup. `range` = [xMin, xMax, yMin, yMax] as printed. */")
emit("export const KM_INFO = " + ts({
    "points": km_n, "digits": [0, 3, 4, 7], "perDigit": km_digit_n, "range": km_range, "k": 4,
    "startText": start_text, "convergedAfter": converged_after, "ari": float(km_ari_text), "ariText": km_ari_text,
}) + " as const;")
emit("/** §1: the 721 points [x, y, true digit] (PCA's two numbers; the same as PCA_POINTS for these digits, in order). */")
emit("export const KM_POINTS: [number, number, number][] = " + ts(km_points) + ";")
emit("/** §1: every state of Lloyd's algorithm, step 0 (4 random images as centers) to step 6 (converged: step 6 = step 5's")
emit(" * assignment). Step s's centers are the means of step s−1's assignment. */")
emit("export const KM_STEPS: KMeansStep[] = [")
for s in km_steps:
    emit("\t" + ts(s, 1, 10**9) + ",")
emit("];")
emit()

head("§2 k-means, k = 10, on all 64 pixels")
emit("/** §2: KMeans(n_clusters=10, random_state=0) as in the hands-on: the defaults it used, iterations and inertia. */")
emit("export const KM10 = " + ts(km10_info) + " as const;")
emit("/** §2: the 10 clusters, ordered by their most common true digit (cluster ids are arbitrary). `center` = the average image")
dup = sorted({c["majority"] for c in clusters10 if sum(1 for o in clusters10 if o["majority"] == c["majority"]) > 1})
dup_txt = "; ".join(f"mostly {d}: ids " + " and ".join(str(c["id"]) for c in clusters10 if c["majority"] == d) for d in dup)
emit(f" * of the cluster (\"the average digits\", violet). Shared majorities ({dup_txt}); no cluster for {', '.join(map(str, no_cluster))}. */")
emit("export const KM10_CLUSTERS: {id: number; size: number; majority: number; majorityCount: number; majorityPctText: string; top: {digit: number; count: number}[]; center: Grid}[] = [")
for c in clusters10:
    emit("\t" + ts(c, 1, 10**9) + ",")
emit("];")
emit("/** §2: the cluster-vs-label table: KM10_TABLE[digit][column], columns in KM10_CLUSTERS order. */")
emit("export const KM10_TABLE: number[][] = " + ts(table10) + ";")
emit("/** §2: naming each cluster after its most common digit; digits with no cluster of their own; the adjusted Rand index. */")
emit("export const KM10_SCORES = " + ts({
    "majorityRight": majority_right, "noCluster": no_cluster, "ari": float(ari10_text), "ariText": ari10_text,
}) + " as const;")
emit("/** §2: five random starts (random_state 0–4): match with the true digits (ARI) and inertia. */")
emit("export const KM10_STARTS: {seed: number; ari: number; ariText: string; inertia: number}[] = " + ts(starts) + ";")
emit()

head("§3 choosing k (k = 1–15)")
emit("/** §3: inertia (elbow) and silhouette per k for the digits, the noise and the shuffled pixels. */")
emit("export const K_CURVES: Record<CurveSeries, KCurve> = {")
for name, cv in curves.items():
    emit(f"\t{qs(name)}: " + ts(cv, 1, 10**9) + ",")
emit("};")
emit("/** §3: the k values on the x axis. Silhouette starts at k = 2. */")
emit("export const K_VALUES = " + ts(list(range(1, 16))) + ";")
emit()

head("§4 clusters in pure noise")
emit("/** §4a: 400 random points in a square [x, y, cluster], KMeans(n_clusters=4, random_state=0); centers in cluster-id order. */")
emit("export const NOISE_SQUARE = " + ts({
    "seedText": sq_seed,
    "sizes": sq_sizes,
    "silhouetteText": sq_sil,
    "centers": nums(sq_centers_raw),
    "centerTexts": [f"[{a}, {b}]" for a, b in sq_centers_raw],
}) + " as const;")
emit("export const NOISE_SQUARE_POINTS: [number, number, number][] = " + ts(sq_points) + ";")
emit("/** §4b: 1,797 images of pure static (uniform 0–16), k = 10: sorted sizes, silhouette, agreement with a rerun; three of the")
emit(" * images (rounded to whole ink) and the 10 cluster centers (all near 8: flat grey). */")
emit("export const NOISE_IMAGES = " + ts({
    "sizes": noise_sizes, "silhouetteText": noise_sil, "rerunText": noise_rerun, "centerRangeTexts": noise_center_range,
}) + " as const;")
emit("export const NOISE_TILES: Grid[] = " + ts(noise_images) + ";")
emit("export const NOISE_CENTERS: Grid[] = " + ts(noise_centers) + ";")
emit("/** §4c: the digits with each pixel column shuffled on its own, k = 10; three shuffled images. */")
emit("export const SHUFFLED = " + ts({"sizes": shuf_sizes, "silhouetteText": shuf_sil, "rerunText": shuf_rerun}) + " as const;")
emit("export const SHUFFLED_TILES: Grid[] = " + ts(shuf_images) + ";")
emit("/** §4d: side by side at k = 10 (S07's table): silhouette, inertia at k = 10 as % of k = 1, agreement with a rerun. */")
emit("export const BASELINES: {name: CurveSeries; silhouetteText: string; inertiaPctText: string; rerunText: string}[] = " + ts(baselines) + ";")
emit()

head("§5 PCA")
emit("/** §5: share of the variance per component (all 64, 4 decimals) and the running total. */")
emit("export const PCA_RATIO: number[] = " + ts([num(t) for t in ratio_t]) + ";")
emit("export const PCA_CUMULATIVE: number[] = " + ts([num(t) for t in cum_t]) + ";")
emit("/** §5: components needed to keep 50 / 80 / 90 / 95 / 99% (and what they keep); the first two components. */")
emit("export const PCA_NEEDED: {targetText: string; n: number; keepsText: string}[] = " + ts(needed) + ";")
emit("export const PCA_FIRST2 = " + ts(pca_first2) + " as const;")
emit("/** §5: the mean image (1 decimal) and the first two directions (2 decimals; + = more ink, − = less: PixelDigit `diverging`). */")
emit("export const PCA_MEAN: Grid = " + ts(pca_mean) + ";")
emit("export const PCA_COMPONENTS: Grid[] = " + ts([pca_c1, pca_c2]) + ";")
emit("/** §5: all 1,797 images as 2 numbers [component 1, component 2, true digit, §2's k-means cluster id]. `range` as printed. */")
emit("export const PCA_RANGE = " + ts(pca_range) + " as const;")
emit("export const PCA_POINTS: [number, number, number, number][] = " + ts(pca_points) + ";")
emit("/** §5: the center of each true digit on the 2-number map. */")
emit("export const PCA_DIGIT_CENTERS: Record<number, [number, number]> = " + ts(digit_centers) + ";")
emit("/** §5: one image (§6's first test image, a 2) rebuilt from its first n components, with the typical pixel error. */")
emit("export const PCA_REBUILD = " + ts({"digit": probe_digit, "original": rebuild_original}) + ";")
emit("export const PCA_REBUILD_STEPS: {n: number; keepsText: string; errorText: string; pixels: Grid}[] = [")
for r in rebuild:
    emit("\t" + ts(r, 1, 10**9) + ",")
emit("];")
emit()

head("§6 k-nearest neighbors")
emit("/** §6: the split, the default model, the scan (distances measured for one prediction; farthest and median distance). */")
emit("export const KNN = " + ts({
    "train": knn_train, "test": knn_test, "splitText": knn_split_how, "default": knn_default, "scan": knn_scan,
    "vote": vote, "predicts": predicts,
}) + " as const;")
emit("/** §6: test accuracy per k. */")
emit("export const KNN_ACCURACY: {k: number; accText: string; correct: number; total: number}[] = " + ts(knn_acc) + ";")
emit("/** §6: the first test image (a 2) and its 5 nearest training images, nearest first. `index` = training index;")
emit(" * `datasetIndex` = the same image's position in the full set (DIGIT_IMAGES), matched by its pixels (§12). */")
emit("export const KNN_PROBE = " + ts(probe) + ";")
emit("export const KNN_NEIGHBORS: {index: number; datasetIndex: number | null; digit: number; distance: number; distanceText: string; pixels: Grid}[] = [")
for nb in neighbors:
    emit("\t" + ts(nb, 1, 10**9) + ",")
emit("];")
emit("/** §6: k-NN (k = 5) after PCA, fitted on the training images only. */")
emit("export const KNN_AFTER_PCA: {n: number; accText: string}[] = " + ts(knn_pca) + ";")
emit()

head("§7 scaling: the wine table")
emit("/** §7: 178 wines, 13 measurements, 3 cultivars; four columns' ranges; k-NN and k-means, raw vs standardized. */")
emit("export const WINE = " + ts({**wine, "sourceText": "UCI Wine · CC BY 4.0"}) + " as const;")
emit("export const WINE_COLUMNS = " + ts(wine_cols) + " as const;")
emit()

head("§8 the curse of dimensionality")
emit("/** §8: 1,000 random points, 100 queries per dimension: mean nearest / farthest ratio, the first query's nearest and farthest,")
emit(" * and its 1,000 distances as a share of its farthest in 10 bins from 0 to 1. */")
emit("export const CURSE: {dim: number; ratio: number; ratioText: string; nearestText: string; farthestText: string; hist: number[]}[] = [")
for c in curse:
    emit("\t" + ts(c, 1, 10**9) + ",")
emit("];")
emit("/** §8: the same ratio for 100 real images vs 100 static images (64 numbers each). */")
emit("export const CURSE_REAL = " + ts({"digitsText": curse_real["digits"], "noiseText": curse_real["noise"], "dim": n_pixels}) + " as const;")
emit("/** §13a: the 2-D panel's real points: §8's first query and its nearest / farthest point (indices into CURSE_SQUARE_POINTS),")
emit(" * regenerated from §8's seed (made-up data · random points). For its histogram use CURSE[0].hist: recomputed from these")
emit(" * 3-decimal points, a few distances cross a bin edge. */")
emit("export const CURSE_SQUARE = " + ts({"query": sq_query, "nearest": sq_near, "farthest": sq_far}) + " as const;")
emit("/** §13a: the 1,000 random points in the unit square [x, y] (3 decimals). */")
emit("export const CURSE_SQUARE_POINTS: [number, number][] = " + ts(square_pts) + ";")
emit()

head("§9 anomalies (distance to the nearest of §2's 10 centers)")
emit("/** §9: median, 99th percentile, largest; images flagged; histogram of the 1,797 distances (bins of 2 from 6 to 44). */")
emit("export const ANOMALY = " + ts({**anom, "bins": anom_bins, "hist": anom_hist}) + " as const;")
emit("/** §9: the 5 most unusual images (farthest first; `nearestMajority` = the most common digit of their nearest cluster). */")
emit("export const ANOMALY_UNUSUAL: {index: number; digit: number; distance: number; distanceText: string; nearestMajority: number; pixels: Grid}[] = [")
for im in unusual:
    emit("\t" + ts(im, 1, 10**9) + ",")
emit("];")
emit("/** §9: the 3 most typical images (nearest first). */")
emit("export const ANOMALY_TYPICAL: {index: number; digit: number; distance: number; distanceText: string; pixels: Grid}[] = [")
for im in typical:
    emit("\t" + ts(im, 1, 10**9) + ",")
emit("];")
emit("/** §9: cross-check: mean distance to the 5 nearest other images, top 5. */")
emit("export const ANOMALY_CROSS_CHECK: {index: number; digit: number; distanceText: string}[] = " + ts(cross_check) + ";")
emit()

head("§10 the half-moons (made-up data)")
emit("/** §10: k-means (k = 2) vs DBSCAN on two half-moons. `kmCenters` is DERIVED (the mean of each k-means cluster's printed")
emit(" * points, for drawing its straight boundary; not printed). */")
emit("export const MOONS = " + ts({
    "recipeText": moons_recipe, "kmeansAriText": moons_km_ari, "dbscan": moons_db, "kmCenters": moon_km_centers,
}) + " as const;")
emit("/** §10: the 300 points [x, y, true moon, k-means cluster, DBSCAN cluster]. */")
emit("export const MOON_POINTS: [number, number, number, number, number][] = " + ts(moon_points) + ";")
emit("/** DERIVED, an illustration of how DBSCAN spreads: each point's hop count (0–1) in a breadth-first walk through")
emit(" * eps-neighbours (core points only) from one end of each moon, on the printed (rounded) points. The final labels are real. */")
emit("export const MOON_DBSCAN_GROWTH: number[] = " + ts(growth) + ";")
emit()

head("§11 variance is not importance (made-up data)")
emit("/** §11: the loud / quiet columns: spreads, PCA's first direction, the two accuracies. */")
emit("export const VARIANCE_VS_IMPORTANCE = " + ts({**var_imp, "recipeText": v_recipe}) + " as const;")
emit("/** §13b: the 400 points [loud, quiet, label 0/1] (2 decimals), regenerated from §11's seed. */")
emit("export const VARIANCE_POINTS: [number, number, number][] = " + ts(var_points) + ";")
emit()

head("hands-on (S15)")
emit("/** output_clusters.txt, parsed (display strings as printed). */")
emit("export const HANDS_ON = " + ts(ho) + " as const;")
emit("/** code/output_clusters.txt, verbatim. */")
emit("export const CLUSTER_OUTPUT = [")
for l in out_lines:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** code/cluster_digits_vs_noise.py, the lines shown on screen (header comment and blank lines dropped; the rest verbatim). */")
emit("export const CLUSTER_CODE = [")
for l in hands_code:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** CLUSTER_CODE with the trailing `# …` comments removed (shorter lines for the Notebook; the code itself is verbatim). */")
emit("export const CLUSTER_CODE_BARE = [")
for l in hands_bare:
    emit("\t" + qs(l) + ",")
emit("];")
emit()

head("§12 all 1,797 images, in dataset order (for the whole-set pictures)")
emit("/** §12: one character per pixel, row by row: '0'–'9' then 'a'–'g' = ink 0–16. Decode with decodeDigit() (aiClusters.tsx). */")
emit("export const INK_CODE = " + qs(INK) + ";")
emit("/** §12: the true digit of every image, one character each (DIGIT_LABELS[i] belongs to DIGIT_IMAGES[i]). */")
emit("export const DIGIT_LABELS = " + qs(all_labels) + ";")
emit("/** §12: all 1,797 images (64 characters each), in dataset order: index i = image i everywhere in this file. */")
emit("export const DIGIT_IMAGES: string[] = [")
for k in range(0, len(all_images), 8):
    emit("\t" + ", ".join(qs(c) for c in all_images[k:k + 8]) + ",")
emit("];")
emit()

OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
for s in info:
    print("INFO", s)
for w in warnings:
    print("WARNING", w)
