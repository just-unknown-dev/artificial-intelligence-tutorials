# Converter: AI06 code/*.txt (+ spam_metrics.py) -> remotion/src/episodes/ai06/metricsData.ts
# Parses the printed outputs, checks every display string against the numbers it came from, and writes typed consts.
# Run:  python -I make_metrics_data.py <repo root>
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[4])  # the video project
CODE = ROOT / "series/02-artificial-intelligence/ai06-is-your-model-any-good-metrics/code"
OUT = ROOT / "remotion/src/episodes/ai06/metricsData.ts"

vd_lines = (CODE / "visual_data.txt").read_text(encoding="utf-8").splitlines()
om_lines = (CODE / "output_metrics.txt").read_text(encoding="utf-8").splitlines()
py_lines = (CODE / "spam_metrics.py").read_text(encoding="utf-8").splitlines()
VD = "\n".join(vd_lines)


def need(cond, what):
    if not cond:
        raise SystemExit(f"check failed: {what}")


def find(pattern, text=VD, flags=0):
    m = re.search(pattern, text, flags)
    need(m is not None, f"pattern not found: {pattern}")
    return m


def section(n):
    """Lines of section n (from the line starting 'n. ' to the next section header)."""
    start = next(i for i, l in enumerate(vd_lines) if l.startswith(f"{n}. "))
    end = next((i for i in range(start + 1, len(vd_lines)) if re.match(r"^\d+\. ", vd_lines[i])), len(vd_lines))
    return vd_lines[start:end]


def pct(v, d=1):
    return f"{v * 100:.{d}f}%"


def thousands(n):
    return f"{n:,}"


SPAM, GOOD = None, None

# --- confusion lines: "  name   TP  114  FP    1  FN   35  TN   965 | accuracy  96.8%  precision  99.1%  recall  76.5%  F1  86.4%"
CONF_RE = re.compile(
    r"^\s+(?P<name>.+?)\s+TP\s+(?P<tp>\d+)\s+FP\s+(?P<fp>\d+)\s+FN\s+(?P<fn>\d+)\s+TN\s+(?P<tn>\d+)\s+\|\s+accuracy\s+(?P<acc>[\d.]+%)\s+precision\s+(?P<pre>[\d.]+%)\s+recall\s+(?P<rec>[\d.]+%)\s+F1\s+(?P<f1>[\d.]+%)$"
)


def scored(line):
    m = CONF_RE.match(line)
    need(m is not None, f"confusion line: {line!r}")
    tp, fp, fn, tn = (int(m[k]) for k in ("tp", "fp", "fn", "tn"))
    n = tp + fp + fn + tn
    acc = (tp + tn) / n
    pre = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    for v, t in ((acc, m["acc"]), (pre, m["pre"]), (rec, m["rec"]), (f1, m["f1"])):
        need(pct(v) == t, f"{m['name']}: {v} vs printed {t}")
    return {
        "label": m["name"],
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": round(acc, 6), "precision": round(pre, 6), "recall": round(rec, 6), "f1": round(f1, 6),
        "accuracyText": m["acc"], "precisionText": m["pre"], "recallText": m["rec"], "f1Text": m["f1"],
    }


# ── §0 hypothetical screening
s0 = section(0)
m = find(r"^0\. HYPOTHETICAL screening \(illustration\): ([\d,]+) people, (\d+)% have the disease", s0[0])
people = int(m[1].replace(",", ""))
sick_share_text = m[2] + "%"
screen = scored(s0[1])
need(screen["tp"] + screen["fn"] == people * int(m[2]) // 100, "§0 sick count")
SCREENING = {
    "people": people, "peopleText": m[1],
    "sick": screen["tp"] + screen["fn"], "sickText": thousands(screen["tp"] + screen["fn"]),
    "healthy": screen["tn"] + screen["fp"], "healthyText": thousands(screen["tn"] + screen["fp"]),
    "sickShareText": sick_share_text,
    "right": screen["tp"] + screen["tn"], "rightText": thousands(screen["tp"] + screen["tn"]),
    "found": screen["tp"], "foundText": str(screen["tp"]),
    "test": screen,
}

# ── §1 test set
m = find(r"^1\. test set: (\d+) messages = (\d+) spam \+ (\d+) good \(spam share ([\d.]+%)\)$", flags=re.M)
SPAM, GOOD = int(m[2]), int(m[3])
need(SPAM + GOOD == int(m[1]), "§1 sizes")
need(pct(SPAM / int(m[1])) == m[4], "§1 share")
TEST_SET = {
    "messages": int(m[1]), "messagesText": thousands(int(m[1])), "spam": SPAM, "good": GOOD,
    "spamShare": round(SPAM / int(m[1]), 6), "spamShareText": m[4],
}

# ── §2 baselines and the two filters
s2 = section(2)
rows2 = [scored(l) for l in s2[1:] if "TP" in l]
need([r["label"] for r in rows2] == ["always 'not spam'", "always 'spam'", "flag only the single surest message",
                                     "AI04's filter, threshold 0.5", "AI04's filter + balanced weights"], "§2 labels")
ALWAYS_NOT_SPAM, ALWAYS_SPAM, SUREST_ONLY, FILTER, BALANCED = rows2
for r in rows2:
    need(r["tp"] + r["fn"] == SPAM and r["fp"] + r["tn"] == GOOD, f"§2 totals {r['label']}")

# ── §3 formulas worked
s3 = "\n".join(section(3))
m = find(r"\[\[TN (\d+), FP (\d+)\], \[FN (\d+), TP (\d+)\]\]", s3)
need([int(x) for x in m.groups()] == [FILTER["tn"], FILTER["fp"], FILTER["fn"], FILTER["tp"]], "§3 matrix")
acc = find(r"accuracy\s+= \(TP \+ TN\) / all\s+= (.+?) = ([\d.]+%)", s3)
pre = find(r"precision = TP / \(TP \+ FP\)\s+= (.+?) = ([\d.]+%)", s3)
rec = find(r"recall\s+= TP / \(TP \+ FN\)\s+= (.+?) = ([\d.]+%)", s3)
f1 = find(r"F1\s+= 2PR / \(P \+ R\)\s+= ([\d.]+%)\s+\(plain average of P and R: ([\d.]+%)\)", s3)
spec = find(r"specificity = TN / \(TN \+ FP\)\s+= (.+?) = ([\d.]+%);\s+false positive rate = ([\d.]+%)", s3)
alls = find(r"'always spam': precision ([\d.]+%), recall ([\d.]+%) -> plain average ([\d.]+%), F1 ([\d.]+%)", s3)
need(pre[2] == FILTER["precisionText"] and rec[2] == FILTER["recallText"] and f1[1] == FILTER["f1Text"], "§3 vs §2")
need(pct((FILTER["precision"] + FILTER["recall"]) / 2) == f1[2], "§3 plain average")
FORMULAS = {
    "accuracy": {"formula": "(TP + TN) / all", "worked": acc[1], "resultText": acc[2]},
    "precision": {"formula": "TP / (TP + FP)", "worked": pre[1], "resultText": pre[2]},
    "recall": {"formula": "TP / (TP + FN)", "worked": rec[1], "resultText": rec[2]},
    "f1": {"formula": "2PR / (P + R)", "resultText": f1[1], "plainAverageText": f1[2]},
    "specificity": {"formula": "TN / (TN + FP)", "worked": spec[1], "resultText": spec[2], "falsePositiveRateText": spec[3]},
    "alwaysSpam": {"precisionText": alls[1], "recallText": alls[2], "plainAverageText": alls[3], "f1Text": alls[4]},
}
need(FORMULAS["precision"]["worked"] == f"{FILTER['tp']} / {FILTER['tp'] + FILTER['fp']}", "§3 precision worked")

# ── §4 threshold sweep: the table (display strings) + the JSON (numbers)
s4 = section(4)
ROW_RE = re.compile(r"^\s+([\d.]+): caught\s+(\d+), flagged\s+(\d+), precision\s+([\d.]+%), recall\s+([\d.]+%), F1\s+([\d.]+%)$")
table = [ROW_RE.match(l) for l in s4 if ROW_RE.match(l)]
js = json.loads(next(l for l in s4 if l.strip().startswith("[[")).strip())
need(len(table) == len(js) == 19, "§4 row count")
SWEEP = []
for t_m, j in zip(table, js):
    t, caught, flagged, p, r, f = j
    need(float(t_m[1]) == t and int(t_m[2]) == caught and int(t_m[3]) == flagged, f"§4 row {t}")
    # the JSON is rounded to 4 dp, so check the printed strings against the exact fractions of the counts
    pe = caught / (caught + flagged) if caught + flagged else 0.0
    re_ = caught / SPAM
    fe = 2 * pe * re_ / (pe + re_) if pe + re_ else 0.0
    need(round(pe, 4) == p and round(re_, 4) == r and round(fe, 4) == f, f"§4 JSON vs counts {t}")
    need(pct(pe) == t_m[4] and pct(re_) == t_m[5] and pct(fe) == t_m[6], f"§4 texts {t}")
    SWEEP.append({
        "t": t, "tText": t_m[1], "caught": caught, "flagged": flagged,
        "precision": p, "recall": r, "f1": f,
        "precisionText": t_m[4], "recallText": t_m[5], "f1Text": t_m[6],
        "counts": {"tp": caught, "fp": flagged, "fn": SPAM - caught, "tn": GOOD - flagged},
    })
m = find(r"highest probability given to any good message: ([\d.]+); lowest given to any spam: ([\d.]+)")
SCORE_RANGE = {"maxGoodScore": float(m[1]), "maxGoodScoreText": m[1], "minSpamScore": float(m[2]), "minSpamScoreText": m[2]}

# ── §5 validated threshold
s5 = section(5)
m = find(r"^5\. threshold with the best F1 on (\d+) validation folds of the training set: ([\d.]+) \(validation F1 ([\d.]+%)\)$", s5[0])
val_test = scored(s5[1])
need(m[2] in val_test["label"], "§5 label")
VALIDATED = {"t": float(m[2]), "tText": m[2], "folds": int(m[1]), "validationF1Text": m[3], "test": val_test,
             "caught": val_test["tp"], "flagged": val_test["fp"],
             "fprPctText": pct(val_test["fp"] / (val_test["fp"] + val_test["tn"])), "tprPctText": pct(val_test["recall"])}

# ── §6 ROC
s6 = section(6)
m = find(r"^6\. ROC curve, AI04's filter: AUC ([\d.]+) \(a coin flip scores ([\d.]+); a perfect ranking ([\d.]+)\); (\d+) corner points$", s6[0])
roc_pts = json.loads(next(l for l in s6 if l.strip().startswith("[[")).strip())
need(len(roc_pts) == int(m[4]), "§6 point count")
roc_auc, roc_auc_text, coin, perfect = float(m[1]), m[1], m[2], m[3]
# trapezoid area of the corner points must give the printed AUC
area = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(roc_pts, roc_pts[1:]))
need(abs(area - roc_auc) < 0.0015, f"§6 area {area} vs {roc_auc}")
ROC_STOP_RE = re.compile(r"^\s+threshold ([\d.]+): true positive rate ([\d.]+) \((\d+)/(\d+)\), false positive rate ([\d.]+) \((\d+)/(\d+)\)$")
roc_stops = [ROC_STOP_RE.match(l) for l in s6 if ROC_STOP_RE.match(l)]
need(len(roc_stops) == 3, "§6 stops")

# ── §7 pairs
m7 = find(r"^7\. all (\d+) x (\d+) = ([\d,]+) \(spam, good\) pairs: spam scored higher in ([\d,]+), tied (\d+), lower in ([\d,]+) -> ([\d.]+) = the AUC$", flags=re.M)
n_pairs = int(m7[3].replace(",", ""))
higher, tied, lower = int(m7[4].replace(",", "")), int(m7[5]), int(m7[6].replace(",", ""))
need(int(m7[1]) * int(m7[2]) == n_pairs == higher + tied + lower, "§7 pair sums")
need(f"{(higher + 0.5 * tied) / n_pairs:.4f}" == m7[7] == roc_auc_text, "§7 = AUC")
PAIRS = {"spam": int(m7[1]), "good": int(m7[2]), "pairs": n_pairs, "pairsText": m7[3], "higher": higher, "higherText": m7[4],
         "tied": tied, "lower": lower, "lowerText": m7[6], "aucText": m7[7]}

# ── §8 PR
s8 = section(8)
m = find(r"^8\. PR curve, AI04's filter: average precision ([\d.]+); a coin flip scores the spam share, ([\d.]+)$", s8[0])
ap, ap_text, base_text = float(m[1]), m[1], m[2]
need(f"{SPAM / (SPAM + GOOD):.3f}" == base_text, "§8 baseline")
pr_pts = json.loads(next(l for l in s8 if l.strip().startswith("[[")).strip())
m = find(r"one per recall level \((\d+)\)")
need(len(pr_pts) == int(m[1]), "§8 count")
# Recover each level's integer counts: caught = recall × 149, flagged = caught / precision − caught.
levels = []
for r, p in pr_pts:
    k = round(r * SPAM)
    need(round(k / SPAM, 4) == r, f"§8 recall level {r}")
    fp = 0 if k == 0 else round(k / p - k)
    if k:
        need(round(k / (k + fp), 4) == p, f"§8 precision level {r}: {p}")
    levels.append([k, fp])
ap_check = sum((levels[i][0] - levels[i - 1][0]) / SPAM * pr_pts[i][1] for i in range(1, len(levels)))
need(f"{ap_check:.4f}" == ap_text, f"§8 AP from levels {ap_check} vs {ap_text}")
PR_STOP_RE = re.compile(r"^\s+threshold ([\d.]+): recall ([\d.]+), precision ([\d.]+)$")
pr_stops = [PR_STOP_RE.match(l) for l in s8 if PR_STOP_RE.match(l)]
need(len(pr_stops) == 3, "§8 stops")

# ── §9 what-if
s9 = section(9)
m = find(r"^9\. WHAT-IF: every good message counted (\d+) times \(spam share ([\d.]+%)\):$", s9[0])
factor, share_after = int(m[1]), m[2]
need(pct(SPAM / (SPAM + factor * GOOD)) == share_after, "§9 share")
m = find(r"ROC-AUC ([\d.]+) \(was ([\d.]+)\);\s+average precision ([\d.]+) \(was ([\d.]+)\)", "\n".join(s9))
need(m[2] == roc_auc_text and m[4] == ap_text, "§9 'was' values")
roc_after, ap_after = m[1], m[3]
pr_whatif = []
for (r, p), (k, fp) in zip(pr_pts, levels):
    pr_whatif.append([r, 1.0 if k == 0 else round(k / (k + factor * fp), 4)])
ap_w = sum((levels[i][0] - levels[i - 1][0]) / SPAM * (levels[i][0] / (levels[i][0] + factor * levels[i][1])) for i in range(1, len(levels)))
need(f"{ap_w:.4f}" == ap_after, f"§9 AP from levels {ap_w} vs {ap_after}")
W_RE = re.compile(r"^\s+threshold ([\d.]+): caught (\d+), flagged (\d+) -> (\d+); precision ([\d.]+%) -> ([\d.]+%); recall ([\d.]+%) \(unchanged\)$")
w_stops = [W_RE.match(l) for l in s9 if W_RE.match(l)]
need(len(w_stops) == 3, "§9 stops")

# ── §10 default vs balanced
s10 = section(10)
C_RE = re.compile(r"^\s+(default|balanced)\s*: at 0\.5 precision ([\d.]+%), recall ([\d.]+%), F1 ([\d.]+%) \| ROC-AUC ([\d.]+), AP ([\d.]+) \| best F1 at any threshold \(on the test set\) ([\d.]+%) at ([\d.]+): caught (\d+), flagged (\d+)$")
cmp_rows = {mm[1]: mm for mm in (C_RE.match(l) for l in s10) if mm}
need(set(cmp_rows) == {"default", "balanced"}, "§10 rows")
COMPARE = {}
for key, src in (("default", FILTER), ("balanced", BALANCED)):
    mm = cmp_rows[key]
    need((mm[2], mm[3], mm[4]) == (src["precisionText"], src["recallText"], src["f1Text"]), f"§10 {key} vs §2")
    COMPARE[key] = {
        "precisionText": mm[2], "recallText": mm[3], "f1Text": mm[4], "rocAucText": mm[5], "apText": mm[6],
        "best": {"f1Text": mm[7], "t": float(mm[8]), "tText": mm[8], "caught": int(mm[9]), "flagged": int(mm[10])},
    }

# ── §11 deliveries
s11 = section(11)
m = find(r"^11\. MADE-UP deliveries, the learned line: (minutes = ([\d.]+) x km \+ ([\d.]+))$", s11[0])
line_text, w, b = m[1], m[2], m[3]
misses = json.loads(next(l for l in s11 if l.strip().startswith("[[")).strip())
mae = find(r"MAE\s+= average of \|miss\|\s+= ([\d.]+) min", "\n".join(s11))[1]
rmse = find(r"RMSE = square root of average miss\^2 = ([\d.]+) min", "\n".join(s11))[1]
base = find(r"baseline 'always guess the average \(([\d.]+) min\)': MAE ([\d.]+), RMSE ([\d.]+)", "\n".join(s11))
need(f"{sum(abs(e) for _, _, e in misses) / len(misses):.2f}" == mae, "§11 MAE from printed misses")
need(f"{math.sqrt(sum(e * e for _, _, e in misses) / len(misses)):.2f}" == rmse, "§11 RMSE from printed misses")
DELIVERY_POINTS = []
for km, minutes, e in misses:
    DELIVERY_POINTS.append({"km": km, "minutes": minutes, "miss": e, "missText": f"{e:.2f}", "sizeText": f"{abs(e):.2f}",
                            "predicted": round(float(w) * km + float(b), 4)})
    need(abs(float(w) * km + float(b) - minutes - e) < 0.02, f"§11 miss at {km}")

# ── §12 outlier
s12 = "\n".join(section(12))
m = find(r"add one delivery \(([\d.]+) km -> ([\d.]+) min, AI03's outlier\)", s12)
o_km, o_min = m[1], m[2]
m = find(r"its miss: predicted ([\d.]+), off by ([\d.]+) min \(squared: (\d+)\)", s12)
o_pred, o_off, o_sq = m[1], m[2], m[3]
ma = find(r"MAE\s+([\d.]+) -> ([\d.]+) min\s+\(x([\d.]+)\)", s12)
rm = find(r"RMSE ([\d.]+) -> ([\d.]+) min\s+\(x([\d.]+)\)", s12)
sh = find(r"share of the total squared miss from that one delivery: ([\d.]+%); share of the total absolute miss: ([\d.]+%)", s12)
need(ma[1] == mae and rm[1] == rmse, "§12 'before' = §11")

# ── output_metrics.txt: the classification reports
REPORT_ROW = re.compile(r"^\s*(not spam|spam|macro avg|weighted avg)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$")
ACC_ROW = re.compile(r"^\s*accuracy\s+([\d.]+)\s+(\d+)$")
AUC_ROW = re.compile(r"^ROC-AUC: ([\d.]+), average precision: ([\d.]+)$")
starts = [i for i, l in enumerate(om_lines) if l.startswith("--- class_weight=")]
need(len(starts) == 2, "output_metrics blocks")
REPORT, OUT_LINE = {}, {}
for key, start, end, src in (("default", starts[0], starts[1], FILTER), ("balanced", starts[1], len(om_lines), BALANCED)):
    blk = om_lines[start:end]
    mat = [[int(x) for x in re.findall(r"\d+", blk[1])], [int(x) for x in re.findall(r"\d+", blk[2])]]
    need(mat == [[src["tn"], src["fp"]], [src["fn"], src["tp"]]], f"output_metrics {key} matrix vs §2")
    rows, idx = {}, {"header": start, "matrix": [start + 1, start + 2]}
    for j, l in enumerate(blk):
        if "precision    recall  f1-score   support" in l:
            idx["reportHeader"] = start + j
        mm = REPORT_ROW.match(l)
        if mm:
            name = {"not spam": "notSpam", "spam": "spam", "macro avg": "macroAvg", "weighted avg": "weightedAvg"}[mm[1]]
            rows[name] = {"precisionText": mm[2], "recallText": mm[3], "f1Text": mm[4], "support": int(mm[5])}
            idx[name] = start + j
        mm = ACC_ROW.match(l)
        if mm:
            rows["accuracy"] = {"text": mm[1], "support": int(mm[2])}
            idx["accuracy"] = start + j
        mm = AUC_ROW.match(l)
        if mm:
            rows["auc"] = {"rocAucText": mm[1], "apText": mm[2]}
            idx["auc"] = start + j
    need(f"{src['precision']:.3f}" == rows["spam"]["precisionText"] and f"{src['recall']:.3f}" == rows["spam"]["recallText"], f"{key} spam row")
    need(f"{src['f1']:.3f}" == rows["spam"]["f1Text"] and f"{src['accuracy']:.3f}" == rows["accuracy"]["text"], f"{key} f1/acc")
    need(rows["spam"]["support"] == SPAM and rows["notSpam"]["support"] == GOOD, f"{key} support")
    REPORT[key] = {
        "header": blk[0], "matrix": mat, "matrixLines": [blk[1], blk[2]],
        "notSpam": rows["notSpam"], "spam": rows["spam"], "macroAvg": rows["macroAvg"], "weightedAvg": rows["weightedAvg"],
        "accuracyText": rows["accuracy"]["text"], "rocAucText": rows["auc"]["rocAucText"], "apText": rows["auc"]["apText"],
    }
    OUT_LINE[key] = idx
need(f"{roc_auc:.3f}" == REPORT["default"]["rocAucText"] and f"{ap:.3f}" == REPORT["default"]["apText"], "AUC/AP 3 dp")
need(REPORT["balanced"]["rocAucText"] == f"{float(COMPARE['balanced']['rocAucText']):.3f}", "balanced AUC")
need(REPORT["balanced"]["apText"] == f"{float(COMPARE['balanced']['apText']):.3f}", "balanced AP")

# ── spam_metrics.py: the lines shown on screen (comment-only and blank lines dropped, as AI04's SPAM_CODE)
CODE_LINES = [l.rstrip() for l in py_lines if l.strip() and not l.strip().startswith("#")]

# ── the shared stops 0.5 / 0.3 / 0.1, joined across §4, §6, §8, §9
sweep_by_t = {r["t"]: r for r in SWEEP}
STOPS = []
for rs, ps, ws in zip(roc_stops, pr_stops, w_stops):
    t = float(rs[1])
    need(float(ps[1]) == t == float(ws[1]), "stop order")
    row = sweep_by_t[t]
    caught, flagged = int(rs[3]), int(rs[6])
    need(caught == row["caught"] == int(ws[2]) and flagged == row["flagged"] == int(ws[3]), f"stop {t} counts")
    need(f"{caught / SPAM:.3f}" == rs[2] == ps[2] and f"{caught / (caught + flagged):.3f}" == ps[3], f"stop {t} rates")
    need(f"{flagged / GOOD:.4f}" == rs[5], f"stop {t} fpr")
    need(ws[5] == row["precisionText"] and ws[7] == row["recallText"] and int(ws[4]) == factor * flagged, f"stop {t} what-if")
    STOPS.append({
        "t": t, "tText": rs[1], "caught": caught, "flagged": flagged,
        "precision": row["precision"], "recall": row["recall"], "f1": row["f1"],
        "precisionText": row["precisionText"], "recallText": row["recallText"], "f1Text": row["f1Text"],
        "tpr": float(rs[2]), "tprText": rs[2], "fpr": float(rs[5]), "fprText": rs[5],
        "fprPctText": pct(flagged / GOOD), "tprPctText": pct(caught / SPAM),
        "prRecallText": ps[2], "prPrecisionText": ps[3],
        "whatIf": {"flagged": int(ws[4]), "precisionText": ws[6], "precision": round(caught / (caught + factor * flagged), 6)},
        "counts": row["counts"],
    })

# ─────────────────────────────────────────────────────────────────────────────────────────────── write TypeScript
def qs(v):
    """A TypeScript string literal: single quotes unless the text has one (house style)."""
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + v.replace("\\", "\\\\") + "'"


def is_pairs(v):
    return isinstance(v, list) and len(v) >= 4 and all(isinstance(x, list) and len(x) == 2 and all(isinstance(y, (int, float)) for y in x) for x in v)


def inline(v):
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {inline(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(inline(x) for x in v) + "]" + (" as XY[]" if is_pairs(v) else "")
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return qs(v)
    return repr(v)


def ts(v, indent=0, width=118):
    """TypeScript literal: inline when it fits in `width` columns, else one key / item per line (point lists stay inline)."""
    one = inline(v)
    if len(one) + indent * 4 <= width or is_pairs(v) or not isinstance(v, (dict, list)):
        return one
    pad, pad1 = "\t" * indent, "\t" * (indent + 1)
    if isinstance(v, dict):
        return "{\n" + "".join(f"{pad1}{k}: {ts(x, indent + 1, width)},\n" for k, x in v.items()) + pad + "}"
    return "[\n" + "".join(f"{pad1}{ts(x, indent + 1, 10_000 if isinstance(x, dict) else width)},\n" for x in v) + pad + "]"


def ts_rows(rows, indent=1):
    pad = "\t" * indent
    return "[\n" + "".join(f"{pad}{ts(r)},\n" for r in rows) + "]"


def ts_lines(lines):
    return "[\n" + "".join(f"\t{json.dumps(l, ensure_ascii=False)},\n" for l in lines) + "]"


ROC_OBJ = {"auc": roc_auc, "aucText": roc_auc_text, "aucShortText": REPORT["default"]["rocAucText"], "coinFlipText": coin,
           "perfectText": perfect, "points": roc_pts}
PR_OBJ = {"ap": ap, "apText": ap_text, "apShortText": REPORT["default"]["apText"], "baseline": float(base_text),
          "baselineText": base_text, "baselinePctText": TEST_SET["spamShareText"], "points": pr_pts, "levels": levels}
WHAT_IF_OBJ = {"factor": factor, "spamShareBeforeText": TEST_SET["spamShareText"], "spamShareAfterText": share_after,
               "rocAucBeforeText": roc_auc_text, "rocAucAfterText": roc_after, "apBeforeText": ap_text, "apAfterText": ap_after,
               "apBeforeShortText": REPORT["default"]["apText"], "apAfterShortText": f"{float(ap_after):.3f}", "prPoints": pr_whatif}
DELIVERY_OBJ = {"w": float(w), "b": float(b), "wText": w, "bText": b, "lineText": line_text, "points": DELIVERY_POINTS,
                "maeText": mae, "rmseText": rmse, "mae": float(mae), "rmse": float(rmse),
                "baseline": {"meanText": base[1], "maeText": base[2], "rmseText": base[3]}}
OUTLIER_OBJ = {
    "km": float(o_km), "minutes": float(o_min), "kmText": o_km, "minutesText": o_min,
    "predictedText": o_pred, "offText": o_off, "off": float(o_off), "squaredText": o_sq,
    "mae": {"beforeText": ma[1], "afterText": ma[2], "ratioText": ma[3], "before": float(ma[1]), "after": float(ma[2])},
    "rmse": {"beforeText": rm[1], "afterText": rm[2], "ratioText": rm[3], "before": float(rm[1]), "after": float(rm[2])},
    "squaredShareText": sh[1], "absShareText": sh[2],
}

SRC = "series/02-artificial-intelligence/ai06-is-your-model-any-good-metrics/code"
o = []
w_ = o.append
w_(f"""// AUTO-GENERATED: do not edit by hand. Real outputs used on screen in AI06, parsed from
// {SRC}/{{visual_data.txt, output_metrics.txt, spam_metrics.py}}
// by the kit converter (make_metrics_data.py), which also checks every display string against the counts it came from.
// To change a number: re-run the Python scripts in code/, then the converter.
//
// Part A is AI04's spam filter (TF-IDF + logistic regression) on the SMS Spam Collection (UCI, CC BY 4.0; Almeida,
// Gomez Hidalgo & Yamakami, 2011), with AI04's exact split: the test set is 1,115 messages, 149 spam and 966 good.
// Positive = spam. §0 (cancer screening) is a stated HYPOTHETICAL, §9 a computed what-if, §11–§12 AI02's MADE-UP deliveries.
// `…Text` fields are display strings exactly as printed (or, where noted, formatted from the printed counts); plain
// numbers are for drawing (bar lengths, curve points, dot positions).

/** The four cells of a confusion matrix. scikit-learn's layout: rows = truth, columns = prediction, `not spam` first:
 *  `[[TN, FP], [FN, TP]]`. */
export type CellKey = 'tn' | 'fp' | 'fn' | 'tp';
/** A curve point [x, y]. */
export type XY = [number, number];
export type Counts = {{tp: number; fp: number; fn: number; tn: number}};

/** One way of answering, counted and scored on a test set (a §0 / §2 / §5 line). */
export type Scored = Counts & {{
\t/** The row label as printed, e.g. `always 'not spam'`. Scenes write their own on-screen wording. */
\tlabel: string;
\taccuracy: number;
\tprecision: number;
\trecall: number;
\tf1: number;
\taccuracyText: string;
\tprecisionText: string;
\trecallText: string;
\tf1Text: string;
}};

/** Counts from "caught" (spam flagged) and "flagged" (good messages flagged) on the test set. */
export const countsOf = (caught: number, flagged: number, spam = {SPAM}, good = {GOOD}): Counts => ({{tp: caught, fp: flagged, fn: spam - caught, tn: good - flagged}});

/** §0, a stated HYPOTHETICAL (tag it "illustration · hypothetical numbers"): 10,000 people screened, 1% sick, and a
 *  test that always says "healthy". `rightText` is the right answers (TN + TP), `foundText` the sick people found. */
export const SCREENING = {ts(SCREENING)};

/** §1: AI04's test set. `messagesText` is formatted with a thousands separator (the txt prints 1115). */
export const TEST_SET = {ts(TEST_SET)};

/** §2: "always not spam": accuracy 86.6%, catches 0 spam (the accuracy cheat). */
export const ALWAYS_NOT_SPAM: Scored = {ts(ALWAYS_NOT_SPAM)};
/** §2: "always spam": recall 100%, precision 13.4%, flags all 966 good messages (the recall cheat). */
export const ALWAYS_SPAM: Scored = {ts(ALWAYS_SPAM)};
/** §2: flag only the single message the model is surest about: precision 100%, recall 0.7% (the precision cheat). */
export const SUREST_ONLY: Scored = {ts(SUREST_ONLY)};
/** §2 / §3 / output_metrics.txt: AI04's filter at the default threshold 0.5 (`[[965 1] [35 114]]`). */
export const FILTER: Scored = {ts(FILTER)};
/** §2 / output_metrics.txt: the same filter with `class_weight="balanced"`, at 0.5 (`[[955 11] [14 135]]`). */
export const BALANCED: Scored = {ts(BALANCED)};

/** §2 (S13): the three cheater cards, each winning one metric (the "medal") and useless at the job. */
export const CHEATS: {{medal: 'accuracy' | 'recall' | 'precision'; model: Scored}}[] = [
\t{{medal: 'accuracy', model: ALWAYS_NOT_SPAM}},
\t{{medal: 'recall', model: ALWAYS_SPAM}},
\t{{medal: 'precision', model: SUREST_ONLY}},
];

/** §3: the formulas worked for AI04's filter at 0.5 (`worked` is the printed arithmetic), plus "always spam"'s plain
 *  average vs F1 (S06). */
export const FORMULAS = {ts(FORMULAS)};

export type SweepRow = {{
\t/** Threshold (P(spam) at or above it → flagged). */
\tt: number;
\t/** As printed in the table: `0.05` … `0.95`. */
\ttText: string;
\t/** Spam flagged, of 149 (TP). */
\tcaught: number;
\t/** Good messages flagged, of 966 (FP). */
\tflagged: number;
\tprecision: number;
\trecall: number;
\tf1: number;
\tprecisionText: string;
\trecallText: string;
\tf1Text: string;
\tcounts: Counts;
}};

/** §4: the threshold sweep of AI04's filter, 0.05 to 0.95 in steps of 0.05 (numbers from the JSON, texts from the table). */
export const SWEEP: SweepRow[] = {ts(SWEEP)};

/** §4: the highest P(spam) given to any good message and the lowest given to any spam. */
export const SCORE_RANGE = {ts(SCORE_RANGE)};

/** §5: the threshold with the best F1 on 5 validation folds of the TRAINING set (0.217), and what it scores on the test
 *  set (135 caught, 14 flagged). `fprPctText` / `tprPctText` are formatted from those counts (14/966, 135/149). */
export const VALIDATED = {ts(VALIDATED)};

export type Stop = {{
\tt: number;
\t/** As printed in §6/§8/§9: `0.5`, `0.3`, `0.1`. */
\ttText: string;
\tcaught: number;
\tflagged: number;
\tprecision: number;
\trecall: number;
\tf1: number;
\t/** §4 table strings: `99.1%`, `76.5%`, `86.4%`. */
\tprecisionText: string;
\trecallText: string;
\tf1Text: string;
\t/** §6: true / false positive rate as printed (`0.765`, `0.0010`). */
\ttpr: number;
\ttprText: string;
\tfpr: number;
\tfprText: string;
\t/** Formatted from the counts, one decimal: `0.1%` (1/966), `76.5%` (114/149). For the ROC dot labels. */
\tfprPctText: string;
\ttprPctText: string;
\t/** §8 as printed (`0.765`, `0.991`). */
\tprRecallText: string;
\tprPrecisionText: string;
\t/** §9: every good message counted 10 times (flagged 7 → 70, precision 94.9% → 65.0%; recall unchanged). */
\twhatIf: {{flagged: number; precisionText: string; precision: number}};
\tcounts: Counts;
}};

/** The shared thresholds 0.5 (the default), 0.3 and 0.1, where the threshold dot stops in S07–S10. */
export const SHARED_THRESHOLDS = [0.5, 0.3, 0.1] as const;
/** §4 + §6 + §8 + §9 joined at the shared thresholds, in the order 0.5, 0.3, 0.1. */
export const STOPS: Stop[] = {ts(STOPS)};

/** §6: the ROC curve, [false positive rate, true positive rate] at each of its 90 corner points (0,0) → (1,1).
 *  `aucText` as printed in §6 (4 dp); `aucShortText` as printed in output_metrics.txt (3 dp). */
export const ROC = {ts(ROC_OBJ)};

/** §7: AUC as a count. Every (spam, good) pair: did the spam message get the higher score? */
export const PAIRS = {ts(PAIRS)};

/** §8: the precision-recall curve, [recall, precision] at each of its 141 recall levels (the top of each step).
 *  `apText` as printed in §8 (4 dp), `apShortText` in output_metrics.txt (3 dp). `baseline` = the spam share, a coin
 *  flip's precision (`baselineText` as printed, `baselinePctText` = §1's 13.4%).
 *  `levels[i]` = [caught, flagged] behind `points[i]` (recovered exactly from the printed rates; the converter checks that
 *  they reproduce every point and the printed average precision). */
export const PR = {ts(PR_OBJ)};

/** §9 WHAT-IF (tag it "what-if"): every good message counted 10 times, so spam is 1.5% instead of 13.4%.
 *  ROC-AUC doesn't move; average precision drops. `apAfterShortText` is the printed 0.8731 rounded to 3 dp.
 *  `prPoints` is the PR curve under that weighting, index-aligned with `PR.points` (same recall; precision =
 *  caught / (caught + 10 × flagged) from `PR.levels`); the converter checks it reproduces the printed 0.8731. */
export const WHAT_IF = {ts(WHAT_IF_OBJ)};

/** §10: default vs `class_weight="balanced"`: different trade-off at 0.5, the same ranking, and the same best point on
 *  the test set (F1 92.2%: 130 caught, 3 flagged, at 0.336 vs 0.665). */
export const COMPARE = {ts(COMPARE)};

/** output_metrics.txt: the two classification reports (S11, S15), every value as printed (3 dp). */
export const REPORT = {ts(REPORT)};

/** §11: AI02's ten MADE-UP deliveries (tag it "made-up data"), sorted by km, with the learned line's miss
 *  (predicted − actual, `missText` as printed; `sizeText` = its size without the sign; `predicted` = the printed line
 *  at that km, for drawing). `lineText` as printed (with x; write × on screen). The converter checks the printed MAE
 *  and RMSE against the printed misses. */
export const DELIVERY = {ts(DELIVERY_OBJ)};

/** §12: AI03's outlier (2.0 km → 60 min) added; the line stays the same. Ratios as printed after the `x` (`5.4`, `12.2`). */
export const OUTLIER_DELIVERY = {ts(OUTLIER_OBJ)};

/** code/spam_metrics.py, the lines shown on screen (comment-only and blank lines dropped, as AI04's SPAM_CODE). */
export const METRICS_CODE = {ts_lines(CODE_LINES)};

/** code/output_metrics.txt, verbatim, one entry per printed line (blank lines kept as ''). */
export const METRICS_OUTPUT = {ts_lines(om_lines)};

/** Indices into METRICS_OUTPUT: each block's `--- class_weight=…` header, the two matrix lines, the report rows and the
 *  `ROC-AUC: …` line. */
export const METRICS_OUTPUT_LINE = {ts(OUT_LINE)};
""")

OUT.write_text("".join(o), encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
print("PR AP check", round(ap_check, 6), "what-if AP check", round(ap_w, 6), "ROC area", round(area, 6))
