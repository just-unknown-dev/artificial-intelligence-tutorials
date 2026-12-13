# AI06 visual data: the real numbers behind the episode's pictures.
# Part A measures AI04's spam filter (same data, split and model as AI04's spam_classifier.py) on the SMS Spam Collection.
# Part B measures AI02/AI03's made-up delivery line (hidden rule: 8 minutes + 3 per km, plus noise).
# Run:  python visual_data.py path/to/SMSSpamCollection > visual_data.txt      (needs: pip install numpy scikit-learn)

import json
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split


def counts(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return int(tp), int(fp), int(fn), int(tn)


def scores(y, yhat):
    """accuracy, precision, recall, F1 (precision and F1 are 0 when nothing is flagged)."""
    acc = float(np.mean(np.asarray(y) == np.asarray(yhat)))
    return (acc, precision_score(y, yhat, zero_division=0), recall_score(y, yhat, zero_division=0),
            f1_score(y, yhat, zero_division=0))


def line(name, y, yhat):
    tp, fp, fn, tn = counts(y, yhat)
    acc, pre, rec, f1 = scores(y, yhat)
    print(f"  {name:36} TP {tp:4d}  FP {fp:4d}  FN {fn:4d}  TN {tn:5d} | accuracy {acc:6.1%}  precision {pre:6.1%}  "
          f"recall {rec:6.1%}  F1 {f1:6.1%}")


# ---------------------------------------------------------------------------------------------------------------
# 0. The Short's hook, a stated HYPOTHETICAL (illustration, not data): 10,000 people screened, 1% have the disease,
#    and a "test" that always answers "healthy".
people = np.array([1] * 100 + [0] * 9900)           # 1 = has the disease
always_healthy = np.zeros_like(people)
print("0. HYPOTHETICAL screening (illustration): 10,000 people, 1% have the disease, a test that always says 'healthy'")
line("always 'healthy'", people, always_healthy)
print()

# ---------------------------------------------------------------------------------------------------------------
# A. AI04's spam filter, exactly as in AI04.
labels, texts = [], []
for row in open(sys.argv[1], encoding="utf-8"):
    label, text = row.rstrip("\n").split("\t", 1)
    labels.append(1 if label == "spam" else 0)
    texts.append(text)
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=0, stratify=labels)
y_train, y_test = np.array(y_train), np.array(y_test)
vec = TfidfVectorizer()
Xtr, Xte = vec.fit_transform(X_train), vec.transform(X_test)
model = LogisticRegression().fit(Xtr, y_train)
bal = LogisticRegression(class_weight="balanced").fit(Xtr, y_train)
p = model.predict_proba(Xte)[:, 1]
pb = bal.predict_proba(Xte)[:, 1]
n_spam, n_good = int(y_test.sum()), int((y_test == 0).sum())
print(f"1. test set: {len(y_test)} messages = {n_spam} spam + {n_good} good (spam share {n_spam / len(y_test):.1%})")

# 2. Four ways to answer, scored four ways. Each single metric has a cheat.
top1 = np.zeros_like(y_test)
top1[np.argmax(p)] = 1                               # flag only the one message the model is surest about
print("2. confusion counts and scores on the test set (positive = spam):")
line("always 'not spam'", y_test, np.zeros_like(y_test))
line("always 'spam'", y_test, np.ones_like(y_test))
line("flag only the single surest message", y_test, top1)
line("AI04's filter, threshold 0.5", y_test, model.predict(Xte))
line("AI04's filter + balanced weights", y_test, bal.predict(Xte))

# 3. The confusion matrix of AI04's filter, cell by cell, and the formulas worked.
tp, fp, fn, tn = counts(y_test, model.predict(Xte))
print("3. AI04's filter at 0.5, as scikit-learn lays it out (rows = truth, columns = prediction, not spam first):")
print(f"  [[TN {tn}, FP {fp}], [FN {fn}, TP {tp}]]")
print(f"  accuracy  = (TP + TN) / all   = ({tp} + {tn}) / {len(y_test)} = {(tp + tn) / len(y_test):.1%}")
print(f"  precision = TP / (TP + FP)    = {tp} / {tp + fp} = {tp / (tp + fp):.1%}   (of the flagged, how many were spam)")
print(f"  recall    = TP / (TP + FN)    = {tp} / {tp + fn} = {tp / (tp + fn):.1%}   (of the spam, how many we caught)")
pre, rec = tp / (tp + fp), tp / (tp + fn)
print(f"  F1        = 2PR / (P + R)     = {2 * pre * rec / (pre + rec):.1%}   (plain average of P and R: {(pre + rec) / 2:.1%})")
print(f"  specificity = TN / (TN + FP)  = {tn} / {tn + fp} = {tn / (tn + fp):.1%};  false positive rate = {fp / (tn + fp):.2%}")
_, pre_all, rec_all, f1_all = scores(y_test, np.ones_like(y_test))
print(f"  'always spam': precision {pre_all:.1%}, recall {rec_all:.0%} -> plain average {(pre_all + rec_all) / 2:.1%}, F1 {f1_all:.1%}")
print()

# 4. Moving the threshold: the precision-recall seesaw (AI04's filter).
print("4. threshold sweep, AI04's filter (threshold: caught of 149, flagged of 966, precision, recall, F1):")
sweep = []
for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
    yhat = (p >= t).astype(int)
    tp_t, fp_t, _, _ = counts(y_test, yhat)
    _, pr_t, rc_t, f1_t = scores(y_test, yhat)
    sweep.append([float(t), tp_t, fp_t, round(pr_t, 4), round(rc_t, 4), round(f1_t, 4)])
    print(f"  {t:.2f}: caught {tp_t:3d}, flagged {fp_t:3d}, precision {pr_t:6.1%}, recall {rc_t:6.1%}, F1 {f1_t:6.1%}")
print("  as JSON [threshold, caught, flagged, precision, recall, F1]:")
print("  " + json.dumps(sweep))
print(f"  highest probability given to any good message: {p[y_test == 0].max():.3f}; lowest given to any spam: {p[y_test == 1].min():.3f}")

# 5. Choosing the threshold honestly: on validation folds of the TRAINING set, never on the test set.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
p_val = cross_val_predict(LogisticRegression(), Xtr, y_train, cv=cv, method="predict_proba")[:, 1]
P_v, R_v, T_v = precision_recall_curve(y_train, p_val)
f1_v = 2 * P_v[:-1] * R_v[:-1] / (P_v[:-1] + R_v[:-1])
t_best = float(T_v[np.argmax(f1_v)])
print(f"5. threshold with the best F1 on 5 validation folds of the training set: {t_best:.3f} (validation F1 {f1_v.max():.1%})")
line(f"that threshold ({t_best:.3f}) on the test set", y_test, (p >= t_best).astype(int))
print()

# 6. The ROC curve (true positive rate vs false positive rate over every threshold), and its area.
fpr, tpr, thr = roc_curve(y_test, p)
auc = roc_auc_score(y_test, p)
print(f"6. ROC curve, AI04's filter: AUC {auc:.4f} (a coin flip scores 0.5; a perfect ranking 1.0); {len(fpr)} corner points")
print("  points as JSON [false positive rate, true positive rate]:")
print("  " + json.dumps([[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr, tpr)]))
for t in (0.5, 0.3, 0.1):
    tp_t, fp_t, _, _ = counts(y_test, (p >= t).astype(int))
    print(f"  threshold {t}: true positive rate {tp_t / n_spam:.3f} ({tp_t}/{n_spam}), false positive rate {fp_t / n_good:.4f} ({fp_t}/{n_good})")

# 7. What AUC means: the chance that a random spam message gets a higher score than a random good message.
diff = p[y_test == 1][:, None] - p[y_test == 0][None, :]
wins, ties = int((diff > 0).sum()), int((diff == 0).sum())
print(f"7. all {n_spam} x {n_good} = {n_spam * n_good:,} (spam, good) pairs: spam scored higher in {wins:,}, tied {ties}, "
      f"lower in {n_spam * n_good - wins - ties:,} -> {(wins + 0.5 * ties) / (n_spam * n_good):.4f} = the AUC")
print()

# 8. The precision-recall curve, and average precision (a summary of its area).
P, R, T = precision_recall_curve(y_test, p)
ap = average_precision_score(y_test, p)
print(f"8. PR curve, AI04's filter: average precision {ap:.4f}; a coin flip scores the spam share, {n_spam / len(y_test):.3f}")
pts = {}
for pr_i, rc_i in zip(P, R):                          # the top corner of each step: best precision at each recall level
    key = round(float(rc_i), 4)
    pts[key] = max(pts.get(key, 0.0), round(float(pr_i), 4))
print(f"  points as JSON [recall, precision], one per recall level ({len(pts)}):")
print("  " + json.dumps(sorted([[k, v] for k, v in pts.items()])))
for t in (0.5, 0.3, 0.1):
    _, pr_t, rc_t, _ = scores(y_test, (p >= t).astype(int))
    print(f"  threshold {t}: recall {rc_t:.3f}, precision {pr_t:.3f}")

# 9. What if good messages were 10x more common? Count every good test message 10 times.
#    ROC doesn't change at all (both of its rates are within one class); precision does.
w10 = np.where(y_test == 0, 10, 1)
print("9. WHAT-IF: every good message counted 10 times (spam share", f"{n_spam / (n_spam + 10 * n_good):.1%}):")
print(f"  ROC-AUC {roc_auc_score(y_test, p, sample_weight=w10):.4f} (was {auc:.4f});  "
      f"average precision {average_precision_score(y_test, p, sample_weight=w10):.4f} (was {ap:.4f})")
for t in (0.5, 0.3, 0.1):
    tp_t, fp_t, _, _ = counts(y_test, (p >= t).astype(int))
    print(f"  threshold {t}: caught {tp_t}, flagged {fp_t} -> {10 * fp_t}; precision {tp_t / (tp_t + fp_t):.1%} -> "
          f"{tp_t / (tp_t + 10 * fp_t):.1%}; recall {tp_t / n_spam:.1%} (unchanged)")
print()

# 10. Default vs balanced class weights: different trade-off at 0.5, almost the same ranking.
print("10. default vs class_weight='balanced':")
for name, q in (("default", p), ("balanced", pb)):
    acc, pr_q, rc_q, f1_q = scores(y_test, (q >= 0.5).astype(int))
    Pq, Rq, Tq = precision_recall_curve(y_test, q)
    f1q = 2 * Pq[:-1] * Rq[:-1] / (Pq[:-1] + Rq[:-1])
    i = int(np.argmax(f1q))
    tp_q = int(round(Rq[i] * n_spam))
    print(f"  {name:8}: at 0.5 precision {pr_q:.1%}, recall {rc_q:.1%}, F1 {f1_q:.1%} | ROC-AUC {roc_auc_score(y_test, q):.4f}, "
          f"AP {average_precision_score(y_test, q):.4f} | best F1 at any threshold (on the test set) {f1q[i]:.1%} "
          f"at {Tq[i]:.3f}: caught {tp_q}, flagged {int(round(tp_q / Pq[i])) - tp_q}")
print()

# ---------------------------------------------------------------------------------------------------------------
# B. Regression metrics on AI02/AI03's ten made-up deliveries.
rng = np.random.default_rng(1)
km = rng.uniform(1, 10, size=10).round(1)
minutes = (8 + 3 * km + rng.normal(0, 3, size=10)).round()
fit = LinearRegression().fit(km.reshape(-1, 1), minutes)
w, b = fit.coef_[0], fit.intercept_
miss = w * km + b - minutes
print(f"11. MADE-UP deliveries, the learned line: minutes = {w:.2f} x km + {b:.2f}")
print("  misses (predicted - actual), sorted by km:")
print("  " + json.dumps([[float(k), float(m), round(float(e), 2)] for k, m, e in sorted(zip(km, minutes, miss))]))
print(f"  MAE  = average of |miss|            = {np.mean(np.abs(miss)):.2f} min")
print(f"  RMSE = square root of average miss^2 = {np.sqrt(np.mean(miss ** 2)):.2f} min")
base = minutes.mean() - minutes
print(f"  baseline 'always guess the average ({minutes.mean():.1f} min)': MAE {np.mean(np.abs(base)):.2f}, RMSE {np.sqrt(np.mean(base ** 2)):.2f}")

# One outlier: AI03's 2.0 km delivery that took 60 minutes. Same line, one more delivery to score.
km2, min2 = np.append(km, 2.0), np.append(minutes, 60.0)
miss2 = w * km2 + b - min2
print(f"12. add one delivery (2.0 km -> 60 min, AI03's outlier); the line stays the same:")
print(f"  its miss: predicted {w * 2.0 + b:.1f}, off by {abs(miss2[-1]):.1f} min (squared: {miss2[-1] ** 2:.0f})")
print(f"  MAE  {np.mean(np.abs(miss)):.2f} -> {np.mean(np.abs(miss2)):.2f} min  (x{np.mean(np.abs(miss2)) / np.mean(np.abs(miss)):.1f})")
print(f"  RMSE {np.sqrt(np.mean(miss ** 2)):.2f} -> {np.sqrt(np.mean(miss2 ** 2)):.2f} min  (x{np.sqrt(np.mean(miss2 ** 2)) / np.sqrt(np.mean(miss ** 2)):.1f})")
print(f"  share of the total squared miss from that one delivery: {miss2[-1] ** 2 / np.sum(miss2 ** 2):.1%}; "
      f"share of the total absolute miss: {abs(miss2[-1]) / np.sum(np.abs(miss2)):.1%}")
