# AI07 visual data: the real numbers behind the episode's pictures.
# Data: Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn (UCI, CC BY 4.0). Same split as the hands-on.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn)

import json

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X, y = data.data, data.target                                  # 0 = malignant, 1 = benign
names = list(data.feature_names)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
LABEL = {0: "malignant", 1: "benign"}


def counts(labels):
    return [int((labels == 0).sum()), int((labels == 1).sum())]          # [malignant, benign]


def gini(c):
    p = np.array(c) / sum(c)
    return 1 - (p ** 2).sum()


def entropy(c):
    p = np.array(c) / sum(c)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def acc(model, A, b):
    return f"{model.score(A, b):.1%}"


# 0. The table.
print("== 0. the table ==")
print(f"rows {len(y)}, columns {X.shape[1]}, malignant {counts(y)[0]}, benign {counts(y)[1]}")
print(f"train {len(y_train)} rows {counts(y_train)} [malignant, benign], test {len(y_test)} rows {counts(y_test)}")
print("the 30 columns = 10 measurements x (mean, error, worst):")
print("  " + ", ".join(n.replace("mean ", "") for n in names[:10]))
show = ["mean radius", "mean texture", "mean perimeter", "mean area", "worst concave points"]
print("the first 6 rows of the table, 5 of the 30 columns (" + ", ".join(show) + ", diagnosis):")
for i in range(6):
    print("  " + json.dumps([round(float(X[i, names.index(c)]), 4) for c in show] + [LABEL[int(y[i])]]))
print()

# 1. Two columns we can draw: mean radius (across) and mean texture (up).
cols = [names.index("mean radius"), names.index("mean texture")]
A_train, A_test = X_train[:, cols], X_test[:, cols]
dom = [6, 29, 9, 40]                                            # x from 6 to 29, y from 9 to 40
print("== 1. two columns for the pictures: mean radius (x), mean texture (y) ==")
print(f"axis domain used for boxes: x {dom[0]}-{dom[1]}, y {dom[2]}-{dom[3]}")
print("training points [mean radius, mean texture, label 0=malignant 1=benign]:")
print("  " + json.dumps([[round(float(a), 2), round(float(b), 2), int(c)] for (a, b), c in zip(A_train, y_train)]))
print("test points [mean radius, mean texture, label]:")
print("  " + json.dumps([[round(float(a), 2), round(float(b), 2), int(c)] for (a, b), c in zip(A_test, y_test)]))
print()

# 2. The first split, by hand: Gini and entropy.
print("== 2. the first split, worked by hand (training rows) ==")
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(A_train, y_train)
f0, t0 = stump.tree_.feature[0], stump.tree_.threshold[0]
col_name = ["mean radius", "mean texture"][f0]
left = A_train[:, f0] <= t0
parent, cl, cr = counts(y_train), counts(y_train[left]), counts(y_train[~left])
n, nl, nr = sum(parent), sum(cl), sum(cr)
g_w = nl / n * gini(cl) + nr / n * gini(cr)
e_w = nl / n * entropy(cl) + nr / n * entropy(cr)
print(f"best first question: {col_name} at most {t0:.2f}")
print(f"  before: {parent} [malignant, benign] of {n}: Gini {gini(parent):.3f}, entropy {entropy(parent):.3f} bits")
print(f"  yes side (at most {t0:.2f}): {cl} of {nl}: Gini {gini(cl):.3f}, entropy {entropy(cl):.3f}, {cl[1] / nl:.1%} benign")
print(f"  no side (above {t0:.2f}): {cr} of {nr}: Gini {gini(cr):.3f}, entropy {entropy(cr):.3f}, {cr[0] / nr:.1%} malignant")
print(f"  weighted Gini after: {nl}/{n} x {gini(cl):.3f} + {nr}/{n} x {gini(cr):.3f} = {g_w:.3f} (drop {gini(parent) - g_w:.3f})")
print(f"  weighted entropy after: {e_w:.3f}, information gain {entropy(parent) - e_w:.3f} bits")
stump_e = DecisionTreeClassifier(max_depth=1, criterion="entropy", random_state=0).fit(A_train, y_train)
print(f"  with criterion='entropy' the best first question is: {['mean radius', 'mean texture'][stump_e.tree_.feature[0]]} "
      f"at most {stump_e.tree_.threshold[0]:.2f}")
def weighted_gini(j, cut):
    """Gini of the two sides of 'column j at most cut', weighted by their sizes."""
    yes = A_train[:, j] <= cut
    return yes.sum() / n * gini(counts(y_train[yes])) + (~yes).sum() / n * gini(counts(y_train[~yes]))


for j, cname in enumerate(["mean radius", "mean texture"]):
    xs = np.unique(A_train[:, j])
    best = min((xs[:-1] + xs[1:]) / 2, key=lambda cut: weighted_gini(j, cut))     # every midpoint between values
    print(f"  best cut on {cname}: at most {best:.2f}, weighted Gini {weighted_gini(j, best):.3f}")
print("weighted Gini as the cut slides along mean radius [threshold, weighted Gini]:")
curve = [[round(float(t), 1), round(weighted_gini(0, t), 3)] for t in np.arange(8, 26.01, 0.5)]
print("  " + json.dumps(curve))
print()


# 3. Deeper and deeper on the two columns: the boxes, and train vs test.
def boxes(tree):
    t, out = tree.tree_, []

    def walk(node, x0, x1, y0, y1):
        if t.children_left[node] == -1:
            c = counts(y_train[tree.apply(A_train) == node])
            out.append([round(x0, 2), round(x1, 2), round(y0, 2), round(y1, 2), int(np.argmax(c)), c[0], c[1]])
            return
        f, th = t.feature[node], float(t.threshold[node])
        if f == 0:
            walk(t.children_left[node], x0, min(x1, th), y0, y1)
            walk(t.children_right[node], max(x0, th), x1, y0, y1)
        else:
            walk(t.children_left[node], x0, x1, y0, min(y1, th))
            walk(t.children_right[node], x0, x1, max(y0, th), y1)

    walk(0, dom[0], dom[1], dom[2], dom[3])
    return out


print("== 3. depth on the two columns: boxes [x0, x1, y0, y1, majority 0/1, malignant, benign] ==")
for depth in (1, 2, 3, 4, 5, 6, 8, 10, None):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(A_train, y_train)
    ones = sum(1 for b in boxes(t) if b[5] + b[6] == 1)
    print(f"max_depth {str(depth):4}: depth {t.get_depth():2}, leaves {t.get_n_leaves():2}, boxes holding one training row {ones:2}, "
          f"train {acc(t, A_train, y_train)}, test {acc(t, A_test, y_test)}")
for depth in (1, 2, 3, 4, None):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(A_train, y_train)
    print(f"boxes at max_depth {depth}:")
    print("  " + json.dumps(boxes(t)))
d2 = DecisionTreeClassifier(max_depth=2, random_state=0).fit(A_train, y_train)
print("depth-2 tree nodes [node, feature, threshold, malignant, benign, gini] (feature -1 = leaf):")
paths = d2.decision_path(A_train).toarray().astype(bool)
nodes = []
for node in range(d2.tree_.node_count):
    c = counts(y_train[paths[:, node]])
    f = int(d2.tree_.feature[node]) if d2.tree_.children_left[node] != -1 else -1
    nodes.append([node, ["mean radius", "mean texture"][f] if f in (0, 1) else "leaf",
                  round(float(d2.tree_.threshold[node]), 2) if f != -1 else None, c[0], c[1], round(gini(c), 3)])
print("  " + json.dumps(nodes))
full2 = DecisionTreeClassifier(random_state=0).fit(A_train, y_train)
alphas = full2.cost_complexity_pruning_path(A_train, y_train).ccp_alphas
pr = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": alphas}, cv=5).fit(A_train, y_train).best_estimator_
print(f"pruned by 5-fold CV on the training rows (ccp_alpha {pr.ccp_alpha:.4f}): leaves {pr.get_n_leaves()}, "
      f"train {acc(pr, A_train, y_train)}, test {acc(pr, A_test, y_test)}")
md = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": list(range(1, 13))}, cv=5).fit(A_train, y_train).best_estimator_
print(f"max_depth picked by 5-fold CV: {md.max_depth}, leaves {md.get_n_leaves()}, train {acc(md, A_train, y_train)}, test {acc(md, A_test, y_test)}")
print()

# 4. One tree on all 30 columns.
print("== 4. one tree on all 30 columns ==")
full = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
leaf_sizes = full.tree_.n_node_samples[full.tree_.children_left == -1]
print(f"grown all the way: depth {full.get_depth()}, leaves {full.get_n_leaves()}, leaves holding one training row {(leaf_sizes == 1).sum()}, "
      f"train {acc(full, X_train, y_train)}, test {acc(full, X_test, y_test)}")
r = full.tree_
print(f"first question: {names[r.feature[0]]} at most {r.threshold[0]:.2f}; then (yes side) {names[r.feature[r.children_left[0]]]} at most "
      f"{r.threshold[r.children_left[0]]:.2f}, (no side) {names[r.feature[r.children_right[0]]]} at most {r.threshold[r.children_right[0]]:.2f}")
fpaths = full.decision_path(X_train).toarray().astype(bool)
fnodes = []
for node in range(r.node_count):
    c = counts(y_train[fpaths[:, node]])
    leaf = r.children_left[node] == -1
    fnodes.append([node, "leaf" if leaf else names[r.feature[node]], None if leaf else round(float(r.threshold[node]), 2),
                   None if leaf else int(r.children_left[node]), None if leaf else int(r.children_right[node]), c[0], c[1]])
print("the full tree's nodes [node, column, cut (yes = at most), yes child, no child, malignant, benign]:")
print("  " + json.dumps(fnodes))
for depth in (1, 2, 3, 4, 5):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
    print(f"  max_depth {depth}: leaves {t.get_n_leaves():2}, train {acc(t, X_train, y_train)}, test {acc(t, X_test, y_test)}")
alphas = full.cost_complexity_pruning_path(X_train, y_train).ccp_alphas
pr = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": alphas}, cv=5).fit(X_train, y_train).best_estimator_
print(f"pruned by 5-fold CV (ccp_alpha {pr.ccp_alpha:.4f}): depth {pr.get_depth()}, leaves {pr.get_n_leaves()}, "
      f"train {acc(pr, X_train, y_train)}, test {acc(pr, X_test, y_test)}")
print()

# 5. The random forest: bootstrap rows, random columns, a vote.
print("== 5. random forest (100 trees, default settings) ==")
rf = RandomForestClassifier(random_state=0).fit(X_train, y_train)
draw = np.random.default_rng(0).integers(0, len(y_train), len(y_train))
print(f"one bootstrap sample of {len(y_train)} draws with replacement: {len(np.unique(draw))} different rows "
      f"({len(np.unique(draw)) / len(y_train):.1%}), {int((np.bincount(draw) >= 2).sum())} rows drawn twice or more")
print(f"columns tried at each split: {rf.estimators_[0].max_features_} of {X.shape[1]} (max_features='sqrt')")
print(f"its trees: average depth {np.mean([e.get_depth() for e in rf.estimators_]):.1f}, average leaves {np.mean([e.get_n_leaves() for e in rf.estimators_]):.1f}")
tree_acc = np.array([(e.predict(X_test) == y_test).mean() for e in rf.estimators_])
forest_acc = rf.score(X_test, y_test)
print(f"each tree alone on the test rows: worst {tree_acc.min():.1%}, best {tree_acc.max():.1%}, average {tree_acc.mean():.1%}")
print(f"the forest's vote: test {forest_acc:.1%}, train {acc(rf, X_train, y_train)}")
print(f"trees below the forest {int((tree_acc < forest_acc).sum())}, tied {int((tree_acc == forest_acc).sum())}, above {int((tree_acc > forest_acc).sum())}")
print("every tree's test accuracy, in tree order (%):")
print("  " + json.dumps([round(100 * a, 1) for a in tree_acc]))
wrong = np.array([e.predict(X_test) != y_test for e in rf.estimators_]).sum(axis=0)      # per test row: trees that miss it
forest_wrong = rf.predict(X_test) != y_test
print("mistakes land on different rows: for each of the 143 test rows, how many of the 100 trees get it wrong:")
print("  " + json.dumps(wrong.tolist()))
print(f"  rows no tree gets wrong {int((wrong == 0).sum())}; rows 1 to 49 trees get wrong {int(((wrong >= 1) & (wrong <= 49)).sum())}; "
      f"rows 50 or more get wrong {int((wrong >= 50).sum())}; rows the forest gets wrong {int(forest_wrong.sum())}")
print(f"  an average tree misses {(100 - 100 * tree_acc.mean()) * len(y_test) / 100:.1f} test rows; the forest misses {int(forest_wrong.sum())}")
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0).fit(X_train, y_train)


def disagreement(trees, A):
    p = np.array([t.predict(A) for t in trees])
    return np.mean([(p[i] != p[j]).mean() for i in range(len(p)) for j in range(i + 1, len(p))])


print(f"bagging only (all 30 columns at every split): test {acc(bag, X_test, y_test)}; "
      f"two of its trees disagree on {disagreement(bag.estimators_, X_test):.1%} of test rows")
roots = [(names[e.tree_.feature[0]], round(float(e.tree_.threshold[0]), 2)) for e in bag.estimators_]
print("unstable trees: first question of bagged trees 1-6 (each on its own bootstrap sample, all 30 columns):")
for i, (c, t) in enumerate(roots[:6]):
    print(f"  tree {i + 1}: {c} at most {t}")
print(f"  across all 100 bagged trees: {len(set(c for c, _ in roots))} different first columns, "
      f"{len(set(roots))} different first questions")
bag_acc = np.array([(e.predict(X_test) == y_test).mean() for e in bag.estimators_])
print(f"  bagged trees alone on the test rows: worst {bag_acc.min():.1%}, best {bag_acc.max():.1%}, average {bag_acc.mean():.1%}")
print(f"random forest (5 random columns per split): test {forest_acc:.1%}; "
      f"two of its trees disagree on {disagreement(rf.estimators_, X_test):.1%} of test rows")
print()

# 6. Gradient boosting: each round adds a small tree that fixes what's left.
print("== 6. gradient boosting (HistGradientBoostingClassifier, defaults: 100 rounds, learning rate 0.1, up to 31 leaves) ==")
hgb = HistGradientBoostingClassifier(random_state=0).fit(X_train, y_train)
print(f"starting guess: the base rate, {y_train.mean():.1%} benign, for every row")
test_stages = list(hgb.staged_predict(X_test))
train_stages = list(hgb.staged_predict_proba(X_train))
print("round: test accuracy (correct of 143) | training rows: accuracy, average leftover error |label - P(benign)|")
print(f"  0: {(y_test == 1).mean():.1%} ({int((y_test == 1).sum())}) | {(y_train == 1).mean():.1%}, {np.abs(y_train - y_train.mean()).mean():.3f}")
for k in (1, 2, 3, 5, 10, 20, 30, 50, 100):
    p = train_stages[k - 1][:, 1]
    print(f"  {k}: {(test_stages[k - 1] == y_test).mean():.1%} ({int((test_stages[k - 1] == y_test).sum())}) | "
          f"{((p >= 0.5) == y_train).mean():.1%}, {np.abs(y_train - p).mean():.4f}")
row = int(np.where(y_train == 0)[0][0])
path = [round(float(y_train.mean()), 3)] + [round(float(train_stages[k - 1][row, 1]), 3) for k in (1, 2, 3, 5, 10, 20, 50, 100)]
print(f"one malignant training row (index {row}), P(benign) at rounds 0, 1, 2, 3, 5, 10, 20, 50, 100: {path}")
long = HistGradientBoostingClassifier(max_iter=500, early_stopping=False, random_state=0).fit(X_train, y_train)
ls = list(long.staged_predict(X_test))
print("500 rounds, no early stopping: test " + ", ".join(f"{k} rounds {(ls[k - 1] == y_test).mean():.1%}" for k in (100, 200, 500)))
print()

# 7. A steadier comparison: 5-fold cross-validation repeated 10 times (50 different splits).
print("== 7. 5-fold CV repeated 10 times, all 569 rows: mean accuracy (spread = standard deviation over the 50 folds) ==")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
for name, model in [("one decision tree", DecisionTreeClassifier(random_state=0)),
                    ("bagged trees, 100", BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0)),
                    ("random forest, 100 trees", RandomForestClassifier(random_state=0)),
                    ("gradient boosting, 100 rounds", HistGradientBoostingClassifier(random_state=0)),
                    ("logistic regression (scaled), AI04", make_pipeline(StandardScaler(), LogisticRegression()))]:
    s = cross_val_score(model, X, y, cv=cv)
    print(f"  {name:36} {s.mean():.1%} (spread {s.std():.1%})")
print()

# 8. Feature importance: impurity-based (training data) vs permutation (test rows).
print("== 8. feature importance, random forest from section 5 ==")
imp = rf.feature_importances_
print("impurity-based (share of all impurity drops, training data), top 8:")
for i in imp.argsort()[::-1][:8]:
    print(f"  {names[i]:22} {imp[i]:.3f}")
perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=0)
print("permutation (shuffle one column of the test rows, average drop in test accuracy over 10 shuffles), top 8:")
for i in perm.importances_mean.argsort()[::-1][:8]:
    print(f"  {names[i]:22} {perm.importances_mean[i]:.3f}")
size = [names.index(c) for c in ("worst radius", "worst perimeter", "worst area", "mean radius")]
corr = np.corrcoef(X[:, size].T)
print("correlation of the size columns: worst radius vs worst perimeter %.3f, vs worst area %.3f, vs mean radius %.3f"
      % (corr[0, 1], corr[0, 2], corr[0, 3]))
