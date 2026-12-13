# AI07 "what can go wrong": leakage through an ID column.
# The same bundled table (Breast Cancer Wisconsin, scikit-learn), saved sorted by diagnosis, the way an export
# might be, with a row number added as a column. A tree is allowed to use it.
# Run:  python id_leakage.py      (needs: pip install numpy scikit-learn)

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
order = np.argsort(data.target, kind="stable")               # all malignant rows first, then benign
X, y = data.data[order], data.target[order]
row_id = np.arange(len(y))                                   # 0, 1, 2, ... in file order
X_leaky = np.column_stack([row_id, X])
names = ["row_id"] + list(data.feature_names)

X_train, X_test, y_train, y_test = train_test_split(X_leaky, y, random_state=0, stratify=y)
tree = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
first, cut = tree.tree_.feature[0], tree.tree_.threshold[0]
print(f"first question: is {names[first]} at most {cut}?  depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")
print(f"importance of row_id: {tree.feature_importances_[0]:.2f}")
print(f"test accuracy, random split: {tree.score(X_test, y_test):.1%}")

new_ids = X_test.copy()
new_ids[:, 0] = np.arange(len(y), len(y) + len(y_test))      # new rows get new IDs, after the last one
caught = sum((tree.predict(new_ids) == 0) & (y_test == 0))
print(f"same rows, new IDs: {tree.score(new_ids, y_test):.1%}, malignant caught: {caught} of {sum(y_test == 0)}")

shuffled = X_test.copy()
shuffled[:, 0] = np.random.default_rng(0).permutation(shuffled[:, 0])   # same IDs, shuffled between rows
print(f"same rows, IDs shuffled: {tree.score(shuffled, y_test):.1%}")

honest = DecisionTreeClassifier(random_state=0).fit(X_train[:, 1:], y_train)     # drop the ID column
print(f"without the ID column: {honest.score(X_test[:, 1:], y_test):.1%}")
