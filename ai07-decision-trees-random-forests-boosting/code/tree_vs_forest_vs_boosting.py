# AI07 hands-on: one decision tree vs a random forest vs gradient boosting, on the same table.
# Data: Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn: 569 rows, 30 measurements of
# cell nuclei from images (UCI Machine Learning Repository, CC BY 4.0). A classic benchmark, not a diagnostic tool.
# Run:  python tree_vs_forest_vs_boosting.py      (needs: pip install scikit-learn)

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)                    # label: 0 = malignant, 1 = benign
print(f"rows: {len(y)}, columns: {X.shape[1]}, malignant: {sum(y == 0)}, benign: {sum(y == 1)}")
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)   # 25% held out
print(f"train: {len(y_train)} rows, test: {len(y_test)} rows")

models = {
    "one decision tree": DecisionTreeClassifier(random_state=0),                    # grown all the way
    "random forest, 100 trees": RandomForestClassifier(random_state=0),             # varied trees vote
    "gradient boosting, 100 rounds": HistGradientBoostingClassifier(random_state=0),  # trees in sequence
}
print("model".ljust(30), " train   test  5-fold CV")
for name, model in models.items():
    model.fit(X_train, y_train)
    cv = cross_val_score(model, X, y, cv=5).mean()                # five different splits, averaged
    print(name.ljust(30), f"{model.score(X_train, y_train):6.1%} {model.score(X_test, y_test):6.1%} {cv:9.1%}")

tree = models["one decision tree"]
print(f"the single tree: depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")
