# AI05 hands-on 2: a model that scores 100% on pure noise, and a leak that makes noise look learnable.
# Run:  python leakage.py      (needs: pip install numpy scikit-learn)

import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5000))                  # 200 rows, 5,000 columns of random numbers
y = rng.integers(0, 2, size=200)                   # coin-flip labels: there is nothing to learn

model = LogisticRegression().fit(X[:100], y[:100])
print(f"training accuracy: {model.score(X[:100], y[:100]):.0%}")
print(f"accuracy on 100 new rows: {model.score(X[100:], y[100:]):.0%}")

# The leak: pick the 20 columns that best match the labels using ALL 200 rows, then cross-validate.
X_leaky = SelectKBest(k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(), X_leaky, y, cv=5)
print(f"leaky cross-validation: {leaky.mean():.1%}   folds: {', '.join(f'{s:.1%}' for s in leaky)}")

# The fix: put the selection inside a pipeline, so each fold picks its columns from its own training rows.
fair = cross_val_score(make_pipeline(SelectKBest(k=20), LogisticRegression()), X, y, cv=5)
print(f"pipeline cross-validation: {fair.mean():.1%}   folds: {', '.join(f'{s:.1%}' for s in fair)}")
