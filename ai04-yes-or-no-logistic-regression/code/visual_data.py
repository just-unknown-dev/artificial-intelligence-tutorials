# AI04 visual data: the real numbers behind the episode's pictures, from the SMS Spam Collection.
# Run:  python visual_data.py path/to/SMSSpamCollection > visual_data.txt      (needs: pip install numpy scikit-learn)

import json
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split

labels, texts = [], []
for line in open(sys.argv[1], encoding="utf-8"):
    label, text = line.rstrip("\n").split("\t", 1)
    labels.append(1 if label == "spam" else 0)
    texts.append(text)
y = np.array(labels)
digits = np.array([sum(ch.isdigit() for ch in t) for t in texts])          # one feature: how many digits
length = np.array([len(t) for t in texts])                                  # a second: how many characters

# 1. Why a straight line can't answer yes/no: fit a line to the 0/1 labels.
lin = LinearRegression().fit(digits.reshape(-1, 1), y)
print("a straight line on (digits -> spam 0/1):")
for d in (0, 10, 20, 30, 40):
    print(f"  {d} digits -> {lin.predict([[d]])[0]:.2f}")

# 2. The sigmoid: logistic regression on the same single feature.
one = LogisticRegression().fit(digits.reshape(-1, 1), y)
w, b = one.coef_[0][0], one.intercept_[0]
print(f"logistic regression on digits: score = {w:.3f} x digits + {b:.3f}")
for d in (0, 5, 10, 15, 20, 30, 40):
    print(f"  {d} digits -> P(spam) {one.predict_proba([[d]])[0][1]:.3f}")
print(f"  P(spam) = 0.5 at {-b / w:.1f} digits (where the score is 0)")
print("  share of real messages that are spam, by digit count:")
for lo, hi in ((0, 0), (1, 4), (5, 9), (10, 14), (15, 19), (20, 200)):
    m = (digits >= lo) & (digits <= hi)
    print(f"    {lo}-{hi} digits: {m.sum()} messages, {y[m].mean():.1%} spam")

# 3. Two features, one boundary: digits and length.
X2 = np.column_stack([digits, length])
two = LogisticRegression(max_iter=1000).fit(X2, y)
(w1, w2), b2 = two.coef_[0], two.intercept_[0]
print(f"two features: score = {w1:.4f} x digits + {w2:.5f} x length + {b2:.3f}")
print(f"  boundary (P = 0.5): digits = {-b2 / w1:.2f} - {w2 / w1:.4f} x length")
print(f"  accuracy on all messages with just these two features: {two.score(X2, y):.1%}")
rng = np.random.default_rng(0)
idx = np.concatenate([rng.choice(np.where(y == 1)[0], 40, replace=False), rng.choice(np.where(y == 0)[0], 80, replace=False)])
print("  sample of 120 messages for the scatter (digits, length, spam):")
print("  " + json.dumps([[int(digits[i]), int(length[i]), int(y[i])] for i in idx]))

# 4. Log loss: how the penalty grows when a spam message (label 1) gets a low probability.
print("log loss for a spam message (label 1):")
for p in (0.99, 0.9, 0.5, 0.1, 0.01):
    print(f"  predicted P(spam) {p} -> loss {-np.log(p):.3f}")

# 5. Softmax: three scores become three probabilities that add up to 1.
z = np.array([2.0, 1.0, 0.1])
print(f"softmax of scores {z.tolist()} -> {np.round(np.exp(z) / np.exp(z).sum(), 3).tolist()}")

# 6. The full text model (same split as spam_classifier.py), and what the threshold does.
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=0, stratify=labels)
y_test = np.array(y_test)
vec = TfidfVectorizer()
Xtr, Xte = vec.fit_transform(X_train), vec.transform(X_test)
model = LogisticRegression().fit(Xtr, y_train)
p = model.predict_proba(Xte)[:, 1]
n_spam, n_good = int(y_test.sum()), int((y_test == 0).sum())
print(f"test set: {n_spam} spam, {n_good} good messages")
for t in (0.5, 0.3, 0.1):
    caught = int(((p >= t) & (y_test == 1)).sum())
    flagged = int(((p >= t) & (y_test == 0)).sum())
    print(f"  threshold {t}: caught {caught} of {n_spam} spam, flagged {flagged} of {n_good} good messages")

# 7. One fix for imbalance: weight the rare class more.
bal = LogisticRegression(class_weight="balanced").fit(Xtr, y_train)
pb = bal.predict_proba(Xte)[:, 1]
print(f"class_weight='balanced', threshold 0.5: caught {int(((pb >= 0.5) & (y_test == 1)).sum())} of {n_spam} spam, "
      f"flagged {int(((pb >= 0.5) & (y_test == 0)).sum())} of {n_good} good messages")
