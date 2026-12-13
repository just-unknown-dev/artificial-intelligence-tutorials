# AI06 hands-on: measure AI04's spam filter properly, with the same data, split and model.
# Data: the SMS Spam Collection (5,574 text messages), UCI Machine Learning Repository, CC BY 4.0
# (Almeida, Gomez Hidalgo & Yamakami, 2011). Download the zip from
# https://archive.ics.uci.edu/dataset/228/sms+spam+collection, unzip it, and pass the path to the SMSSpamCollection file.
# Run:  python spam_metrics.py path/to/SMSSpamCollection      (needs: pip install scikit-learn)

import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

labels, texts = [], []
for line in open(sys.argv[1], encoding="utf-8"):
    label, text = line.rstrip("\n").split("\t", 1)
    labels.append(1 if label == "spam" else 0)
    texts.append(text)

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=0, stratify=labels)
vec = TfidfVectorizer()
X_train, X_test = vec.fit_transform(X_train), vec.transform(X_test)

for weights in (None, "balanced"):                          # AI04's filter, then the same filter with class weights
    model = LogisticRegression(class_weight=weights).fit(X_train, y_train)
    pred = model.predict(X_test)                            # yes/no at the default threshold, 0.5
    score = model.predict_proba(X_test)[:, 1]               # the probability, used to rank messages
    print(f"--- class_weight={weights}")
    print(confusion_matrix(y_test, pred))                   # rows: the truth, columns: the prediction
    print(classification_report(y_test, pred, target_names=["not spam", "spam"], digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, score):.3f}, average precision: {average_precision_score(y_test, score):.3f}")
