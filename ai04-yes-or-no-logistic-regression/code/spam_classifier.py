# AI04 hands-on: a real spam filter with logistic regression.
# Data: the SMS Spam Collection (5,574 text messages), UCI Machine Learning Repository, CC BY 4.0
# (Almeida, Gomez Hidalgo & Yamakami, 2011). Download the zip from
# https://archive.ics.uci.edu/dataset/228/sms+spam+collection, unzip it, and pass the path to the SMSSpamCollection file.
# Run:  python spam_classifier.py path/to/SMSSpamCollection      (needs: pip install scikit-learn)

import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

labels, texts = [], []
for line in open(sys.argv[1], encoding="utf-8"):
    label, text = line.rstrip("\n").split("\t", 1)
    labels.append(1 if label == "spam" else 0)
    texts.append(text)
print(f"messages: {len(texts)}, spam: {sum(labels)} ({sum(labels) / len(labels):.1%})")

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=0, stratify=labels)
vec = TfidfVectorizer()                      # each message -> a score for every word it contains
model = LogisticRegression()                 # a weighted sum of those scores, squashed into a probability
model.fit(vec.fit_transform(X_train), y_train)

print(f"test accuracy: {model.score(vec.transform(X_test), y_test):.1%}")
print(f"always saying 'not spam' would score: {1 - sum(y_test) / len(y_test):.1%}")

new = [
    "WINNER! You have won a free prize. Call now to claim it",
    "Are we still on for lunch tomorrow?",
    "Your parcel is waiting. Reply to arrange delivery",
]
for text, p in zip(new, model.predict_proba(vec.transform(new))[:, 1]):
    print(f"{p:7.2%} spam -> {'spam ' if p >= 0.5 else 'inbox'}  {text}")      # default threshold: 0.5

words = vec.get_feature_names_out()
top = model.coef_[0].argsort()[::-1][:8]
print("words that push hardest toward spam:", ", ".join(words[i] for i in top))
