# AI02 hands-on, part 2: real data. Split it, train a decision tree, test it, and print the rules it learned.
# Run:  python learn_rules_iris.py   (needs: pip install scikit-learn)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

iris = load_iris()
X, y = iris.data, iris.target                  # 150 flowers: 4 measurements each (features) and a species (label)
names = [str(n) for n in iris.target_names]
print("examples:", X.shape[0])
print("features:", ", ".join(iris.feature_names))
print("labels:  ", ", ".join(names))

# Hold back 20% as a test set the model never trains on.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
print("train:", len(X_train), "flowers, test:", len(X_test), "flowers")

model = DecisionTreeClassifier(max_depth=2, random_state=0)
model.fit(X_train, y_train)                    # learn from the training examples only
correct = (model.predict(X_test) == y_test).sum()
print(f"test accuracy: {correct} of {len(y_test)} = {correct / len(y_test):.1%}")

print("the rules it learned:")
print(export_text(model, feature_names=iris.feature_names, class_names=names))

new_flower = [[5.0, 3.4, 1.5, 0.2]]            # sepal length, sepal width, petal length, petal width (cm)
print("new flower ->", names[model.predict(new_flower)[0]])
