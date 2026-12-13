# AI08 visual data: the real numbers behind the episode's pictures.
# Data: the handwritten digits bundled with scikit-learn (load_digits: 1,797 images, 8 x 8 pixels, values 0-16;
# UCI Optical Recognition of Handwritten Digits, CC BY 4.0) and the wine table (load_wine: 178 wines, 13
# chemical measurements, 3 cultivars; UCI Wine, CC BY 4.0). The noise, the moons and the "variance is not
# importance" example are made-up data, generated below from stated seeds.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy scikit-learn)

import json

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, load_wine, make_moons
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)                      # y: the true digit, only used to CHECK the clusters
noise = np.random.default_rng(0).uniform(0, 16, size=X.shape)   # same noise as the hands-on
shuffled = X.copy()                                      # each pixel column shuffled on its own:
rng_shuffle = np.random.default_rng(1)                   # same pixel values, the shapes destroyed
for j in range(X.shape[1]):
    shuffled[:, j] = rng_shuffle.permutation(shuffled[:, j])


def img(row, nd=0):
    """An 8 x 8 image as a list of 8 rows (for drawing)."""
    a = np.asarray(row, dtype=float).reshape(8, 8)
    return [[int(v) for v in r] for r in a] if nd == 0 else [[round(float(v), nd) + 0.0 for v in r] for r in a]


def members_mean(data, labels, c):
    """A cluster's center, recomputed as the plain average of its members (the same numbers as KMeans'
    cluster_centers_ after convergence, but summed in a fixed order, so the printed digits never flicker)."""
    return data[labels == c].mean(0)


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def pct(v):
    return f"{v:.1%}"


# 0. The digits.
print("== 0. the digits ==")
print(f"images {X.shape[0]}, numbers per image {X.shape[1]} (8 x 8 pixels), pixel values {int(X.min())}-{int(X.max())}")
print("how many of each digit (hidden from k-means, PCA and the anomaly detector):",
      dumps({d: int((y == d).sum()) for d in range(10)}))
print("the first 40 images, 8 x 8 pixels each (row by row, 0 = blank, 16 = full ink):")
for i in range(40):
    print(f"  image {i}, label {y[i]}: " + dumps(img(X[i])))
print("straight-line distance between two images (64 numbers each): "
      f"image 0 (a 0) to image 10 (a 0): {np.linalg.norm(X[0] - X[10]):.1f}; "
      f"image 0 to image 7 (a 7): {np.linalg.norm(X[0] - X[7]):.1f}")
print()

# 1. k-means step by step, on 4 digits squeezed to 2 numbers each (PCA, fitted on all 1,797 images).
print("== 1. k-means step by step: digits 0, 3, 4 and 7, two numbers per image (PCA, see section 5), k = 4 ==")
P2 = PCA(n_components=2).fit_transform(X)
pick = np.isin(y, [0, 3, 4, 7])
Q, q_digit = P2[pick], y[pick]
print(f"points: {len(Q)} images (digit 0: {(q_digit == 0).sum()}, 3: {(q_digit == 3).sum()}, "
      f"4: {(q_digit == 4).sum()}, 7: {(q_digit == 7).sum()})")
print(f"axis range: x {Q[:, 0].min():.1f} to {Q[:, 0].max():.1f}, y {Q[:, 1].min():.1f} to {Q[:, 1].max():.1f}")
print("points [x, y, true digit]:")
print("  " + dumps([[round(float(a), 1), round(float(b), 1), int(d)] for (a, b), d in zip(Q, q_digit)]))
rng_start = np.random.default_rng(0)
centers = Q[rng_start.choice(len(Q), 4, replace=False)]           # Lloyd's algorithm from 4 random images
print("start: 4 centers on 4 random images, numpy default_rng(0)")
previous, step = None, 0
while True:
    labels = ((Q[:, None, :] - centers[None, :, :]) ** 2).sum(-1).argmin(1)    # assign to the nearest center
    inertia = float(((Q - centers[labels]) ** 2).sum())
    print(f"step {step}: centers {dumps([[round(float(a), 1), round(float(b), 1)] for a, b in centers])}, "
          f"sizes {np.bincount(labels, minlength=4).tolist()}, inertia {inertia:,.0f}")
    print("  assignment per point (same order as the points): " + "".join(str(v) for v in labels))
    if previous is not None and (labels == previous).all():
        print(f"  no point changed cluster: converged after {step} moves")
        break
    centers = np.array([Q[labels == k].mean(0) for k in range(4)])               # move each center to its mean
    previous, step = labels, step + 1
print(f"match with the true digits (adjusted Rand index): {adjusted_rand_score(q_digit, labels):.3f}")
print()

# 2. k-means with k = 10 on all 64 numbers.
print("== 2. k-means, k = 10, on all 64 pixels (KMeans(n_clusters=10, random_state=0), as in the hands-on) ==")
km = KMeans(n_clusters=10, random_state=0).fit(X)
params = km.get_params()
print(f"scikit-learn defaults used: init={params['init']!r}, n_init={params['n_init']!r}, algorithm={params['algorithm']!r}; "
      f"iterations to converge: {km.n_iter_}; inertia (sum of squared distances to the centers): {km.inertia_:,.0f}")
majority = [int(np.bincount(y[km.labels_ == c], minlength=10).argmax()) for c in range(10)]
order = sorted(range(10), key=lambda c: (majority[c], -np.sum(km.labels_ == c)))
print("clusters, ordered by their most common true digit (the cluster ids are arbitrary):")
for c in order:
    members = y[km.labels_ == c]
    counts = np.bincount(members, minlength=10)
    top = [f"{d}: {counts[d]}" for d in np.argsort(-counts, kind="stable")[:3] if counts[d]]
    print(f"  cluster {c}: size {len(members)}, most common digit {majority[c]} "
          f"({counts[majority[c]]}, {counts[majority[c]] / len(members):.1%}); top digits {', '.join(top)}")
print("table: rows = true digit 0-9, columns = clusters in the order above:")
for d in range(10):
    print(f"  digit {d}: " + dumps([int(((y == d) & (km.labels_ == c)).sum()) for c in order]))
correct = sum(np.bincount(y[km.labels_ == c], minlength=10).max() for c in range(10))
print(f"naming each cluster after its most common digit gets {correct} of {len(y)} images right ({correct / len(y):.1%})")
print(f"digits with no cluster of their own: {[d for d in range(10) if d not in majority]}")
print(f"match with the true digits (adjusted Rand index; 1 = perfect, about 0 = random): {adjusted_rand_score(y, km.labels_):.3f}")
print("the 10 cluster centers as 8 x 8 images (the average image of each cluster), in the order above:")
for c in order:
    print(f"  cluster {c} (mostly {majority[c]}): " + dumps(img(members_mean(X, km.labels_, c), 1)))
print("different random starts (random_state 0-4): [match with the true digits, inertia]:")
print("  " + dumps([[round(adjusted_rand_score(y, m.labels_), 3), round(m.inertia_)]
                    for m in (KMeans(n_clusters=10, random_state=s).fit(X) for s in range(5))]))
print()

# 3. Choosing k.
print("== 3. choosing k: inertia (elbow) and silhouette, k = 1-15 ==")
print("silhouette per image: a = mean distance to its own cluster, b = mean distance to the nearest other cluster, "
      "s = (b - a) / max(a, b), from -1 to 1; the score is the average")
curves = {}
for name, data in {"digits": X, "noise": noise, "shuffled pixels": shuffled}.items():
    inert, sil = [], []
    for k in range(1, 16):
        m = KMeans(n_clusters=k, random_state=0).fit(data)
        inert.append(m.inertia_)
        if k > 1:
            sil.append(round(float(silhouette_score(data, m.labels_)), 3))
    curves[name] = (inert, sil)
    print(f"{name}:")
    print("  inertia, k = 1-15: " + dumps([round(v) for v in inert]))
    print("  inertia as % of k = 1: " + dumps([round(100 * v / inert[0], 1) for v in inert]))
    print("  silhouette, k = 2-15: [" + ", ".join(f"{v:.3f}" for v in sil) + "]")
    best = int(np.argmax(sil)) + 2
    print(f"  highest silhouette: k = {best} ({max(sil):.3f})")
print()

# 4. What can go wrong: clusters in pure noise.
print("== 4. clusters in pure noise ==")
square = np.random.default_rng(2).uniform(0, 1, size=(400, 2))
sq = KMeans(n_clusters=4, random_state=0).fit(square)
print("a) 400 random points in a square (numpy default_rng(2), uniform 0-1), KMeans(n_clusters=4, random_state=0):")
print("  points [x, y, cluster]: " + dumps([[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(square, sq.labels_)]))
print("  centers: " + dumps([[round(float(a), 3), round(float(b), 3)] for a, b in (members_mean(square, sq.labels_, c) for c in range(4))]))
print(f"  sizes {np.bincount(sq.labels_).tolist()}, silhouette {silhouette_score(square, sq.labels_):.3f} "
      "(in 2 dimensions even noise scores this high: compare against a baseline of the same shape)")
print("b) 1,797 'images' of pure static (uniform 0-16, numpy default_rng(0), as in the hands-on), k = 10:")
kn = KMeans(n_clusters=10, random_state=0).fit(noise)
kn1 = KMeans(n_clusters=10, random_state=1).fit(noise)
print(f"  sizes {sorted(np.bincount(kn.labels_).tolist())}, silhouette {silhouette_score(noise, kn.labels_):.3f}, "
      f"agreement with a rerun (random_state=1) {adjusted_rand_score(kn.labels_, kn1.labels_):.3f}")
print("  three noise images: " + dumps([img(np.round(noise[i])) for i in range(3)]))
noise_centers = np.array([members_mean(noise, kn.labels_, c) for c in range(10)])
print("  the 10 noise cluster centers: " + dumps([img(c, 1) for c in noise_centers]))
print(f"  center pixel values range {noise_centers.min():.1f}-{noise_centers.max():.1f} (every pixel near 8: grey)")
print("c) the digits with each pixel column shuffled separately (same values per pixel, shapes destroyed), k = 10:")
ks = KMeans(n_clusters=10, random_state=0).fit(shuffled)
ks1 = KMeans(n_clusters=10, random_state=1).fit(shuffled)
print(f"  sizes {sorted(np.bincount(ks.labels_).tolist())}, silhouette {silhouette_score(shuffled, ks.labels_):.3f}, "
      f"agreement with a rerun {adjusted_rand_score(ks.labels_, ks1.labels_):.3f}")
print("  three shuffled images: " + dumps([img(shuffled[i]) for i in range(3)]))
print("d) side by side, k = 10:")
kd1 = KMeans(n_clusters=10, random_state=1).fit(X)
for name, data, a, b in [("digits", X, km, kd1), ("noise", noise, kn, kn1), ("shuffled pixels", shuffled, ks, ks1)]:
    inert, sil = curves[name]
    print(f"  {name:16s} silhouette {silhouette_score(data, a.labels_):.3f} | inertia at k=10: {100 * inert[9] / inert[0]:.1f}% of k=1 "
          f"| agreement with a rerun {adjusted_rand_score(a.labels_, b.labels_):.3f}")
print()

# 5. PCA.
print("== 5. PCA on the 64 pixels (fitted without labels) ==")
pca = PCA().fit(X)
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)
print("share of the variance per component, all 64: " + dumps([round(float(v), 4) for v in ratio]))
print("cumulative: " + dumps([round(float(v), 4) for v in cum]))
for target in [0.5, 0.8, 0.9, 0.95, 0.99]:
    n = PCA(n_components=target).fit(X).n_components_
    print(f"  components needed to keep {target:.0%}: {n} (they keep {cum[n - 1]:.1%})")
print(f"the first 2 components keep {cum[1]:.1%} (component 1: {ratio[0]:.1%}, component 2: {ratio[1]:.1%})")
print("the mean image and the first two directions (components) as 8 x 8 images (directions: + = more ink, - = less):")
print("  mean image: " + dumps(img(pca.mean_, 1)))
print("  component 1: " + dumps(img(pca.components_[0], 2)))
print("  component 2: " + dumps(img(pca.components_[1], 2)))
print("all 1,797 images as 2 numbers [component 1, component 2, true digit, k-means cluster from section 2]:")
print("  " + dumps([[round(float(a), 1), round(float(b), 1), int(d), int(c)] for (a, b), d, c in zip(P2, y, km.labels_)]))
print(f"axis range: component 1 {P2[:, 0].min():.1f} to {P2[:, 0].max():.1f}, component 2 {P2[:, 1].min():.1f} to {P2[:, 1].max():.1f}")
print("the center of each true digit in the 2-number map: " + dumps({d: [round(float(v), 1) for v in P2[y == d].mean(0)] for d in range(10)}))
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
probe = X_test[0]
print(f"rebuilding one image (the first test image of section 6, a {y_test[0]}) from its first n components:")
print("  original: " + dumps(img(probe)))
for n in [1, 2, 5, 10, 21, 64]:
    p = PCA(n_components=n).fit(X)
    rebuilt = p.inverse_transform(p.transform(probe[None, :]))[0]
    err = np.sqrt(((rebuilt - probe) ** 2).mean())
    print(f"  {n} components (keep {cum[n - 1]:.1%} of the variance), typical pixel error {err:.2f}: " + dumps(img(np.clip(rebuilt, 0, 16), 1)))
print()

# 6. k-nearest neighbors (the labels come back).
print("== 6. k-nearest neighbors, with the labels back ==")
print(f"split: {len(y_train)} training images, {len(y_test)} test images (train_test_split, random_state=0, stratified)")
for k in [1, 3, 5, 15, 51, 201]:
    acc = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test)
    print(f"  k = {k:3d}: test accuracy {pct(acc)} ({round(acc * len(y_test))} of {len(y_test)})")
knn = KNeighborsClassifier().fit(X_train, y_train)
print(f"default KNeighborsClassifier(): n_neighbors={knn.n_neighbors}, distance = straight-line (Euclidean); "
      f"wrong on {int((knn.predict(X_test) != y_test).sum())} of {len(y_test)}")
dist, idx = knn.kneighbors(probe[None, :])
print(f"one test image (test image 0, true digit {y_test[0]}): " + dumps(img(probe)))
print("  its 5 nearest training images [training index, digit, distance]: "
      + dumps([[int(i), int(y_train[i]), round(float(d), 1)] for i, d in zip(idx[0], dist[0])]))
for i in idx[0]:
    print(f"  neighbor {int(i)} (digit {y_train[i]}): " + dumps(img(X_train[i])))
print(f"  the vote: {dumps({int(k): int(v) for k, v in zip(*np.unique(y_train[idx[0]], return_counts=True))})} -> predicts {knn.predict(probe[None, :])[0]}")
d_all = np.sqrt(((X_train - probe) ** 2).sum(1))
print(f"  to find them it measured {len(X_train)} distances over 64 numbers each; farthest training image: {d_all.max():.1f}, "
      f"median: {np.median(d_all):.1f}")
print("k-NN after PCA (PCA fitted on the training images only), k = 5:")
for n in [2, 5, 10, 21, 64]:
    acc = make_pipeline(PCA(n_components=n), KNeighborsClassifier()).fit(X_train, y_train).score(X_test, y_test)
    print(f"  {n:2d} numbers per image: test accuracy {pct(acc)}")
print()

# 7. Distances need comparable scales: the wine table.
print("== 7. scaling: the wine table (178 wines, 13 measurements, 3 cultivars) ==")
wine = load_wine()
W, wy = wine.data, wine.target
names = list(wine.feature_names)
print(f"rows {len(wy)}, columns {W.shape[1]}, wines per cultivar {np.bincount(wy).tolist()}")
for col in ["proline", "magnesium", "alcohol", "hue"]:
    v = W[:, names.index(col)]
    print(f"  {col}: {v.min():g} to {v.max():g} (spread {v.std():.2f})")
W_train, W_test, wy_train, wy_test = train_test_split(W, wy, random_state=0, stratify=wy)
raw = KNeighborsClassifier().fit(W_train, wy_train).score(W_test, wy_test)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier()).fit(W_train, wy_train).score(W_test, wy_test)
print(f"k-NN (k = 5), {len(wy_test)} test wines: raw columns {pct(raw)}, standardized columns {pct(scaled)}")
ari_raw = adjusted_rand_score(wy, KMeans(n_clusters=3, random_state=0).fit_predict(W))
ari_scaled = adjusted_rand_score(wy, KMeans(n_clusters=3, random_state=0).fit_predict(StandardScaler().fit_transform(W)))
print(f"k-means (k = 3) vs the true cultivars (adjusted Rand index): raw {ari_raw:.2f}, standardized {ari_scaled:.2f}")
share = W.var(0) / W.var(0).sum()
print(f"share of the raw variance in the proline column alone: {share[names.index('proline')]:.1%}")
print()

# 8. The curse of dimensionality.
print("== 8. the curse of dimensionality: 1,000 random points (uniform in a unit cube), 100 random queries ==")
rng_cube = np.random.default_rng(3)
for dim in [2, 10, 100, 1000]:
    pts = rng_cube.uniform(size=(1000, dim))
    queries = rng_cube.uniform(size=(100, dim))
    D = np.sqrt(((queries[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    near, far = D.min(1), D.max(1)
    hist = np.histogram(D[0] / far[0], bins=10, range=(0, 1))[0].tolist()
    print(f"  {dim:4d} dimensions: nearest / farthest = {np.mean(near / far):.3f} on average "
          f"(first query: nearest {near[0]:.2f}, farthest {far[0]:.2f}); "
          f"first query's 1,000 distances as a share of its farthest, in 10 bins 0-1: {hist}")
print("real data vs noise, both 64 numbers per point (100 random images each, numpy default_rng(4), against all others):")
pick100 = np.random.default_rng(4).choice(len(X), 100, replace=False)
for name, data in {"digits": X, "noise": noise}.items():
    r = []
    for i in pick100:
        d = np.sqrt(((data - data[i]) ** 2).sum(1))
        d = np.delete(d, i)
        r.append(d.min() / d.max())
    print(f"  {name}: nearest / farthest = {np.mean(r):.3f} on average")
print()

# 9. Anomaly detection: distance to the nearest k-means center.
print("== 9. anomalies: each image's distance to its nearest k-means center (the k = 10 model from section 2) ==")
dc = km.transform(X).min(1)
cut = np.percentile(dc, 99)
print(f"distance: median {np.median(dc):.1f}, 99th percentile {cut:.1f}, largest {dc.max():.1f}; "
      f"images above the 99th percentile: {int((dc > cut).sum())}")
print("histogram of the 1,797 distances, bins of 2 from 6 to 44: " + dumps(np.histogram(dc, bins=19, range=(6, 44))[0].tolist()))
top = np.argsort(-dc)[:5]
print("the 5 most unusual images [image index, true digit, distance, nearest cluster's most common digit]:")
print("  " + dumps([[int(i), int(y[i]), round(float(dc[i]), 1), majority[km.labels_[i]]] for i in top]))
for i in top:
    print(f"  image {int(i)} (digit {y[i]}): " + dumps(img(X[i])))
typical = np.argsort(dc)[:3]
print("the 3 most typical images [image index, true digit, distance]: "
      + dumps([[int(i), int(y[i]), round(float(dc[i]), 1)] for i in typical]))
for i in typical:
    print(f"  image {int(i)} (digit {y[i]}): " + dumps(img(X[i])))
nn_dist = NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, 1:].mean(1)
print("cross-check, mean distance to the 5 nearest other images, top 5 [index, digit, distance]: "
      + dumps([[int(i), int(y[i]), round(float(nn_dist[i]), 1)] for i in np.argsort(-nn_dist)[:5]]))
print()

# 10. Shapes k-means can't see.
print("== 10. two half-moons (made-up data: make_moons(300, noise=0.07, random_state=0)) ==")
M, my = make_moons(n_samples=300, noise=0.07, random_state=0)
mk = KMeans(n_clusters=2, random_state=0).fit_predict(M)
md = DBSCAN(eps=0.2).fit_predict(M)
print(f"k-means (k = 2) vs the true moons: adjusted Rand index {adjusted_rand_score(my, mk):.2f}")
print(f"DBSCAN (eps = 0.2, min_samples = 5, no k given) vs the true moons: {adjusted_rand_score(my, md):.2f}, "
      f"clusters found {len(set(md) - {-1})}, points left as noise {int((md == -1).sum())}")
print("points [x, y, true moon, k-means cluster, DBSCAN cluster]: "
      + dumps([[round(float(a), 3), round(float(b), 3), int(t), int(k), int(d)] for (a, b), t, k, d in zip(M, my, mk, md)]))
print()

# 11. Variance is not importance (made-up data).
print("== 11. variance is not importance (made-up data, numpy default_rng(5), 400 points) ==")
rng_v = np.random.default_rng(5)
label = rng_v.integers(0, 2, 400)
loud = rng_v.normal(0, 5, 400)                          # big spread, unrelated to the label
quiet = (2 * label - 1) + rng_v.normal(0, 0.4, 400)     # small spread, carries the label
V = np.column_stack([loud, quiet])
print(f"spread (std): loud column {loud.std():.2f}, quiet column {quiet.std():.2f}")
p1 = PCA(n_components=1).fit(V)
print(f"PCA's first component keeps {p1.explained_variance_ratio_[0]:.1%} of the variance; "
      f"its direction [loud, quiet] = {dumps([round(float(v), 3) for v in p1.components_[0]])}")
both = cross_val_score(LogisticRegression(), V, label, cv=5).mean()
first = cross_val_score(make_pipeline(PCA(n_components=1), LogisticRegression()), V, label, cv=5).mean()
print(f"logistic regression, 5-fold CV accuracy: both columns {pct(both)}, PCA's first component only {pct(first)}")
print()

# 12. Every image, for the pictures of the whole set (appended last, so every section above prints exactly as before).
print("== 12. all 1,797 images in dataset order, for the pictures of the whole set ==")
INK = "0123456789abcdefg"
print("encoding: one character per pixel, row by row, '0'-'9' then 'a'-'g' for ink 0-16 (64 characters per image)")
print("labels (the true digit of each image, in order, one character each): " + "".join(str(int(d)) for d in y))
print("images: " + dumps(["".join(INK[int(v)] for v in row) for row in X]))
print()

# 13. The made-up points behind two pictures, regenerated from the same seeds (section 8's 2-D panel, section 11's scatter).
print("== 13. made-up points behind two pictures, regenerated from the seeds above ==")
rng_square = np.random.default_rng(3)               # section 8 draws the 2-D points, then the 2-D queries, first
square_pts = rng_square.uniform(size=(1000, 2))
square_query = rng_square.uniform(size=(100, 2))[0]  # section 8's "first query"
d_square = np.sqrt(((square_pts - square_query) ** 2).sum(1))
print("a) section 8, 2 dimensions: the 1,000 random points (numpy default_rng(3), uniform in the unit square) and the first query")
print(f"  query {dumps([round(float(v), 3) for v in square_query])}; nearest: point {int(d_square.argmin())} at {d_square.min():.2f}; "
      f"farthest: point {int(d_square.argmax())} at {d_square.max():.2f}")
print("  points [x, y]: " + dumps([[round(float(a), 3), round(float(b), 3)] for a, b in square_pts]))
print("b) section 11: the 400 points [loud, quiet, label] (numpy default_rng(5))")
print("  points: " + dumps([[round(float(a), 2), round(float(b), 2), int(c)] for a, b, c in zip(loud, quiet, label)]))
