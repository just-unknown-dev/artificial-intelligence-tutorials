# AI08 hands-on: k-means on real handwritten digits, then on pure noise, and PCA's explained variance.
# Data: the 1,797 handwritten digits bundled with scikit-learn, 8 x 8 pixels each (UCI Optical Recognition
# of Handwritten Digits, Alpaydin & Kaynak, CC BY 4.0). The labels stay hidden until we check the clusters.
# Run:  python cluster_digits_vs_noise.py      (needs: pip install numpy scikit-learn)

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

X, y = load_digits(return_X_y=True)                              # y = the true digits, never shown to k-means
noise = np.random.default_rng(0).uniform(0, 16, size=X.shape)    # same shape, pure static
print(f"images: {len(X)}, numbers per image: {X.shape[1]}")

for name, data in {"digits": X, "noise": noise}.items():
    kmeans = KMeans(n_clusters=10, random_state=0).fit(data)
    rerun = KMeans(n_clusters=10, random_state=1).fit(data)      # same data, a different start
    print(f"{name}: 10 clusters, sizes {sorted(np.bincount(kmeans.labels_).tolist())}")
    print(f"  silhouette {silhouette_score(data, kmeans.labels_):.3f}, "
          f"agreement with a rerun {adjusted_rand_score(kmeans.labels_, rerun.labels_):.2f}")
    if name == "digits":
        print(f"  match with the hidden labels: {adjusted_rand_score(y, kmeans.labels_):.2f}")

pca = PCA().fit(X)                                               # no labels here either
print("variance kept by each component:", np.round(pca.explained_variance_ratio_[:5], 3).tolist(), "...")
print(f"the first 2 components keep {pca.explained_variance_ratio_[:2].sum():.1%}")
print("components needed to keep 90%:", PCA(n_components=0.9).fit(X).n_components_)
