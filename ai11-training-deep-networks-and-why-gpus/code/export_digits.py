# AI11 helper: saves the 1,077 training digits (the hands-on's split) to a small file, so gpu_timing.py can train on
# them with a CUDA build of PyTorch that has no scikit-learn installed.
# Data: the handwritten digits bundled with scikit-learn (UCI, CC BY 4.0).
# Run:  python export_digits.py > export_digits.txt      (needs: pip install numpy scikit-learn); writes digits_train.npz

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)          # AI08 / AI09's split
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)
np.savez_compressed("digits_train.npz", X_train=X_train.astype(np.uint8), y_train=y_train.astype(np.uint8))
print(f"digits_train.npz: {len(X_train):,} training images x {X_train.shape[1]} pixels (ink 0-{int(X_train.max())}); "
      f"images per digit 0-9: {np.bincount(y_train).tolist()}")
