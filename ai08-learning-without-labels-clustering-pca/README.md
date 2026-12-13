# AI08 · Learning Without Labels: Clustering, PCA & Nearest Neighbors

Episode 8 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Every model so far learned from labels. What if nobody gave it the answers? We hide the labels on 1,797 real handwritten digits and let the machine find structure: k-means step by step, choosing k, PCA squeezing 64 numbers into 2, k-nearest neighbors, scaling, the curse of dimensionality, and anomaly detection. Plus the trap: k-means finds "groups" even in pure noise. Every number on screen is real output from code you can run.

- The video: https://youtu.be/ARs3SImeRXM
- The Short: https://youtube.com/shorts/hkW31-NzTr4
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`cluster_digits_vs_noise.py`**: K-means on real handwritten digits, then on pure noise, and PCA's explained variance.

  ```
  python cluster_digits_vs_noise.py
  ```
  (Needs: pip install numpy scikit-learn.)

## The files

| File | What it is |
|---|---|
| [`cluster_digits_vs_noise.py`](code/cluster_digits_vs_noise.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`output_clusters.txt`](code/output_clusters.txt) | The saved output of `cluster_digits_vs_noise.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_cluster_data.py`](code/make_cluster_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
