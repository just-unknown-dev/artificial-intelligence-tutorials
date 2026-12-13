# AI05 · Overfitting, Bias–Variance & Regularization

Episode 5 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. A model that scores 100% on its training data and 50% on new data: that's overfitting. We fit curves of every degree from 1 to 15 to made-up delivery orders and watch training error fall to zero while validation error explodes. Then: train / validation / test, the bias-variance trade-off, ridge (L2) and lasso (L1) regularization, cross-validation, more data vs a simpler model, and data leakage, the bug that turns pure noise into 79.5% accuracy. Every number on screen is real output from code you can run.

- The video: https://youtu.be/9evbJGmHPkU
- The Short: https://youtube.com/shorts/IhTqyu0XjVw
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`degree_sweep.py`**: A polynomial degree sweep on made-up delivery data. As the curve gets bendier, the training error keeps falling, but the validation error falls and then explodes.

  ```
  python degree_sweep.py
  ```
  (Needs: pip install numpy.)

- **`leakage.py`**: A model that scores 100% on pure noise, and a leak that makes noise look learnable.

  ```
  python leakage.py
  ```
  (Needs: pip install numpy scikit-learn.)

## The files

| File | What it is |
|---|---|
| [`degree_sweep.py`](code/degree_sweep.py) | The hands-on (above). |
| [`leakage.py`](code/leakage.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures, from the same made-up orders as degree_sweep.py. |
| [`output_leakage.txt`](code/output_leakage.txt) | The saved output of `leakage.py`, from the run in the video. |
| [`output_sweep.txt`](code/output_sweep.txt) | The saved output of `degree_sweep.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_fit_data.py`](code/make_fit_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
