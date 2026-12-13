# AI07 · Decision Trees, Random Forests & Boosting

Episode 7 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. A decision tree scores 100% on its training rows and 90.2% on new ones: it memorized. A hundred trees voting score 94.4%. We grow trees on a real table, then work through Gini impurity by hand, depth and pruning, bagging and random forests, boosting round by round, why tree models still lead on tabular data (and when they don't), feature importance, and a leak through row IDs that scores a perfect, useless 100%. Every number on screen is real output from code you can run.

- The video: https://youtu.be/Mk1YqhNYVSM
- The Short: https://youtube.com/shorts/Ir4yT3GlWGw
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`tree_vs_forest_vs_boosting.py`**: One decision tree vs a random forest vs gradient boosting, on the same table.

  ```
  python tree_vs_forest_vs_boosting.py
  ```
  (Needs: pip install scikit-learn.)

## The files

| File | What it is |
|---|---|
| [`tree_vs_forest_vs_boosting.py`](code/tree_vs_forest_vs_boosting.py) | The hands-on (above). |
| [`id_leakage.py`](code/id_leakage.py) | Leakage through an ID column. The same bundled table (Breast Cancer Wisconsin, scikit-learn), saved sorted by diagnosis, the way an export might be, with a row number added as a column. |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`output_leakage.txt`](code/output_leakage.txt) | The saved output of `id_leakage.py`, from the run in the video. |
| [`output_models.txt`](code/output_models.txt) | The saved output of `tree_vs_forest_vs_boosting.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_tree_data.py`](code/make_tree_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
