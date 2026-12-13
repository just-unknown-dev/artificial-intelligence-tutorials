# AI06 · Is Your Model Any Good? Metrics That Matter

Episode 6 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. A cancer test that's 99% accurate can catch zero cancers. So how do you know if a model is any good? We measure episode four's real spam filter properly: the confusion matrix, precision, recall and F1, thresholds, PR and ROC curves (and what AUC means), class weights, MAE vs RMSE, Goodhart's law, and why offline wins need an A/B test. Every number on screen is real output from code you can run.

- The video: https://youtu.be/q8ZoCbj-47Q
- The Short: https://youtube.com/shorts/fEG0pbZfqZ0
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`spam_metrics.py`**: Measure AI04's spam filter properly, with the same data, split and model.

  ```
  python spam_metrics.py path/to/SMSSpamCollection
  ```
  (Needs: pip install scikit-learn.)

Needs AI04's SMS Spam Collection: download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection, unzip it, and pass the path to the `SMSSpamCollection` file.

## The files

| File | What it is |
|---|---|
| [`spam_metrics.py`](code/spam_metrics.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. Part A measures AI04's spam filter (same data, split and model as AI04's spam_classifier.py) on the SMS Spam Collection. |
| [`output_metrics.txt`](code/output_metrics.txt) | The saved output of `spam_metrics.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_metrics_data.py`](code/make_metrics_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
