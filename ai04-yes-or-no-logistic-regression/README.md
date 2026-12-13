# AI04 · Yes or No? Logistic Regression & Classification

Episode 4 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Why does a spam filter say "96% spam" instead of just yes? We build a real one on 5,574 real text messages. Logistic regression adds up clues into a score, the sigmoid squashes it into a probability, and a threshold makes the call. Plus: the decision boundary, log loss, softmax, SVMs in brief, why accuracy is a trap with imbalanced classes, and choosing your threshold. Every number on screen is real output from code you can run.

- The video: https://youtu.be/edkG-f8KtP8
- The Short: https://youtube.com/shorts/JfBFBPFc7L0
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`spam_classifier.py`**: A real spam filter with logistic regression.

  ```
  python spam_classifier.py path/to/SMSSpamCollection
  ```
  (Needs: pip install scikit-learn.)

Needs the SMS Spam Collection (5,574 text messages; UCI Machine Learning Repository, CC BY 4.0): download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection, unzip it, and pass the path to the `SMSSpamCollection` file.

## The files

| File | What it is |
|---|---|
| [`spam_classifier.py`](code/spam_classifier.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures, from the SMS Spam Collection. |
| [`output_spam.txt`](code/output_spam.txt) | The saved output of `spam_classifier.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
