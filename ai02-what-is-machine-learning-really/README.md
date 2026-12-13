# AI02 · What Is Machine Learning, Really?

Episode 2 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Regular code: you write the rules. Machine learning: you give it examples with the answers, and it works out the rules itself. From a spam filter that breaks to features and labels, models as functions with knobs, generalization, the three kinds of learning (and how ChatGPT used all three), the ML workflow and what biased data does. Then real code: scikit-learn finds a rule I hid in made-up data, and a decision tree prints the rules it learned from the Iris flowers.

- The video: https://youtu.be/1IW084HvToY
- The Short: https://youtube.com/shorts/N652QuBR1hY
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`learn_a_rule.py`**: Hide a rule in some made-up data, then let scikit-learn find it from the examples alone.

  ```
  python learn_a_rule.py
  ```
  (Needs: pip install numpy scikit-learn.)

- **`learn_rules_iris.py`**: Real data. Split it, train a decision tree, test it, and print the rules it learned.

  ```
  python learn_rules_iris.py
  ```
  (Needs: pip install scikit-learn.)

## The files

| File | What it is |
|---|---|
| [`learn_a_rule.py`](code/learn_a_rule.py) | The hands-on (above). |
| [`learn_rules_iris.py`](code/learn_rules_iris.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | Real numbers behind the "turn the knobs" scene, from the same made-up delivery data as learn_a_rule.py. |
| [`output_iris.txt`](code/output_iris.txt) | The saved output of `learn_rules_iris.py`, from the run in the video. |
| [`output_rule.txt`](code/output_rule.txt) | The saved output of `learn_a_rule.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
