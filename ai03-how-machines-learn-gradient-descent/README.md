# AI03 · How Machines Learn: Linear Regression & Gradient Descent

Episode 3 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. How does a machine actually learn? It walks downhill, blindfolded. We take the delivery-time model from episode two and let it find its own knob settings: a loss that measures how wrong it is (mean squared error), the loss landscape, the gradient as the slope under your feet, and gradient descent stepping downhill. Then the learning rate (too small crawls, too big explodes), reading a loss curve, feature scaling, batch vs stochastic vs mini-batch, why we don't just solve it, and what one outlier does to your line. All with real numbers from code you can run.

- The video: https://youtu.be/RMdcDY8C3-8
- The Short: https://youtube.com/shorts/CV9dQaBGoPs
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`gradient_descent.py`**: Gradient descent from scratch in NumPy, on AI02's made-up delivery data.

  ```
  python gradient_descent.py
  ```
  (Needs: pip install numpy scikit-learn.)

- **`learning_rates.py`**: The same gradient descent with three learning rates.

  ```
  python learning_rates.py
  ```
  (Needs: pip install numpy.)

## The files

| File | What it is |
|---|---|
| [`gradient_descent.py`](code/gradient_descent.py) | The hands-on (above). |
| [`learning_rates.py`](code/learning_rates.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures, from the same made-up deliveries as AI02. |
| [`output_gd.txt`](code/output_gd.txt) | The saved output of `gradient_descent.py`, from the run in the video. |
| [`output_lr.txt`](code/output_lr.txt) | The saved output of `learning_rates.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
