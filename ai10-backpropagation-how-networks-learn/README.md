# AI10 · Backpropagation: How Networks Learn

Episode 10 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. A neural network makes a mistake. Which weights are to blame, and by how much? We turn one neuron into a computational graph, multiply slopes with the chain rule, send the blame backward through episode nine's XOR network, take one training step by hand, and train it until it solves XOR on its own. Plus: why backprop beats nudging every knob, PyTorch's autograd, and vanishing and exploding gradients. Every number on screen is real output from code you can run.

- The video: https://youtu.be/zg-dqolecbE
- The Short: https://youtube.com/shorts/66DIO3OJ8Bg
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`backprop_check.py`**: One neuron's gradient three ways: by hand (the chain rule), by PyTorch (loss.backward()), and by a nudge test.

  ```
  python backprop_check.py
  ```
  (Needs: pip install torch.)

## The files

| File | What it is |
|---|---|
| [`backprop_check.py`](code/backprop_check.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`output_backprop.txt`](code/output_backprop.txt) | The saved output of `backprop_check.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_backprop_data.py`](code/make_backprop_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
