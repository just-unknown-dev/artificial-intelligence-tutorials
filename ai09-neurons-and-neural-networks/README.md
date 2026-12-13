# AI09 · Neurons & Neural Networks

Episode 9 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Remove one tiny function from a 10-layer neural network, and it drops from 100% to 47%: no better than a coin flip. We build up from a single artificial neuron (it's exactly logistic regression from episode four), the bias, Rosenblatt's perceptron and the XOR problem it can't solve, two layers that solve it, activation functions (sigmoid, tanh, ReLU), the forward pass of a real network on handwritten digits, why stacked layers collapse into one line without activations, universal approximation, and dead ReLUs. Every number on screen is real output from code you can run.

- The video: https://youtu.be/Bfg7BbDXnOM
- The Short: https://youtube.com/shorts/bgKYiSVQ_Zc
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`xor_forward_pass.py`**: The forward pass of a two-layer neural network in NumPy, solving XOR. The weights are set by hand here; how a network finds its own weights is episode ten (backpropagation).

  ```
  python xor_forward_pass.py
  ```
  (Needs: pip install numpy.)

`visual_data.py` also uses AI04's SMS Spam Collection: pass the path to `SMSSpamCollection`, or put it in `.cache/datasets/sms-spam-collection/` at the top of this repo.

## The files

| File | What it is |
|---|---|
| [`xor_forward_pass.py`](code/xor_forward_pass.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`output_forward.txt`](code/output_forward.txt) | The saved output of `xor_forward_pass.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_neuron_data.py`](code/make_neuron_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
