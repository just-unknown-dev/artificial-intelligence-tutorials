# AI11 · Training Deep Networks (and Why GPUs)

Episode 11 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. A real network learns handwritten digits in mini-batches, and one changed number turns its loss into NaN. Epochs and batches, momentum and Adam, learning-rate warmup and decay, batch norm, dropout, early stopping, debugging a NaN, and why GPUs win (and when they lose), timed on a laptop. Every number on screen is real output from code you can run.

- The video: https://youtu.be/TQLqNWZJN30
- The Short: https://youtube.com/shorts/Rs2N9BpZ18g
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`train_digits.py`**: A real PyTorch training loop on handwritten digits: shuffled mini-batches, epochs, Adam, dropout (on while training, off to evaluate), and keeping the best epoch's weights (early stopping).

  ```
  python train_digits.py
  ```
  (Needs: pip install torch scikit-learn.)

`gpu_timing.py` needs a CUDA build of PyTorch and an NVIDIA graphics card; everything else runs on the CPU.

## The files

| File | What it is |
|---|---|
| [`train_digits.py`](code/train_digits.py) | The hands-on (above). |
| [`export_digits.py`](code/export_digits.py) | Saves the 1,077 training digits (the hands-on's split) to a small file, so gpu_timing.py can train on them with a CUDA build of PyTorch that has no scikit-learn installed. |
| [`gpu_timing.py`](code/gpu_timing.py) | The same float32 math on the CPU and on a graphics card, timed on our machine (a laptop). |
| [`nan_grid.py`](code/nan_grid.py) | The whole grid of scores at step 17, where training blows up; `visual_data.py` prints only its first row and the count. |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures (everything except the GPU timings, which come from gpu_timing.py, run with a CUDA build of PyTorch). |
| [`digits_train.npz`](code/digits_train.npz) | The hands-on's 1,077 training digits, saved by `export_digits.py` so `gpu_timing.py` can run without scikit-learn. |
| [`export_digits.txt`](code/export_digits.txt) | The saved output of `export_digits.py`, from the run in the video. |
| [`gpu_timing.txt`](code/gpu_timing.txt) | The saved output of `gpu_timing.py`, from the run in the video. |
| [`nan_grid.txt`](code/nan_grid.txt) | The saved output of `nan_grid.py`, from the run in the video. |
| [`output_train.txt`](code/output_train.txt) | The saved output of `train_digits.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_training_data.py`](code/make_training_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
