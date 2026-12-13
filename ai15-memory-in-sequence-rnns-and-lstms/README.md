# AI15 · Memory in Sequence: RNNs & LSTMs

Episode 15 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. A tiny LSTM reads this channel's own scripts, one character at a time. After 1,500 steps on a laptop, its loss falls from 4.29 to 1.55 and it writes "one bias downhill for a networks". A plain RNN recalls a symbol 10 steps back every time; 20 steps back, it's right 10.7% of the time: guessing. The hidden state by hand, backprop through time, vanishing gradients, LSTM gates, the GRU, seq2seq. Every number is real output from code you can run.

- The video: https://youtu.be/1hNuXFv3mNw
- The Short: https://youtube.com/shorts/uMx81-WIwJ4
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`char_lstm.py`**: A tiny character-level LSTM learns to write like this channel, one character at a time.

  ```
  python char_lstm.py
  ```
  (Needs: pip install torch; corpus.txt can be any plain text, ours is AI01-AI13's narration.)

## The files

| File | What it is |
|---|---|
| [`char_lstm.py`](code/char_lstm.py) | The hands-on (above). |
| [`make_corpus.py`](code/make_corpus.py) | Builds `corpus.txt` from the spoken narration of AI01-AI13. Reads the episodes' narration scripts, which aren't in this repo, so it won't rerun here; its output is saved. |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`corpus.txt`](code/corpus.txt) | The text the model learns from: the spoken narration of AI01-AI13, one paragraph per line, built by `make_corpus.py`. |
| [`make_corpus.txt`](code/make_corpus.txt) | The saved output of `make_corpus.py`, from the run in the video. |
| [`output_char_lstm.txt`](code/output_char_lstm.txt) | The saved output of `char_lstm.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_lstm_data.py`](code/make_lstm_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
