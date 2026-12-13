# AI16 · Attention & the Transformer

Episode 16 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. At the word "it", one of GPT-2's 144 attention heads puts 61% of its weight on "suitcase". Change "big" to "small" later in the sentence, and not one weight moves: GPT-2 hasn't read it yet. Queries, keys and values by hand, scaled dot products and why we divide by √d, softmax, the causal mask, real GPT-2 heads, multi-head attention, word order, the transformer block, and the catch: 4 times the text made attention 15.8 times slower on our laptop. Every number is real output from code you can run.

- The video: https://youtu.be/Duc0Cs9wWxA
- The Short: https://youtube.com/shorts/50XGhKnuSQQ
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`attention_from_scratch.py`**: Self-attention from scratch in NumPy, on four tokens. Made-up embeddings and random weights (seed 0): the arithmetic is real; useful weights only come from training.

  ```
  python attention_from_scratch.py
  ```
  (Needs: pip install numpy.)

## The files

| File | What it is |
|---|---|
| [`attention_from_scratch.py`](code/attention_from_scratch.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`output_attention.txt`](code/output_attention.txt) | The saved output of `attention_from_scratch.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_attention_data.py`](code/make_attention_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
