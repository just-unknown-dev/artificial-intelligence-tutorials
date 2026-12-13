# AI01 · What Happens When You Ask ChatGPT a Question?

Episode 1 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. What really happens in the few seconds after you ask ChatGPT a question? Your text is split into tokens, each token becomes a list of numbers, those numbers flow through a stack of transformer layers, and out comes a probability for every possible next token. One gets picked with a weighted roll of the dice, and the loop starts again, hundreds of times per answer. We follow the whole pipeline with real numbers from GPT-2, then look at where those probabilities come from (training), why models hallucinate, and how to answer the interview question.

- The video: https://youtu.be/V6VrY4fdxO4
- The Short: https://youtube.com/shorts/zoFhdnDBAW4
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`next_token.py`**: Ask GPT-2 for its next-token probabilities, then let it write a few tokens.

  ```
  python next_token.py
  ```
  (Needs: pip install torch transformers.)

## The files

| File | What it is |
|---|---|
| [`next_token.py`](code/next_token.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real GPT-2 numbers used in the episode's visuals (tokens, IDs, probabilities, sizes). |
| [`output.txt`](code/output.txt) | The saved output of `next_token.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
