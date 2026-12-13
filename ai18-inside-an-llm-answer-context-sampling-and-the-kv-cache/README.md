# AI18 · Inside an LLM Answer: Context, Sampling & the KV Cache

Episode 18 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Ask a small open model, Qwen3-0.6B, why the sky is blue. At temperature 0, the answer never changes; at 0.7, three tries gave three answers. Turn GPT-2 up to 1.5, and 79.8% of its chances sit outside its top 10: "people surf there down between angry increase holovi posts". Without the KV cache, its next token, 1,000 tokens in, took 30.4 times as long. Every number is real output from code you can run.

- The video: https://youtu.be/f1n4rY1L5_8
- The Short: https://youtube.com/shorts/4Wpjw7l5GLc
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`temperature.py`**: One question, three temperatures. The generation loop by hand, with a KV cache: score every token, divide the scores by the temperature, roll the weighted dice, feed back only the new token.

  ```
  python temperature.py
  ```
  (Needs: pip install torch transformers; Qwen3-0.6B, about 1.5 GB, Apache-2.0.)

## The files

| File | What it is |
|---|---|
| [`temperature.py`](code/temperature.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. Reads the episodes' narration scripts, which aren't in this repo, so it won't rerun here; its output is saved. |
| [`output_temperature.txt`](code/output_temperature.txt) | The saved output of `temperature.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_inference_data.py`](code/make_inference_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
