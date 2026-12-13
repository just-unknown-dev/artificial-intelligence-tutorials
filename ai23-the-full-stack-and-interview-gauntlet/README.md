# AI23 · The Full Stack + Interview Gauntlet

Episode 23 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Why is the sky blue? We took AI01's question through every stop again, on a small open chat model (Qwen3-0.6B) on a laptop CPU: 18 tokens, rows of 1,024 numbers, 28 blocks, and a first word, "The", at 99.95%. Then 212 passes, one token each, and a 52,756,480-byte KV cache. Then 20 rapid-fire interview questions from across the season. Every number is real output from code you can run.

- The video: https://youtu.be/f0P3oyMLlrE
- The Short: https://youtube.com/shorts/ArajTZfwKIo
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`full_stack_trace.py`**: The whole trip for one question, on a small open chat model (Qwen3-0.6B, Apache-2.0), on a laptop CPU.

  ```
  python full_stack_trace.py
  ```
  (Needs: pip install torch transformers; Qwen3-0.6B, about 1.5 GB.)

`app_call.py` uses AI21's agent and AI20's search: keep both folders next to this one, as they are here.

## The files

| File | What it is |
|---|---|
| [`full_stack_trace.py`](code/full_stack_trace.py) | The hands-on (above). |
| [`app_call.py`](code/app_call.py) | The same small model inside an app, end to end. AI21's agent loop (imported, unchanged: Qwen3-0.6B, greedy, thinking off) with two of AI21's tools: an exact calculator, and search_series, AI20's search over this series' narration (episodes 1 to 14). |
| [`visual_data.py`](code/visual_data.py) | Every other number the finale's pictures need, for the same question, 'Why is the sky blue?', on Qwen3-0.6B, plus checks against the earlier episodes' saved outputs (AI01, AI14, AI17, AI18) and AI01's GPT-2 numbers re-run. |
| [`output_app.txt`](code/output_app.txt) | The saved output of `app_call.py`, from the run in the video. |
| [`output_trace.txt`](code/output_trace.txt) | The saved output of `full_stack_trace.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_finale_data.py`](code/make_finale_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
