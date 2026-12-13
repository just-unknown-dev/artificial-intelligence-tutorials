# AI17 · How LLMs Are Trained: Pretraining, Fine-Tuning & RLHF

Episode 17 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Two models with the same 596,049,920 knobs, asked "Why is the sky blue?" The base model, only pretrained, writes back more questions. The chat model answers in tidy numbered points, but point 1 is wrong. Post-training moved 98.5% of the knobs, by just 6.3% of the weights' size. Next-token loss, a tiny GPT trained on our own scripts, scaling laws, fine-tuning, LoRA, RLHF, DPO and reasoning. Every number is real output from code you can run.

- The video: https://youtu.be/Ghhd3xZzWxM
- The Short: https://youtube.com/shorts/Cg1h7A9DHu4
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`base_vs_chat.py`**: One question, two models with the same 0.6 billion knobs. One was only pretrained (the base model); the other was then post-trained into a chat model (by learning to imitate bigger Qwen3 chat models).

  ```
  python base_vs_chat.py
  ```
  (Needs: pip install torch transformers; downloads about 2.7 GB once.)

## The files

| File | What it is |
|---|---|
| [`base_vs_chat.py`](code/base_vs_chat.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures (the hands-on is base_vs_chat.py). Reads the episodes' narration scripts, which aren't in this repo, so it won't rerun here; its output is saved. |
| [`output_base_vs_chat.txt`](code/output_base_vs_chat.txt) | The saved output of `base_vs_chat.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_pretraining_data.py`](code/make_pretraining_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
