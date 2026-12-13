# AI14 · Words as Numbers: Tokens & Embeddings

Episode 14 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Strawberry has three r's, but GPT-2 never sees them: it gets three tokens, st, raw and berry (IDs 301, 1831, 8396), and each ID becomes 768 learned numbers. Byte pair encoding on our own narration, GPT-2's real embedding table, nearest neighbors, cosine similarity, king − man + woman, sentence embeddings, and what goes wrong. Every number is real output from code you can run.

- The video: https://youtu.be/bxQ7LHlL7KE
- The Short: https://youtube.com/shorts/koFMLTdG4kA
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`tokens_and_embeddings.py`**: What a language model sees. GPT-2's tokens for "strawberry", then sentence embeddings and cosine similarity.

  ```
  python tokens_and_embeddings.py
  ```
  (Needs: pip install torch transformers.)

## The files

| File | What it is |
|---|---|
| [`tokens_and_embeddings.py`](code/tokens_and_embeddings.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures (tokens, merges, embeddings, similarities). Reads the episodes' narration scripts, which aren't in this repo, so it won't rerun here; its output is saved. |
| [`output_tokens_embeddings.txt`](code/output_tokens_embeddings.txt) | The saved output of `tokens_and_embeddings.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_embedding_data.py`](code/make_embedding_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
