# AI20 · RAG & Vector Search

Episode 20 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. We asked a small open chat model, Qwen3-0.6B, what ResNet-18 called our photo of the Summer Palace. It had no idea. We searched our own scripts and pasted the 3 best scenes into its prompt: a bell cote, at 54%, citing [AI12 S09]. On 20 questions we wrote: 0 right without sources, 10 with RAG. Embeddings, chunking, HNSW, RAG vs fine-tuning, evaluation, what goes wrong. Every number is real output from code you can run.

- The video: https://youtu.be/nSun_swq87Y
- The Short: https://youtube.com/shorts/oaCvJTyLEh0
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`rag.py`**: A 40-line RAG over this series' own scripts. Embed every scene, search by meaning, answer with sources.

  ```
  python rag.py
  ```
  (Needs: pip install torch transformers; series_scenes.json comes from make_kb.py.)

## The files

| File | What it is |
|---|---|
| [`rag.py`](code/rag.py) | The hands-on (above). |
| [`eval_set.py`](code/eval_set.py) | The test questions for "Ask the series", written for this video (not from any benchmark). |
| [`hnsw.py`](code/hnsw.py) | A small HNSW (hierarchical navigable small world) index, written by hand to show how vector databases find near neighbors without comparing the question with every vector. |
| [`make_kb.py`](code/make_kb.py) | Builds `series_scenes.json` from the spoken narration of AI01-AI14, one record per scene. Reads the episodes' narration scripts, which aren't in this repo, so it won't rerun here; its output is saved. |
| [`visual_answers.py`](code/visual_answers.py) | Everything the answering model (Qwen3-0.6B) writes in this episode, saved verbatim. |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures (retrieval, chunking, evaluation, exact vs approximate search). |
| [`make_kb.txt`](code/make_kb.txt) | The saved output of `make_kb.py`, from the run in the video. |
| [`output_rag.txt`](code/output_rag.txt) | The saved output of `rag.py`, from the run in the video. |
| [`series_scenes.json`](code/series_scenes.json) | The knowledge base: the spoken narration of AI01-AI14, one record per scene, built by `make_kb.py`. |
| [`visual_answers.txt`](code/visual_answers.txt) | The saved output of `visual_answers.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_rag_data.py`](code/make_rag_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
