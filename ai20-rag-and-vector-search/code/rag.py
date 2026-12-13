# AI20 hands-on: a 40-line RAG over this series' own scripts. Embed every scene, search by meaning, answer with sources.
# Run:  python rag.py      (needs: pip install torch transformers; series_scenes.json comes from make_kb.py)
import functools, json, os
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MINI, QWEN = "sentence-transformers/all-MiniLM-L6-v2", "Qwen/Qwen3-0.6B"     # the embedder, and the answering model
REV = {MINI: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", QWEN: "c1899de289a04d12100db370d81485cdf75e47ca"}

# 1. The documents: one chunk per scene of episodes 1-14, each with its source.
scenes = json.load(open(os.path.join(HERE, "series_scenes.json"), encoding="utf-8"))
chunks = [dict(source=s["id"], episode=s["episode"], scene=s["scene"], text=" ".join(s["paragraphs"])) for s in scenes]

# 2. Embed every chunk once (mean of the word-piece vectors, scaled to length 1). Questions use the same model.
tok, encoder = AutoTokenizer.from_pretrained(MINI, revision=REV[MINI]), AutoModel.from_pretrained(MINI, revision=REV[MINI])

def embed(texts):
    batch = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        vectors = encoder(**batch).last_hidden_state
    mask = batch.attention_mask.unsqueeze(-1)
    return torch.nn.functional.normalize((vectors * mask).sum(1) / mask.sum(1), dim=1)

index = embed([c["text"] for c in chunks])                    # 252 chunks x 384 numbers

# 3. Search: cosine similarity with every chunk (a dot product, since every vector has length 1); keep the best k.
def search(query, k=3):
    best = (index @ embed([query])[0]).topk(k)
    return [dict(chunks[i], score=round(float(s), 3)) for s, i in zip(best.values, best.indices)]

# 4. Answer: a small chat model, greedy (always its top token), with or without sources in its prompt.
@functools.cache
def chat_model():
    return AutoTokenizer.from_pretrained(QWEN, revision=REV[QWEN]), AutoModelForCausalLM.from_pretrained(
        QWEN, revision=REV[QWEN], dtype=torch.float32)

def ask(prompt, new_tokens=100):
    qtok, llm = chat_model()
    text = qtok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
    ids = qtok(text, return_tensors="pt").input_ids
    return qtok.decode(llm.generate(ids, max_new_tokens=new_tokens, do_sample=False)[0, ids.shape[1]:],
                       skip_special_tokens=True)

def rag_prompt(question, found):
    sources = "\n\n".join(f"[{c['source']}] {c['text']}" for c in found)
    return (f"Sources:\n\n{sources}\n\nQuestion: {question}\n"
            "Answer in one sentence, using only the sources, and name the source you used in square brackets.")

if __name__ == "__main__":
    question = "What did ResNet-18 think the photo of the Summer Palace was?"
    print("WITHOUT SOURCES:", ask(question))
    for c in search(question):
        print(c["score"], c["source"], c["text"][:60] + "...")
    print("WITH SOURCES:", ask(rag_prompt(question, search(question))))
