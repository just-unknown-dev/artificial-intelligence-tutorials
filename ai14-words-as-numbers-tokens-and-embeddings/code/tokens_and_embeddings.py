# AI14 hands-on: what a language model sees. GPT-2's tokens for "strawberry", then sentence embeddings and cosine similarity.
# Run:  python tokens_and_embeddings.py      (needs: pip install torch transformers)

import torch
from transformers import AutoModel, AutoTokenizer

# 1. Tokens: GPT-2 never sees letters, only token IDs.
gpt2 = AutoTokenizer.from_pretrained("gpt2")
for word in ["strawberry", " strawberry"]:
    ids = gpt2(word).input_ids
    print(f"{word!r}: tokens {[gpt2.decode(i) for i in ids]}, IDs {ids}")
print("r's in each token:", [gpt2.decode(i).count("r") for i in gpt2("strawberry").input_ids])

# 2. Sentence embeddings: a small model trained to put similar meanings close together.
name, version = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
tok = AutoTokenizer.from_pretrained(name, revision=version)
model = AutoModel.from_pretrained(name, revision=version)

sentences = ["I forgot my password.", "I can't log in to my account.", "I forgot my umbrella.",
             "The dog bit the man.", "The man bit the dog."]
batch = tok(sentences, padding=True, return_tensors="pt")
with torch.no_grad():
    vectors = model(**batch).last_hidden_state                  # one vector per token
mask = batch.attention_mask.unsqueeze(-1)                        # 1 for real tokens, 0 for padding
emb = (vectors * mask).sum(1) / mask.sum(1)                      # mean pooling: average the token vectors
emb = torch.nn.functional.normalize(emb, dim=1)                  # length 1, so a dot product is the cosine
print("numbers per sentence:", emb.shape[1])

sim = emb @ emb.T                                                # cosine similarity of every pair
for i, j in [(0, 1), (0, 2), (3, 4)]:
    print(f"{sim[i, j]:.2f}  {sentences[i]!r} vs {sentences[j]!r}")
