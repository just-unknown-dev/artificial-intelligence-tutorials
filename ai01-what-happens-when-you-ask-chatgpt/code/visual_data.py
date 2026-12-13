# AI01: the real GPT-2 numbers used in the episode's visuals (tokens, IDs, probabilities, sizes).
# Run:  python visual_data.py > visual_data.txt

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")


def tokens(text):
    ids = tok(text).input_ids
    return [(tok.decode(i), i) for i in ids]


def top(prompt, k=5):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        probs = torch.softmax(model(ids).logits[0, -1], dim=-1)
    t = torch.topk(probs, k)
    return [(tok.decode(i), round(p.item() * 100, 1)) for p, i in zip(t.values, t.indices)]


print("parameters:", f"{model.num_parameters():,}")
print("layers:", model.config.n_layer, "· embedding size:", model.config.n_embd, "· vocabulary:", model.config.vocab_size, "· context:", model.config.n_positions)
for text in ["Why is the sky blue?", "The sky looks blue because sunlight", "unbelievably", "Tokenization", " strawberry"]:
    print(f"tokens {text!r}:", tokens(text))
for prompt in ["The sky looks blue because", "The sky looks blue because sunlight", "The capital of France is"]:
    print(f"next after {prompt!r}:", top(prompt))
emb = model.transformer.wte.weight
print("embedding of ' sky' (first 6 of 768):", [round(x, 3) for x in emb[tok(" sky").input_ids[0]][:6].tolist()])

# Rare words mid-sentence (with their leading space), to pick one that splits.
for word in [" unbelievably", "Unbelievably", " tokenization", " hallucination", " embeddings", " transformer"]:
    print(f"tokens {word!r}:", tokens(word))

# The sample answer streamed in the cold-open chat window (an illustration of a chat answer; physically
# accurate: shorter wavelengths scatter more). Its token boundaries are GPT-2's real ones.
answer = "The sky looks blue because sunlight is scattered by the air. Blue light has a shorter wavelength, so it scatters much more than red light."
print("answer tokens:", [tok.decode(i) for i in tok(answer).input_ids])

# Greedy decoding (always take the top token) on the S10/S11 prompt.
ids = tok("The sky looks blue because", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
print("greedy:", repr(tok.decode(out[0][ids.shape[1]:])))
print("greedy tokens:", [tok.decode(i) for i in out[0][ids.shape[1]:]])

# Sampled continuations of the same prompt (Short S05 answer cards), same settings as next_token.py.
for seed in (1, 2):
    torch.manual_seed(seed)
    out = model.generate(ids, max_new_tokens=8, do_sample=True, temperature=0.8, pad_token_id=tok.eos_token_id)
    print(f"sampled seed {seed}:", repr(tok.decode(out[0][ids.shape[1]:])))
