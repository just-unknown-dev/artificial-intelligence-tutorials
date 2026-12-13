# AI01 hands-on: ask GPT-2 for its next-token probabilities, then let it write a few tokens.
# Run:  python next_token.py      (needs: pip install torch transformers)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = "The capital of France is"
ids = tok(prompt, return_tensors="pt").input_ids
print("tokens:", [tok.decode(i) for i in ids[0]])
print("ids:   ", ids[0].tolist())

with torch.no_grad():
    logits = model(ids).logits[0, -1]      # one score for every token in the vocabulary
probs = torch.softmax(logits, dim=-1)       # scores -> probabilities that add up to 1
print("vocabulary size:", probs.shape[0])

top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode(i)!r:12} {p.item():.1%}")

# Now the loop: pick a token, append it, repeat.
for seed in (1, 2):
    torch.manual_seed(seed)
    out = model.generate(ids, max_new_tokens=12, do_sample=True, temperature=0.8, pad_token_id=tok.eos_token_id)
    print(f"seed {seed}:", repr(tok.decode(out[0][ids.shape[1]:])))
