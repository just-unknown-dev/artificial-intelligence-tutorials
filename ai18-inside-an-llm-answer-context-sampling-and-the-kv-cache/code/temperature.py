# AI18 hands-on: one question, three temperatures. The generation loop by hand, with a KV cache:
# score every token, divide the scores by the temperature, roll the weighted dice, feed back only the new token.
# Run:  python temperature.py      (needs: pip install torch transformers; Qwen3-0.6B, about 1.5 GB, Apache-2.0)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
name, version = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
tok = AutoTokenizer.from_pretrained(name, revision=version)
model = AutoModelForCausalLM.from_pretrained(name, revision=version, dtype=torch.float32)

chat = [{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}]
text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
prompt = tok(text, return_tensors="pt").input_ids
print("prompt tokens:", prompt.shape[1])

def answer(temperature, seed, max_new_tokens=40):
    torch.manual_seed(seed)
    ids, cache, new = prompt, None, []
    for _ in range(max_new_tokens):
        with torch.no_grad():
            out = model(ids, past_key_values=cache, use_cache=True)
        scores, cache = out.logits[0, -1], out.past_key_values     # one score per token in the vocabulary
        if temperature == 0:
            next_id = scores.argmax()                                # greedy: always the top token
        else:
            probs = torch.softmax(scores / temperature, dim=-1)      # temperature divides the scores
            next_id = torch.multinomial(probs, 1)[0]                 # the weighted roll of the dice
        if next_id == tok.eos_token_id:                              # the model's own stop token
            break
        new.append(next_id.item())
        ids = next_id.view(1, 1)                                     # the cache remembers the rest
    return tok.decode(new)

print("temperature 0 (greedy):", repr(answer(0, seed=0)))
for temperature in (0.7, 1.5):
    for seed in (1, 2, 3):
        print(f"temperature {temperature}, seed {seed}:", repr(answer(temperature, seed)))
