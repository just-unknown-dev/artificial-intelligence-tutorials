# AI23 hands-on: the whole trip for one question, on a small open chat model (Qwen3-0.6B, Apache-2.0), on a laptop CPU.
# The app's chat template, the tokens, the model's shape, the first answer token's probabilities, then the loop
# (prefill once, then one token per pass with a KV cache), greedy, timed, until the model writes its stop token.
# Run:  python full_stack_trace.py      (needs: pip install torch transformers; Qwen3-0.6B, about 1.5 GB)
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
name, version = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
tok = AutoTokenizer.from_pretrained(name, revision=version)
model = AutoModelForCausalLM.from_pretrained(name, revision=version, dtype=torch.float32)
c = model.config

chat = [{"role": "user", "content": "Why is the sky blue?"}]
text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt").input_ids
print("the app's text:", repr(text))
print("tokens:", ids.shape[1], [tok.decode(i) for i in ids[0]])
print("IDs:", ids[0].tolist())
print(f"each ID picks a row of a {c.vocab_size:,} x {c.hidden_size:,} table; {c.num_hidden_layers} blocks;"
      f" {c.num_attention_heads} query heads share {c.num_key_value_heads} key-value heads")

t = time.perf_counter()
with torch.no_grad():
    out = model(ids, use_cache=True)                          # prefill: the whole prompt in one pass
prefill = time.perf_counter() - t
probs = torch.softmax(out.logits[0, -1], dim=-1)              # a score for every row, turned into probabilities
top = torch.topk(probs, 5)
print("first answer token:", [(tok.decode(i), f"{p:.2%}") for p, i in zip(top.values.tolist(), top.indices)])

cache, next_id, answer, times = out.past_key_values, probs.argmax(), [], []
while next_id != tok.eos_token_id and len(answer) != 600:       # until the model's own stop token
    answer.append(next_id.item())
    t = time.perf_counter()
    with torch.no_grad():
        out = model(next_id.view(1, 1), past_key_values=cache, use_cache=True)   # decode: one new token
    times.append(time.perf_counter() - t)
    cache, next_id = out.past_key_values, out.logits[0, -1].argmax()            # greedy: always the top token
print("answer:", repr(tok.decode(answer)))
print(f"prefill: {ids.shape[1]} tokens in {prefill:.2f} s; decode: {len(answer)} tokens,"
      f" {1000 * sorted(times)[len(times) // 2]:.0f} ms each (median), {sum(times):.1f} s in all")
kv = sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)
print(f"KV cache for this conversation: {cache.get_seq_length()} tokens, {kv:,} bytes")
