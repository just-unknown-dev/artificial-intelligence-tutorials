# AI17 hands-on: one question, two models with the same 0.6 billion knobs. One was only pretrained (the base model);
# the other was then post-trained into a chat model (by learning to imitate bigger Qwen3 chat models).
# Run:  python base_vs_chat.py      (needs: pip install torch transformers; downloads about 2.7 GB once)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REVISION = {"Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",   # the exact weights we ran
            "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca"}
question = "Why is the sky blue?"


def generate(name, text, new_tokens=60):
    tok = AutoTokenizer.from_pretrained(name, revision=REVISION[name])
    model = AutoModelForCausalLM.from_pretrained(name, revision=REVISION[name], dtype=torch.float32)
    ids = tok(text, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=new_tokens, do_sample=False)   # greedy: always the top token
    print(f"{model.num_parameters():,} parameters, {len(out[0]) - len(ids[0])} new tokens")
    return tok.decode(out[0, len(ids[0]):], skip_special_tokens=True)


# 1. The base model, after pretraining only: it just continues the text.
print("BASE:", repr(generate("Qwen/Qwen3-0.6B-Base", question)))

# 2. The chat model: the same question, wrapped in the chat format it was fine-tuned on (thinking switched off).
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision=REVISION["Qwen/Qwen3-0.6B"])
chat = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
print("CHAT FORMAT:", repr(chat))
print("CHAT:", repr(generate("Qwen/Qwen3-0.6B", chat)))
