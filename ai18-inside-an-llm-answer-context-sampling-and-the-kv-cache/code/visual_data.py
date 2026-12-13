# AI18 visual data: the real numbers behind the episode's pictures.
# Models (all from the series' local cache, offline; nothing is downloaded):
#   - Qwen3-0.6B (post-trained, Apache-2.0), revision c1899de2..., run in float32 on the CPU, chat template with thinking off;
#   - Qwen3-0.6B-Base (the same network before post-training), revision da87bfb6..., float32 (section 7 only);
#   - GPT-2 small (124M), float32, where a smaller model makes a cleaner measurement (sections 1-6).
# Text for the measurements: this channel's own narration (the owner's text), the script.long.md files of AI01-AI13.
# Made-up text, always labeled on screen: the four "needle" facts of section 12 and the follow-up chat question of section 9.
# Seeds: every sampled run calls torch.manual_seed(seed) right before it, with the seed printed beside it; section 12 picks
# its filler paragraphs with np.random.default_rng(0). Greedy runs use no dice.
# Timings (sections 5, 10) are this laptop's CPU (Intel i7-13700HX, PyTorch float32, 8 threads), measured while other jobs
# shared the machine; they change from run to run (the fastest of several tries is printed, the medians beside it). Everything else reruns exactly.
# Sections: 0 the models and the prompt; 1 the loop (GPT-2, AI01's prompt); 2 temperature (GPT-2); 3 top-k and top-p;
# 4 too cold, too hot (GPT-2); 5 the KV cache on and off, timed (GPT-2); 6 quantization (GPT-2); 7 base vs post-trained;
# 8 the hands-on, step by step (Qwen3-0.6B); 9 the context window, and what a chat costs in tokens; 10 prefill vs decode,
# timed (Qwen3-0.6B); 11 the KV cache's size; 12 lost in the middle, a small probe; 13 why temperature 0 can still change.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy torch transformers)

import os
from pathlib import Path

SERIES = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(SERIES / ".cache" / "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"

import gc
import json
import math
import re
import statistics
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

sys.stdout.reconfigure(encoding="utf-8")                  # the output file is UTF-8 on every OS
hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()
torch.set_num_threads(8)
T_START = time.time()

QWEN, QWEN_REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
BASE, BASE_REV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
QUESTION = "Why is the sky blue? Answer in one sentence."     # the hands-on's question (temperature.py)


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def pct(p, nd=1):
    return round(float(p) * 100, nd)


def section(n, title):
    print(f"\n== {n}. {title} ==", flush=True)


def narration(code):
    """The narrated paragraphs of one earlier episode's script.long.md (no headers, no visual lines)."""
    path = next(SERIES.glob(f"{code}-*/script.long.md"))
    body = path.read_text(encoding="utf-8").split("\n## S", 1)[1]
    paras, cur = [], []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith((">", "#", "---", "**")) or re.match(r"^\d\d · ", s):
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        cur.append(s)
    if cur:
        paras.append(" ".join(cur))
    return [p for p in paras if p != "This is Just Known. From unknown, to known."]


@torch.no_grad()
def loop(model, ids, temperature=0.0, seed=None, max_new=40, stop=(), keep=False):
    """The generation loop by hand, as in temperature.py: score, divide by the temperature, roll the dice, feed back one token.
    Returns the new token IDs and, if keep=True, the scores (logits) at every step."""
    if seed is not None:
        torch.manual_seed(seed)
    x, cache, new, steps = ids, None, [], []
    for _ in range(max_new):
        out = model(x, past_key_values=cache, use_cache=True)
        scores, cache = out.logits[0, -1].float(), out.past_key_values
        if keep:
            steps.append(scores.clone())
        if temperature == 0:
            nid = scores.argmax()
        else:
            nid = torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1)[0]
        if nid.item() in stop:
            new.append(nid.item())
            break
        new.append(nid.item())
        x = nid.view(1, 1)
    return (new, steps) if keep else new


def topk_list(tok, probs, k):
    t = torch.topk(probs, k)
    return [[tok.decode(i), pct(p, 2)] for p, i in zip(t.values, t.indices)]


def nucleus_size(probs, top_p):
    s = torch.sort(probs, descending=True).values
    return int((torch.cumsum(s, 0) < top_p).sum().item()) + 1


# ---------------------------------------------------------------------------------------------------------------------
section(0, "the models and the prompt (read from the real configs and tokenizers)")
print(f"python {sys.version.split()[0]} · torch {torch.__version__} · transformers {transformers.__version__} · CPU threads: {torch.get_num_threads()}")
qcfg = AutoConfig.from_pretrained(QWEN, revision=QWEN_REV)
bcfg = AutoConfig.from_pretrained(BASE, revision=BASE_REV)
gcfg = AutoConfig.from_pretrained("gpt2")
for label, c in (("Qwen3-0.6B", qcfg), ("Qwen3-0.6B-Base", bcfg)):
    print(f"{label}: layers {c.num_hidden_layers} · query heads {c.num_attention_heads} · KV heads {c.num_key_value_heads} · head size {c.head_dim}"
          f" · hidden size {c.hidden_size} · MLP size {c.intermediate_size} · vocabulary rows {c.vocab_size:,} · max_position_embeddings {c.max_position_embeddings:,}"
          f" · tied embeddings {c.tie_word_embeddings} · stored as {getattr(c, 'dtype', None)}")
print(f"  Qwen's model card (published): 'Context Length: 32,768' · 'Number of Attention Heads (GQA): 16 for Q and 8 for KV' · 'Number of Layers: 28'")
print(f"GPT-2 small: layers {gcfg.n_layer} · heads {gcfg.n_head} (each has its own keys and values) · head size {gcfg.n_embd // gcfg.n_head} · hidden size {gcfg.n_embd}"
      f" · vocabulary {gcfg.vocab_size:,} · context {gcfg.n_positions:,}")
qtok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV)
gtok = AutoTokenizer.from_pretrained("gpt2")
print(f"Qwen tokenizer: {len(qtok):,} tokens (the model scores {qcfg.vocab_size:,} rows; the extra rows are unused padding) · stop token {qtok.eos_token!r} = {qtok.eos_token_id}")
chat = [{"role": "user", "content": QUESTION}]
text = qtok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
prompt = qtok(text, return_tensors="pt").input_ids
print("the hands-on's prompt after the chat template (thinking off):", dumps(text))
print(f"its tokens ({prompt.shape[1]}):", dumps([qtok.decode(i) for i in prompt[0]]))
print("their IDs:", dumps(prompt[0].tolist()))
gen_cfg = transformers.GenerationConfig.from_pretrained(QWEN, revision=QWEN_REV)
print("Qwen3-0.6B's generation_config.json (its default sampling settings):", dumps({k: getattr(gen_cfg, k) for k in ("do_sample", "temperature", "top_k", "top_p")}))
print("  Qwen's model card (published), non-thinking mode: 'Temperature=0.7, TopP=0.8, TopK=20, and MinP=0'; thinking mode: 'Temperature=0.6, TopP=0.95, TopK=20'")

# ---------------------------------------------------------------------------------------------------------------------
section(1, "the loop: GPT-2 on AI01's prompt 'The sky looks blue because'")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
print(f"GPT-2 parameters: {gpt2.num_parameters():,}")
sky = gtok("The sky looks blue because", return_tensors="pt").input_ids
print("tokens:", dumps([gtok.decode(i) for i in sky[0]]), "IDs:", dumps(sky[0].tolist()))
with torch.no_grad():
    sky_scores = gpt2(sky).logits[0, -1]
p1 = torch.softmax(sky_scores, -1)
print("next-token probabilities, top 10 (temperature 1, as in AI01):", dumps(topk_list(gtok, p1, 10)))
print(f"  everything else: {pct(1 - torch.topk(p1, 10).values.sum())}% spread over {gcfg.vocab_size - 10:,} other tokens")
g_new, g_steps = loop(gpt2, sky, 0.0, max_new=24, keep=True)
print("greedy, 24 passes (always the top token), the text:", dumps(gtok.decode(g_new)))
print("pass by pass: [pass, chosen token, its probability %, the next two]:")
for i, (nid, sc) in enumerate(zip(g_new, g_steps), 1):
    pr = torch.softmax(sc, -1)
    t3 = topk_list(gtok, pr, 3)
    print(f"  {dumps([i, gtok.decode(nid), pct(pr[nid]), t3[1], t3[2]])}")

# ---------------------------------------------------------------------------------------------------------------------
section(2, "temperature: divide the scores, then softmax (GPT-2, same prompt)")
s4 = torch.tensor([2.0, 1.0, 0.1])
print("AI04's softmax example, scores [2.0, 1.0, 0.1] (spam, promotion, personal), probabilities % at each temperature:",
      dumps({f"T = {T}": [pct(v) for v in torch.softmax(s4 / T, -1)] for T in (0.5, 1.0, 1.5, 2.0)}))
top5 = torch.topk(sky_scores, 5)
print("the top 5 raw scores (logits):", dumps([[gtok.decode(i), round(s.item(), 3)] for s, i in zip(top5.values, top5.indices)]))
gap = (top5.values[0] - top5.values[1]).item()
print(f"gap between ' of' and ' the': {gap:.3f}; probability ratio = e^(gap / T)")
for T in (0.5, 1.0, 1.5):
    pT = torch.softmax(sky_scores / T, -1)
    print(f"T = {T}: scores / {T} -> top 5 scores {dumps([round(s.item() / T, 3) for s in top5.values])}")
    print(f"  top 10 probabilities %: {dumps(topk_list(gtok, pT, 10))}")
    print(f"  ' of' / ' the' = {(pT[top5.indices[0]] / pT[top5.indices[1]]).item():.2f} (e^({gap:.3f} / {T}) = {math.exp(gap / T):.2f}) · everything outside the top 10: {pct(1 - torch.topk(pT, 10).values.sum())}%"
          f" · outside the top 100: {pct(1 - torch.topk(pT, 100).values.sum())}% · tokens needed to cover 90%: {nucleus_size(pT, 0.9):,}")
print("T -> 0: all the probability goes to the top token (' of'): that is greedy decoding; the code uses argmax instead of dividing by 0")

# ---------------------------------------------------------------------------------------------------------------------
section(3, "top-k and top-p (nucleus) on the same distribution (GPT-2, temperature 1)")
k5 = torch.topk(p1, 5)
print("top-k = 5 keeps:", dumps([[gtok.decode(i), pct(p), pct(p / k5.values.sum())] for p, i in zip(k5.values, k5.indices)]), "([token, before %, after renormalizing %])")
print(f"  the 5 kept add up to {pct(k5.values.sum())}% before renormalizing")
for tp in (0.9, 0.5):
    n = nucleus_size(p1, tp)
    s = torch.sort(p1, descending=True)
    print(f"top-p = {tp} keeps the smallest set of top tokens reaching {tp:.0%}: {n:,} tokens (they add up to {pct(s.values[:n].sum())}%; the last one kept: {gtok.decode(s.indices[n - 1])!r} at {pct(s.values[n - 1], 3)}%)")
print("top-p = 0.9, how many tokens it keeps at each pass of the greedy run in section 1 (the nucleus adapts):")
print("  ", dumps([[gtok.decode(nid), nucleus_size(torch.softmax(sc, -1), 0.9)] for nid, sc in zip(g_new, g_steps)]))
print("top-k = 5 at the same passes always keeps 5")

# ---------------------------------------------------------------------------------------------------------------------
section(4, "too cold, too hot: GPT-2 continues 'The sky looks blue because' for 30 tokens")
print("T = 0 (greedy):", dumps(gtok.decode(loop(gpt2, sky, 0.0, max_new=30))))
for T in (0.7, 1.5):
    for seed in (1, 2, 3):
        print(f"T = {T}, seed {seed}:", dumps(gtok.decode(loop(gpt2, sky, T, seed=seed, max_new=30))))

# ---------------------------------------------------------------------------------------------------------------------
section(5, "the KV cache on and off (GPT-2, greedy): same tokens, then the time for one new token as the text grows")


@torch.no_grad()
def greedy_ids(model, ids, n, use_cache):
    seq, x, cache = ids, ids, None
    for _ in range(n):
        if use_cache:
            out = model(x, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        else:
            out = model(seq, use_cache=False)           # no memory: the whole text goes through again
        nid = out.logits[0, -1].argmax().view(1, 1)
        seq, x = torch.cat([seq, nid], dim=1), nid
    return seq[0, ids.shape[1]:].tolist()


print(f"60 greedy tokens after 'The sky looks blue because', with and without the cache, identical: {greedy_ids(gpt2, sky, 60, True) == greedy_ids(gpt2, sky, 60, False)}")
kv_pool = gtok(" ".join(narration("ai02")), return_tensors="pt").input_ids
print("time for the next token when the text is already L tokens long (AI02's narration; fastest of 5 tries, milliseconds):")
print("  [L, with the cache (one new token reads the cached keys and values), without (all L tokens go through again), ratio]:")
for L in (16, 128, 256, 512, 1000):
    with torch.no_grad():
        cache = gpt2(kv_pool[:, :L - 1], use_cache=True).past_key_values
        tw, tn = [], []
        for _ in range(5):
            t = time.perf_counter()
            gpt2(kv_pool[:, L - 1:L], past_key_values=cache, use_cache=True)
            tw.append(time.perf_counter() - t)
            cache.crop(-1)                                   # forget the new token, so every try starts from L - 1
            assert cache.get_seq_length() == L - 1
            t = time.perf_counter()
            gpt2(kv_pool[:, :L], use_cache=False)
            tn.append(time.perf_counter() - t)
    print(f"  {dumps([L, round(min(tw) * 1000, 1), round(min(tn) * 1000, 1), round(min(tn) / min(tw), 1)])}")

# ---------------------------------------------------------------------------------------------------------------------
section(6, "quantization: GPT-2's weights in fewer bits (round trip, then measure)")
fixed = " ".join(narration("ai02"))
fixed_ids = gtok(fixed, return_tensors="pt").input_ids[:, :1024]
print(f"fixed text: the first {fixed_ids.shape[1]:,} GPT-2 tokens of AI02's narration; starts {dumps(gtok.decode(fixed_ids[0, :12]))}")


@torch.no_grad()
def surprise(model):
    out = model(fixed_ids, labels=fixed_ids)
    return out.loss.item()


params = dict(gpt2.named_parameters())                   # the output layer shares the token-embedding matrix, counted once
orig = {k: v.detach().clone() for k, v in params.items()}
mats = [k for k, v in orig.items() if v.ndim == 2]       # every weight matrix (embeddings, attention, MLP); biases and norms stay float32
n_mat = sum(orig[k].numel() for k in mats)
n_all = sum(v.numel() for v in orig.values())
n_rest = n_all - n_mat
print(f"parameters: {n_all:,} · in weight matrices ({len(mats)}): {n_mat:,} ({pct(n_mat / n_all)}%) · biases and norms: {n_rest:,}")


def rows_of(k, w):
    """GPT-2's Conv1D stores (inputs, outputs): transpose so each row is one output's weights. Embeddings: one row per token."""
    return w.t() if ("attn" in k or "mlp" in k) else w


def round_trip(w, bits, group=None):
    qmax = 2 ** (bits - 1) - 1                           # int8: -127..127 · int4: -7..7
    r = w.reshape(w.shape[0], -1, group) if group else w.unsqueeze(1)
    scale = (r.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12)
    q = torch.round(r / scale).clamp(-qmax, qmax)
    return (q * scale).reshape(w.shape), scale.numel()


def restore():
    with torch.no_grad():
        for k, v in orig.items():
            params[k].copy_(v)


base_loss = surprise(gpt2)
results = [["float32", 4.0 * n_all, 0.0, base_loss]]
with torch.no_grad():
    for k in mats:                                        # bfloat16: round every weight to bfloat16 and back
        params[k].copy_(orig[k].to(torch.bfloat16).float())
err = max((params[k].detach() - orig[k]).abs().max().item() for k in mats)
results.append(["bfloat16", 2.0 * n_all, err, surprise(gpt2)])
for label, bits, group in (("int8, one scale per row", 8, None), ("int4, one scale per 32 weights", 4, 32)):
    restore()
    n_scales, err = 0, 0.0
    with torch.no_grad():
        for k in mats:
            w = rows_of(k, orig[k])
            dq, ns = round_trip(w, bits, group)
            n_scales += ns
            err = max(err, (dq - w).abs().max().item())
            params[k].copy_(rows_of(k, dq))
    size = n_mat * bits / 8 + n_scales * 2 + n_rest * 4   # scales stored as 16-bit numbers; biases and norms float32
    results.append([label, size, err, surprise(gpt2)])
restore()
assert surprise(gpt2) == base_loss
print("[weights, size in MB (million bytes), largest change to any weight, average surprise on the fixed text (nats per token), perplexity]:")
for label, size, err, loss in results:
    print(f"  {dumps([label, round(size / 1e6, 1), float(f'{err:.3g}'), round(loss, 4), round(math.exp(loss), 2)])}")
w_abs = max(orig[k].abs().max().item() for k in mats)
w_med = torch.cat([orig[k].abs().flatten() for k in mats]).median().item()
print(f"for scale: the largest weight in GPT-2's matrices is {w_abs:.3f} in size; a typical one (median size): {w_med:.4f}; the largest is {w_abs / w_med:.0f} times the typical size")
del orig
gc.collect()

# ---------------------------------------------------------------------------------------------------------------------
section(7, "base vs post-trained (AI17): the same question, no chat template, greedy, to Qwen3-0.6B-Base")
base = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, dtype=torch.float32).eval()
raw = qtok(QUESTION, return_tensors="pt").input_ids
b_new = loop(base, raw, 0.0, max_new=40, stop=(bcfg.eos_token_id,))
print(f"Qwen3-0.6B-Base, prompt {dumps(QUESTION)} as plain text, 40 tokens max:", dumps(qtok.decode(b_new)))
b2 = loop(base, prompt, 0.0, max_new=40, stop=(bcfg.eos_token_id, qtok.eos_token_id))
print("Qwen3-0.6B-Base, the same chat-template prompt as the hands-on:", dumps(qtok.decode(b2)))
del base
gc.collect()

# ---------------------------------------------------------------------------------------------------------------------
section(8, "the hands-on, step by step (Qwen3-0.6B, float32, chat template, thinking off)")
qwen = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REV, dtype=torch.float32).eval()
n_q = qwen.num_parameters()
n_q_emb = qwen.get_input_embeddings().weight.numel()
print(f"Qwen3-0.6B parameters: {n_q:,} (embedding table {n_q_emb:,}, shared with the output layer; the rest {n_q - n_q_emb:,})")
print(f"its weights: float32 {n_q * 4 / 1e9:.2f} GB · bfloat16 {n_q * 2 / 1e9:.2f} GB · int8 about {n_q / 1e9:.2f} GB · int4 about {n_q / 2e9:.2f} GB (arithmetic: parameters x bytes, scales not counted)")
STOP = (qtok.eos_token_id,)
runs = [(0, 0)] + [(T, s) for T in (0.7, 1.5) for s in (1, 2, 3)]
for T, seed in runs:
    new = loop(qwen, prompt, T, seed=seed, max_new=40, stop=STOP)
    ended = new[-1] == qtok.eos_token_id
    body = new[:-1] if ended else new
    label = "T = 0 (greedy)" if T == 0 else f"T = {T}, seed {seed}"
    print(f"{label}: {dumps(qtok.decode(body))} ({len(body)} tokens{', then the stop token' if ended else ', no stop token within 40'})")
    print(f"  tokens: {dumps([qtok.decode(i) for i in body])}")
greedy_new, greedy_steps = loop(qwen, prompt, 0.0, max_new=40, stop=STOP, keep=True)
print("the greedy answer pass by pass: [pass, chosen token, its probability % at T = 1, the runner-up and its %]:")
for i, (nid, sc) in enumerate(zip(greedy_new, greedy_steps), 1):
    pr = torch.softmax(sc, -1)
    t2 = topk_list(qtok, pr, 2)
    print(f"  {dumps([i, qtok.decode(nid), pct(pr[nid], 2), t2[1]])}")
first = greedy_steps[0]
for T in (0.7, 1.0, 1.5):
    pT = torch.softmax(first / T, -1)
    print(f"first answer token, T = {T}: top 5 {dumps(topk_list(qtok, pT, 5))} · outside the top 20: {pct(1 - torch.topk(pT, 20).values.sum(), 3)}%")
print("along the greedy answer, the chance at each pass of rolling a token outside the top 20, and the expected number of such rolls over the whole answer:")
for T in (0.7, 1.5):
    out20 = [1 - torch.topk(torch.softmax(sc / T, -1), 20).values.sum().item() for sc in greedy_steps]
    print(f"  T = {T}: per pass % {dumps([round(v * 100, 3) + 0.0 for v in out20])} · expected over {len(out20)} passes: {sum(out20):.3f}")
print("top-p = 0.9 at each pass of the greedy answer keeps:", dumps([nucleus_size(torch.softmax(sc, -1), 0.9) for sc in greedy_steps]), "tokens")
story = qtok(qtok.apply_chat_template([{"role": "user", "content": "Write a short story about a lighthouse keeper."}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False), return_tensors="pt").input_ids
print("a longer, open-ended request: 'Write a short story about a lighthouse keeper.' (first 50 tokens of the answer)")
for T, seed in ((0, 0), (0.7, 1), (1.5, 1)):
    label = "T = 0 (greedy)" if T == 0 else f"T = {T}, seed {seed}"
    print(f"  {label}: {dumps(qtok.decode(loop(qwen, story, T, seed=seed, max_new=50, stop=STOP)))}")

# ---------------------------------------------------------------------------------------------------------------------
section(9, "the context window, and what a chat costs in tokens")
print(f"Qwen3-0.6B: 'Context Length: 32,768' (model card); GPT-2: {gcfg.n_positions:,} positions. The window holds the input and the answer together.")
answer1 = qtok.decode(greedy_new[:-1])
print(f"the hands-on: {prompt.shape[1]} input tokens + {len(greedy_new) - 1} answer tokens + 1 stop token = {prompt.shape[1] + len(greedy_new)} of 32,768")
follow = "Then why are sunsets red? Answer in one sentence."   # made-up follow-up question
chat2 = chat + [{"role": "assistant", "content": answer1}, {"role": "user", "content": follow}]
p2 = qtok(qtok.apply_chat_template(chat2, tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors="pt").input_ids
a2 = loop(qwen, p2, 0.0, max_new=40, stop=STOP)
print(f"turn 2 (made-up follow-up {dumps(follow)}): the app sends the whole chat again: {p2.shape[1]} input tokens; greedy answer {dumps(qtok.decode(a2[:-1] if a2[-1] in STOP else a2))} ({len(a2)} tokens with the stop token)")
print(f"  input tokens per turn: turn 1 {prompt.shape[1]}, turn 2 {p2.shape[1]}; output tokens: turn 1 {len(greedy_new)}, turn 2 {len(a2)}; input tokens across both turns: {prompt.shape[1] + p2.shape[1]}")
print("this series' scripts so far, in Qwen3 tokens ([episode, narration only, running total, whole script.long.md file with its visual notes, running total; GPT-2 tokens of the narration]):")
t_n, t_f, rows = 0, 0, []
for e in range(1, 14):
    code = f"ai{e:02d}"
    txt = " ".join(narration(code))
    full = next(SERIES.glob(f"{code}-*/script.long.md")).read_text(encoding="utf-8")
    n_n, n_f, n_g = len(qtok(txt).input_ids), len(qtok(full).input_ids), len(gtok(txt).input_ids)
    t_n, t_f = t_n + n_n, t_f + n_f
    rows.append([code.upper(), n_n, t_n, n_f, t_f, n_g])
    print(f"  {dumps(rows[-1])}")
print(f"all 13 narrations: {t_n:,} tokens, which fits 32,768 and leaves {32768 - t_n:,} for the answer · GPT-2's 1,024 is smaller than any one episode's narration")
over = next((r[0] for r in rows if r[4] > 32768), None)
print(f"all 13 whole script files: {t_f:,} tokens ({t_f / 32768:.1f} windows); the running total passes 32,768 at {over}")
keep, tot = [], 0
for r in reversed(rows):
    if tot + r[3] > 32768:
        break
    keep.insert(0, r[0])
    tot += r[3]
print(f"if an app keeps only the newest whole script files that fit 32,768 tokens: {dumps(keep)} ({tot:,} tokens); dropped from the front: {dumps([r[0] for r in rows if r[0] not in keep])}")

# ---------------------------------------------------------------------------------------------------------------------
section(10, "prefill vs decode, timed (Qwen3-0.6B, float32, this laptop's CPU, 8 threads, shared with other jobs)")
pool = qtok(" ".join(narration("ai01") + narration("ai02")), return_tensors="pt").input_ids
print(f"prompts: the first n tokens of AI01-AI02's narration (pool {pool.shape[1]:,} tokens)")
print("[prompt tokens, prefill seconds (time to first token, fastest of 3), prefill tokens per second, decode ms per new token (fastest of 16),"
      " decode tokens per second, (medians: prefill s, decode ms)]:")
with torch.no_grad():
    qwen(pool[:, :8])                                     # warm-up
for n in (16, 64, 256, 1024, 2048):
    ids = pool[:, :n]
    tp = []
    for _ in range(3):
        t = time.perf_counter()
        with torch.no_grad():
            out = qwen(ids, use_cache=True)
        tp.append(time.perf_counter() - t)
    cache, x, td = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True), []
    for _ in range(16):
        t = time.perf_counter()
        with torch.no_grad():
            out = qwen(x, past_key_values=cache, use_cache=True)
        td.append(time.perf_counter() - t)
        cache, x = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    pf, dc = min(tp), min(td)
    print(f"  {dumps([n, round(pf, 3), round(n / pf), round(dc * 1000, 1), round(1 / dc, 1), [round(statistics.median(tp), 3), round(statistics.median(td) * 1000, 1)]])}")
    if n == 16:
        dc16 = dc
print(f"each decode pass reads all {n_q * 4 / 1e9:.2f} GB of float32 weights to make one token: at {dc16 * 1000:.1f} ms per token that is {n_q * 4 / dc16 / 1e9:.0f} GB of weights read per second (arithmetic)")

# ---------------------------------------------------------------------------------------------------------------------
section(11, "the KV cache's size: formula vs the real tensors")
with torch.no_grad():
    out = qwen(prompt, use_cache=True)
cache = out.past_key_values
L0 = cache.layers[0]
measured = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
print(f"after reading the hands-on's {prompt.shape[1]}-token prompt: {len(cache.layers)} layers; each layer keeps keys {list(L0.keys.shape)} and values {list(L0.values.shape)}"
      " ([batch, KV heads, tokens, head size]), "
      f"{L0.keys.dtype}")
L, H, D = qcfg.num_hidden_layers, qcfg.num_key_value_heads, qcfg.head_dim
formula = 2 * L * H * D * 4 * prompt.shape[1]
print(f"measured: {measured:,} bytes · formula 2 x {L} layers x {H} KV heads x {D} x 4 bytes x {prompt.shape[1]} tokens = {formula:,} · equal: {measured == formula}")
per_tok_bf16 = 2 * L * H * D * 2
ctx = 32768
print(f"per token: float32 {2 * L * H * D * 4:,} bytes · bfloat16 {per_tok_bf16:,} bytes ({per_tok_bf16 / 1024:.0f} KiB)")
print(f"a full 32,768-token window, bfloat16: {per_tok_bf16 * ctx:,} bytes = {per_tok_bf16 * ctx / 1e9:.2f} GB ({per_tok_bf16 * ctx / 2**30:.2f} GiB) · the model's own weights in bfloat16: {n_q * 2 / 1e9:.2f} GB")
no_gqa = 2 * L * qcfg.num_attention_heads * D * 2
print(f"without grouped-query attention (16 KV heads, one per query head): {no_gqa:,} bytes per token, {no_gqa * ctx / 1e9:.2f} GB for the full window")
g_tok = 2 * gcfg.n_layer * gcfg.n_head * (gcfg.n_embd // gcfg.n_head) * 4
print(f"GPT-2, float32: {g_tok:,} bytes per token; its full 1,024-token window: {g_tok * 1024 / 1e6:.1f} MB; its weights: {gpt2.num_parameters() * 4 / 1e6:.1f} MB")
print("growth with the conversation (bfloat16, Qwen3-0.6B): [tokens, MB]:", dumps([[n, round(per_tok_bf16 * n / 1e6, 1)] for n in (100, 1000, 4096, 8192, 16384, 32768)]))

# ---------------------------------------------------------------------------------------------------------------------
section(12, "lost in the middle, a small probe (Qwen3-0.6B, greedy, thinking off)")
pool_p = [p for e in range(2, 14) for p in narration(f"ai{e:02d}") if 40 <= len(p.split()) <= 90]
rng = np.random.default_rng(0)
filler = [pool_p[i] for i in rng.choice(len(pool_p), 20, replace=False)]
needles = [  # made-up facts and questions
    ("Note: the lighthouse keeper's cat is named Biscuit.", "What is the lighthouse keeper's cat named?", "biscuit"),
    ("Note: the train to Lindholm leaves from platform 14.", "Which platform does the train to Lindholm leave from?", "14"),
    ("Note: Mira's favorite fruit is the persimmon.", "What is Mira's favorite fruit?", "persimmon"),
    ("Note: the bakery on Elm Street opens at 6:45 in the morning.", "What time does the bakery on Elm Street open?", "6:45"),
]
positions = {"start (before paragraph 1)": 0, "middle (after paragraph 10)": 10, "end (after paragraph 20)": 20}
print(f"filler: 20 paragraphs of AI02-AI13's narration (40-90 words each, picked with default_rng(0) from {len(pool_p)}); one made-up fact inserted; 4 facts x 3 positions")
hits = {}
for pname, pos in positions.items():
    hits[pname] = 0
    for fact, q, want in needles:
        paras = filler[:pos] + [fact] + filler[pos:]
        msg = "Read the notes below, then answer the question.\n\n" + "\n\n".join(paras) + f"\n\nQuestion: {q} Answer in a few words."
        ids = qtok(qtok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors="pt").input_ids
        ans = qtok.decode([i for i in loop(qwen, ids, 0.0, max_new=16, stop=STOP) if i not in STOP])
        ok = want in ans.lower()
        hits[pname] += ok
        print(f"  {pname}, {ids.shape[1]:,} tokens, Q {dumps(q)}: {dumps(ans)} -> {'found' if ok else 'missed'}")
print("hits per position:", dumps({k: f"{v} of {len(needles)}" for k, v in hits.items()}))

# ---------------------------------------------------------------------------------------------------------------------
section(13, "why temperature 0 can still change: batching and number formats (Qwen3-0.6B, greedy)")
others = ["Give me three tips for learning to cook, with a short reason for each.", "What is a prime number?"]
texts = [text] + [qtok.apply_chat_template([{"role": "user", "content": o}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for o in others]
qtok.padding_side = "right"                               # padding after our prompt: its tokens keep the same positions
rbatch = qtok(texts, return_tensors="pt", padding=True)
assert torch.equal(rbatch.input_ids[0, :prompt.shape[1]], prompt[0])
with torch.no_grad():
    alone = qwen(prompt).logits[0, -1]
    together = qwen(**rbatch).logits[0, prompt.shape[1] - 1]
diff = (alone - together).abs()
pa, pt = torch.softmax(alone, -1), torch.softmax(together, -1)
print(f"the hands-on prompt alone vs the same prompt in a batch of 3 (same tokens, same positions; the batch padded to {rbatch.input_ids.shape[1]} tokens):"
      f" largest difference among its {alone.numel():,} first-step scores: {diff.max().item():.3g}; scores bit-for-bit identical: {torch.equal(alone, together)};"
      f" top token's probability {pct(pa.max(), 6)}% vs {pct(pt.max(), 6)}%; same top token: {alone.argmax().item() == together.argmax().item()}")
qtok.padding_side = "left"                                # generate() continues every row from its end, so pad on the left
batch = qtok(texts, return_tensors="pt", padding=True)
g_alone = qwen.generate(prompt, max_new_tokens=40, do_sample=False, pad_token_id=qtok.pad_token_id)[0, prompt.shape[1]:]
g_batch = qwen.generate(**batch, max_new_tokens=40, do_sample=False, pad_token_id=qtok.pad_token_id)[0, batch.input_ids.shape[1]:]
print("greedy answer alone:   ", dumps(qtok.decode(g_alone, skip_special_tokens=True)))
print("greedy answer in batch:", dumps(qtok.decode(g_batch, skip_special_tokens=True)))
qwen = qwen.to(torch.bfloat16)
bf = loop(qwen, prompt, 0.0, max_new=40, stop=STOP)
bf_text = qtok.decode([i for i in bf if i not in STOP])
print("greedy answer, weights and math in bfloat16 instead of float32:", dumps(bf_text))
f32 = [i for i in greedy_new if i not in STOP]
bfl = [i for i in bf if i not in STOP]
same = 0
while same < min(len(f32), len(bfl)) and f32[same] == bfl[same]:
    same += 1
print(f"  identical to the float32 greedy answer: {bfl == f32}; the first {same} tokens match")

print(f"\n(run time: {time.time() - T_START:.0f} s)")
