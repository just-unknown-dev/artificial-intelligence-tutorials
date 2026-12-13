# AI23: every other number the finale's pictures need, for the same question, 'Why is the sky blue?', on Qwen3-0.6B,
# plus checks against the earlier episodes' saved outputs (AI01, AI14, AI17, AI18) and AI01's GPT-2 numbers re-run.
# Run:  python -I -X utf8 visual_data.py > visual_data.txt
# Models (from the series' local cache, offline; nothing is downloaded): Qwen/Qwen3-0.6B pinned to c1899de289 (float32
# on the CPU, 8 threads, thinking off, greedy: no dice anywhere except AI01's two seeded GPT-2 samples) and gpt2.
# Sections:
#  0 setup: the model's shape from its config and its weights; where the parameters are; GPT-2 small for comparison
#  1 the app's text: the chat template, its 18 tokens and IDs; the question's tokens in Qwen3 and in GPT-2
#  2 embeddings: rows of the table for the question's tokens; nearest rows to ' sky' and ' blue'; positions (rotary)
#  3 the stack: block 0's parts and shapes; the last prompt token's vector read out after every block
#  4 the first answer token: top 10 at temperature 1; at 0.7; what top-k 20 and top-p 0.8 keep
#  5 the greedy answer pass by pass (token, probability, runner-up), and the match with the hands-on and AI17
#  6 prefill and decode, timed (this laptop's CPU, shared with other jobs: timings vary from run to run)
#  7 the KV cache for this conversation: measured vs formula, per token, in 16-bit numbers
#  8 checks against earlier episodes: AI14's tokens, AI17's chat format and answer, AI18's one-sentence answer
#  9 AI01's GPT-2 numbers re-run: next_token.py's output and two visual lines, line by line vs AI01's saved files
import ast, os, sys, time, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERIES = HERE.parent.parent
os.environ.setdefault("HF_HOME", str(SERIES / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
T0 = time.perf_counter()
QWEN, REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
AI01 = SERIES / "ai01-what-happens-when-you-ask-chatgpt" / "code"
AI14 = SERIES / "ai14-words-as-numbers-tokens-and-embeddings" / "code"
AI17 = SERIES / "ai17-how-llms-are-trained-pretraining-fine-tuning-and-rlhf" / "code"
AI18 = SERIES / "ai18-inside-an-llm-answer-context-sampling-and-the-kv-cache" / "code"


def section(n, title):
    print(f"\n== {n}. {title} ==")


def r(x, d=4):
    return round(float(x), d)


tok = AutoTokenizer.from_pretrained(QWEN, revision=REV)
model = AutoModelForCausalLM.from_pretrained(QWEN, revision=REV, dtype=torch.float32).eval()
c = model.config

# ---------------------------------------------------------------------------------------------------------------
section(0, "setup: Qwen3-0.6B, read from its config and its weights")
print(f"python {sys.version.split()[0]} · torch {torch.__version__} · transformers {transformers.__version__} · CPU threads: {torch.get_num_threads()}")
print(f"Qwen3-0.6B @ {REV[:10]}: blocks (layers) {c.num_hidden_layers} · numbers per token (hidden size) {c.hidden_size} · query heads {c.num_attention_heads} · key-value heads {c.num_key_value_heads} · numbers per head {c.head_dim} · MLP size {c.intermediate_size} · activation {c.hidden_act} · vocabulary rows {c.vocab_size:,} · tied input/output table {c.tie_word_embeddings} · rope_theta {c.rope_parameters["rope_theta"]:,} · stored as {transformers.AutoConfig.from_pretrained(QWEN, revision=REV).dtype} (loaded here as {model.dtype})")
print(f"tokenizer: {len(tok):,} tokens (the table has {c.vocab_size:,} rows; the extra rows are unused padding) · stop token {tok.eos_token!r} = {tok.eos_token_id}")
total = sum(p.numel() for p in model.parameters())
groups = {"token table (also the output layer)": 0, "attention": 0, "MLP": 0, "norms": 0}
for n, p in model.named_parameters():
    if "embed_tokens" in n:
        groups["token table (also the output layer)"] += p.numel()
    elif ".self_attn." in n and "norm" not in n:
        groups["attention"] += p.numel()
    elif ".mlp." in n:
        groups["MLP"] += p.numel()
    else:
        groups["norms"] += p.numel()
print(f"parameters: {total:,} · " + " · ".join(f"{k} {v:,} ({100 * v / total:.1f}%)" for k, v in groups.items()))
print("a position table in the weights:", [n for n, _ in model.named_parameters() if "position" in n or "wpe" in n] or "none (positions are rotations of the queries and keys: rotary)")
print("GPT-2 small (AI01, AI16): 124,439,808 parameters · 12 blocks · 768 numbers per token · 12 heads, each with its own keys and values · vocabulary 50,257 · context 1,024 (from AI16's visual_data.txt §0)")

# ---------------------------------------------------------------------------------------------------------------
section(1, "the app's text: the chat template (thinking off), its tokens and IDs")
question = "Why is the sky blue?"
text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt").input_ids
toks = [tok.decode(i) for i in ids[0]]
print("text:", json.dumps(text))
print(f"tokens ({ids.shape[1]}):", json.dumps(toks, ensure_ascii=False))
print("IDs:", ids[0].tolist())
special = {t: tok.convert_tokens_to_ids(t) for t in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]}
print("special tokens:", json.dumps(special), "· tokens that are special:", sum(1 for i in ids[0].tolist() if i in special.values()), "of", ids.shape[1])
q_ids = tok(question).input_ids
print("the question alone in Qwen3:", json.dumps([[tok.decode(i), i] for i in q_ids], ensure_ascii=False))
print("the question in GPT-2 (AI01, AI14): [[\"Why\", 5195], [\" is\", 318], [\" the\", 262], [\" sky\", 6766], [\" blue\", 4171], [\"?\", 30]] (re-run in section 9)")
print("everything around the question:", ids.shape[1] - len(q_ids), "tokens")

# ---------------------------------------------------------------------------------------------------------------
section(2, "embeddings: each ID picks one row of the table")
table = model.model.embed_tokens.weight.detach()
print(f"table: {list(table.shape)} = {table.numel():,} numbers; the same table scores the next token at the top (tied: {model.lm_head.weight.data_ptr() == table.data_ptr()})")
for i in q_ids:
    row = table[i]
    print(f"  row {i} ({tok.decode(i)!r}): first 6 of {c.hidden_size}: {[r(x, 3) for x in row[:6].tolist()]} · length {r(row.norm(), 3)}")
norms = table.norm(dim=1)
real = len(tok)
for word in [" sky", " blue"]:
    i = tok(word).input_ids[0]
    cos = (table[:real] @ table[i]) / (norms[:real] * norms[i])
    cos[i] = -2
    best = torch.topk(cos, 8)
    print(f"  nearest rows to {word!r} (cosine, its own row left out):", json.dumps([[tok.decode(j), r(s, 3)] for s, j in zip(best.values, best.indices)], ensure_ascii=False))
i_sky, i_blue = tok(" sky").input_ids[0], tok(" blue").input_ids[0]
print(f"  cosine(' sky', ' blue'): {r((table[i_sky] @ table[i_blue]) / (norms[i_sky] * norms[i_blue]), 3)}")
print(f"positions: no table; every query and key is rotated by an angle that grows with its position (rope_theta {c.rope_parameters["rope_theta"]:,}); GPT-2 instead learned a 1,024 x 768 position table (AI16 §7)")

# ---------------------------------------------------------------------------------------------------------------
section(3, "the stack: 28 blocks; the last prompt token's vector, read out after every block")
b0 = model.model.layers[0]
print("block 0's parts (name, shape):", json.dumps([[n, list(p.shape)] for n, p in b0.named_parameters()]))
print(f"each block: attention {sum(p.numel() for n, p in b0.named_parameters() if 'self_attn' in n and 'norm' not in n):,} numbers · MLP {sum(p.numel() for n, p in b0.named_parameters() if 'mlp' in n):,} · norms {sum(p.numel() for n, p in b0.named_parameters() if 'norm' in n):,}")
print(f"  queries: {c.num_attention_heads} heads x {c.head_dim} = {c.num_attention_heads * c.head_dim} numbers · keys and values: {c.num_key_value_heads} heads x {c.head_dim} = {c.num_key_value_heads * c.head_dim} each (two query heads share one key-value head: grouped-query attention)")
captured = {}
hooks = [layer.register_forward_hook(lambda m, a, out, k=k: captured.__setitem__(k, (out[0] if isinstance(out, tuple) else out).detach()))
         for k, layer in enumerate(model.model.layers)]
with torch.no_grad():
    full = model(ids, use_cache=False)
    emb = model.model.embed_tokens(ids)
for h in hooks:
    h.remove()
real_probs = torch.softmax(full.logits[0, -1], dim=-1)
print(f"position read: the last prompt token, {toks[-1]!r} (number {ids.shape[1]}): what comes next is the first answer token")
print("[after block (0 = the embedding, before any block), the top next token if we stopped here and scored the vector, its probability %, the vector's length]:")
lens = []
with torch.no_grad():
    for k in range(c.num_hidden_layers + 1):
        h = emb[0, -1] if k == 0 else captured[k - 1][0, -1]
        p = torch.softmax(model.lm_head(model.model.norm(h)), dim=-1)
        top = p.argmax().item()
        lens.append([k, tok.decode(top), r(100 * p[top], 2), r(h.norm(), 1)])
        print("  " + json.dumps(lens[-1], ensure_ascii=False))
    last = torch.softmax(model.lm_head(model.model.norm(captured[c.num_hidden_layers - 1][0, -1])), dim=-1)
print(f"check: the read-out after block {c.num_hidden_layers} equals the model's real output: largest difference {float((last - real_probs).abs().max()):.2e}")
first_the = next(k for k, t, _, _ in lens if t == "The")
print(f"'The' is first the top token after block {first_the}, and stays the top token from block {next(k for k in range(len(lens)) if all(t == 'The' for _, t, _, _ in lens[k:]))} on")

# ---------------------------------------------------------------------------------------------------------------
section(4, "the first answer token: one score per row, softmax, then the pick")
scores = full.logits[0, -1]
print(f"scores: {scores.shape[0]:,} (one per row of the table) · the top score {r(scores.max(), 3)} · softmax turns them into probabilities that add up to {r(real_probs.sum(), 4)}")
top10 = torch.topk(real_probs, 10)
print("temperature 1, top 10 [token, %]:", json.dumps([[tok.decode(i), r(100 * p, 3)] for p, i in zip(top10.values, top10.indices)], ensure_ascii=False))
print(f"  everything else: {r(100 * (1 - top10.values.sum()), 3)}% spread over {scores.shape[0] - 10:,} other rows")
for T in (0.7, 1.5):
    pT = torch.softmax(scores / T, dim=-1)
    t5 = torch.topk(pT, 5)
    print(f"temperature {T}, top 5 [token, %]:", json.dumps([[tok.decode(i), r(100 * p, 3)] for p, i in zip(t5.values, t5.indices)], ensure_ascii=False))
p7 = torch.softmax(scores / 0.7, dim=-1)
srt = torch.sort(p7, descending=True).values
print(f"Qwen's suggested non-thinking settings (temperature 0.7, top-k 20, top-p 0.8): top-k 20 keeps {r(100 * srt[:20].sum(), 3)}% of the chances; top-p 0.8 keeps {int((srt.cumsum(0) - srt).lt(0.8).sum())} token(s)")
print(f"temperature 0 (greedy): always {tok.decode(real_probs.argmax())!r}")

# ---------------------------------------------------------------------------------------------------------------
section(5, "the greedy answer, pass by pass (prefill once, then one token per pass with the KV cache)")
def greedy(prompt_ids, cap=600, record=False):
    with torch.no_grad():
        t = time.perf_counter()
        out = model(prompt_ids, use_cache=True)
        pre = time.perf_counter() - t
        cache, steps, ms = out.past_key_values, [], []
        p = torch.softmax(out.logits[0, -1], dim=-1)
        nxt = p.argmax()
        while nxt.item() != tok.eos_token_id and len(steps) != cap:
            two = torch.topk(p, 2)
            steps.append([nxt.item(), r(100 * two.values[0], 2), two.indices[1].item(), r(100 * two.values[1], 2)])
            t = time.perf_counter()
            out = model(nxt.view(1, 1), past_key_values=cache, use_cache=True)
            ms.append(1000 * (time.perf_counter() - t))
            cache = out.past_key_values
            p = torch.softmax(out.logits[0, -1], dim=-1)
            nxt = p.argmax()
        stop_p = r(100 * p[tok.eos_token_id], 2)
    return steps, pre, ms, cache, stop_p

steps, pre, ms, cache, stop_p = greedy(ids)
answer_ids = [s[0] for s in steps]
answer = tok.decode(answer_ids)
print(f"answer: {len(answer_ids)} tokens, then the stop token {tok.eos_token!r} (its probability at that pass: {stop_p}%)")
print("text:", json.dumps(answer, ensure_ascii=False))
print("[pass, token, its probability %, runner-up, its %] (pass 1 is the first answer token, made by the prefill pass):")
for k, (i, p, j, q) in enumerate(steps, 1):
    print("  " + json.dumps([k, tok.decode(i), p, tok.decode(j), q], ensure_ascii=False))
close = [[k, tok.decode(i), p, tok.decode(j), q] for k, (i, p, j, q) in enumerate(steps, 1) if p - q < 20]
print(f"passes where the top token led the runner-up by under 20 points: {len(close)}:", json.dumps(close, ensure_ascii=False))
print(f"passes at 99% or more: {sum(1 for s in steps if s[1] >= 99)} of {len(steps)} · the least sure pass: {json.dumps(min(([k, tok.decode(i), p] for k, (i, p, _, _) in enumerate(steps, 1)), key=lambda x: x[2]), ensure_ascii=False)}")
hands_on = (HERE / "output_trace.txt").read_text(encoding="utf-8")
line = next(l for l in hands_on.splitlines() if l.startswith("answer: "))
print("matches the hands-on's answer (output_trace.txt):", line == "answer: " + repr(answer))
ai17 = (AI17 / "output_base_vs_chat.txt").read_text(encoding="utf-8")
ai17_chat = ast.literal_eval(next(l for l in ai17.splitlines() if l.startswith("CHAT: "))[6:])   # a saved Python string literal
print(f"its first 60 tokens match AI17's saved 60-token chat answer (output_base_vs_chat.txt): {tok.decode(answer_ids[:60]) == ai17_chat}")
words = answer.split()
print(f"length: {len(answer):,} characters · {len(words)} words · {answer.count(chr(10))} line breaks")
for phrase in ["Refraction", "refract", "Scattering", "scatter", "Rayleigh", "wavelength"]:
    print(f"  {phrase!r} appears {answer.count(phrase)} time(s)" + (f", first at token {next(k for k in range(1, len(answer_ids) + 1) if phrase in tok.decode(answer_ids[:k]))}" if phrase in answer else ""))

# ---------------------------------------------------------------------------------------------------------------
section(6, "prefill vs decode, timed (this laptop's CPU, 8 threads, shared with other jobs: the numbers vary run to run)")
tp = []
for _ in range(3):
    with torch.no_grad():
        t = time.perf_counter()
        model(ids, use_cache=True)
        tp.append(time.perf_counter() - t)
srt_ms = sorted(ms)
print(f"prefill: all {ids.shape[1]} prompt tokens in one pass: {pre:.3f} s in the pass above; 3 more tries: {[round(x, 3) for x in tp]} s (fastest {min(tp):.3f} s, {ids.shape[1] / min(tp):.0f} tokens per second)")
print(f"decode: {len(ms)} passes, one new token each: median {srt_ms[len(ms) // 2]:.1f} ms · fastest {srt_ms[0]:.1f} · slowest {srt_ms[-1]:.1f} · {1000 / srt_ms[len(ms) // 2]:.1f} tokens per second at the median · all passes {sum(ms) / 1000:.1f} s")
quarters = [round(sorted(ms[a:b])[(b - a) // 2], 1) for a, b in [(0, len(ms) // 4), (len(ms) // 4, len(ms) // 2), (len(ms) // 2, 3 * len(ms) // 4), (3 * len(ms) // 4, len(ms))]]
print(f"median ms per token in each quarter of the answer (the cache grows as it goes): {quarters}")
print(f"each decode pass reads all {total * 4 / 1e9:.2f} GB of float32 weights to make one token (arithmetic: {total:,} x 4 bytes)")

# ---------------------------------------------------------------------------------------------------------------
section(7, "the KV cache for this conversation (keys and values of every token, in every block)")
L0 = cache.layers[0]
measured = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
n = cache.get_seq_length()
formula = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 4 * n
print(f"tokens in the cache: {n} ({ids.shape[1]} prompt + {len(answer_ids)} answer; the stop token is never fed back) · {len(cache.layers)} blocks, each keeping keys {list(L0.keys.shape)} and values {list(L0.values.shape)} ([batch, key-value heads, tokens, numbers per head]), {L0.keys.dtype}")
print(f"measured: {measured:,} bytes · formula 2 x {c.num_hidden_layers} blocks x {c.num_key_value_heads} heads x {c.head_dim} numbers x 4 bytes x {n} tokens = {formula:,} · equal: {measured == formula}")
print(f"per token: float32 {formula // n:,} bytes · bfloat16 {formula // n // 2:,} bytes · this conversation in bfloat16: {formula // 2:,} bytes ({formula / 2 / 1e6:.1f} MB)")
print(f"a full 32,768-token window in bfloat16: {2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 2 * 32768:,} bytes (AI18 §11: 3,758,096,384) · GPT-2 small, float32, per token: {2 * 12 * 12 * 64 * 4:,} bytes (AI18 §11: 73,728)")

# ---------------------------------------------------------------------------------------------------------------
section(8, "checks against earlier episodes' saved outputs")
ai14 = (AI14 / "visual_data.txt").read_text(encoding="utf-8")
print("AI14 §6 Qwen3 tokens of the question:", json.dumps([tok.decode(i) for i in q_ids]) in ai14)
ai17v = (AI17 / "visual_data.txt").read_text(encoding="utf-8")
print(f"AI17 §10 chat format ('= 18 tokens, of which the question is 6'): ours {ids.shape[1]} tokens, the question {len(q_ids)} · same text as AI17's: {repr(text) + ' = 18 tokens, of which the question is 6' in ai17v}")
ai18 = (AI18 / "output_temperature.txt").read_text(encoding="utf-8")
ai18_greedy = ast.literal_eval(next(l for l in ai18.splitlines() if l.startswith("temperature 0 (greedy): "))[len("temperature 0 (greedy): "):])
t18 = tok.apply_chat_template([{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids18 = tok(t18, return_tensors="pt").input_ids
s18, _, _, _, _ = greedy(ids18, cap=60)
a18 = tok.decode([s[0] for s in s18])
print(f"AI18's prompt ('{'Why is the sky blue? Answer in one sentence.'}', {ids18.shape[1]} tokens), greedy: {json.dumps(a18)} · matches AI18's saved greedy answer: {a18 == ai18_greedy}")

# ---------------------------------------------------------------------------------------------------------------
section(9, "AI01's GPT-2 numbers, re-run (next_token.py's steps, then two lines of AI01's visual_data.py)")
gtok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
lines = []
gids = gtok("The capital of France is", return_tensors="pt").input_ids
lines.append(f"tokens: {[gtok.decode(i) for i in gids[0]]}")
lines.append(f"ids:    {gids[0].tolist()}")
with torch.no_grad():
    gp = torch.softmax(gpt2(gids).logits[0, -1], dim=-1)
lines.append(f"vocabulary size: {gp.shape[0]}")
gt = torch.topk(gp, 5)
for p, i in zip(gt.values, gt.indices):
    lines.append(f"{gtok.decode(i)!r:12} {p.item():.1%}")
for seed in (1, 2):
    torch.manual_seed(seed)
    out = gpt2.generate(gids, max_new_tokens=12, do_sample=True, temperature=0.8, pad_token_id=gtok.eos_token_id)
    lines.append(f"seed {seed}: {gtok.decode(out[0][gids.shape[1]:])!r}")
saved = (AI01 / "output.txt").read_text(encoding="utf-8").splitlines()
for mine, theirs in zip(lines, saved):
    print(f"  {'same' if mine == theirs else 'DIFFERENT'} · {mine}" + ("" if mine == theirs else f"   (AI01 saved: {theirs})"))
print(f"next_token.py, line for line: {sum(a == b for a, b in zip(lines, saved))} of {len(saved)} lines match AI01's output.txt")
saved_v = (AI01 / "visual_data.txt").read_text(encoding="utf-8").splitlines()
def toks_line(t):
    return f"tokens {t!r}: {[(gtok.decode(i), i) for i in gtok(t).input_ids]}"
def top_line(prompt):
    x = gtok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        pr = torch.softmax(gpt2(x).logits[0, -1], dim=-1)
    tt = torch.topk(pr, 5)
    return f"next after {prompt!r}: {[(gtok.decode(i), round(p.item() * 100, 1)) for p, i in zip(tt.values, tt.indices)]}"
for mine in [f"parameters: {gpt2.num_parameters():,}", toks_line("Why is the sky blue?"), top_line("The sky looks blue because")]:
    print(f"  {'same' if mine in saved_v else 'DIFFERENT'} as AI01's visual_data.txt · {mine}")

print(f"\nrun time: {time.perf_counter() - T0:.0f} s")
