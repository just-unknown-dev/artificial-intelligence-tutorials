# AI16 visual data: the real numbers behind the episode's pictures.
# Model: GPT-2 small (124M parameters), loaded with Hugging Face transformers from the series' local cache
# (HF_HOME = series/02-artificial-intelligence/.cache/hf, offline; nothing is downloaded). attn_implementation="eager"
# so the model returns its attention weights.
# Made-up numbers, always labeled on screen: the four-token example (sections 1, 3a, 7a: the hands-on's seeded
# embeddings and weights), the random vectors of section 2, and the random weights of the timing test (section 9).
# Seeds: np.random.default_rng(0) for the hands-on example (same as attention_from_scratch.py), default_rng(1) for
# section 2, default_rng(2) for section 3a, default_rng(3) for section 9. GPT-2 runs are deterministic (no sampling).
# Timings (section 9) are our laptop's CPU (NumPy float32, 8 threads) and change a little from run to run;
# everything else reruns exactly.
# Sections: 0 GPT-2's sizes; 1 the hands-on example step by step; 2 why divide by sqrt(d); 3 the causal mask
# (and one pass = a guess at every position); 4 the trophy sentence: where 'it' looks, in all 144 heads; 5 one head's
# full weight matrix on AI01's question; 6 all 144 heads on a paragraph (multi-head); 7 word order and positions;
# 8 the transformer block and where the parameters are; 9 the quadratic cost, timed; 10 the hands-on's lines with
# GPT-2's real weights, checked against GPT-2's own attention.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install numpy torch transformers)

import os
from pathlib import Path

SERIES = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(SERIES / ".cache" / "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "8"

import json
import platform
import sys
import time
import tracemalloc

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T_START = time.time()
torch.set_num_threads(8)
sys.stdout.reconfigure(encoding="utf-8")
transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=4):
    """Round a number or array for printing (and turn -0.0 into 0.0); -inf stays as the string "-inf"."""
    a = np.asarray(a, dtype=float)
    out = (np.round(a, nd) + 0.0).tolist()
    if np.isinf(a).any():
        def fix(x):
            if isinstance(x, list):
                return [fix(y) for y in x]
            return "-inf" if x == float("-inf") else x
        out = fix(out)
    return out


def softmax_rows(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()
cfg = model.config
NL, NH, D = cfg.n_layer, cfg.n_head, cfg.n_embd
DH = D // NH


def run(text):
    """GPT-2 on one text: its tokens, attention weights (layers x heads x n x n), hidden states, logits."""
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        o = model(ids, output_attentions=True, output_hidden_states=True)
    A = torch.stack(o.attentions)[:, 0].double().numpy()
    toks = [tok.decode(i) for i in ids[0]]
    return toks, ids[0].tolist(), A, o


def hl(l, h):
    return f"layer {l}, head {h}"


# ---------------------------------------------------------------------------------------------------------
print("== 0. setup: GPT-2 small, read from its config and weights ==")
print(f"python {platform.python_version()}, numpy {np.__version__}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}")
print(f"layers (transformer blocks): {NL}; attention heads per layer: {NH}; heads in all: {NL * NH}")
print(f"model width (numbers per token): {D}; numbers per head (query, key and value): {DH} = {D} / {NH}")
print(f"context: {cfg.n_positions} tokens; vocabulary: {cfg.vocab_size} tokens")
mlp_w = model.transformer.h[0].mlp.c_fc.weight.shape[1]
print(f"MLP width inside each block: {mlp_w} = {mlp_w // D} x {D}; activation: {cfg.activation_function} (a GELU)")
wpe = model.transformer.wpe.weight
print(f"position embeddings: a learned table, {tuple(wpe.shape)} (one row of {D} numbers per position), "
      f"trainable parameter: {wpe.requires_grad}")
print("counting: layers and heads are counted from 0, as in the code (layer 0 is the first block)")
print("sqrt of numbers per head:", f"sqrt({DH}) = {np.sqrt(DH):g}; in the hands-on example: sqrt(2) = {np.sqrt(2):.4f}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 1. the hands-on example, step by step (made-up embeddings, random weights, seed 0) ==")
rng = np.random.default_rng(0)
TOKENS = ["The", "sky", "is", "blue"]
X = rng.normal(size=(4, 4)).round(1)
Wq, Wk, Wv = rng.normal(size=(3, 4, 2)).round(1)
d = 2
Q, K, V = X @ Wq, X @ Wk, X @ Wv
raw = Q @ K.T
scaled = raw / np.sqrt(d)
future = np.triu(np.ones((4, 4), dtype=bool), k=1)
masked = scaled.copy()
masked[future] = -np.inf
W = softmax_rows(masked)
OUT = W @ V
W_nomask = softmax_rows(scaled)
gpt_ids = tok("The sky is blue").input_ids
print("tokens:", dumps(TOKENS), "; GPT-2's tokens and IDs for 'The sky is blue' (for the chips):",
      dumps([[tok.decode(i), i] for i in gpt_ids]))
print("X, made-up embeddings (4 tokens x 4 numbers):", dumps(r(X, 1)))
print("Wq (4 x 2):", dumps(r(Wq, 1)))
print("Wk (4 x 2):", dumps(r(Wk, 1)))
print("Wv (4 x 2):", dumps(r(Wv, 1)))
print("Q = X Wq:", dumps(r(Q)))
print("K = X Wk:", dumps(r(K)))
print("V = X Wv:", dumps(r(V)))
print("Q K^T (raw dot products, row = the token asking, column = the token asked):", dumps(r(raw)))
print("Q K^T, 2 decimals:", dumps(r(raw, 2)))
print(f"scaled, Q K^T / sqrt({d}):", dumps(r(scaled)))
print("scaled, 2 decimals:", dumps(r(scaled, 2)))
print("causal mask (1 = a future token, blocked):", dumps(future.astype(int).tolist()))
print("masked scores:", dumps(r(masked)))
print("attention weights, softmax row by row:", dumps(r(W)))
print("attention weights, 2 decimals:", dumps(r(W, 2)))
print("each row sums to:", dumps(r(W.sum(axis=1), 12)))
print("outputs = weights x V:", dumps(r(OUT)))
print("outputs, 2 decimals:", dumps(r(OUT, 2)))
print("for comparison, weights with no mask (blue's row is the same; earlier rows would see the future):",
      dumps(r(W_nomask, 2)))
qb, ks = Q[3], K[1]
print(f"worked score, blue's query . sky's key: ({qb[0]:.2f} x {ks[0]:.2f}) + ({qb[1]:.2f} x {ks[1]:.2f}) = "
      f"{qb[0] * ks[0]:.4f} + {qb[1] * ks[1]:.4f} = {qb @ ks:.4f}; / sqrt(2) = {qb @ ks / np.sqrt(2):.4f}")
srow = masked[3]
e = np.exp(srow)
print(f"worked softmax, blue's row: scores {dumps(r(srow, 2))} -> e^score {dumps(r(e, 4))}, sum {e.sum():.4f} "
      f"-> weights {dumps(r(e / e.sum(), 4))}")
terms = " + ".join(f"{W[3, j]:.4f} x [{V[j, 0]:.2f}, {V[j, 1]:.2f}]" for j in range(4))
print(f"worked output, blue: {terms} = {dumps(r(OUT[3], 4))}")
srow = masked[1]
e = np.exp(srow[:2])
print(f"worked softmax, sky's row: scores {dumps(r(srow, 2))} -> e^score of the first two {dumps(r(e, 4))}, "
      f"sum {e.sum():.4f} -> weights {dumps(r(e / e.sum(), 4))}; the masked ones: e^-inf = 0")
print("largest weight in each row (which earlier token each token looks at most):",
      dumps([[TOKENS[i], TOKENS[int(W[i].argmax())], round(float(W[i].max()), 4)] for i in range(4)]))

# ---------------------------------------------------------------------------------------------------------
print("\n== 2. why divide by sqrt(d): random queries and keys with GPT-2's head size (made-up, seed 1) ==")
rng = np.random.default_rng(1)
d64, rows, keys = DH, 10_000, 8
q = rng.normal(size=(rows, d64))
k = rng.normal(size=(rows, keys, d64))
s = np.einsum("rd,rkd->rk", q, k)
for name, sc in (("not scaled", s), (f"scaled by sqrt({d64}) = {np.sqrt(d64):g}", s / np.sqrt(d64))):
    w = softmax_rows(sc)
    print(f"{name}: spread (standard deviation) of the {rows * keys:,} scores {sc.std():.3f}; "
          f"with {keys} keys per row, the largest weight averages {w.max(axis=1).mean():.4f}; "
          f"rows where one key takes over 99%: {(w.max(axis=1) > 0.99).mean():.1%}; "
          f"average slope of a weight with respect to its own score, w(1 - w): {(w * (1 - w)).mean():.4f}")
print(f"example row (first of the {rows:,}), {keys} keys:")
print("  scores, not scaled:", dumps(r(s[0], 2)))
print("  weights, not scaled:", dumps(r(softmax_rows(s[0]), 4)))
print("  scores, scaled:", dumps(r(s[0] / np.sqrt(d64), 2)))
print("  weights, scaled:", dumps(r(softmax_rows(s[0] / np.sqrt(d64)), 4)))
print(f"why: each score adds up {d64} products of two numbers with spread 1, so its spread is about sqrt({d64}) = "
      f"{np.sqrt(d64):g}; dividing by sqrt({d64}) brings it back to about 1")

# ---------------------------------------------------------------------------------------------------------
print("\n== 3. the causal mask: no looking ahead ==")
rng = np.random.default_rng(2)
X2 = X.copy()
X2[3] = rng.normal(size=4).round(1)
Q2, K2, V2 = X2 @ Wq, X2 @ Wk, X2 @ Wv
s2 = Q2 @ K2.T / np.sqrt(d)
s2[future] = -np.inf
OUT2 = softmax_rows(s2) @ V2
print(f"(a) hands-on example: give 'blue' a different made-up embedding {dumps(r(X2[3], 1))}: outputs change by "
      f"{dumps(r(np.abs(OUT2 - OUT).max(axis=1), 6))} (max per token); the first three don't move")
ta, ia, Aa, oa = run("The sky is blue")
tb, ib_, Ab, ob = run("The sky is green")
ha, hb = oa.hidden_states[-1][0].numpy(), ob.hidden_states[-1][0].numpy()
print(f"(b) GPT-2, 'The sky is blue' vs 'The sky is green' ({len(ta)} tokens each: {dumps(ta)} / {dumps(tb)}): "
      f"largest change in the final vectors at each position: {dumps([float(np.abs(ha[i] - hb[i]).max()) for i in range(len(ta))])}")
la, lb = oa.logits[0].numpy(), ob.logits[0].numpy()
print(f"    largest change in the next-token scores at each position: "
      f"{dumps([float(np.abs(la[i] - lb[i]).max()) for i in range(len(ta))])}")
text = "Why is the sky blue?"
tw, iw, Aw, ow = run(text)
probs = torch.softmax(ow.logits[0], dim=-1).numpy()
rows_out = []
for i in range(len(tw)):
    top = int(probs[i].argmax())
    row = {"after": "".join(tw[:i + 1]), "top guess": tok.decode(top), "p": round(float(probs[i, top]), 4)}
    if i + 1 < len(tw):
        nxt = iw[i + 1]
        row["actual next"] = tw[i + 1]
        row["p(actual)"] = round(float(probs[i, nxt]), 4)
        row["loss -ln p"] = round(float(-np.log(probs[i, nxt])), 4)
    rows_out.append(row)
print(f"(c) one pass of GPT-2 over {text!r} ({len(tw)} tokens) gives a next-token guess at every position at once:")
for row in rows_out:
    print("   ", dumps(row))
losses = [row["loss -ln p"] for row in rows_out if "loss -ln p" in row]
print(f"    training loss for this sentence = the average of the {len(losses)} losses: {np.mean(losses):.4f} "
      f"(PyTorch's own: {torch.nn.functional.cross_entropy(ow.logits[0, :-1], torch.tensor(iw[1:])).item():.4f})")
print(f"    the KV cache (AI18): when generating, the keys and values of earlier tokens never change, so they can be "
      f"saved and reused; checked above: earlier positions are identical whatever comes later")

# ---------------------------------------------------------------------------------------------------------
print("\n== 4. GPT-2 on a pronoun sentence: where does 'it' look? ==")
SENT = {w: f"The trophy didn't fit in the suitcase because it was too {w}." for w in ("big", "small")}
res = {w: run(t) for w, t in SENT.items()}
toks = res["big"][0]
i_it, i_tr, i_su = toks.index(" it"), toks.index(" trophy"), toks.index(" suitcase")
print("sentence:", SENT["big"])
print("tokens:", dumps([[i, t] for i, t in enumerate(toks)]))
A = res["big"][2]
row = A[:, :, i_it, :]                                  # 12 x 12 x n: every head's weights from ' it'
tr, su, first = row[:, :, i_tr], row[:, :, i_su], row[:, :, 0]
print(f"' it' is token {i_it}; it can see tokens 0-{i_it} (itself and the ones before), not 'was too big'")
print(f"heads (of {NL * NH}) whose largest weight from ' it' lands on the first token 'The': "
      f"{int((row.argmax(-1) == 0).sum())}; on ' suitcase': {int((row.argmax(-1) == i_su).sum())}; "
      f"on ' trophy': {int((row.argmax(-1) == i_tr).sum())}; on ' it' itself: {int((row.argmax(-1) == i_it).sum())}")
print(f"average over all {NL * NH} heads of the weight from ' it': on 'The' {first.mean():.4f}, on ' trophy' "
      f"{tr.mean():.4f}, on ' suitcase' {su.mean():.4f}; heads with more on ' trophy' than ' suitcase': "
      f"{int((tr > su).sum())}")
order = np.argsort(-su.ravel())[:5]
print("top 5 heads by weight on ' suitcase':",
      dumps([[hl(*divmod(int(x), NH)), round(float(su.ravel()[x]), 4), round(float(tr.ravel()[x]), 4)] for x in order]),
      "(weight on suitcase, on trophy)")
order = np.argsort(-tr.ravel())[:5]
print("top 5 heads by weight on ' trophy':",
      dumps([[hl(*divmod(int(x), NH)), round(float(tr.ravel()[x]), 4), round(float(su.ravel()[x]), 4)] for x in order]),
      "(weight on trophy, on suitcase)")
L9, H9 = divmod(int(np.argmax(su)), NH)
print(f"the strongest: {hl(L9, H9)}, the full row from ' it' (tokens 0-{i_it}):",
      dumps([[toks[j], round(float(A[L9, H9, i_it, j]), 4)] for j in range(i_it + 1)]))
Ls, Hs = divmod(int(np.argmax(tr)), NH)
print(f"the strongest on trophy: {hl(Ls, Hs)}, the full row from ' it':",
      dumps([[toks[j], round(float(A[Ls, Hs, i_it, j]), 4)] for j in range(i_it + 1)]))
print(f"{hl(L9, H9)}, its full {len(toks)} x {len(toks)} weight matrix on the sentence (row = token looking, "
      f"column = token looked at; the upper triangle is 0, the causal mask):")
for i in range(len(toks)):
    print(f"   {toks[i]!r:12} {dumps(r(A[L9, H9, i], 2))}")
Asm = res["small"][2]
print(f"swap 'big' for 'small': largest change in any head's weights from ' it' (all {NL * NH} heads): "
      f"{np.abs(Asm[:, :, i_it, :i_it + 1] - A[:, :, i_it, :i_it + 1]).max()}")
i_last = len(toks) - 2
for w in ("big", "small"):
    Aw_ = res[w][2]
    t_ = Aw_[:, :, i_last, i_tr]
    s_ = Aw_[:, :, i_last, i_su]
    print(f"from the last word ' {w}' (token {i_last}), which can see both nouns: heads with more on ' trophy' than "
          f"' suitcase': {int((t_ > s_).sum())} of {NL * NH}; average weight on trophy {t_.mean():.4f}, on suitcase "
          f"{s_.mean():.4f}")
print("we read these as weights, not as decisions: a head's weights show where it copies information from, not "
      "what the model has concluded")

# ---------------------------------------------------------------------------------------------------------
print("\n== 5. one head's full weight matrix: 'Why is the sky blue?' (AI01's question) ==")
print("tokens:", dumps(tw))
n = len(tw)
prev = np.array([[np.mean([Aw[l, h, i, i - 1] for i in range(1, n)]) for h in range(NH)] for l in range(NL)])
firsts = np.array([[np.mean([Aw[l, h, i, 0] for i in range(1, n)]) for h in range(NH)] for l in range(NL)])
ib, isk = tw.index(" blue"), tw.index(" sky")
bs = Aw[:, :, ib, isk]
order = np.argsort(-bs.ravel())[:5]
print("top 5 heads by weight from ' blue' on ' sky':",
      dumps([[hl(*divmod(int(x), NH)), round(float(bs.ravel()[x]), 4),
              round(float(prev.ravel()[x]), 4)] for x in order]), "(weight blue -> sky; the head's average weight on "
                                                                 "the previous token, over this sentence)")
LP, HP = divmod(int(np.argmax(prev)), NH)
print(f"the strongest previous-token head on this sentence: {hl(LP, HP)} (average weight on the token just before: "
      f"{prev[LP, HP]:.4f})")
for (l, h, why) in ((LP, HP, "previous-token head"), (0, 0, "the very first head"),
                    (*divmod(int(np.argsort(-bs.ravel())[1]), NH), "second strongest blue -> sky")):
    print(f"{hl(l, h)} ({why}), weights (row = token looking, column = token looked at):")
    for i in range(n):
        print(f"   {tw[i]!r:8} {dumps(r(Aw[l, h, i], 4))}")
print(f"heads (of {NL * NH}) that put over half their weight on the first token, on average over tokens 1-{n - 1}: "
      f"{int((firsts > 0.5).sum())}; average over all heads: {firsts.mean():.4f}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 6. multi-head: all 144 heads on a longer text (AI01's narration, the owner's words) ==")
PASSAGE = ("The token vectors climb through a stack of layers. The small GPT-2, the one we'll run later, has twelve. "
           "The biggest GPT-3 has ninety-six. Each layer does two things. First, attention. Every token looks back "
           "over itself and the tokens before it, and weighs which ones matter right now. Blue looks back and finds "
           "sky. A word like it can work out what it refers to.")
tp, ip, Ap, op = run(PASSAGE)
n = len(tp)
prev = np.array([[np.mean([Ap[l, h, i, i - 1] for i in range(1, n)]) for h in range(NH)] for l in range(NL)])
firsts = np.array([[np.mean([Ap[l, h, i, 0] for i in range(1, n)]) for h in range(NH)] for l in range(NL)])
selfw = np.array([[np.mean([Ap[l, h, i, i] for i in range(1, n)]) for h in range(NH)] for l in range(NL)])
print(f"text: {PASSAGE!r} ({n} tokens)")
print("per head, the average weight (over tokens 1 to the end) on the previous token, 12 x 12, row = layer 0-11, "
      "column = head 0-11:", dumps(r(prev, 2)))
print("per head, the average weight on the first token:", dumps(r(firsts, 2)))
print("per head, the average weight on the token itself:", dumps(r(selfw, 2)))
kind = np.where(prev > 0.5, "P", np.where(firsts > 0.5, "F", np.where(selfw > 0.5, "S", ".")))
print("labels (P: over half on the previous token, F: over half on the first token, S: over half on itself, "
      ". mixed):", dumps(["".join(row) for row in kind]))
print(f"counts: previous-token {int((kind == 'P').sum())}, first-token {int((kind == 'F').sum())}, itself "
      f"{int((kind == 'S').sum())}, mixed {int((kind == '.').sum())}")
order = np.argsort(-prev.ravel())[:5]
print("top 5 previous-token heads:", dumps([[hl(*divmod(int(x), NH)), round(float(prev.ravel()[x]), 4)] for x in order]))
c_attn = model.transformer.h[0].attn.c_attn.weight
print(f"one layer's query, key and value weights in GPT-2: c_attn {tuple(c_attn.shape)} = [Wq | Wk | Wv], "
      f"each {D} x {D}; head h uses columns h x {DH} to h x {DH} + {DH - 1} of each; then c_proj "
      f"{tuple(model.transformer.h[0].attn.c_proj.weight.shape)} mixes the {NH} heads' outputs back together")
i_blue = tp.index(" Blue")
print(f"from ' Blue' (token {i_blue}) in the passage, the top 3 tokens for a few heads:")
for (l, h) in [(LP, HP), (L9, H9), (Ls, Hs), (0, 0)]:
    w = Ap[l, h, i_blue, :i_blue + 1]
    top = np.argsort(-w)[:3]
    print(f"   {hl(l, h)}:", dumps([[int(j), tp[j], round(float(w[j]), 4)] for j in top]))

# ---------------------------------------------------------------------------------------------------------
print("\n== 7. word order: positions ==")
perm = [3, 2, 1, 0]
def plain_attention(Xin):
    q_, k_, v_ = Xin @ Wq, Xin @ Wk, Xin @ Wv
    return softmax_rows(q_ @ k_.T / np.sqrt(d)) @ v_
o1 = plain_attention(X)
o2 = plain_attention(X[perm])
print(f"(a) plain attention, no mask, no positions, on the hands-on example; reverse the order "
      f"({dumps([TOKENS[p] for p in perm])}): outputs for each word, original order {dumps(r(o1, 4))}; reversed "
      f"{dumps(r(o2, 4))}; largest difference for the same word: {np.abs(o2 - o1[perm]).max():.2e}")
def sinusoid(npos, dm):
    pos = np.arange(npos)[:, None]
    i = np.arange(0, dm, 2)[None, :]
    angle = pos / 10000 ** (i / dm)
    pe = np.zeros((npos, dm))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angle), np.cos(angle)
    return pe
PE4 = sinusoid(4, 4)
o3 = plain_attention(X + PE4)
o4 = plain_attention(X[perm] + PE4)
print(f"    add the 2017 paper's position numbers (4 per position, the formula below) first: largest difference for "
      f"the same word: {np.abs(o4 - o3[perm]).max():.4f} (order now matters); the 4 x 4 position numbers: {dumps(r(PE4, 4))}")
PE = sinusoid(32, 32)
print("(b) the 2017 paper's sinusoidal encoding: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = "
      "cos(pos / 10000^(2i/d))")
print("    heatmap, 32 positions (rows 0-31) x 32 numbers per position (d = 32 for the picture; the paper used 512):",
      dumps(r(PE, 2)))
print("    position 0, first 8 numbers:", dumps(r(PE[0, :8], 4)), "; position 1:", dumps(r(PE[1, :8], 4)),
      "; position 2:", dumps(r(PE[2, :8], 4)))
wl = 2 * np.pi * 10000 ** (np.arange(0, 32, 2) / 32)
print("    wavelength of each sine/cosine pair (in positions), d = 32:", dumps(r(wl, 1)))
print(f"    with the paper's d = 512: wavelengths from 2 pi = {2 * np.pi:.2f} to "
      f"2 pi x 10000^(510/512) = {2 * np.pi * 10000 ** (510 / 512):,.0f} positions")
P = wpe.detach().numpy().astype(np.float64)
Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
cos_next = np.sum(Pn[:-1] * Pn[1:], axis=1)
idx = np.arange(0, 1024, 32)
print(f"(c) GPT-2's learned position table {P.shape}: cosine similarity of each position with the next one, "
      f"average {cos_next.mean():.4f} (positions 0-1: {cos_next[0]:.4f}, 1-2: {cos_next[1]:.4f}, 100-101: "
      f"{cos_next[100]:.4f}); position 100 with 600: {Pn[100] @ Pn[600]:.4f}")
print("    cosine similarity between positions 0, 32, 64, ..., 992 (32 x 32):", dumps(r(Pn[idx] @ Pn[idx].T, 2)))
print("    first 16 numbers of positions 0-31 (32 x 16), for a picture:", dumps(r(P[:32, :16], 3)))

# ---------------------------------------------------------------------------------------------------------
print("\n== 8. the transformer block, and where the parameters are ==")
blk = model.transformer.h[0]
cnt = lambda m: sum(p.numel() for p in m.parameters())
parts = {"layer norm 1": cnt(blk.ln_1), "attention: Wq, Wk, Wv (c_attn)": cnt(blk.attn.c_attn),
         "attention: output mix (c_proj)": cnt(blk.attn.c_proj), "layer norm 2": cnt(blk.ln_2),
         "MLP: up, 768 -> 3072 (c_fc)": cnt(blk.mlp.c_fc), "MLP: down, 3072 -> 768 (c_proj)": cnt(blk.mlp.c_proj)}
print("one block:", dumps(parts))
att_b, mlp_b, ln_b, blk_t = cnt(blk.attn), cnt(blk.mlp), cnt(blk.ln_1) + cnt(blk.ln_2), cnt(blk)
print(f"one block: attention {att_b:,}, MLP {mlp_b:,}, layer norms {ln_b:,}, total {blk_t:,}; "
      f"MLP / attention = {mlp_b / att_b:.3f}")
wte_n, wpe_n, lnf_n = model.transformer.wte.weight.numel(), wpe.numel(), cnt(model.transformer.ln_f)
total = model.num_parameters()
groups = {"token embeddings (50,257 x 768)": wte_n, "position embeddings (1,024 x 768)": wpe_n,
          "attention, 12 blocks": att_b * NL, "MLPs, 12 blocks": mlp_b * NL, "layer norms (24 + final)": ln_b * NL + lnf_n}
print("whole model:", dumps({k: v for k, v in groups.items()}), f"; total {total:,} (sum of the groups: "
      f"{sum(groups.values()):,})")
print("shares:", dumps({k: f"{v / total:.1%}" for k, v in groups.items()}))
print(f"the output layer reuses the token embeddings (tied weights): "
      f"{model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()}")
# the pre-norm block, by hand: x + attention(layer norm(x)), then x + MLP(layer norm(x)); checked against the model
ids = torch.tensor([iw])
causal = torch.full((len(iw), len(iw)), torch.finfo(torch.float32).min).triu(1)[None, None]   # add to the scores
with torch.no_grad():
    x = model.transformer.wte(ids) + model.transformer.wpe(torch.arange(len(iw))[None])
    gaps, norms = [], []
    for l, b in enumerate(model.transformer.h):
        a = b.attn(b.ln_1(x), attention_mask=causal)[0]
        x_mid = x + a
        m = b.mlp(b.ln_2(x_mid))
        x_new = x_mid + m
        ref = ow.hidden_states[l + 1][0] if l + 1 < NL else None
        norms.append([round(float(x[0, -1].norm()), 2), round(float(a[0, -1].norm()), 2),
                      round(float(m[0, -1].norm()), 2), round(float(x_new[0, -1].norm()), 2)])
        if ref is not None:
            gaps.append(float((x_new[0] - ref).abs().max()))
        x = x_new
    final = model.transformer.ln_f(x)
    gaps.append(float((final[0] - ow.hidden_states[NL][0]).abs().max()))
print(f"pre-norm block by hand (x + attn(ln_1(x)); then x + mlp(ln_2(x))), {NL} blocks on {text!r}: largest gap "
      f"to the model's own vectors: {max(gaps):.2e}")
print(f"the last token {tw[-1]!r} through the stack, per block: [size of the vector coming in, size of what attention "
      f"adds, size of what the MLP adds, size going out] (Euclidean length):", dumps(norms))

# ---------------------------------------------------------------------------------------------------------
print("\n== 9. what can go wrong: the cost grows with the square of the context (timed on our laptop's CPU) ==")
rng = np.random.default_rng(3)
f32 = np.float32


def attention_head(q, k, v):
    s = q @ k.T                       # n x n scores: the part that grows with n squared
    s *= f32(1 / np.sqrt(DH))
    s -= s.max(axis=1, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(axis=1, keepdims=True)
    return s @ v


def best_time(fn, reps=5):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


Wqkv = rng.normal(0, 0.02, size=(D, 3 * D)).astype(f32)
Wo = rng.normal(0, 0.02, size=(D, D)).astype(f32)
W1 = rng.normal(0, 0.02, size=(D, 4 * D)).astype(f32)
W2 = rng.normal(0, 0.02, size=(4 * D, D)).astype(f32)
print(f"setup: NumPy float32, {os.environ['OPENBLAS_NUM_THREADS']} threads, random weights (seed 3), GPT-2's sizes "
      f"({NH} heads of {DH}, width {D}, MLP {4 * D}); no mask (the mask doesn't change the cost); best of 5 runs")
rows9 = []
base = None
for n in (256, 512, 1024, 2048, 4096):
    xs = rng.normal(size=(n, D)).astype(f32)
    qkv = xs @ Wqkv
    qs, ks, vs = (qkv[:, j * D:(j + 1) * D] for j in range(3))
    heads = [(np.ascontiguousarray(qs[:, h * DH:(h + 1) * DH]), np.ascontiguousarray(ks[:, h * DH:(h + 1) * DH]),
              np.ascontiguousarray(vs[:, h * DH:(h + 1) * DH])) for h in range(NH)]
    t_att = best_time(lambda: [attention_head(*hd) for hd in heads])

    def rest():                       # the parts that grow in step with n: the Q, K, V and output matrices, the MLP
        xs @ Wqkv
        xs @ Wo
        return np.maximum(xs @ W1, 0) @ W2          # (a ReLU stands in for GELU; same matrix sizes)
    t_rest = best_time(rest)
    tracemalloc.start()
    attention_head(*heads[0])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if base is None:
        base = (n, t_att, peak)
    row = {"n": n, "n^2 (scores per head)": n * n, "n^2 ratio": (n / base[0]) ** 2,
           "attention, 12 heads (s)": round(t_att, 4), "time ratio": round(t_att / base[1], 1),
           "projections + MLP (s)": round(t_rest, 4), "attention share": f"{t_att / (t_att + t_rest):.0%}",
           "peak memory, one head (MB)": round(peak / 1e6, 1), "memory ratio": round(peak / base[2], 1),
           "one head's score table, float32 (MB)": round(n * n * 4 / 1e6, 1),
           "all 12 heads' tables at once (MB)": round(NH * n * n * 4 / 1e6, 1)}
    rows9.append(row)
    print("  ", dumps(row))
print("each doubling of n, how many times longer / bigger:",
      dumps([{"n": f"{a['n']:,} -> {b['n']:,}",
              "attention time": round(b["attention, 12 heads (s)"] / a["attention, 12 heads (s)"], 2),
              "projections + MLP time": round(b["projections + MLP (s)"] / a["projections + MLP (s)"], 2),
              "peak memory": round(b["peak memory, one head (MB)"] / a["peak memory, one head (MB)"], 2)}
             for a, b in zip(rows9, rows9[1:])]))
a, b = rows9[2], rows9[4]
KA, KR, KT = "attention, 12 heads (s)", "projections + MLP (s)", "one head's score table, float32 (MB)"
print(f"from {a['n']:,} tokens (GPT-2's context) to {b['n']:,} (4 times as many): attention {a[KA]} s -> {b[KA]} s "
      f"(x{b[KA] / a[KA]:.1f}; n^2 grows x16), projections + MLP {a[KR]} s -> {b[KR]} s (x{b[KR] / a[KR]:.1f}; "
      f"n grows x4), one head's score table {a[KT]} MB -> {b[KT]} MB (x{b[KT] / a[KT]:.0f})")
print(f"GPT-2's full context (1,024 tokens): {NL} layers x {NH} heads x 1,024^2 = {NL * NH * 1024 ** 2:,} attention "
      f"weights per pass")
for n in (100_000, 1_000_000):
    print(f"arithmetic: at {n:,} tokens, one head's table has {n * n:,} entries; stored in float32: "
          f"{n * n * 4 / 1e9:,.0f} GB, per head, per layer")

# ---------------------------------------------------------------------------------------------------------
print("\n== 10. the same few lines with GPT-2's real weights: layer 0, all 12 heads, on 'Why is the sky blue?' ==")
with torch.no_grad():
    emb = (model.transformer.wte(torch.tensor(iw)) + model.transformer.wpe(torch.arange(len(iw)))).double().numpy()
ln = model.transformer.h[0].ln_1
mu = emb.mean(axis=1, keepdims=True)
var = emb.var(axis=1, keepdims=True)
Xn = (emb - mu) / np.sqrt(var + ln.eps) * ln.weight.detach().double().numpy() + ln.bias.detach().double().numpy()
Wc = model.transformer.h[0].attn.c_attn.weight.detach().double().numpy()
bc = model.transformer.h[0].attn.c_attn.bias.detach().double().numpy()
QKV = Xn @ Wc + bc
n = len(iw)
mask = np.triu(np.ones((n, n), dtype=bool), k=1)
worst = 0.0
mine = []
for h in range(NH):
    qh = QKV[:, h * DH:(h + 1) * DH]
    kh = QKV[:, D + h * DH:D + (h + 1) * DH]
    sc = qh @ kh.T / np.sqrt(DH)
    sc[mask] = -np.inf
    wh = softmax_rows(sc)
    mine.append(wh)
    worst = max(worst, np.abs(wh - Aw[0, h]).max())
print(f"NumPy from scratch (layer norm, then Q = X Wq + b, K = X Wk + b, softmax(Q K^T / 8) with the causal mask) "
      f"vs GPT-2's own attention weights: largest difference over all 12 heads x {n} x {n} weights: {worst:.2e}")
print("layer 0, head 0, from scratch:", dumps(r(mine[0], 4)))

print(f"\n(run time: {time.time() - T_START:.0f} s)")
