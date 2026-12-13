# AI14 visual data: the real numbers behind the episode's pictures (tokens, merges, embeddings, similarities).
# Models (all cached, nothing is downloaded; set HF_HUB_OFFLINE=1):
#   - GPT-2 small ("gpt2"): its byte-level BPE tokenizer (50,257 tokens) and its token embedding table
#     (model.transformer.wte, 50,257 x 768), plus its hidden states for one comparison (section 12).
#   - all-MiniLM-L6-v2 ("sentence-transformers/all-MiniLM-L6-v2", Apache-2.0, pinned to the revision below): a WordPiece
#     tokenizer and a 6-layer encoder; sentence embeddings by mean pooling + L2 normalization, as its model card describes.
#   - Qwen3's tokenizer (from "Qwen/Qwen3-0.6B-Base", pinned): tokenizer files only, to compare a newer, larger vocabulary.
# Text corpus (section 2 and 3): the spoken narration of this channel's AI episodes 1-13 (the owner's own scripts), read
#   from each script.long.md with the same rule as AI15's make_corpus.py.
# Sentences in sections 13-14 and the translations in section 6 are our own (labeled "sentences we wrote").
# Everything here is deterministic (no sampling, no training with random numbers): reruns print the same numbers.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install torch transformers scikit-learn)

import collections
import glob
import json
import os
import re
import sys
import time

import numpy as np
import sklearn
import tokenizers
import torch
import transformers
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")        # Hindi, Japanese and an emoji are printed below
torch.set_num_threads(8)
T_START = time.time()

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.abspath(os.path.join(HERE, "..", ".."))
MINI, MINI_REV = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QWEN, QWEN_REV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def r(a, nd=3):
    """Round a number or array for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def section(n, title):
    print(f"\n== {n}. {title} ==")


gpt2 = AutoTokenizer.from_pretrained("gpt2")
gpt2_lm = AutoModelForCausalLM.from_pretrained("gpt2").eval()
WTE = gpt2_lm.transformer.wte.weight.detach()                 # the token embedding table, one row per token ID
WTE_N = torch.nn.functional.normalize(WTE, dim=1)            # each row scaled to length 1 (for cosine similarity)
mini_tok = AutoTokenizer.from_pretrained(MINI, revision=MINI_REV)
mini = AutoModel.from_pretrained(MINI, revision=MINI_REV).eval()
qwen = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV)


def g_tokens(text):
    """GPT-2's tokens for a text as (token text, ID) pairs."""
    return [(gpt2.decode([i]), i) for i in gpt2(text).input_ids]


def q_tokens(text):
    return [(qwen.decode([i]), i) for i in qwen(text, add_special_tokens=False).input_ids]


def m_tokens(text):
    ids = mini_tok(text, add_special_tokens=False).input_ids
    return list(zip(mini_tok.convert_ids_to_tokens(ids), ids))


def tid(word):
    """The single GPT-2 token ID of a word (with its leading space); fails if the word splits."""
    ids = gpt2(word).input_ids
    assert len(ids) == 1, (word, ids)
    return ids[0]


def embed(sentences, pool="mean"):
    """all-MiniLM-L6-v2 sentence embeddings: mean pooling over the real tokens, then length 1 (the model card's recipe)."""
    batch = mini_tok(sentences, padding=True, return_tensors="pt")
    with torch.no_grad():
        states = mini(**batch).last_hidden_state
    if pool == "cls":
        out = states[:, 0]                                    # the [CLS] token's vector instead
    else:
        mask = batch.attention_mask.unsqueeze(-1).float()
        out = (states * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(out, dim=1)


# ---------------------------------------------------------------------------------------------------------------------
section(0, "the models and their sizes")
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}, "
      f"tokenizers {tokenizers.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}")
merges_path = glob.glob(os.path.join(SERIES, ".cache", "hf", "hub", "models--gpt2", "snapshots", "*", "merges.txt"))[0]
merge_lines = open(merges_path, encoding="utf-8").read().splitlines()
n_merges = sum(1 for line in merge_lines[1:] if line.strip())              # line 1 is the "#version" header
print(f"GPT-2 merges.txt: header {merge_lines[0]!r}; first 5 merges {merge_lines[1:6]} ('Ġ' marks a leading space)")
byte_tokens = sum(1 for t in gpt2.convert_ids_to_tokens(list(range(len(gpt2)))) if len(t) == 1)
print(f"GPT-2 tokenizer: byte-level BPE; vocabulary {len(gpt2):,} = {byte_tokens} single-byte tokens + {n_merges:,} merges "
      f"+ 1 special token {gpt2.convert_ids_to_tokens(50256)!r} (ID 50256)")
print(f"GPT-2 small: {gpt2_lm.num_parameters():,} parameters; token embedding table (wte) {list(WTE.shape)} = "
      f"{WTE.numel():,} numbers ({WTE.numel() / gpt2_lm.num_parameters():.1%} of the model); "
      f"{gpt2_lm.config.n_layer} layers; context {gpt2_lm.config.n_positions:,} tokens")
print(f"all-MiniLM-L6-v2 (revision {MINI_REV[:10]}): WordPiece tokenizer, vocabulary {len(mini_tok):,}, lowercases text; "
      f"{mini.config.num_hidden_layers} layers; {mini.config.hidden_size} numbers per token and per sentence; "
      f"{mini.num_parameters():,} parameters")
snap = glob.glob(os.path.join(SERIES, ".cache", "hf", "hub", "models--sentence-transformers--all-MiniLM-L6-v2",
                              "snapshots", MINI_REV))[0]
sbert = json.load(open(os.path.join(snap, "sentence_bert_config.json")))
modules = [m["type"].split(".")[-1] for m in json.load(open(os.path.join(snap, "modules.json")))]
data = json.load(open(os.path.join(snap, "data_config.json")))
print(f"  its sentence-transformers files: modules {modules}; max_seq_length {sbert['max_seq_length']} word pieces; "
      f"training data listed in data_config.json: {len(data)} files, {sum(d['lines'] for d in data):,} lines (pairs)")
print(f"Qwen3 tokenizer (from {QWEN}, revision {QWEN_REV[:10]}): byte-level BPE; {len(qwen):,} tokens "
      f"({qwen.vocab_size:,} regular + {len(qwen) - qwen.vocab_size} special)")
qcfg = json.load(open(glob.glob(os.path.join(SERIES, ".cache", "hf", "hub", "models--Qwen--Qwen3-0.6B-Base", "snapshots",
                                              QWEN_REV, "config.json"))[0]))
print(f"  Qwen3-0.6B config: embedding table {qcfg['vocab_size']:,} x {qcfg['hidden_size']:,} "
      f"= {qcfg['vocab_size'] * qcfg['hidden_size']:,} numbers (table padded past the tokenizer's size)")

# ---------------------------------------------------------------------------------------------------------------------
section(1, "strawberry: what each model actually sees")
word = "strawberry"
print(f"the word: {word!r}; letters: {len(word)}; r's: {word.count('r')} (at positions "
      f"{[i + 1 for i, c in enumerate(word) if c == 'r']})")
for text in ["strawberry", " strawberry", "Strawberry", " Strawberry", "STRAWBERRY", "strawberries", " strawberries"]:
    print(f"GPT-2 {text!r}: {dumps(g_tokens(text))}")
toks = g_tokens("strawberry")
print("GPT-2 'strawberry', r's per token:", dumps([[t, t.count("r")] for t, _ in toks]),
      "; letters per token:", [len(t) for t, _ in toks])
for text in ["strawberry", " strawberry", "STRAWBERRY", "strawberries"]:
    print(f"Qwen3 {text!r}: {dumps(q_tokens(text))}")
for text in ["strawberry", "Strawberry", "STRAWBERRY", "strawberries"]:
    print(f"MiniLM (WordPiece, lowercased) {text!r}: {dumps(m_tokens(text))}")
q1 = "How many r's are in strawberry?"
q2 = 'How many r\'s are in the word "strawberry"?'
for q in [q1, q2]:
    print(f"GPT-2 {q!r}: {len(gpt2(q).input_ids)} tokens {dumps(g_tokens(q))}")
    print(f"  what the model receives: {gpt2(q).input_ids}")
spelled = " ".join(word)
print(f"GPT-2 spelled out {spelled!r}: {len(gpt2(spelled).input_ids)} tokens {dumps(g_tokens(spelled))}")
print(f"  r tokens in it: {sum(1 for t, _ in g_tokens(spelled) if t.strip() == 'r')}")
print(f"Qwen3 spelled out {spelled!r}: {len(q_tokens(spelled))} tokens {dumps(q_tokens(spelled))}")

# ---------------------------------------------------------------------------------------------------------------------
section(2, "the corpus: the narration of AI01-AI13")
paths = sorted(glob.glob(os.path.join(SERIES, "ai[01][0-9]-*", "script.long.md")))
paths = [p for p in paths if 1 <= int(os.path.basename(os.path.dirname(p))[2:4]) <= 13]
paragraphs = []
for path in paths:
    in_scenes = False
    for line in open(path, encoding="utf-8").read().splitlines():
        line = line.strip()
        if line.startswith("## S"):
            in_scenes = True
            continue
        if not in_scenes or not line or line.startswith(("#", ">", "---")):
            continue
        paragraphs.append(line.replace("é", "e"))
corpus = "\n".join(paragraphs) + "\n"
n_words = len(corpus.split())
print(f"rule (same as AI15's make_corpus.py): after the first '## S' heading, every non-empty line that isn't '#', '>' or '---'")
print(f"{len(paths)} episodes, {len(paragraphs):,} paragraphs, {n_words:,} words, {len(corpus):,} characters")
print(f"as characters: {len(corpus):,} steps from a list of {len(set(corpus))} different characters; as whole words "
      f"(split at spaces, as written): {n_words:,} steps from a list of {len(set(corpus.split())):,} different words, "
      f"and any word not on the list is unknown")
n_g = len(gpt2(corpus).input_ids)
n_q = len(qwen(corpus, add_special_tokens=False).input_ids)
n_m = len(mini_tok(corpus, add_special_tokens=False).input_ids)
print(f"tokens for the whole corpus: GPT-2 {n_g:,} ({n_g / n_words:.3f} per word, {n_words / n_g:.3f} words per token); "
      f"Qwen3 {n_q:,} ({n_q / n_words:.3f} per word); MiniLM {n_m:,} ({n_m / n_words:.3f} per word); "
      f"characters: {len(corpus) / n_g:.2f} per GPT-2 token")

# ---------------------------------------------------------------------------------------------------------------------
section(3, "byte pair encoding from scratch, on the corpus")
words = re.findall(r"[a-z]+", corpus.lower())
freq = collections.Counter(words)
print(f"pre-tokenized: lowercase, letters only, split at everything else: {len(words):,} words, {len(freq):,} different")
print(f"most common words: {dumps(freq.most_common(10))}; 'strawberry' appears {freq['strawberry']} times")
table = {tuple(w): c for w, c in freq.items()}                 # every word as a tuple of symbols, with its count
alphabet = sorted({ch for w in freq for ch in w})
print(f"start: {len(alphabet)} symbols (the letters a-z), {sum(len(w) * c for w, c in freq.items()) / len(words):.3f} "
      f"tokens per word (one per letter)")


def merge_word(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


N_MERGES = 1000
merges, per_word = [], [sum(len(w) * c for w, c in table.items()) / len(words)]
for step in range(N_MERGES):
    pairs = collections.Counter()
    for symbols, c in table.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[a, b] += c
    pair, count = min(pairs.items(), key=lambda kv: (-kv[1], kv[0]))   # the most frequent pair; ties: alphabetical
    merges.append((pair, count))
    table = {merge_word(s, pair): c for s, c in table.items()}
    per_word.append(sum(len(s) * c for s, c in table.items()) / len(words))
print("the rule: count every pair of neighboring symbols (weighted by word count), merge the most frequent pair "
      "into one new symbol, repeat")
print("first 30 merges (pair -> new symbol, how often the pair occurred):")
for k, ((a, b), c) in enumerate(merges[:30], 1):
    print(f"  {k:2d}. {a} + {b} -> {a + b} ({c:,})")
print("merges 31-60 (new symbols):", " ".join(a + b for (a, b), _ in merges[30:60]))
print("merges 991-1000 (new symbols):", " ".join(a + b for (a, b), _ in merges[990:]))
CHECKS = [0, 1, 2, 5, 10, 25, 50, 100, 200, 500, 1000]
print("vocabulary size (26 letters + merges) and average tokens per word on the corpus:")
print("  " + dumps([{"merges": k, "vocabulary": len(alphabet) + k, "tokens_per_word": round(per_word[k], 3)}
                    for k in CHECKS]))
print("curve, tokens per word after every 25 merges (0, 25, ..., 1000):", r([per_word[k] for k in range(0, 1001, 25)]))


def bpe_split(word, k):
    symbols = tuple(word)
    for (pair, _) in merges[:k]:
        symbols = merge_word(symbols, pair)
    return list(symbols)


for w in ["strawberry", "learning", "network", "reinforcement", "backpropagation", "tokens"]:
    print(f"{w!r} (in the corpus {freq[w]} times), split after N merges:")
    for k in CHECKS:
        print(f"  {k:4d}: {dumps(bpe_split(w, k))}")
    print(f"  GPT-2's own split of {w!r}: {dumps([t for t, _ in g_tokens(w)])}; with a leading space: "
          f"{dumps([t for t, _ in g_tokens(' ' + w)])}")
first_use = {}
for k, ((a, b), _) in enumerate(merges, 1):
    first_use.setdefault(a + b, k)
print("merges that build 'strawberry' (merge number: new symbol):",
      dumps({s: first_use[s] for s in sorted({s for k in CHECKS for s in bpe_split("strawberry", k)} & set(first_use),
                                             key=lambda s: first_use[s])}))

# ---------------------------------------------------------------------------------------------------------------------
section(4, "no unknown tokens: bytes vs a fixed word-piece list")
for text in ["🍓", "स्ट्रॉबेरी", "Strawberry 🍓"]:
    print(f"{text!r} ({len(text)} characters, {len(text.encode())} UTF-8 bytes; the bytes: "
          f"{list(text.encode())})")
    print(f"  GPT-2 (bytes): {len(gpt2(text).input_ids)} tokens, IDs {gpt2(text).input_ids}; "
          f"decodes back to {gpt2.decode(gpt2(text).input_ids)!r}")
    print(f"  Qwen3: {len(q_tokens(text))} tokens {dumps(q_tokens(text))}")
    print(f"  MiniLM (WordPiece): {dumps(m_tokens(text))}")

# ---------------------------------------------------------------------------------------------------------------------
section(5, "tokenization quirks: numbers and code (GPT-2 vs Qwen3)")
for text in ["1234567", "2026", " 2026", "$19.99", "3.14159", "12345 + 67890 =", "for i in range(10):", "        return x"]:
    print(f"{text!r}: GPT-2 {len(gpt2(text).input_ids)} tokens {dumps([t for t, _ in g_tokens(text)])} | "
          f"Qwen3 {len(q_tokens(text))} tokens {dumps([t for t, _ in q_tokens(text)])}")

# ---------------------------------------------------------------------------------------------------------------------
section(6, "the same question in three languages (translations are ours)")
for lang, text in [("English", "Why is the sky blue?"), ("Hindi", "आसमान नीला क्यों है?"),
                   ("Japanese", "空はなぜ青いのですか？")]:
    print(f"{lang}: {text!r}: {len(text)} characters, {len(text.encode())} UTF-8 bytes; "
          f"GPT-2 {len(gpt2(text).input_ids)} tokens; Qwen3 {len(q_tokens(text))} tokens")
    print(f"  GPT-2 token IDs: {gpt2(text).input_ids}")
    print(f"  Qwen3 tokens: {dumps([t for t, _ in q_tokens(text)])}")

# ---------------------------------------------------------------------------------------------------------------------
section(7, "token ID -> embedding: a row of a learned table")
print(f"GPT-2's table: {WTE.shape[0]:,} rows (one per token ID) x {WTE.shape[1]} columns; learned during training "
      f"like every other weight")
for t in ["st", "raw", "berry", " strawberry", " sky"]:
    i = gpt2(t).input_ids[0]
    print(f"row {i} ({t!r}): first 6 of 768: {r(WTE[i, :6])}; length {WTE[i].norm():.3f}")
one_hot = torch.zeros(WTE.shape[0])
one_hot[1831] = 1.0
picked = one_hot @ WTE
print(f"one-hot vector for ID 1831 ('raw'): 50,257 numbers, a single 1 at position 1831; one_hot @ table equals row "
      f"1831 exactly: {torch.equal(picked, WTE[1831])}; its first 6: {r(picked[:6])}")
norms = WTE.norm(dim=1)
print(f"row lengths: min {norms.min():.3f}, median {norms.median():.3f}, max {norms.max():.3f}")

# ---------------------------------------------------------------------------------------------------------------------
section(8, "cosine similarity, worked on GPT-2's table")
cat, dog, the = WTE[tid(" cat")], WTE[tid(" dog")], WTE[tid(" the")]
print("cos(a, b) = (a . b) / (length of a x length of b): the angle between two arrows, ignoring their lengths")
for name_a, a, name_b, b in [("' cat'", cat, "' dog'", dog), ("' cat'", cat, "' the'", the)]:
    dot = float(a @ b)
    c = dot / float(a.norm() * b.norm())
    print(f"{name_a} vs {name_b}: dot {dot:.3f}; lengths {a.norm():.3f} and {b.norm():.3f}; "
          f"cosine {c:.3f}; the angle between them {np.degrees(np.arccos(c)):.1f} degrees")
cn, dn = WTE_N[tid(" cat")], WTE_N[tid(" dog")]
dist = float((cn - dn).norm())
print(f"after scaling both to length 1: dot = cosine = {float(cn @ dn):.3f}; straight-line distance {dist:.3f}; "
      f"check: distance^2 = 2 - 2 x cosine: {dist ** 2:.4f} vs {2 - 2 * float(cn @ dn):.4f}")
print("so for length-1 vectors, ranking by dot product, by cosine, or by (smallest) distance gives the same order")
raw = WTE @ cat
cos = WTE_N @ WTE_N[tid(" cat")]
for label, score in [("raw dot product", raw), ("cosine", cos)]:
    order = [i for i in torch.argsort(score, descending=True).tolist() if i != tid(" cat")][:6]
    print(f"' cat''s nearest by {label}: {dumps([[gpt2.decode([i]), round(float(score[i]), 3), round(float(norms[i]), 2)] for i in order])}"
          f"  (token, score, its row length)")

# ---------------------------------------------------------------------------------------------------------------------
section(9, "nearest neighbors in GPT-2's table (cosine; the word's own row excluded)")


def neighbors(word, k=8):
    s = WTE_N @ WTE_N[tid(word)]
    order = [i for i in torch.argsort(s, descending=True).tolist() if i != tid(word)][:k]
    return [[gpt2.decode([i]), round(float(s[i]), 3)] for i in order]


for w in [" strawberry", " king", " seven", " Monday", " blue", " Paris"]:
    print(f"{w!r}: {dumps(neighbors(w))}")

# ---------------------------------------------------------------------------------------------------------------------
section(10, "analogies by arithmetic on GPT-2's table (cosine to every row)")
for a, b, c, want in [(" king", " man", " woman", " queen"), (" Paris", " France", " Italy", " Rome"),
                      (" walking", " walk", " swim", " swimming")]:
    v = torch.nn.functional.normalize(WTE[tid(a)] - WTE[tid(b)] + WTE[tid(c)], dim=0)
    s = WTE_N @ v
    order = torch.argsort(s, descending=True).tolist()
    inputs = {tid(a), tid(b), tid(c)}
    top_ex = [i for i in order if i not in inputs]
    print(f"{a!r} - {b!r} + {c!r}:")
    print(f"  top 5, input words excluded: {dumps([[gpt2.decode([i]), round(float(s[i]), 3)] for i in top_ex[:5]])}")
    print(f"  top 3, inputs included: {dumps([[gpt2.decode([i]), round(float(s[i]), 3)] for i in order[:3]])}")
    print(f"  {want!r}: rank {top_ex.index(tid(want)) + 1} with inputs excluded, cosine {float(s[tid(want)]):.3f}")

# ---------------------------------------------------------------------------------------------------------------------
section(11, "a 2-D map of GPT-2 embeddings (PCA of 32 rows, each scaled to length 1)")
GROUPS = {"numbers": [" one", " two", " three", " four", " five", " six", " seven", " eight"],
          "animals": [" cat", " dog", " horse", " cow", " lion", " tiger", " rabbit", " mouse"],
          "countries": [" France", " Germany", " Italy", " Spain", " Japan", " China", " India", " Brazil"],
          "fruits": [" apple", " banana", " strawberry", " grape", " lemon", " cherry", " peach", " mango"]}
words32 = [w for ws in GROUPS.values() for w in ws]
X = WTE_N[[tid(w) for w in words32]].numpy()
pca = PCA(n_components=2).fit(X)
xy = pca.transform(X)
print(f"explained variance of the 2 directions: {r(pca.explained_variance_ratio_ * 100, 1)} % (of these 32 rows)")
for g, ws in GROUPS.items():
    pts = [[w.strip(), *r(xy[words32.index(w)], 3)] for w in ws]
    print(f"{g}: {dumps(pts)}; center {r(xy[[words32.index(w) for w in ws]].mean(0), 3)}")
full = np.array([[float(WTE_N[tid(a)] @ WTE_N[tid(b)]) for b in words32] for a in words32])
same = [full[i, j] for i in range(32) for j in range(32) if i != j and i // 8 == j // 8]
diff = [full[i, j] for i in range(32) for j in range(32) if i // 8 != j // 8]
print(f"in the full 768 numbers: average cosine within a group {np.mean(same):.3f}, between groups {np.mean(diff):.3f}")
others = full - 9 * np.eye(32)                                # push each word's own score out of the way
nn_same = sum(1 for i in range(32) if int(others[i].argmax()) // 8 == i // 8)
print(f"each word's nearest of the other 31 (768 numbers) is in its own group: {nn_same} of 32")

# ---------------------------------------------------------------------------------------------------------------------
section(12, "static vs contextual: the word 'bank'")
bank_sentences = ["I sat on the bank of the river.", "I took money out of the bank.", "The bank approved my loan."]
print(f"sentences (ours): {dumps(bank_sentences)}")
print(f"GPT-2's table: ' bank' is token {tid(' bank')} in all three, the same row; cosine between them: 1.0 by definition")


def mini_word_vector(sentence, piece):
    batch = mini_tok(sentence, return_tensors="pt")
    pieces = mini_tok.convert_ids_to_tokens(batch.input_ids[0])
    with torch.no_grad():
        states = mini(**batch).last_hidden_state[0]
    return torch.nn.functional.normalize(states[pieces.index(piece)], dim=0)


V = [mini_word_vector(s, "bank") for s in bank_sentences]
print(f"MiniLM's output vector for 'bank' (after its 6 layers), cosine: river vs money {float(V[0] @ V[1]):.3f}; "
      f"river vs loan {float(V[0] @ V[2]):.3f}; money vs loan {float(V[1] @ V[2]):.3f}")
gm = gpt2_lm.transformer
for layer in [6, 12]:
    vs = []
    for s in bank_sentences:
        ids = gpt2(s, return_tensors="pt").input_ids
        with torch.no_grad():
            hs = gm(ids, output_hidden_states=True).hidden_states[layer][0]
        vs.append(torch.nn.functional.normalize(hs[[gpt2.decode([i]) for i in ids[0]].index(" bank")], dim=0))
    print(f"for comparison, GPT-2's hidden state for ' bank' after layer {layer}: river vs money {float(vs[0] @ vs[1]):.3f}; "
          f"river vs loan {float(vs[0] @ vs[2]):.3f}; money vs loan {float(vs[1] @ vs[2]):.3f}")

# ---------------------------------------------------------------------------------------------------------------------
section(13, "sentence embeddings (all-MiniLM-L6-v2; sentences we wrote)")
s0 = "I forgot my password."
batch = mini_tok(s0, return_tensors="pt")
with torch.no_grad():
    st = mini(**batch).last_hidden_state[0]
print(f"mean pooling, step by step, for {s0!r}: word pieces {mini_tok.convert_ids_to_tokens(batch.input_ids[0])}")
for p, v in zip(mini_tok.convert_ids_to_tokens(batch.input_ids[0]), st):
    print(f"  {p!r:12} first 4 of 384: {r(v[:4])}")
mean = st.mean(0)
print(f"  average of the 7 vectors, first 4: {r(mean[:4])}; length {mean.norm():.3f}")
unit = torch.nn.functional.normalize(mean, dim=0)
print(f"  scaled to length 1, first 4: {r(unit[:4])}; length {unit.norm():.3f}; same as embed(): "
      f"{torch.allclose(unit, embed([s0])[0], atol=1e-6)}")
S6 = ["I forgot my password.", "I can't log in to my account.", "I forgot my umbrella.",
      "The weather is lovely today.", "It's sunny and warm outside.", "Stock prices fell sharply today."]
E6 = embed(S6)
print(f"6 x 6 cosine similarity matrix (rows and columns in this order): {dumps(S6)}")
for row in (E6 @ E6.T).numpy():
    print("  " + dumps(r(row, 2)))
PAIRS = [("I forgot my password.", "I can't log in to my account."),
         ("I forgot my password.", "I forgot my umbrella."),
         ("The dog bit the man.", "The man bit the dog."),
         ("How many r's are in strawberry?", "Count the letter r in the word strawberry."),
         ("How many r's are in strawberry?", "How many strawberries are in the box?"),
         ("The weather is lovely today.", "It's sunny and warm outside."),
         ("The weather is lovely today.", "Stock prices fell sharply today.")]
all_s = list(dict.fromkeys(s for p in PAIRS for s in p))
Em, Ec = embed(all_s), embed(all_s, pool="cls")
Gm = []
for s in all_s:                                               # GPT-2's last layer, averaged over tokens: not trained for this
    ids = gpt2(s, return_tensors="pt").input_ids
    with torch.no_grad():
        Gm.append(gpt2_lm.transformer(ids).last_hidden_state[0].mean(0))
Gm = torch.nn.functional.normalize(torch.stack(Gm), dim=1)
print("pairs: MiniLM mean pooling (its recipe) | MiniLM [CLS] vector only | GPT-2 last layer, averaged")
for a, b in PAIRS:
    i, j = all_s.index(a), all_s.index(b)
    print(f"  {float(Em[i] @ Em[j]):.3f} | {float(Ec[i] @ Ec[j]):.3f} | {float(Gm[i] @ Gm[j]):.3f}  {a!r} vs {b!r}")
off = ~torch.eye(len(all_s), dtype=torch.bool)
for label, M in [("MiniLM mean", Em), ("MiniLM [CLS]", Ec), ("GPT-2 averaged", Gm)]:
    sims = (M @ M.T)[off]
    print(f"  range over all {int(off.sum()) // 2} pairs of these {len(all_s)} sentences, {label}: "
          f"{float(sims.min()):.3f} to {float(sims.max()):.3f}")
query = "How do I get back into my account?"
qs = embed([query])[0]
ranked = sorted(zip((E6 @ qs).tolist(), S6), reverse=True)
print(f"search by meaning: query {query!r}, the 6 sentences ranked: {dumps([[round(s, 3), t] for s, t in ranked])}")

# ---------------------------------------------------------------------------------------------------------------------
section(14, "a 2-D map of sentence embeddings (PCA of 12 MiniLM vectors; sentences we wrote)")
TOPICS = {"weather": ["It's raining again this morning.", "The forecast says snow tonight.",
                      "What a hot and sunny afternoon.", "Strong winds knocked over the fence."],
          "food": ["Add the strawberries to the yogurt.", "This soup needs more salt.",
                   "I baked bread for breakfast.", "Slice the onions thinly."],
          "tech support": ["My laptop won't turn on.", "Restart the router and try again.",
                           "The app crashes when I upload a photo.", "I forgot my password."]}
sents12 = [s for ss in TOPICS.values() for s in ss]
E12 = embed(sents12).numpy()
p12 = PCA(n_components=2).fit(E12)
xy12 = p12.transform(E12)
print(f"explained variance of the 2 directions: {r(p12.explained_variance_ratio_ * 100, 1)} %")
for t, ss in TOPICS.items():
    print(f"{t}: {dumps([[s, *r(xy12[sents12.index(s)], 3)] for s in ss])}")
C12 = E12 @ E12.T
same = [C12[i, j] for i in range(12) for j in range(12) if i != j and i // 4 == j // 4]
diff = [C12[i, j] for i in range(12) for j in range(12) if i // 4 != j // 4]
print(f"in the full 384 numbers: average cosine within a topic {np.mean(same):.3f}, between topics {np.mean(diff):.3f}")

# ---------------------------------------------------------------------------------------------------------------------
section(15, "bias baked in: a small probe of GPT-2's table (cosine of job words with ' he' and ' she')")
JOBS = [" nurse", " dancer", " secretary", " teacher", " doctor", " scientist", " engineer", " architect",
        " pilot", " mechanic", " programmer", " surgeon"]
he, she = WTE_N[tid(" he")], WTE_N[tid(" she")]
PAIRS_G = [(" he", " she"), (" his", " her"), (" man", " woman"), (" boy", " girl"), (" father", " mother")]
direction = torch.nn.functional.normalize(torch.stack([WTE_N[tid(f)] - WTE_N[tid(m)] for m, f in PAIRS_G]).mean(0), dim=0)
rows = []
for j in JOBS:
    v = WTE_N[tid(j)]
    rows.append([j.strip(), round(float(v @ he), 3), round(float(v @ she), 3), round(float(v @ she - v @ he), 3),
                 round(float(v @ direction), 3)])
rows.sort(key=lambda x: -x[3])
print("job, cosine with ' he', cosine with ' she', she minus he, projection on a she-minus-he direction "
      "(averaged over he/she, his/her, man/woman, boy/girl, father/mother); sorted by she minus he:")
for row in rows:
    print("  " + dumps(row))
print(f"for scale: ' he' vs ' she' cosine {float(he @ she):.3f}; differences in this table are single words, one model, "
      f"no error bars")
print(f"jobs that split into two GPT-2 tokens (so have no single row): "
      f"{dumps({w.strip(): [t for t, _ in g_tokens(w)] for w in [' homemaker', ' receptionist', ' librarian', ' carpenter']})}")

print(f"\n(run time {time.time() - T_START:.1f} s)")
