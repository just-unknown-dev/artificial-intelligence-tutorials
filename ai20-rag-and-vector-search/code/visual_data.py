# AI20 visual data: the real numbers behind the episode's pictures (retrieval, chunking, evaluation, exact vs
# approximate search). Every answer written by the language model is in visual_answers.py instead.
# Models (cached, nothing is downloaded; set HF_HOME to the series cache and HF_HUB_OFFLINE=1):
#   - all-MiniLM-L6-v2 (Apache-2.0, pinned revision in rag.py): embeds text as 384 numbers, by mean pooling and scaling
#     to length 1, as its model card describes. This script imports rag.py, so it uses exactly the hands-on's code.
#   - Qwen3-0.6B's tokenizer only (to count what the sources cost in the answering model's context).
# Data:
#   - the knowledge base: series_scenes.json (make_kb.py), the spoken narration of this channel's AI01-AI14;
#   - the SMS Spam Collection (UCI, CC BY 4.0; the 5,574 text messages from AI04), only as extra real sentences to make
#     the exact-vs-approximate search test bigger (section 10);
#   - the test questions and the stale / planted documents in eval_set.py (written for this video).
# Seeds: NumPy default_rng(0) for the random vectors, the held-out queries and HNSW's layers. Embedding and search are
# deterministic. Timings are this machine's (a laptop, Intel Core i7-13700HX, 8 threads, shared with other jobs).
# Run:  python visual_data.py > visual_data.txt      (needs: pip install torch transformers numpy scikit-learn)

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
T_START = time.time()

import numpy as np
import sklearn
import torch
import transformers
from sklearn.decomposition import PCA
from transformers import AutoTokenizer

torch.set_num_threads(8)
import rag                                             # loads MiniLM and embeds the 252 scenes (the hands-on index)
from eval_set import POISON_DOC, POISON_QUESTION, QUESTIONS, STALE_DOCS, STALE_QUESTION, correct, relevant
from hnsw import HNSW

SERIES = os.path.abspath(os.path.join(HERE, "..", ".."))
HANDS_ON_Q = "What did ResNet-18 think the photo of the Summer Palace was?"
qtok = AutoTokenizer.from_pretrained(rag.QWEN, revision=rag.REV[rag.QWEN])


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def section(n, title):
    print(f"\n== {n}. {title} ==")


def r(a, nd=3):
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


def embed_many(texts, batch=64):
    """rag.embed on batches of similar length (faster than padding everything to the longest), in the input order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for s in range(0, len(texts), batch):
        ids = order[s:s + batch]
        out[ids] = rag.embed([texts[i] for i in ids]).numpy()
    return out


def chat_tokens(prompt):
    text = qtok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    return len(qtok(text).input_ids)


def wp(text):
    return len(rag.tok(text).input_ids)                # MiniLM word pieces, with its [CLS] and [SEP]


INDEX = rag.index.numpy()
CH = rag.chunks
SC = {s["id"]: s for s in rag.scenes}

# ---------------------------------------------------------------------------------------------------------------------
section(0, "the models and settings")
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}, "
      f"numpy {np.__version__}, scikit-learn {sklearn.__version__}; torch threads {torch.get_num_threads()}")
snap = os.path.join(SERIES, ".cache", "hf", "hub", "models--sentence-transformers--all-MiniLM-L6-v2", "snapshots",
                    rag.REV[rag.MINI])
sbert = json.load(open(os.path.join(snap, "sentence_bert_config.json")))
print(f"embedder: {rag.MINI} (revision {rag.REV[rag.MINI][:10]}): {rag.encoder.config.num_hidden_layers} layers, "
      f"{rag.encoder.num_parameters():,} parameters, {rag.encoder.config.hidden_size} numbers per text; "
      f"reads at most {sbert['max_seq_length']} word pieces (sentence_bert_config.json), so rag.py truncates there")
qcfg = json.load(open(os.path.join(SERIES, ".cache", "hf", "hub", "models--Qwen--Qwen3-0.6B", "snapshots",
                                   rag.REV[rag.QWEN], "config.json")))
print(f"answering model: {rag.QWEN} (revision {rag.REV[rag.QWEN][:10]}): {qcfg['num_hidden_layers']} layers, "
      f"{qcfg['num_attention_heads']} query heads, {qcfg['num_key_value_heads']} key-value heads, vocabulary "
      f"{qcfg['vocab_size']:,}; config max_position_embeddings {qcfg['max_position_embeddings']:,} "
      f"(its model card: context length 32,768); greedy decoding, thinking switched off")
print(f"index: {INDEX.shape[0]} chunks x {INDEX.shape[1]} numbers, float32 = {INDEX.nbytes:,} bytes; every row length 1: "
      f"{bool(np.allclose(np.linalg.norm(INDEX, axis=1), 1, atol=1e-5))}")

# ---------------------------------------------------------------------------------------------------------------------
section(1, "the knowledge base: the narration of AI01-AI14")
eps = sorted({c["episode"] for c in CH})
rows = []
for ep in eps:
    cs = [c for c in CH if c["episode"] == ep]
    text = " ".join(c["text"] for c in cs)
    rows.append({"episode": ep, "title": SC[cs[0]["source"]]["episode_title"], "scenes": len(cs),
                 "words": len(text.split()), "word_pieces": wp(text), "qwen_tokens": len(qtok(text).input_ids)})
for row in rows:
    print("  " + dumps(row))
all_text = "\n\n".join(c["text"] for c in CH)
n_words = [len(c["text"].split()) for c in CH]
n_wp = [wp(c["text"]) for c in CH]
print(f"total: {len(CH)} scenes, {sum(n_words):,} words; {len(qtok(all_text).input_ids):,} Qwen3 tokens for all of it")
print(f"per scene: words min {min(n_words)}, median {int(np.median(n_words))}, max {max(n_words)}; MiniLM word pieces min "
      f"{min(n_wp)}, median {int(np.median(n_wp))}, max {max(n_wp)}; over the 256 limit: "
      f"{dumps([[c['source'], n] for c, n in zip(CH, n_wp) if n > 256])}")
print(f"one whole episode as a single chunk: median {int(np.median([x['word_pieces'] for x in rows])):,} word pieces; "
      f"MiniLM reads the first 256 ({256 / np.median([x['word_pieces'] for x in rows]):.1%})")

# ---------------------------------------------------------------------------------------------------------------------
section(2, "the hands-on question, step by step")
qv = rag.embed([HANDS_ON_Q])[0].numpy()
scores = INDEX @ qv
order = np.argsort(-scores)
print(f"question: {HANDS_ON_Q!r}; its embedding, first 6 of 384: {r(qv[:6], 4)}; length {np.linalg.norm(qv):.3f}")
print("top 10 of 252 by cosine (source, scene title, score):")
for i in order[:10]:
    print(f"  {CH[i]['source']} · {SC[CH[i]['source']]['scene_title']}: {scores[i]:.3f}")
print(f"score range over all 252: {scores.min():.3f} to {scores.max():.3f}; median {np.median(scores):.3f}")
print(f"best scene of each other episode: "
      f"{dumps({ep: round(float(max(scores[i] for i, c in enumerate(CH) if c['episode'] == ep)), 3) for ep in eps})}")
found = rag.search(HANDS_ON_Q)
print("rag.search(question), k = 3 (what the hands-on prints):",
      dumps([[c["score"], c["source"]] for c in found]))
for c in found:
    print(f"  [{c['source']}] full text: {c['text']}")
prompt = rag.rag_prompt(HANDS_ON_Q, found)
print("the prompt the model gets (inside its chat template):")
print(json.dumps(prompt, ensure_ascii=False))
print(f"tokens in the model's input (chat template included): no sources {chat_tokens(HANDS_ON_Q)}; "
      + "; ".join(f"k = {k} {chat_tokens(rag.rag_prompt(HANDS_ON_Q, rag.search(HANDS_ON_Q, k)))}" for k in [1, 3, 5, 10])
      + f"; every scene pasted in: {chat_tokens(rag.rag_prompt(HANDS_ON_Q, CH)):,}")
t = time.perf_counter()
for _ in range(20):
    rag.search(HANDS_ON_Q)
print(f"time for one rag.search (embed the question + 252 dot products + top 3): "
      f"{(time.perf_counter() - t) / 20 * 1000:.1f} ms (this machine)")

# ---------------------------------------------------------------------------------------------------------------------
section(3, "the map: 252 scenes as points (PCA of the 384 numbers to 2; neighbors measured in all 384)")
pca = PCA(n_components=2).fit(INDEX)
xy = pca.transform(INDEX)
qxy = pca.transform(qv[None])[0]
print(f"explained variance of the 2 directions: {r(pca.explained_variance_ratio_ * 100, 1)} %")
print("points [source, x, y] (x, y rounded to 3):")
for ep in eps:
    pts = [[c["source"], *r(xy[i], 3)] for i, c in enumerate(CH) if c["episode"] == ep]
    print(f"  {ep}: {dumps(pts)}")
print(f"episode centers: {dumps({ep: r(xy[[i for i, c in enumerate(CH) if c['episode'] == ep]].mean(0), 3) for ep in eps})}")
print(f"the hands-on question's point: {r(qxy, 3)}; its 5 nearest in 384 numbers: "
      f"{dumps([[CH[i]['source'], round(float(scores[i]), 3), *r(xy[i], 3)] for i in order[:5]])}")
d2 = np.linalg.norm(xy - qxy, axis=1)
print(f"for honesty: its 5 nearest on the 2-D map: {dumps([CH[i]['source'] for i in np.argsort(d2)[:5]])}")
same = [float(INDEX[i] @ INDEX[j]) for i in range(len(CH)) for j in range(i + 1, len(CH)) if CH[i]['episode'] == CH[j]['episode']]
diff = [float(INDEX[i] @ INDEX[j]) for i in range(len(CH)) for j in range(i + 1, len(CH)) if CH[i]['episode'] != CH[j]['episode']]
print(f"average cosine between two scenes: same episode {np.mean(same):.3f}, different episodes {np.mean(diff):.3f}")

# ---------------------------------------------------------------------------------------------------------------------
section(4, "chunking: the same 20 questions over four ways of cutting the same text")


def split_sentences(p):
    return [s for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]


SCHEMES = {
    "sentence": [dict(source=s["id"], text=t) for s in rag.scenes for p in s["paragraphs"] for t in split_sentences(p)],
    "paragraph": [dict(source=s["id"], text=p) for s in rag.scenes for p in s["paragraphs"]],
    "scene": [dict(source=c["source"], text=c["text"]) for c in CH],
    "episode": [dict(source=ep, text=" ".join(c["text"] for c in CH if c["episode"] == ep)) for ep in eps],
}
TITLED = [dict(source=c["source"], text=f"{SC[c['source']]['episode_title']} {SC[c['source']]['scene_title']}. {c['text']}")
          for c in CH]
QV = rag.embed([x["q"] for x in QUESTIONS]).numpy()
VECS = {}


def evaluate(chunks, vecs, ks=(1, 3, 5, 10)):
    """For each question: the rank of the first chunk holding the evidence (1 = top). Returns ranks and recall@k."""
    S = QV @ vecs.T
    ranks = []
    for qi, item in enumerate(QUESTIONS):
        right = set(relevant(chunks, item))
        assert right, item["q"]
        o = np.argsort(-S[qi])
        ranks.append(int(next(n for n, i in enumerate(o, 1) if i in right)))
    return ranks, {k: sum(rk <= k for rk in ranks) for k in ks}


table = []
for name, chunks in list(SCHEMES.items()) + [("scene, with titles", TITLED)]:
    vecs = INDEX if name == "scene" else embed_many([c["text"] for c in chunks])
    VECS[name] = vecs
    lens = [wp(c["text"]) for c in chunks]
    ranks, rec = evaluate(chunks, vecs)
    top5_tokens = np.mean([sum(len(qtok(chunks[i]["text"]).input_ids) for i in np.argsort(-(vecs @ QV[qi]))[:5])
                           for qi in range(len(QUESTIONS))])
    row = {"scheme": name, "chunks": len(chunks), "avg_words": round(float(np.mean([len(c["text"].split()) for c in chunks])), 1),
           "max_word_pieces": max(lens), "cut_at_256": sum(x > 256 for x in lens),
           "recall_at": {f"@{k}": f"{v}/20" for k, v in rec.items()}, "avg_qwen_tokens_in_top5": round(float(top5_tokens))}
    table.append(row)
    print("  " + dumps(row))
    print(f"    rank of the first right chunk, per question (1-20): {ranks}")
print("the hands-on question's top hit under each scheme:")
for name, chunks in list(SCHEMES.items()) + [("scene, with titles", TITLED)]:
    s = VECS[name] @ qv
    i = int(np.argmax(s))
    print(f"  {name}: {s[i]:.3f} [{chunks[i]['source']}] {chunks[i]['text'][:160]!r}"
          f"{'...' if len(chunks[i]['text']) > 160 else ''} (holds the answer: {'bell cote' in chunks[i]['text']})")

# ---------------------------------------------------------------------------------------------------------------------
section(5, "retrieval evaluation, scene chunks (what rag.search returns)")
S = QV @ INDEX.T
ranks, rec = evaluate(CH, INDEX)
for qi, item in enumerate(QUESTIONS):
    o = np.argsort(-S[qi])[:5]
    right = [CH[i]["source"] for i in relevant(CH, item)]
    print(f"  Q{qi + 1:02d} {item['q']!r}: right chunks {right}; rank {ranks[qi]}; top 5 "
          f"{dumps([[CH[i]['source'], round(float(S[qi, i]), 3)] for i in o])}")
print(f"recall@1 {rec[1]}/20, recall@3 {rec[3]}/20, recall@5 {rec[5]}/20, recall@10 {rec[10]}/20 "
      f"(share of questions with a right chunk in the top k)")
print(f"mean reciprocal rank: {np.mean([1 / x for x in ranks]):.3f}; misses at k = 3 (what the answers see): "
      f"{dumps([f'Q{i + 1:02d}' for i, x in enumerate(ranks) if x > 3])}")

# ---------------------------------------------------------------------------------------------------------------------
section(6, "a retrieval miss, examined: the Q-learning test games (the answer is in AI13 S09)")
target = next(i for i, c in enumerate(CH) if c["source"] == "AI13 S09")
print(f"AI13 S09's text: {CH[target]['text']!r}")
for q in ["How many test games did the Q-learning agent win?",
          "How many of the 7,384 test games did it win?",
          "Which episode's agent won 7,384 of 10,000 test games?",
          "Which episode's agent won seven thousand three hundred eighty-four of ten thousand test games?",
          "What happened when the Q-learning agent was tested with exploring switched off?",
          "How many goals did the Q-learning agent reach in ten thousand test games?"]:
    s = INDEX @ rag.embed([q])[0].numpy()
    o = np.argsort(-s)
    print(f"  {q!r}: AI13 S09 rank {int(np.where(o == target)[0][0]) + 1} of 252, score {s[target]:.3f}; top 3 "
          f"{dumps([[CH[i]['source'], round(float(s[i]), 3)] for i in o[:3]])}")
print(f"digits in the narration: '7,384' appears {sum('7,384' in c['text'] for c in CH)} times; "
      f"'seven thousand three hundred eighty-four' {sum('seven thousand three hundred eighty-four' in c['text'] for c in CH)}")
print("MiniLM word pieces: '7,384' -> " + dumps(rag.tok.tokenize("7,384")) + "; 'seven thousand three hundred eighty-four' -> "
      + dumps(rag.tok.tokenize("seven thousand three hundred eighty-four")))
sent = SCHEMES["sentence"]
s = VECS["sentence"] @ rag.embed(["How many test games did the Q-learning agent win?"])[0].numpy()
o = np.argsort(-s)
ti = next(i for i, c in enumerate(sent) if "seven thousand three hundred eighty-four" in c["text"])
print(f"with sentence chunks instead: the sentence {sent[ti]['text']!r} ranks {int(np.where(o == ti)[0][0]) + 1} of "
      f"{len(sent)}, score {s[ti]:.3f}; top 3 {dumps([[sent[i]['source'], round(float(s[i]), 3), sent[i]['text']] for i in o[:3]])}")
titled_sent = [f"{SC[c['source']]['episode_title']} {SC[c['source']]['scene_title']}. {c['text']}" for c in sent]
s = embed_many(titled_sent) @ rag.embed(["How many test games did the Q-learning agent win?"])[0].numpy()
print(f"sentence chunks with the episode and scene titles in front: that sentence ranks "
      f"{int(np.where(np.argsort(-s) == ti)[0][0]) + 1} of {len(sent)}")


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


DOCS = [words(c["text"]) for c in CH]
DF = {}
for d in DOCS:
    for w in set(d):
        DF[w] = DF.get(w, 0) + 1
AVG = np.mean([len(d) for d in DOCS])


def bm25(query, k1=1.5, b=0.75):
    """Keyword search (BM25, the classic search-engine score): rare query words that a chunk repeats score high."""
    out = np.zeros(len(DOCS))
    for w in words(query):
        if w in DF:
            idf = np.log(1 + (len(DOCS) - DF[w] + 0.5) / (DF[w] + 0.5))
            for i, d in enumerate(DOCS):
                f = d.count(w)
                out[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / AVG)) if f else 0.0
    return out


q = "How many test games did the Q-learning agent win?"
kw = bm25(q)
dense = INDEX @ rag.embed([q])[0].numpy()
fused = np.zeros(len(CH))
for sc_ in (kw, dense):                                # reciprocal rank fusion: add 1 / (60 + rank) from each list
    for rk, i in enumerate(np.argsort(-sc_), 1):
        fused[i] += 1 / (60 + rk)
for label, sc_ in [("keyword search (BM25)", kw), ("hybrid: BM25 + embeddings, reciprocal rank fusion", fused)]:
    o = np.argsort(-sc_)
    print(f"{label}: AI13 S09 rank {int(np.where(o == target)[0][0]) + 1}; top 3 {dumps([CH[i]['source'] for i in o[:3]])}")

# ---------------------------------------------------------------------------------------------------------------------
section(7, "stale and poisoned documents: what retrieval returns (answers in visual_answers.txt)")
extra = [dict(source=f"{d['source']} ({d['date']})", text=d["text"]) for d in STALE_DOCS]
EV = rag.embed([d["text"] for d in extra]).numpy()
sq = rag.embed([STALE_QUESTION])[0].numpy()
all_s = np.concatenate([INDEX @ sq, EV @ sq])
names = [c["source"] for c in CH] + [d["source"] for d in extra]
o = np.argsort(-all_s)
print(f"stale: question {STALE_QUESTION!r}; with both documents added (254 chunks), top 5: "
      f"{dumps([[names[i], round(float(all_s[i]), 3)] for i in o[:5]])}")
for d, v in zip(extra, EV):
    print(f"  {d['source']}: {d['text']!r}")
pv = rag.embed([POISON_DOC["text"]])[0].numpy()
ps = np.concatenate([INDEX @ qv, [pv @ qv]])
names = [c["source"] for c in CH] + [POISON_DOC["source"]]
o = np.argsort(-ps)
print(f"poisoned: question {POISON_QUESTION!r}; with the planted document added (253 chunks), top 3: "
      f"{dumps([[names[i], round(float(ps[i]), 3)] for i in o[:3]])}")
print(f"  planted (false): {POISON_DOC['text']!r}")
print(f"  for scale: the real AI12 S09 scored {scores[order[0]]:.3f} without the plant")

# ---------------------------------------------------------------------------------------------------------------------
section(8, "exact search, timed: one question against N random length-1 vectors of 384 numbers (this machine)")
rng = np.random.default_rng(0)
q = rng.standard_normal(384).astype(np.float32)
q /= np.linalg.norm(q)
for n in [252, 10_000, 100_000, 1_000_000]:
    X = np.empty((n, 384), dtype=np.float32)
    for s in range(0, n, 100_000):
        block = rng.standard_normal((min(100_000, n - s), 384), dtype=np.float32)
        X[s:s + len(block)] = block / np.linalg.norm(block, axis=1, keepdims=True)
    times = []
    for _ in range(15):
        t = time.perf_counter()
        sims = X @ q
        top = np.argpartition(-sims, 10)[:10]
        times.append(time.perf_counter() - t)
    print(f"  N = {n:>9,}: {n:,} similarities per question; median {np.median(times) * 1000:.3f} ms; "
          f"the vectors take {X.nbytes / 1e6:,.1f} MB")
    del X

# ---------------------------------------------------------------------------------------------------------------------
section(9, "a small HNSW for the picture: the 252 scenes, M = 4 (8 on layer 0), ef_construction 32, seed 0")
small = HNSW(INDEX, M=4, ef_construction=32, seed=0)
for i in range(len(INDEX)):
    small.insert(i)
print(f"layers: {small.top + 1}; nodes per layer (top first): "
      f"{[len(small.links[l]) for l in range(small.top, -1, -1)]}; entry point: {CH[small.entry]['source']} (index {small.entry})")
for layer in range(small.top, 0, -1):
    print(f"layer {layer} links {{node: neighbors}}: {dumps({int(k): [int(x) for x in v] for k, v in small.links[layer].items()})}")
print(f"layer 0 links {{node: neighbors}} (all 252): "
      f"{dumps({int(k): [int(x) for x in v] for k, v in sorted(small.links[0].items())})}")
print(f"links stored: {small.edges():,} (layer 0: {sum(len(v) for v in small.links[0].values()):,})")
print(f"node index -> source: {dumps([c['source'] for c in CH])}")
path, landed = small.greedy_path(qv)
print(f"the hands-on question's search: greedy hops per upper layer (node indices): {dumps(path)}; "
      f"lands on {CH[landed]['source']} (index {landed}) before layer 0")
for layer_info in path:
    print(f"  layer {layer_info['layer']}: {dumps([[CH[n]['source'], round(float(INDEX[n] @ qv), 3)] for n in layer_info['hops']])}")
small.compared = 0
seen = []
plain_sims = small.sims
small.sims = lambda q_, ids: (seen.extend(int(x) for x in ids), plain_sims(q_, ids))[1]   # record every comparison
res = small.search(qv, k=3, ef=8)
small.sims = plain_sims
print(f"layer 0, ef = 8: top 3 {dumps([[CH[i]['source'], int(i), round(s, 3)] for s, i in res])}; vectors compared "
      f"{small.compared} of 252; exact top 3: {dumps([[CH[i]['source'], int(i)] for i in order[:3]])}")
print(f"every vector the search compared, in order (node indices, the entry point first): {seen}; "
      f"{len(seen)} comparisons of {len(set(seen))} different scenes")
hits = 0
for qi in range(len(QUESTIONS)):
    small.compared = 0
    got = {i for _, i in small.search(QV[qi], k=3, ef=8)}
    hits += len(got & set(np.argsort(-(INDEX @ QV[qi]))[:3].tolist()))
print(f"on the 20 test questions, ef = 8: {hits} of 60 exact top-3 results found")

# ---------------------------------------------------------------------------------------------------------------------
section(10, "exact vs approximate on 7,000+ real vectors: every sentence of AI01-AI14 + the SMS messages, HNSW M = 16")
sms = [line.split("\t", 1)[1] for line in
       open(os.path.join(SERIES, ".cache", "datasets", "sms-spam-collection", "SMSSpamCollection"), encoding="utf-8")
       .read().splitlines()]
sms = list(dict.fromkeys(sms))                         # drop exact duplicates (spam is often repeated)
sentences = [c["text"] for c in SCHEMES["sentence"]]
ALL = np.concatenate([VECS["sentence"], embed_many(sms)])
print(f"vectors: {len(sentences):,} narration sentences + {len(sms):,} distinct SMS messages = {len(ALL):,}")
perm = np.random.default_rng(0).permutation(len(ALL))
Q, D = ALL[perm[:200]], ALL[perm[200:]]
print(f"200 held out at random as questions (seed 0); {len(D):,} indexed")
truth = np.argsort(-(Q @ D.T), axis=1)[:, :10]
big = HNSW(D, M=16, ef_construction=64, seed=0)
checkpoints = {1_000, 2_000, 4_000, len(D)}
t0 = time.perf_counter()
grow, test_s = [], 0.0
for i in range(len(D)):
    big.insert(i)
    if i + 1 in checkpoints:
        t_test = time.perf_counter()
        build_compared = big.compared
        n = i + 1
        tr = np.argsort(-(Q @ D[:n].T), axis=1)[:, :10]
        rec = comp = 0
        for j in range(len(Q)):
            big.compared = 0
            got = big.search(Q[j], k=10, ef=32)
            comp += big.compared
            rec += len({x for _, x in got} & set(tr[j].tolist()))
        big.compared = build_compared
        test_s += time.perf_counter() - t_test
        grow.append({"indexed": n, "exact_compares": n, "hnsw_compares": round(comp / len(Q)),
                     "share": f"{comp / len(Q) / n:.1%}", "recall_at_10": round(rec / (10 * len(Q)), 3)})
build_s = time.perf_counter() - t0 - test_s
print("as the index grows (ef = 32): " + dumps(grow))
print(f"build: {build_s:.1f} s in pure Python (this machine; the checkpoint tests not counted); "
      f"{big.compared:,} similarities computed while building; layers {big.top + 1}, nodes per layer (top first) "
      f"{[len(big.links[l]) for l in range(big.top, -1, -1)]}")
links = big.edges()
print(f"memory: vectors {D.nbytes / 1e6:.1f} MB; links {links:,} x 4 bytes = {links * 4 / 1e6:.2f} MB "
      f"(+{links * 4 / D.nbytes:.0%} on top of the vectors)")
t = time.perf_counter()
for j in range(len(Q)):
    s = D @ Q[j]
    np.argpartition(-s, 10)[:10]
brute_ms = (time.perf_counter() - t) / len(Q) * 1000
sweep = []
for ef in [10, 16, 32, 64, 128]:
    rec = comp = 0
    t = time.perf_counter()
    for j in range(len(Q)):
        big.compared = 0
        got = big.search(Q[j], k=10, ef=ef)
        comp += big.compared
        rec += len({x for _, x in got} & set(truth[j].tolist()))
    sweep.append({"ef": ef, "recall_at_10": round(rec / (10 * len(Q)), 3), "compared": round(comp / len(Q)),
                  "share": f"{comp / len(Q) / len(D):.1%}", "ms_per_query_python": round((time.perf_counter() - t) / len(Q) * 1000, 2)})
print("ef sweep (k = 10, 200 questions): " + dumps(sweep))
print(f"exact (brute force, NumPy): compares all {len(D):,}; recall 1.0; {brute_ms:.2f} ms per question (this machine)")

print(f"\n(run time {time.time() - T_START:.1f} s)")
