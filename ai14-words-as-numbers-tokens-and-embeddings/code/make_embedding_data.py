# AI14: convert the episode's real outputs into remotion/src/episodes/ai14/data.ts.
# Parses visual_data.txt (sections 0-15), output_tokens_embeddings.txt and the hands-on tokens_and_embeddings.py (verbatim), plus
# AI01's printed GPT-2 tokens of 'Why is the sky blue?' (§6 prints only their IDs), and re-checks them against each other wherever
# a number appears twice:
#   §0  50,257 = 256 + 50,000 + 1; the table 50,257 x 768 = 38,597,376 = 31.0% of 124,439,808; Qwen3 151,643 + 26 = 151,669 and its
#       table 151,936 x 1,024; MiniLM's 384 against §13 and the hands-on;
#   §1  every split re-joins to its text; the r positions and per-token r counts re-counted from the letters; ' strawberry' 41236 in
#       the question; the 'what the model receives' IDs; the spelled-out r tokens; the hands-on's tokens, IDs and r counts;
#   §2  1.335 tokens per word, 0.749 words per token, 4.35 characters per token re-divided;
#   §3  vocabulary = 26 + merges at every checkpoint; the curve's points against the checkpoint table; merges 1-30 re-applied to
#       every printed word's letters and compared with its printed splits after 0-25 merges; every split re-joins to the word; the
#       merges that build 'strawberry' against the printed splits; counts decreasing;
#   §4  the bytes are the text's UTF-8; GPT-2's 'Strawberry 🍓' IDs = 'Strawberry' (§1) + the emoji's bytes;
#   §5  every split re-joins to its text, the token counts;
#   §6  characters, UTF-8 bytes and token counts re-counted; the English IDs against AI01's printed tokens and S04;
#   §7  the one-hot row = row 1831; rows 301 / 1831 / 8396 against §1's IDs;
#   §8  dot / (length x length) = cosine, the angles = arccos, distance^2 = 2 - 2 x cosine, ' dog' in the cosine list, the lengths;
#   §9  ' queen' in ' king''s list vs §10;
#   §10 rank and cosine of the wanted word against the top-5 lists; inputs-included lists;
#   §11 the printed centers = the mean of each group's points; 4 groups x 8 = 32;
#   §13 the 6 x 6 matrix symmetric with 1.0 on the diagonal and equal to the pairs' 3-decimal cosines rounded; the average of the
#       printed first-4 vectors and the scaled average; the ranges against the pairs; the search ranked; the hands-on's three
#       cosines against the pairs;
#   §15 she - he = the printed difference; sorted.
# With the two script files it also checks that the strings the scripts quote (chips, counters, lists, readouts, the hands-on's
# output) are exactly what the data gives, and that every number the narration speaks rounds from the data.
#
# Do NOT re-run visual_data.py or tokens_and_embeddings.py: the narration was written against these saved outputs. This only reads.
#
#   python -I make_embedding_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>] [<AI01 visual_data.txt>]
#
# Standard library only.

import ast
import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]
AI01_VD = Path(sys.argv[5]) if len(sys.argv) > 5 else CODE.resolve().parent.parent / "ai01-what-happens-when-you-ask-chatgpt" / "code" / "visual_data.txt"


def read(path):
    return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read(CODE / "visual_data.txt")
out_te = read(CODE / "output_tokens_embeddings.txt")
hands_py = read(CODE / "tokens_and_embeddings.py")
ai01 = read(AI01_VD)

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    if cur is not None and line.strip() and not line.startswith("(run time"):
        sec[cur].append(line)
assert sorted(sec) == list(range(16)), sorted(sec)


def find(s, pattern):
    """The first line of section s matching `pattern` (regex) and its match."""
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def findall(s, pattern):
    return [(line, m) for line in sec[s] for m in [re.search(pattern, line)] if m]


def jafter(line, marker):
    """The JSON list or dict that starts right after `marker` (balanced brackets; strings may hold brackets)."""
    i = line.index(marker) + len(marker)
    while line[i] == " ":
        i += 1
    return jat(line, i)


def jat(line, i):
    depth = 0
    in_str = False
    esc = False
    for j in range(i, len(line)):
        ch = line[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                return json.loads(line[i:j + 1])
    raise AssertionError(f"unbalanced at {i}: {line}")


def raw_nums(text):
    """'[0.075, -0.117]' -> ['0.075', '-0.117'] (the printed strings, exactly)."""
    t = text.strip()
    assert t[0] == "[" and t[-1] == "]", t
    return [x.strip() for x in t[1:-1].split(",")]


def raw_list_after(line, marker):
    i = line.index(marker) + len(marker)
    j = line.index("]", i)
    return raw_nums(line[i:j + 1].strip())


def inum(s):
    return int(s.replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def rnd(text, places):
    """Round a printed decimal string half-up (Decimal) to `places` decimals, as a string."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(text).quantize(q, rounding=ROUND_HALF_UP))


def show(text, places):
    """A printed decimal shown with exactly `places` decimals: padded with zeros when shorter (exact), rounded half-up when
    longer (a derived display, e.g. 0.778 -> '0.78')."""
    return rnd(text, places)


def minus(s):
    return s.replace("-", "−")


def dot(s):
    """A token as the script writes it: a leading space as '·'."""
    return ("·" + s[1:]) if s.startswith(" ") else s


def close(a, b, tol):
    return abs(a - b) <= tol + 1e-12


info = []

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the models and their sizes
line, m = find(0, r"^python (\S+), torch (\S+), transformers (\S+), tokenizers (\S+), numpy (\S+), scikit-learn (\S+)$")
VERSIONS = dict(zip(["python", "torch", "transformers", "tokenizers", "numpy", "sklearn"], m.groups()))
line, m = find(0, r"^GPT-2 merges\.txt: header '([^']+)'; first 5 merges (\[.*\]) \('Ġ' marks a leading space\)$")
MERGES_HEADER = m.group(1)
FIRST_MERGES = ast.literal_eval(m.group(2))
assert MERGES_HEADER == "#version: 0.2" and FIRST_MERGES == ["Ġ t", "Ġ a", "h e", "i n", "r e"], FIRST_MERGES
line, m = find(0, r"^GPT-2 tokenizer: byte-level BPE; vocabulary ([\d,]+) = (\d+) single-byte tokens \+ ([\d,]+) merges \+ (\d+) special token '([^']+)' \(ID (\d+)\)$")
G_VOCAB, G_BYTES, G_MERGES, G_SPECIAL, G_SPECIAL_TOK, G_SPECIAL_ID = inum(m.group(1)), int(m.group(2)), inum(m.group(3)), int(m.group(4)), m.group(5), int(m.group(6))
assert G_BYTES + G_MERGES + G_SPECIAL == G_VOCAB == 50257 and G_SPECIAL_ID == G_VOCAB - 1
line, m = find(0, r"^GPT-2 small: ([\d,]+) parameters; token embedding table \(wte\) \[(\d+), (\d+)\] = ([\d,]+) numbers \(([\d.]+)% of the model\); (\d+) layers; context ([\d,]+) tokens$")
G_PARAMS, G_ROWS, G_COLS, G_TABLE, G_TABLE_PCT, G_LAYERS, G_CONTEXT = inum(m.group(1)), int(m.group(2)), int(m.group(3)), inum(m.group(4)), m.group(5), int(m.group(6)), inum(m.group(7))
assert G_ROWS == G_VOCAB and G_ROWS * G_COLS == G_TABLE and f"{G_TABLE / G_PARAMS:.1%}" == G_TABLE_PCT + "%"
line, m = find(0, r"^all-MiniLM-L6-v2 \(revision (\w+)\): WordPiece tokenizer, vocabulary ([\d,]+), lowercases text; (\d+) layers; (\d+) numbers per token and per sentence; ([\d,]+) parameters$")
M_REV, M_VOCAB, M_LAYERS, M_DIMS, M_PARAMS = m.group(1), inum(m.group(2)), int(m.group(3)), int(m.group(4)), inum(m.group(5))
line, m = find(0, r"modules (\[.*?\]); max_seq_length (\d+) word pieces; training data listed in data_config\.json: (\d+) files, ([\d,]+) lines \(pairs\)$")
M_MODULES, M_MAXSEQ, M_FILES, M_PAIRS = ast.literal_eval(m.group(1)), int(m.group(2)), int(m.group(3)), inum(m.group(4))
line, m = find(0, r"^Qwen3 tokenizer \(from ([^,]+), revision (\w+)\): byte-level BPE; ([\d,]+) tokens \(([\d,]+) regular \+ (\d+) special\)$")
Q_FROM, Q_REV, Q_VOCAB, Q_REGULAR, Q_SPECIAL = m.group(1), m.group(2), inum(m.group(3)), inum(m.group(4)), int(m.group(5))
assert Q_REGULAR + Q_SPECIAL == Q_VOCAB
line, m = find(0, r"Qwen3-0\.6B config: embedding table ([\d,]+) x ([\d,]+) = ([\d,]+) numbers")
Q_ROWS, Q_COLS, Q_TABLE = inum(m.group(1)), inum(m.group(2)), inum(m.group(3))
assert Q_ROWS * Q_COLS == Q_TABLE and Q_ROWS > Q_VOCAB

MODELS = {
    "versions": VERSIONS,
    "gpt2": {
        "name": "gpt2", "tokenizer": "byte-level BPE", "vocab": G_VOCAB, "vocabText": fmt_int(G_VOCAB), "byteTokens": G_BYTES, "merges": G_MERGES,
        "mergesText": fmt_int(G_MERGES), "special": G_SPECIAL, "specialToken": G_SPECIAL_TOK, "specialId": G_SPECIAL_ID,
        "mergesHeader": MERGES_HEADER, "firstMerges": FIRST_MERGES,
        "params": G_PARAMS, "paramsText": fmt_int(G_PARAMS), "tableRows": G_ROWS, "tableCols": G_COLS, "tableNumbers": G_TABLE,
        "tableNumbersText": fmt_int(G_TABLE), "tablePctText": G_TABLE_PCT, "layers": G_LAYERS, "context": G_CONTEXT, "contextText": fmt_int(G_CONTEXT),
    },
    "minilm": {
        "name": "all-MiniLM-L6-v2", "revision": M_REV, "tokenizer": "WordPiece", "vocab": M_VOCAB, "vocabText": fmt_int(M_VOCAB), "lowercases": True,
        "layers": M_LAYERS, "dims": M_DIMS, "params": M_PARAMS, "paramsText": fmt_int(M_PARAMS), "modules": M_MODULES, "maxSeqLength": M_MAXSEQ,
        "trainFiles": M_FILES, "trainPairs": M_PAIRS, "trainPairsText": fmt_int(M_PAIRS),
    },
    "qwen3": {
        "from": Q_FROM, "revision": Q_REV, "tokenizer": "byte-level BPE", "vocab": Q_VOCAB, "vocabText": fmt_int(Q_VOCAB), "regular": Q_REGULAR,
        "special": Q_SPECIAL, "tableRows": Q_ROWS, "tableCols": Q_COLS, "tableNumbers": Q_TABLE, "tableNumbersText": fmt_int(Q_TABLE),
    },
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 strawberry
line, m = find(1, r"^the word: '(\w+)'; letters: (\d+); r's: (\d+) \(at positions (\[.*\])\)$")
WORD, LETTERS, RCOUNT, RPOS = m.group(1), int(m.group(2)), int(m.group(3)), json.loads(m.group(4))
assert WORD == "strawberry" and len(WORD) == LETTERS and WORD.count("r") == RCOUNT
assert RPOS == [i + 1 for i, c in enumerate(WORD) if c == "r"] == [3, 8, 9]


def splits_of(prefix):
    """{text: [[token, id], ...]} for lines '<prefix> '<repr>': [[...]]' in §1."""
    res = {}
    for line in sec[1]:
        mm = re.match(r"^" + re.escape(prefix) + r" ('(?:[^'\\]|\\.)*'): (\[\[.*\]\])$", line)
        if mm:
            text = ast.literal_eval(mm.group(1))
            toks = json.loads(mm.group(2))
            assert "".join(t for t, _ in toks).lower() == text.lower() or prefix.startswith("MiniLM"), (prefix, text, toks)
            res[text] = [[t, i] for t, i in toks]
    return res


G1 = splits_of("GPT-2")
Q1 = splits_of("Qwen3")
M1 = splits_of("MiniLM (WordPiece, lowercased)")
assert list(G1) == ["strawberry", " strawberry", "Strawberry", " Strawberry", "STRAWBERRY", "strawberries", " strawberries"], list(G1)
assert list(Q1) == ["strawberry", " strawberry", "STRAWBERRY", "strawberries"] and list(M1) == ["strawberry", "Strawberry", "STRAWBERRY", "strawberries"]
for text, toks in list(G1.items()) + list(Q1.items()):
    assert "".join(t for t, _ in toks) == text, (text, toks)
for text, toks in M1.items():
    assert "".join(t.replace("##", "") for t, _ in toks) == text.lower(), (text, toks)
assert G1["strawberry"] == [["st", 301], ["raw", 1831], ["berry", 8396]] and G1[" strawberry"] == [[" strawberry", 41236]]
assert G1["Strawberry"][1:] == G1["strawberry"][1:] and G1["Strawberry"][0] != G1["strawberry"][0]
line, m = find(1, r"^GPT-2 'strawberry', r's per token: (\[\[.*\]\]) ; letters per token: (\[.*\])$")
R_PER = json.loads(m.group(1))
LET_PER = json.loads(m.group(2))
assert R_PER == [[t, t.count("r")] for t, _ in G1["strawberry"]] and sum(c for _, c in R_PER) == RCOUNT
assert LET_PER == [len(t) for t, _ in G1["strawberry"]] and sum(LET_PER) == LETTERS
# the r positions fall in the tokens as counted: st (1-2), raw (3-5), berry (6-10)
bounds = []
p = 0
for t, _ in G1["strawberry"]:
    bounds.append((p + 1, p + len(t)))
    p += len(t)
assert [sum(1 for q in RPOS if a <= q <= b) for a, b in bounds] == [c for _, c in R_PER]

QUESTIONS = []
for line in sec[1]:
    mm = re.match(r"^GPT-2 (\"[^\"]*\"|'(?:[^'\\]|\\.)*'): (\d+) tokens (\[\[.*\]\])$", line)
    if mm:
        QUESTIONS.append({"text": ast.literal_eval(mm.group(1)), "n": int(mm.group(2)), "tokens": json.loads(mm.group(3))})
recv = [json.loads(l.split("what the model receives: ")[1]) for l in sec[1] if "what the model receives:" in l]
assert len(QUESTIONS) == 2 and len(recv) == 2
for q, ids in zip(QUESTIONS, recv):
    assert len(q["tokens"]) == q["n"] and "".join(t for t, _ in q["tokens"]) == q["text"] and [i for _, i in q["tokens"]] == ids
    q["ids"] = ids
ASK, ASK_WORD = QUESTIONS
assert ASK["text"] == "How many r's are in strawberry?" and [" strawberry", 41236] in ASK["tokens"]
assert ASK_WORD["tokens"][9:12] == G1["strawberry"]
line, m = find(1, r"^GPT-2 spelled out '([a-z ]+)': (\d+) tokens (\[\[.*\]\])$")
SPELLED_TEXT, SPELLED_N, SPELLED_G = m.group(1), int(m.group(2)), json.loads(m.group(3))
line, m = find(1, r"^  r tokens in it: (\d+)$")
SPELLED_R = int(m.group(1))
line, m = find(1, r"^Qwen3 spelled out '([a-z ]+)': (\d+) tokens (\[\[.*\]\])$")
SPELLED_Q = json.loads(m.group(3))
assert SPELLED_TEXT == " ".join(WORD) and len(SPELLED_G) == SPELLED_N == 10 and "".join(t for t, _ in SPELLED_G) == SPELLED_TEXT
assert SPELLED_R == RCOUNT == sum(1 for t, _ in SPELLED_G if t.strip() == "r") and "".join(t for t, _ in SPELLED_Q) == SPELLED_TEXT

VARIANT_KEYS = {"strawberry": "plain", " strawberry": "space", "Strawberry": "cap", " Strawberry": "capSpace", "STRAWBERRY": "upper", "strawberries": "plural", " strawberries": "pluralSpace"}


def variants(d):
    return {VARIANT_KEYS[k]: {"text": k, "tokens": v} for k, v in d.items()}


STRAWBERRY = {
    "word": WORD, "letters": LETTERS, "char": "r", "count": RCOUNT, "positions": RPOS,
    "counts": R_PER, "lettersPerToken": LET_PER,
    "gpt2": variants(G1), "qwen3": variants(Q1), "minilm": variants(M1),
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 the corpus
line, m = find(2, r"^(\d+) episodes, (\d+) paragraphs, ([\d,]+) words, ([\d,]+) characters$")
C_EPS, C_PARAS, C_WORDS, C_CHARS = int(m.group(1)), int(m.group(2)), inum(m.group(3)), inum(m.group(4))
line, m = find(2, r"^as characters: ([\d,]+) steps from a list of (\d+) different characters; as whole words \(split at spaces, as written\): ([\d,]+) steps from a list of ([\d,]+) different words")
assert inum(m.group(1)) == C_CHARS and inum(m.group(3)) == C_WORDS
C_CHARSET, C_WORDSET = int(m.group(2)), inum(m.group(4))
line, m = find(2, r"^tokens for the whole corpus: GPT-2 ([\d,]+) \(([\d.]+) per word, ([\d.]+) words per token\); Qwen3 ([\d,]+) \(([\d.]+) per word\); MiniLM ([\d,]+) \(([\d.]+) per word\); characters: ([\d.]+) per GPT-2 token$")
C_G, C_GPW, C_WPT, C_Q, C_QPW, C_M, C_MPW, C_CPT = inum(m.group(1)), m.group(2), m.group(3), inum(m.group(4)), m.group(5), inum(m.group(6)), m.group(7), m.group(8)
assert f"{C_G / C_WORDS:.3f}" == C_GPW and f"{C_WORDS / C_G:.3f}" == C_WPT and f"{C_Q / C_WORDS:.3f}" == C_QPW and f"{C_M / C_WORDS:.3f}" == C_MPW
assert f"{C_CHARS / C_G:.2f}" == C_CPT
CORPUS = {
    "episodes": C_EPS, "paragraphs": C_PARAS, "words": C_WORDS, "wordsText": fmt_int(C_WORDS), "chars": C_CHARS, "charsText": fmt_int(C_CHARS),
    "charList": C_CHARSET, "wordList": C_WORDSET, "wordListText": fmt_int(C_WORDSET),
    "gpt2Tokens": C_G, "gpt2TokensText": fmt_int(C_G), "gpt2PerWordText": C_GPW, "wordsPerTokenText": C_WPT, "wordsPerTokenShow": show(C_WPT, 2),
    "qwen3Tokens": C_Q, "qwen3TokensText": fmt_int(C_Q), "qwen3PerWordText": C_QPW, "minilmTokens": C_M, "minilmTokensText": fmt_int(C_M),
    "minilmPerWordText": C_MPW, "charsPerTokenText": C_CPT,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 byte pair encoding from scratch
line, m = find(3, r"^pre-tokenized: lowercase, letters only, split at everything else: ([\d,]+) words, ([\d,]+) different$")
B_WORDS, B_DISTINCT = inum(m.group(1)), inum(m.group(2))
line, m = find(3, r"^most common words: (\[\[.*\]\]); 'strawberry' appears (\d+) times$")
B_TOP, B_STRAW = json.loads(m.group(1)), int(m.group(2))
line, m = find(3, r"^start: (\d+) symbols \(the letters a-z\), ([\d.]+) tokens per word \(one per letter\)$")
B_START, B_START_TPW = int(m.group(1)), m.group(2)
assert B_START == 26
MERGES = []
for line, mm in findall(3, r"^\s+(\d+)\. (\w+) \+ (\w+) -> (\w+) \(([\d,]+)\)$"):
    n, a, b, s, c = int(mm.group(1)), mm.group(2), mm.group(3), mm.group(4), mm.group(5)
    assert a + b == s, (a, b, s)
    MERGES.append({"n": n, "a": a, "b": b, "symbol": s, "count": inum(c), "countText": c})
assert [x["n"] for x in MERGES] == list(range(1, 31))
assert all(MERGES[i]["count"] >= MERGES[i + 1]["count"] for i in range(29))
line, m = find(3, r"^merges 31-60 \(new symbols\): (.*)$")
SYM31 = m.group(1).split()
line, m = find(3, r"^merges 991-1000 \(new symbols\): (.*)$")
SYM991 = m.group(1).split()
assert len(SYM31) == 30 and len(SYM991) == 10
ck_line = [l for l in sec[3] if l.startswith('  [{"merges"')]
assert len(ck_line) == 1
CHECKS = json.loads(ck_line[0].strip())
CK_RAW = re.findall(r'"tokens_per_word": ([\d.]+)', ck_line[0])
CK_LIST = [c["merges"] for c in CHECKS]
assert CK_LIST == [0, 1, 2, 5, 10, 25, 50, 100, 200, 500, 1000]
for c, t in zip(CHECKS, CK_RAW):
    assert c["vocabulary"] == 26 + c["merges"]
    c["tpwText"] = t
assert CHECKS[0]["tpwText"] == B_START_TPW
line, m = find(3, r"^curve, tokens per word after every 25 merges \(0, 25, \.\.\., 1000\): (\[.*\])$")
CURVE_TEXTS = raw_nums(m.group(1))
CURVE_X = list(range(0, 1001, 25))
assert len(CURVE_TEXTS) == len(CURVE_X) == 41
for c in CHECKS:
    if c["merges"] % 25 == 0:
        assert float(CURVE_TEXTS[c["merges"] // 25]) == c["tokens_per_word"], c
assert all(float(CURVE_TEXTS[i]) > float(CURVE_TEXTS[i + 1]) for i in range(40))

SPLITS = {}
cur_w = None
for line in sec[3]:
    mm = re.match(r"^'(\w+)' \(in the corpus (\d+) times\), split after N merges:$", line)
    if mm:
        cur_w = mm.group(1)
        SPLITS[cur_w] = {"word": cur_w, "count": int(mm.group(2)), "steps": []}
        continue
    mm = re.match(r"^\s+(\d+): (\[.*\])$", line)
    if mm and cur_w:
        SPLITS[cur_w]["steps"].append({"merges": int(mm.group(1)), "pieces": json.loads(mm.group(2))})
        continue
    mm = re.match(r"^  GPT-2's own split of '(\w+)': (\[.*\]); with a leading space: (\[.*\])$", line)
    if mm:
        assert mm.group(1) == cur_w
        SPLITS[cur_w]["gpt2"] = json.loads(mm.group(2))
        SPLITS[cur_w]["gpt2Space"] = json.loads(mm.group(3))
        cur_w = None
assert list(SPLITS) == ["strawberry", "learning", "network", "reinforcement", "backpropagation", "tokens"]
assert SPLITS["strawberry"]["count"] == B_STRAW == 0


def apply_merges(word, k):
    syms = list(word)
    for mg in MERGES[:k]:
        out_ = []
        i = 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == mg["a"] and syms[i + 1] == mg["b"]:
                out_.append(mg["symbol"])
                i += 2
            else:
                out_.append(syms[i])
                i += 1
        syms = out_
    return syms


for w, s in SPLITS.items():
    assert [x["merges"] for x in s["steps"]] == CK_LIST, w
    for st in s["steps"]:
        assert "".join(st["pieces"]) == w, (w, st)
        if st["merges"] <= 30:
            assert apply_merges(w, st["merges"]) == st["pieces"], (w, st, apply_merges(w, st["merges"]))
    lens = [len(x["pieces"]) for x in s["steps"]]
    assert all(lens[i] >= lens[i + 1] for i in range(len(lens) - 1)), (w, lens)
    assert "".join(s["gpt2"]) == w and "".join(s["gpt2Space"]) == " " + w
line, m = find(3, r"^merges that build 'strawberry' \(merge number: new symbol\): (\{.*\})$")
BUILDS = json.loads(m.group(1))
for sym, n in BUILDS.items():
    if n <= 30:
        assert MERGES[n - 1]["symbol"] == sym
    elif n <= 60:
        assert SYM31[n - 31] == sym
    # the symbol shows up in the printed splits from the first checkpoint at or after its merge, never before
    for st in SPLITS["strawberry"]["steps"]:
        pieces = st["pieces"]
        has = sym in pieces or any(sym in p for p in pieces)
        if st["merges"] < n:
            assert sym not in pieces, (sym, st)
assert set(SPLITS["strawberry"]["steps"][-1]["pieces"]) <= set(BUILDS) | set("abcdefghijklmnopqrstuvwxyz")
for ck in CHECKS:
    ck["tpwShow"] = show(ck["tpwText"], 2)
BPE = {
    "words": B_WORDS, "wordsText": fmt_int(B_WORDS), "distinct": B_DISTINCT, "distinctText": fmt_int(B_DISTINCT), "topWords": B_TOP,
    "strawberryCount": B_STRAW, "startSymbols": B_START, "startTpwText": B_START_TPW,
    "merges": MERGES, "symbols31to60": SYM31, "symbols991to1000": SYM991,
    "checkpoints": [{"merges": c["merges"], "vocabulary": c["vocabulary"], "vocabularyText": fmt_int(c["vocabulary"]), "tpw": c["tokens_per_word"],
                     "tpwText": c["tpwText"], "tpwShow": c["tpwShow"]} for c in CHECKS],
    "curve": {"xs": CURVE_X, "values": [float(t) for t in CURVE_TEXTS], "texts": CURVE_TEXTS},
    "builds": BUILDS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 bytes vs unknown tokens
BYTES = {}
blocks = []
for line in sec[4]:
    mm = re.match(r"^'(.+)' \((\d+) characters, (\d+) UTF-8 bytes; the bytes: (\[.*\])\)$", line)
    if mm:
        blocks.append({"text": mm.group(1), "chars": int(mm.group(2)), "nBytes": int(mm.group(3)), "bytes": json.loads(mm.group(4))})
        continue
    mm = re.match(r"^  GPT-2 \(bytes\): (\d+) tokens, IDs (\[.*\]); decodes back to '(.+)'$", line)
    if mm:
        blocks[-1]["gpt2Ids"] = json.loads(mm.group(2))
        assert len(blocks[-1]["gpt2Ids"]) == int(mm.group(1)) and mm.group(3) == blocks[-1]["text"]
        blocks[-1]["gpt2Decodes"] = True
        continue
    mm = re.match(r"^  Qwen3: (\d+) tokens (\[\[.*\]\])$", line)
    if mm:
        blocks[-1]["qwen3"] = json.loads(mm.group(2))
        assert len(blocks[-1]["qwen3"]) == int(mm.group(1))
        continue
    mm = re.match(r"^  MiniLM \(WordPiece\): (\[\[.*\]\])$", line)
    if mm:
        blocks[-1]["minilm"] = json.loads(mm.group(1))
for b in blocks:
    assert len(b["text"]) == b["chars"] and list(b["text"].encode("utf-8")) == b["bytes"] and len(b["bytes"]) == b["nBytes"], b["text"]
assert [b["text"] for b in blocks] == ["🍓", "स्ट्रॉबेरी", "Strawberry 🍓"]
EMOJI, HINDI_WORD, MIXED = blocks
assert EMOJI["nBytes"] == 4 and EMOJI["gpt2Ids"] == [8582, 235, 241] and EMOJI["minilm"] == [["[UNK]", 100]]
assert MIXED["gpt2Ids"][:3] == [i for _, i in G1["Strawberry"]] and MIXED["gpt2Ids"][-2:] == EMOJI["gpt2Ids"][-2:]
BYTES = {"emoji": EMOJI, "hindiWord": HINDI_WORD, "mixed": MIXED}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 numbers and code
QUIRK_KEYS = {"1234567": "digits", "2026": "year", " 2026": "yearSpace", "$19.99": "price", "3.14159": "pi", "12345 + 67890 =": "sum",
              "for i in range(10):": "loop", "        return x": "indent"}
QUIRKS = {}
for line in sec[5]:
    mm = re.match(r"^('(?:[^'\\]|\\.)*'): GPT-2 (\d+) tokens (\[.*\]) \| Qwen3 (\d+) tokens (\[.*\])$", line)
    assert mm, line
    text = ast.literal_eval(mm.group(1))
    g, q = json.loads(mm.group(3)), json.loads(mm.group(5))
    assert len(g) == int(mm.group(2)) and len(q) == int(mm.group(4)) and "".join(g) == text and "".join(q) == text, text
    QUIRKS[QUIRK_KEYS[text]] = {"text": text, "gpt2": g, "qwen3": q}
assert list(QUIRKS) == list(QUIRK_KEYS.values())

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 one question in three languages
LANGS = {}
cur_l = None
for line in sec[6]:
    mm = re.match(r"^(English|Hindi|Japanese): '(.+)': (\d+) characters, (\d+) UTF-8 bytes; GPT-2 (\d+) tokens; Qwen3 (\d+) tokens$", line)
    if mm:
        key = {"English": "en", "Hindi": "hi", "Japanese": "ja"}[mm.group(1)]
        cur_l = {"lang": mm.group(1), "text": mm.group(2), "chars": int(mm.group(3)), "bytes": int(mm.group(4)), "gpt2Count": int(mm.group(5)), "qwen3Count": int(mm.group(6))}
        LANGS[key] = cur_l
        continue
    mm = re.match(r"^  GPT-2 token IDs: (\[.*\])$", line)
    if mm:
        cur_l["gpt2Ids"] = json.loads(mm.group(1))
        continue
    mm = re.match(r"^  Qwen3 tokens: (\[.*\])$", line)
    if mm:
        cur_l["qwen3Tokens"] = json.loads(mm.group(1))
for k, l in LANGS.items():
    assert len(l["text"]) == l["chars"] and len(l["text"].encode("utf-8")) == l["bytes"], k
    assert len(l["gpt2Ids"]) == l["gpt2Count"] and len(l["qwen3Tokens"]) == l["qwen3Count"], k
assert list(LANGS) == ["en", "hi", "ja"]
assert LANGS["en"]["text"] == "Why is the sky blue?" and "".join(LANGS["en"]["qwen3Tokens"]) == LANGS["en"]["text"]
# GPT-2's token texts for the English question are printed by AI01's visual_data.txt (§6 prints only the IDs)
mm = re.search(r"^tokens 'Why is the sky blue\?': (\[.*\])$", ai01, re.M)
assert mm, "AI01 visual_data.txt: no 'Why is the sky blue?' tokens line"
EN_TOKS = [[t, i] for t, i in ast.literal_eval(mm.group(1))]
assert [i for _, i in EN_TOKS] == LANGS["en"]["gpt2Ids"] and "".join(t for t, _ in EN_TOKS) == LANGS["en"]["text"]
LANGS["en"]["gpt2Tokens"] = EN_TOKS
assert EN_TOKS[3] == [" sky", 6766]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 the embedding table
line, m = find(7, r"^GPT-2's table: ([\d,]+) rows \(one per token ID\) x (\d+) columns")
assert inum(m.group(1)) == G_ROWS and int(m.group(2)) == G_COLS
ROWS = {}
for line, mm in findall(7, r"^row (\d+) \('(.+)'\): first 6 of 768: (\[.*\]); length ([\d.]+)$"):
    rid = int(mm.group(1))
    texts = raw_nums(mm.group(3))
    ROWS[rid] = {"id": rid, "token": mm.group(2), "first6Texts": texts, "first6": [float(t) for t in texts], "lengthText": mm.group(4)}
assert list(ROWS) == [301, 1831, 8396, 41236, 6766]
assert [[ROWS[i]["token"], i] for i in (301, 1831, 8396)] == G1["strawberry"] and ROWS[41236]["token"] == " strawberry"
line, m = find(7, r"^one-hot vector for ID (\d+) \('(\w+)'\): ([\d,]+) numbers, a single 1 at position (\d+); one_hot @ table equals row \d+ exactly: (True|False); its first 6: (\[.*\])$")
OH_ID, OH_N, OH_EQ, OH_FIRST = int(m.group(1)), inum(m.group(3)), m.group(5) == "True", raw_nums(m.group(6))
assert OH_ID == int(m.group(4)) == 1831 and OH_N == G_VOCAB and OH_EQ and OH_FIRST == ROWS[1831]["first6Texts"]
line, m = find(7, r"^row lengths: min ([\d.]+), median ([\d.]+), max ([\d.]+)$")
LEN_MIN, LEN_MED, LEN_MAX = m.group(1), m.group(2), m.group(3)
assert float(LEN_MIN) < float(LEN_MED) < float(LEN_MAX)
for r_ in ROWS.values():
    assert float(LEN_MIN) <= float(r_["lengthText"]) <= float(LEN_MAX)
TABLE = {
    "rows": G_ROWS, "rowsText": fmt_int(G_ROWS), "cols": G_COLS, "numbers": G_TABLE, "numbersText": fmt_int(G_TABLE), "pctText": G_TABLE_PCT,
    "row": ROWS,
    "oneHot": {"id": OH_ID, "size": OH_N, "sizeText": fmt_int(OH_N), "equal": OH_EQ, "first6Texts": OH_FIRST},
    "lengths": {"minText": LEN_MIN, "medianText": LEN_MED, "maxText": LEN_MAX},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 cosine similarity
PAIRS8 = {}
for line, mm in findall(8, r"^' (\w+)' vs ' (\w+)': dot ([\d.]+); lengths ([\d.]+) and ([\d.]+); cosine ([\d.]+); the angle between them ([\d.]+) degrees$"):
    a, b = mm.group(1), mm.group(2)
    d = {"a": " " + a, "b": " " + b, "dotText": mm.group(3), "lenAText": mm.group(4), "lenBText": mm.group(5), "cosText": mm.group(6), "angleText": mm.group(7),
         "cos": float(mm.group(6)), "angle": float(mm.group(7))}
    assert close(float(d["dotText"]) / (float(d["lenAText"]) * float(d["lenBText"])), d["cos"], 0.0011), d
    assert close(math.degrees(math.acos(d["cos"])), d["angle"], 0.1), d
    PAIRS8[f"{a}{b.capitalize()}"] = d
assert list(PAIRS8) == ["catDog", "catThe"] and PAIRS8["catDog"]["lenAText"] == PAIRS8["catThe"]["lenAText"]
line, m = find(8, r"^after scaling both to length 1: dot = cosine = ([\d.]+); straight-line distance ([\d.]+); check: distance\^2 = 2 - 2 x cosine: ([\d.]+) vs ([\d.]+)$")
U_COS, U_DIST, U_D2, U_RHS = m.group(1), m.group(2), m.group(3), m.group(4)
assert U_COS == PAIRS8["catDog"]["cosText"] and U_D2 == U_RHS and close(float(U_DIST) ** 2, float(U_D2), 0.001) and close(2 - 2 * float(U_COS), float(U_RHS), 0.001)
NEAR8 = {}
for line, mm in findall(8, r"^' cat''s nearest by (raw dot product|cosine): (\[\[.*\]\])  \(token, score, its row length\)$"):
    lst = json.loads(mm.group(2))
    raw = re.findall(r'\["(?:[^"\\]|\\.)*", ([\d.]+), ([\d.]+)\]', mm.group(2))
    NEAR8["dot" if mm.group(1).startswith("raw") else "cos"] = [{"token": t, "score": s, "scoreText": rs, "lengthText": rl} for (t, s, _), (rs, rl) in zip(lst, raw)]
assert {"token": " dog", "score": 0.55, "scoreText": "0.55", "lengthText": "3.21"} in NEAR8["cos"]
assert rnd(PAIRS8["catDog"]["lenBText"], 2) == "3.21" and float(PAIRS8["catDog"]["cosText"]) == 0.55
COSINE = {**PAIRS8, "unit": {"cosText": U_COS, "distText": U_DIST, "dist2Text": U_D2, "rhsText": U_RHS}, "nearestDot": NEAR8["dot"], "nearestCos": NEAR8["cos"]}


def scored(lst, raw_scores=None):
    out_ = []
    for k, (t, s) in enumerate(lst):
        txt = raw_scores[k] if raw_scores else repr(s)
        out_.append({"token": t, "score": s, "scoreText": txt, "show2": show(txt, 2), "show3": show(txt, 3)})
    return out_


def raw_scores_of(text):
    return re.findall(r'\["(?:[^"\\]|\\.)*", (-?[\d.]+)\]', text)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 nearest neighbors
NB_KEYS = {" strawberry": "strawberry", " king": "king", " seven": "seven", " Monday": "monday", " blue": "blue", " Paris": "paris"}
NEIGHBORS = {}
for line, mm in findall(9, r"^('[^']+'): (\[\[.*\]\])$"):
    w = ast.literal_eval(mm.group(1))
    lst = json.loads(mm.group(2))
    NEIGHBORS[NB_KEYS[w]] = {"word": w, "list": scored(lst, raw_scores_of(mm.group(2)))}
    assert len(lst) == 8 and all(lst[i][1] >= lst[i + 1][1] for i in range(7)) and w not in [t for t, _ in lst]
assert list(NEIGHBORS) == list(NB_KEYS.values())

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 analogies
ANALOGIES = {}
cur_a = None
AN_KEYS = {(" king", " man", " woman"): "kingQueen", (" Paris", " France", " Italy"): "parisRome", (" walking", " walk", " swim"): "walkSwim"}
for line in sec[10]:
    mm = re.match(r"^('[^']+') - ('[^']+') \+ ('[^']+'):$", line)
    if mm:
        abc = tuple(ast.literal_eval(mm.group(i)) for i in (1, 2, 3))
        cur_a = {"a": abc[0], "b": abc[1], "c": abc[2]}
        ANALOGIES[AN_KEYS[abc]] = cur_a
        continue
    mm = re.match(r"^  top 5, input words excluded: (\[\[.*\]\])$", line)
    if mm:
        cur_a["top5"] = scored(json.loads(mm.group(1)), raw_scores_of(mm.group(1)))
        continue
    mm = re.match(r"^  top 3, inputs included: (\[\[.*\]\])$", line)
    if mm:
        cur_a["top3"] = scored(json.loads(mm.group(1)), raw_scores_of(mm.group(1)))
        continue
    mm = re.match(r"^  ('[^']+'): rank (\d+) with inputs excluded, cosine ([\d.]+)$", line)
    if mm:
        cur_a["want"] = ast.literal_eval(mm.group(1))
        cur_a["rank"] = int(mm.group(2))
        cur_a["cosText"] = mm.group(3)
for k, a in ANALOGIES.items():
    hit = a["top5"][a["rank"] - 1]
    assert hit["token"] == a["want"] and hit["score"] == float(a["cosText"]), k
    inputs = {a["a"], a["b"], a["c"]}
    assert not inputs & {x["token"] for x in a["top5"]}
    # the inputs-included list = the inputs and the excluded list merged by score
    merged = [x for x in a["top3"] if x["token"] not in inputs]
    assert [x["token"] for x in merged] == [x["token"] for x in a["top5"][:len(merged)]], k
assert ANALOGIES["kingQueen"]["top3"][0]["token"] == " king" and ANALOGIES["parisRome"]["rank"] == 5
# ' queen' in ' king''s neighbors (§9) is a different number (a neighbor of king, not the analogy): just present
assert any(x["token"] == " queen" for x in NEIGHBORS["king"]["list"])

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §11 the 2-D map of 32 GPT-2 rows
line, m = find(11, r"^explained variance of the 2 directions: \[([\d.]+), ([\d.]+)\] % \(of these 32 rows\)$")
VAR11 = [m.group(1), m.group(2)]
GROUPS11 = []
for line, mm in findall(11, r"^(numbers|animals|countries|fruits): (\[\[.*\]\]); center (\[.*\])$"):
    pts = json.loads(mm.group(2))
    ctr = json.loads(mm.group(3))
    mx = sum(p[1] for p in pts) / len(pts)
    my = sum(p[2] for p in pts) / len(pts)
    assert close(mx, ctr[0], 0.0011) and close(my, ctr[1], 0.0011), (mm.group(1), mx, my, ctr)
    GROUPS11.append({"name": mm.group(1), "points": [{"word": p[0], "x": p[1], "y": p[2]} for p in pts], "center": ctr})
assert [g["name"] for g in GROUPS11] == ["numbers", "animals", "countries", "fruits"] and all(len(g["points"]) == 8 for g in GROUPS11)
line, m = find(11, r"^in the full 768 numbers: average cosine within a group ([\d.]+), between groups ([\d.]+)$")
WITHIN11, BETWEEN11 = m.group(1), m.group(2)
line, m = find(11, r"^each word's nearest of the other 31 \(768 numbers\) is in its own group: (\d+) of (\d+)$")
NN11, N11 = int(m.group(1)), int(m.group(2))
assert N11 == 32 and NN11 == 32
assert "strawberry" in [p["word"] for p in GROUPS11[3]["points"]] and "cat" in [p["word"] for p in GROUPS11[1]["points"]]
MAP32 = {"varianceTexts": VAR11, "groups": GROUPS11, "withinText": WITHIN11, "betweenText": BETWEEN11, "withinShow": show(WITHIN11, 2),
         "betweenShow": show(BETWEEN11, 2), "nnSame": NN11, "n": N11}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §12 bank
line, m = find(12, r"^sentences \(ours\): (\[.*\])$")
BANK_S = json.loads(m.group(1))
line, m = find(12, r"^GPT-2's table: ' bank' is token (\d+) in all three, the same row; cosine between them: ([\d.]+) by definition$")
BANK_ID, BANK_COS = int(m.group(1)), m.group(2)


def rml(line_):
    mm = re.search(r"river vs money ([\d.]+); river vs loan ([\d.]+); money vs loan ([\d.]+)$", line_)
    return {"riverMoney": mm.group(1), "riverLoan": mm.group(2), "moneyLoan": mm.group(3)}


BANK_M = rml(find(12, r"^MiniLM's output vector for 'bank'")[0])
BANK_G6 = rml(find(12, r"after layer 6:")[0])
BANK_G12 = rml(find(12, r"after layer 12:")[0])
assert float(BANK_M["moneyLoan"]) > max(float(BANK_M["riverMoney"]), float(BANK_M["riverLoan"]))
assert all(" bank" in s or "bank" in s for s in BANK_S)
BANK = {"sentences": BANK_S, "gpt2Id": BANK_ID, "gpt2CosText": BANK_COS, "minilm": BANK_M, "gpt2Layer6": BANK_G6, "gpt2Layer12": BANK_G12}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §13 sentence embeddings
line, m = find(13, r"^mean pooling, step by step, for '(.+)': word pieces (\[.*\])$")
POOL_S, POOL_PIECES = m.group(1), ast.literal_eval(m.group(2))
POOL_VECS = []
for line, mm in findall(13, r"^  '(.+?)'\s+first 4 of 384: (\[.*\])$"):
    POOL_VECS.append((mm.group(1), raw_nums(mm.group(2))))
assert [p for p, _ in POOL_VECS] == POOL_PIECES and len(POOL_PIECES) == 7
line, m = find(13, r"^  average of the (\d+) vectors, first 4: (\[.*\]); length ([\d.]+)$")
assert int(m.group(1)) == len(POOL_PIECES)
POOL_AVG, POOL_AVG_LEN = raw_nums(m.group(2)), m.group(3)
line, m = find(13, r"^  scaled to length 1, first 4: (\[.*\]); length ([\d.]+); same as embed\(\): (True|False)$")
POOL_UNIT, POOL_UNIT_LEN, POOL_SAME = raw_nums(m.group(1)), m.group(2), m.group(3) == "True"
for c in range(4):
    mean_c = sum(float(v[c]) for _, v in POOL_VECS) / 7
    assert close(mean_c, float(POOL_AVG[c]), 0.0011), (c, mean_c, POOL_AVG[c])
    assert close(float(POOL_AVG[c]) / float(POOL_AVG_LEN), float(POOL_UNIT[c]), 0.0011), c
assert POOL_UNIT_LEN == "1.000" and POOL_SAME
POOL = {"sentence": POOL_S, "pieces": POOL_PIECES, "vectorTexts": [v for _, v in POOL_VECS], "vectors": [[float(x) for x in v] for _, v in POOL_VECS],
        "avgTexts": POOL_AVG, "avgLengthText": POOL_AVG_LEN, "unitTexts": POOL_UNIT, "unitLengthText": POOL_UNIT_LEN, "same": POOL_SAME, "dims": M_DIMS}
i6 = next(i for i, l in enumerate(sec[13]) if l.startswith("6 x 6 cosine similarity matrix"))
SIM_S = jafter(sec[13][i6], "(rows and columns in this order): ")
SIM_T = [raw_nums(sec[13][i6 + 1 + r_]) for r_ in range(6)]
SIM_V = [[float(x) for x in row] for row in SIM_T]
for r_ in range(6):
    assert SIM_V[r_][r_] == 1.0
    for c in range(6):
        assert SIM_V[r_][c] == SIM_V[c][r_], (r_, c)
SIM6 = {"sentences": SIM_S, "values": SIM_V, "texts": SIM_T, "shows": [[show(x, 2) for x in row] for row in SIM_T]}
PAIRS = []
for line, mm in findall(13, r"^  (-?[\d.]+) \| (-?[\d.]+) \| (-?[\d.]+)  (.+)$"):
    rest = mm.group(4)
    ab = re.match(r"^(\"[^\"]*\"|'[^']*') vs (\"[^\"]*\"|'[^']*')$", rest)
    assert ab, rest
    PAIRS.append({"a": ast.literal_eval(ab.group(1)), "b": ast.literal_eval(ab.group(2)), "meanText": mm.group(1), "clsText": mm.group(2), "gpt2Text": mm.group(3),
                  "mean": float(mm.group(1)), "cls": float(mm.group(2)), "gpt2": float(mm.group(3))})
assert len(PAIRS) == 7
for p_ in PAIRS:
    if p_["a"] in SIM_S and p_["b"] in SIM_S:
        assert SIM_T[SIM_S.index(p_["a"])][SIM_S.index(p_["b"])] == repr(round(p_["mean"], 2)), p_
RANGES = {}
for line, mm in findall(13, r"^  range over all (\d+) pairs of these (\d+) sentences, (MiniLM mean|MiniLM \[CLS\]|GPT-2 averaged): (-?[\d.]+) to (-?[\d.]+)$"):
    assert int(mm.group(1)) == 55 and int(mm.group(2)) == 11 and 11 * 10 // 2 == 55
    key = {"MiniLM mean": "mean", "MiniLM [CLS]": "cls", "GPT-2 averaged": "gpt2"}[mm.group(3)]
    RANGES[key] = {"loText": mm.group(4), "hiText": mm.group(5), "lo": float(mm.group(4)), "hi": float(mm.group(5))}
for key in ("mean", "cls", "gpt2"):
    vals = [p_[key] for p_ in PAIRS]
    assert RANGES[key]["lo"] <= min(vals) and max(vals) <= RANGES[key]["hi"], key
assert RANGES["mean"]["hiText"] == "0.978" == next(p_["meanText"] for p_ in PAIRS if p_["a"] == "The dog bit the man.")
RANGES["pairs"] = 55
RANGES["sentences"] = 11
line, m = find(13, r"^search by meaning: query '(.+)', the 6 sentences ranked: (\[\[.*\]\])$")
SEARCH_Q = m.group(1)
SEARCH_RAW = re.findall(r'\[(-?[\d.]+), "((?:[^"\\]|\\.)*)"\]', m.group(2))
SEARCH = {"query": SEARCH_Q, "ranked": [{"score": float(s), "scoreText": s, "text": json.loads('"' + t + '"')} for s, t in SEARCH_RAW]}
assert len(SEARCH["ranked"]) == 6 and sorted(x["text"] for x in SEARCH["ranked"]) == sorted(SIM_S)
assert all(SEARCH["ranked"][i]["score"] >= SEARCH["ranked"][i + 1]["score"] for i in range(5))

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §14 the 2-D map of 12 sentence embeddings
line, m = find(14, r"^explained variance of the 2 directions: \[([\d.]+), ([\d.]+)\] %$")
VAR14 = [m.group(1), m.group(2)]
GROUPS14 = []
for line, mm in findall(14, r"^(weather|food|tech support): (\[\[.*\]\])$"):
    GROUPS14.append({"name": mm.group(1), "points": [{"text": p[0], "x": p[1], "y": p[2]} for p in json.loads(mm.group(2))]})
assert [g["name"] for g in GROUPS14] == ["weather", "food", "tech support"] and all(len(g["points"]) == 4 for g in GROUPS14)
line, m = find(14, r"^in the full 384 numbers: average cosine within a topic ([\d.]+), between topics ([\d.]+)$")
MAP12 = {"varianceTexts": VAR14, "groups": GROUPS14, "withinText": m.group(1), "betweenText": m.group(2)}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §15 bias probe
BIAS_ROWS = []
for line, mm in findall(15, r'^  \["(\w+)", (-?[\d.]+), (-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]$'):
    job, he, she, d, pj = mm.groups()
    assert close(float(she) - float(he), float(d), 0.0011), job
    BIAS_ROWS.append({"job": job, "heText": he, "sheText": she, "diffText": d, "projText": pj, "he": float(he), "she": float(she), "diff": float(d), "proj": float(pj)})
assert len(BIAS_ROWS) == 12 and all(BIAS_ROWS[i]["diff"] >= BIAS_ROWS[i + 1]["diff"] for i in range(11))
line, m = find(15, r"^for scale: ' he' vs ' she' cosine ([\d.]+);")
HE_SHE = m.group(1)
line, m = find(15, r"^jobs that split into two GPT-2 tokens \(so have no single row\): (\{.*\})$")
SPLIT_JOBS = json.loads(m.group(1))
for job, pieces in SPLIT_JOBS.items():
    assert "".join(pieces) == " " + job and len(pieces) == 2
BIAS = {"rows": BIAS_ROWS, "heSheText": HE_SHE, "splitJobs": SPLIT_JOBS, "n": len(BIAS_ROWS)}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: tokens_and_embeddings.py and its output
SRC_LINES = hands_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 31, len(SRC_LINES)
CODE_LINES = [l for l in SRC_LINES[2:] if l.strip()]
OUT_LINES = out_te.rstrip("\n").split("\n")
assert len(OUT_LINES) == 7


def cl(sub, n=1):
    hits = [i for i, l in enumerate(CODE_LINES) if sub in l]
    assert len(hits) == n, (sub, hits)
    return hits[0] if n == 1 else hits


HL = {
    "imports": [cl("import torch"), cl("from transformers import")],
    "tokensComment": cl("# 1. Tokens"),
    "gpt2": cl('gpt2 = AutoTokenizer.from_pretrained("gpt2")'),
    "forWord": [cl("for word in"), cl('print(f"{word!r}')],
    "rCount": cl("print(\"r's in each token:\""),
    "embedComment": cl("# 2. Sentence embeddings"),
    "pin": cl("name, version ="),
    "miniTok": cl("tok = AutoTokenizer.from_pretrained(name"),
    "model": cl("model = AutoModel.from_pretrained("),
    "sentences": [cl("sentences = ["), cl('"The dog bit the man."')],
    "batch": cl("batch = tok(sentences"),
    "vectors": [cl("with torch.no_grad():"), cl("vectors = model(**batch)")],
    "mask": cl("mask = batch.attention_mask"),
    "meanPool": cl("emb = (vectors * mask).sum(1) / mask.sum(1)"),
    "normalize": cl("emb = torch.nn.functional.normalize("),
    "printDims": cl('print("numbers per sentence:"'),
    "sim": cl("sim = emb @ emb.T"),
    "printPairs": [cl("for i, j in [(0, 1), (0, 2), (3, 4)]:"), cl('print(f"{sim[i, j]:.2f}')],
}
CELLS = {"tokens": [0, HL["rCount"]], "embeddings": [HL["embedComment"], len(CODE_LINES) - 1]}
assert HL["forWord"][1] == HL["forWord"][0] + 2 and HL["sentences"][1] == HL["sentences"][0] + 1
OUT_IDX = {"tokens": [0, 1], "rCount": 2, "dims": 3, "pairs": [4, 6], "dogMan": 6}
# the hands-on output against §1 and §13
mm = re.match(r"^'strawberry': tokens (\[.*\]), IDs (\[.*\])$", OUT_LINES[0])
assert ast.literal_eval(mm.group(1)) == [t for t, _ in G1["strawberry"]] and json.loads(mm.group(2)) == [i for _, i in G1["strawberry"]]
mm = re.match(r"^' strawberry': tokens (\[.*\]), IDs (\[.*\])$", OUT_LINES[1])
assert ast.literal_eval(mm.group(1)) == [" strawberry"] and json.loads(mm.group(2)) == [41236]
assert OUT_LINES[2] == "r's in each token: " + json.dumps([c for _, c in R_PER])
assert OUT_LINES[3] == f"numbers per sentence: {M_DIMS}"
HANDS_SENT = ast.literal_eval(re.search(r"sentences = (\[.*?\])", " ".join(l.strip() for l in CODE_LINES[HL["sentences"][0]:HL["sentences"][1] + 1])).group(1))
assert len(HANDS_SENT) == 5
HANDS_PAIRS = []
for (i, j), l in zip([(0, 1), (0, 2), (3, 4)], OUT_LINES[4:7]):
    mm = re.match(r"^([\d.]+)  (\"[^\"]*\"|'[^']*') vs (\"[^\"]*\"|'[^']*')$", l)
    a, b = ast.literal_eval(mm.group(2)), ast.literal_eval(mm.group(3))
    assert a == HANDS_SENT[i] and b == HANDS_SENT[j]
    p_ = next(p_ for p_ in PAIRS if p_["a"] == a and p_["b"] == b)
    assert mm.group(1) == f"{p_['mean']:.2f}", (mm.group(1), p_)
    HANDS_PAIRS.append({"a": a, "b": b, "text": mm.group(1)})
MAX_CODE = max(len(l) for l in CODE_LINES)
MAX_OUT = max(len(l) for l in OUT_LINES)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# what the scripts quote (derived from the data above; every string must appear verbatim in the script)

ARROW = " → "


def nb2(key, n):
    return " · ".join(f"`{dot(x['token'])} {x['show2']}`" for x in NEIGHBORS[key]["list"][:n])


def ids_q(toks):
    return " ".join(f"`{i}`" for _, i in toks)


def first3(rid):
    return minus(" ".join(ROWS[rid]["first6Texts"][:3])) + " …"


ck = {c["merges"]: c for c in BPE["checkpoints"]}
sp = {w: {st["merges"]: st["pieces"] for st in s["steps"]} for w, s in SPLITS.items()}
mrow = lambda i: f"{MERGES[i]['n']}. {MERGES[i]['a']} + {MERGES[i]['b']} → {MERGES[i]['symbol']} ({MERGES[i]['countText']})"
QUOTES_LONG = [
    # S01
    f"(letters {RPOS[0]}, {RPOS[1]} and {RPOS[2]}, §1)",
    f"`r's: {RCOUNT}`",
    " ".join(f"`{t}`" for t, _ in G1["strawberry"]),
    ids_q(G1["strawberry"]),
    f"`{first3(301)}` · `{first3(1831)}` · `{first3(8396)}`",
    f"`{G_COLS} numbers`",
    # S03
    f"`characters · {fmt_int(C_CHARS)} steps · a list of {C_CHARSET}`",
    f"`whole words · {fmt_int(C_WORDS)} steps · a list of {fmt_int(C_WORDSET)} that never ends`",
    f"`GPT-2 tokens · {fmt_int(C_G)} steps · a list of {fmt_int(G_VOCAB)}`",
    f"`{show(C_WPT, 2)} words per token` (§2: {C_WPT}",
    f"`backpropagation` splits into " + " ".join(f"`{t}`" for t in SPLITS["backpropagation"]["gpt2"]),
    f"`·learning` stays one chip",
    # S04
    " ".join(f"`{dot(t)}`" for t, _ in EN_TOKS) + " with IDs " + ids_q(EN_TOKS),
    f"`GPT-2's vocabulary: {fmt_int(G_VOCAB)} tokens`",
    f"`·strawberry` → one chip `{G1[' strawberry'][0][1]}`",
    "`strawberry` → " + " · ".join(f"`{t} {i}`" for t, i in G1["strawberry"]),
    "`Strawberry` → " + " · ".join(f"`{t} {i}`" for t, i in G1["Strawberry"]),
    "`STRAWBERRY` → " + " · ".join(f"`{t} {i}`" for t, i in G1["STRAWBERRY"]),
    f"`same word · 4 different ID sequences`",
    # S05
    f"`{fmt_int(B_WORDS)} words · {fmt_int(B_DISTINCT)} different · lowercase letters only`",
    f"`{B_START} letters`",
    " · ".join(f"`{mrow(i)}`" for i in range(5)),
    f"`{mrow(9)}`",
    f"`{' '.join(sp['learning'][0])}` (0) → `{' '.join(sp['learning'][2])}` (2) → `{' '.join(sp['learning'][25])}` (25) → `{' '.join(sp['learning'][100])}` (100) → `{' '.join(sp['learning'][200])}` (200)",
    f"`merges 100 · vocabulary {ck[100]['vocabulary']}` and `merges 200 · vocabulary {ck[200]['vocabulary']}`",
    f"`in our text: {B_STRAW} times`",
    " → ".join(f"`{' '.join(sp['strawberry'][k])}` ({k})" for k in (0, 5, 25, 50, 500)),
    f"`GPT-2's own: {' · '.join(SPLITS['strawberry']['gpt2'])}`",
    # S06
    f"`{B_START} letters: {ck[0]['tpwShow']} tokens per word` · `100 merges: {ck[100]['tpwShow']}` · `500: {ck[500]['tpwShow']}` · `1,000 merges (vocabulary {ck[1000]['vocabularyText']}): {ck[1000]['tpwShow']}`",
    f"`{G_BYTES} byte tokens + {fmt_int(G_MERGES)} merges + {G_SPECIAL} end-of-text token = {fmt_int(G_VOCAB)}`",
    f"`{MERGES_HEADER}` · " + " · ".join(f"`{x}`" for x in FIRST_MERGES),
    f"`{EMOJI['nBytes']} bytes: {' '.join(str(b) for b in EMOJI['bytes'])}`",
    " ".join(f"`{i}`" for i in EMOJI["gpt2Ids"]),
    f"`GPT-2: {fmt_int(G_VOCAB)}` · `Qwen3: {fmt_int(Q_VOCAB)}`",
    # S07
    "`" + " · ".join(f"{t} {i}" for t, i in G1["strawberry"]).replace(" · ", "` · `") + "`",
    f"`GPT-2's embedding table · {fmt_int(G_ROWS)} rows × {G_COLS} columns`",
    f"`{fmt_int(G_TABLE)} learned numbers · {G_TABLE_PCT}% of GPT-2 small`",
    f"`ID {OH_ID} as a one-hot vector: {fmt_int(OH_N)} numbers, all 0 except a single 1`",
    f"`{minus(' '.join(ROWS[1831]['first6Texts']))} …`",
    f"`exactly row {OH_ID}`",
    # S08
    "`·strawberry`: " + nb2("strawberry", 5),
    "`·seven`: " + nb2("seven", 3),
    "`·Monday`: " + nb2("monday", 6),
    f"`this 2-D view keeps {VAR11[0]}% + {VAR11[1]}% of the variation`",
    f"`nearest of the other 31 is in its own group: {NN11} of {N11}`",
    f"`average cosine: within a group {show(WITHIN11, 2)} · between groups {show(BETWEEN11, 2)}`",
    # S09
    f"`{PAIRS8['catDog']['angleText']}°`",
    f"`{PAIRS8['catDog']['dotText']} / ({PAIRS8['catDog']['lenAText']} × {PAIRS8['catDog']['lenBText']}) = {PAIRS8['catDog']['cosText']}`",
    f"`·cat vs ·the: {PAIRS8['catThe']['cosText']} · {PAIRS8['catThe']['angleText']}°`",
    f"`GPT-2 row lengths: {LEN_MIN} to {LEN_MAX} · median {LEN_MED}`",
    f"`distance² = 2 − 2 × cosine: {U_D2} = {U_RHS}`",
    # S10
    " · ".join(f"`{dot(x['token'])} {x['scoreText']}`" for x in ANALOGIES["kingQueen"]["top5"]).replace(f"`·queen {ANALOGIES['kingQueen']['top5'][0]['scoreText']}`", f"`·queen {ANALOGIES['kingQueen']['top5'][0]['scoreText']}` (green)"),
    f"`inputs included: {dot(ANALOGIES['kingQueen']['top3'][0]['token'])} {ANALOGIES['kingQueen']['top3'][0]['scoreText']} comes first`",
    " · ".join(f"`{dot(x['token'])} {x['show3']}`" for x in ANALOGIES["parisRome"]["top5"]) + f" (amber ring, `rank {ANALOGIES['parisRome']['rank']}`)",
    # S11
    f"`{BANK_ID}`",
    f"`cosine: {BANK_COS}, always`",
    f"`money · loan {BANK_M['moneyLoan']}`",
    f"`river · money {BANK_M['riverMoney']}` and `river · loan {BANK_M['riverLoan']}`",
    # S12
    f"`all-MiniLM-L6-v2 · {M_LAYERS} layers · {M_DIMS} numbers per sentence · fine-tuned on {fmt_int(M_PAIRS)} sentence pairs · Apache-2.0`",
    " ".join(f"`{p}`" for p in POOL_PIECES),
    f"`{minus(' '.join(POOL_AVG))} … · length {POOL_AVG_LEN}`",
    f"`{minus(' '.join(POOL_UNIT))} … · length {POOL_UNIT_LEN}`",
    " · ".join(f"`{s}`" for s in SIM_S),
    f"`{SIM6['shows'][0][1]}` (password vs log in",
    f"`{SIM6['shows'][0][2]}` (`I forgot my` underlined)",
    f"`{SIM6['shows'][3][4]}` (lovely vs sunny) and `{SIM6['shows'][3][5]}` (lovely vs stock prices)",
    f"query `{SEARCH_Q}` → " + " · ".join(f"`{x['scoreText']} {x['text']}`" for x in SEARCH["ranked"][:3]),
    # S13
    " ".join(f"`{dot(t)}`" for t, _ in ASK["tokens"]),
    f"`·strawberry {G1[' strawberry'][0][1]}`",
    f"`strawberry: {RCOUNT} r's`",
    f"`{QUIRKS['digits']['text']}` → `{' · '.join(QUIRKS['digits']['gpt2'])}` vs `{' · '.join(QUIRKS['digits']['qwen3'])}`",
    f"`{QUIRKS['sum']['text']}` → GPT-2 `{' · '.join(dot(t) for t in QUIRKS['sum']['gpt2'])}`",
    f"`{LANGS['en']['text']}` · `{LANGS['hi']['text']}` · `{LANGS['ja']['text']}`",
    f"GPT-2 counts `{LANGS['en']['gpt2Count']}` · `{LANGS['hi']['gpt2Count']}` · `{LANGS['ja']['gpt2Count']}`",
    f"Qwen3's beside them in slate: `{LANGS['en']['qwen3Count']}` · `{LANGS['hi']['qwen3Count']}` · `{LANGS['ja']['qwen3Count']}`",
    # S14
    f"`{BIAS_ROWS[0]['job']} +{BIAS_ROWS[0]['diffText']}` and `{BIAS_ROWS[1]['job']} +{BIAS_ROWS[1]['diffText']}`",
    " · ".join(f"`{r_['job']} {minus(r_['diffText'])}`" for r_ in BIAS_ROWS[-3:]),
    f"`he {BIAS_ROWS[0]['heText']} · she {BIAS_ROWS[0]['sheText']}`",
    f"`{len(BIAS_ROWS)} words · one model · no error bars`",
    # S17
    f"Averaged GPT-2 states scored {RANGES['gpt2']['loText']} to {RANGES['gpt2']['hiText']} on every pair we tried",
    f"spread the same pairs from {minus(RANGES['mean']['loText'])} to {RANGES['mean']['hiText']}",
    f"`GPT-2 last layer, averaged: {RANGES['gpt2']['loText']} to {RANGES['gpt2']['hiText']}`",
    f"`MiniLM, mean pooling: {minus(RANGES['mean']['loText'])} to {RANGES['mean']['hiText']}`",
    f"`MiniLM's [CLS] vector alone: {RANGES['cls']['loText']} to {RANGES['cls']['hiText']} · use the pooling it was trained with`",
    f"({RANGES['pairs']} pairs of {RANGES['sentences']} sentences)" if False else f"§13, {RANGES['pairs']} pairs of {RANGES['sentences']} sentences",
]
for l in OUT_LINES:
    QUOTES_LONG.append("> " + l)
QUOTES_SHORT = [
    f"letters {RPOS[0]}, {RPOS[1]} and {RPOS[2]}",
    f"`r's: {RCOUNT}`",
    " ".join(f"`{t}`" for t, _ in G1["strawberry"]),
    ids_q(G1["strawberry"]),
    f"`{first3(301)}` · `{first3(1831)}` · `{first3(8396)}`",
    f"`{G_COLS} numbers each`",
    f"`{dot(G1[' strawberry'][0][0])}` with the ID `{G1[' strawberry'][0][1]}`",
    f"badges `{R_PER[0][1]}` · `{R_PER[1][1]}` · `{R_PER[2][1]}` under `st` · `raw` · `berry`",
    f"centered green total `{RCOUNT}`",
    f"IDs 301 · 1831 · 8396",
    f"the r's per token 0 · 1 · 2, ` strawberry` as one token, 41236; the letter positions 3, 8, 9",
]

# numbers the narration speaks, re-derived from the data (rounded as spoken)
SPOKEN = [
    ("a hundred thirty-three thousand characters", round(C_CHARS, -3) == 133000),
    ("about thirty-one thousand tokens", round(C_G, -3) == 31000),
    ("fifty thousand two hundred fifty-seven", G_VOCAB == 50257),
    ("twenty-seven hundred times", MERGES[0]["count"] == 2700),
    ("Fourth, t h and e merge into the word the", MERGES[3]["a"] + MERGES[3]["b"] == "the" and MERGES[3]["a"] == "th"),
    ("After a hundred merges, learning is two tokens", len(sp["learning"][100]) == 2),
    ("After two hundred, it's one", len(sp["learning"][200]) == 1),
    ("into five pieces", len(sp["strawberry"][1000]) == 5 and len(sp["strawberry"][500]) == 5),
    ("four point four tokens each", rnd(ck[0]["tpwText"], 1) == "4.4"),
    ("After a thousand merges, one point three", rnd(ck[1000]["tpwText"], 1) == "1.3"),
    ("two hundred fifty-six possible byte values", G_BYTES == 256),
    ("fifty thousand merges", G_MERGES == 50000),
    ("a strawberry emoji becomes three tokens", len(EMOJI["gpt2Ids"]) == 3),
    ("turns that emoji into unknown", EMOJI["minilm"] == [["[UNK]", 100]]),
    ("Qwen three's has about a hundred fifty-two thousand", round(Q_VOCAB, -3) == 152000),
    ("seven hundred sixty-eight columns", G_COLS == 768),
    ("thirty-eight point six million numbers", round(G_TABLE / 1e6, 1) == 38.6),
    ("nearly a third of the whole model", 0.30 < G_TABLE / G_PARAMS < 1 / 3),
    ("token eighteen thirty-one ... token three hundred one", [i for _, i in G1["strawberry"]][:2] == [301, 1831]),
    ("Seven's are six, eight and five", [x["token"] for x in NEIGHBORS["seven"]["list"][:3]] == [" six", " eight", " five"]),
    ("Strawberry's are its capitalized form, strawberries, then tomato, raspberry and peach",
     [x["token"] for x in NEIGHBORS["strawberry"]["list"][:5]] == [" Strawberry", " strawberries", " tomato", " raspberry", " peach"]),
    ("Monday's are the other days of the week", all(x["token"].strip() in ("Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday") for x in NEIGHBORS["monday"]["list"][:6])),
    ("thirty-two rows", N11 == 32),
    ("for every one of the thirty-two words, its closest neighbor is in its own group", NN11 == 32),
    ("five point seven six", rnd(PAIRS8["catDog"]["dotText"], 2) == "5.76"),
    ("about three point two six times three point two one", rnd(PAIRS8["catDog"]["lenAText"], 2) == "3.26" and rnd(PAIRS8["catDog"]["lenBText"], 2) == "3.21"),
    ("a cosine of zero point five five", rnd(PAIRS8["catDog"]["cosText"], 2) == "0.55"),
    ("Cat and the: zero point two one", rnd(PAIRS8["catThe"]["cosText"], 2) == "0.21"),
    ("from about two and a half to six point three", 2.4 < float(LEN_MIN) < 2.6 and rnd(LEN_MAX, 1) == "6.3"),
    ("queen comes first", ANALOGIES["kingQueen"]["top5"][0]["token"] == " queen"),
    ("Leave them in, and king itself wins", ANALOGIES["kingQueen"]["top3"][0]["token"] == " king"),
    ("Rome comes fifth", ANALOGIES["parisRome"]["rank"] == 5),
    ("their cosine is exactly one", BANK_COS == "1.0"),
    ("at zero point eight five", rnd(BANK_M["moneyLoan"], 2) == "0.85"),
    ("than either does to the river bank, below zero point eight", float(BANK_M["riverMoney"]) < 0.8 and float(BANK_M["riverLoan"]) < 0.8),
    ("the six layers of a small sentence model", M_LAYERS == 6),
    ("fine-tuned on over a billion sentence pairs", M_PAIRS > 1_000_000_000),
    ("three hundred eighty-four numbers per sentence", M_DIMS == 384),
    ("share only two small words, yet score zero point five five", SIM6["shows"][0][1] == "0.55"),
    ("I forgot my umbrella shares three words, and scores zero point three", rnd(SIM6["texts"][0][2], 1) == "0.3"),
    ("none in st, one in raw, two in berry", [c for _, c in R_PER] == [0, 1, 2]),
    ("the word arrives as a single token", [" strawberry", 41236] in ASK["tokens"]),
    ("one twenty-three, forty-five, sixty-seven", QUIRKS["digits"]["gpt2"] == ["123", "45", "67"]),
    ("six GPT-2 tokens in English, thirty-one in Hindi, and eighteen in Japanese",
     (LANGS["en"]["gpt2Count"], LANGS["hi"]["gpt2Count"], LANGS["ja"]["gpt2Count"]) == (6, 31, 18)),
    ("Nurse sits clearly closer to she than to he, and so does dancer", [r_["job"] for r_ in BIAS_ROWS[:2]] == ["nurse", "dancer"] and BIAS_ROWS[1]["diff"] > 0),
    ("Engineer, doctor and architect sit almost exactly in between", all(abs(r_["diff"]) < 0.01 for r_ in BIAS_ROWS if r_["job"] in ("engineer", "doctor", "architect"))),
    ("A dozen words", len(BIAS_ROWS) == 12),
    ("three tokens, holding zero, one and two r's", OUT_LINES[2] == "r's in each token: [0, 1, 2]"),
    ("embeds five sentences", len(HANDS_SENT) == 5),
    ("zero point five five, zero point three, and zero point nine eight", [p_["text"] for p_ in HANDS_PAIRS] == ["0.55", "0.30", "0.98"]),
    ("about thirty lines of Python", 28 <= len(SRC_LINES) <= 32),
    ("Averaged GPT-2 states scored at least zero point nine eight on every pair we tried", RANGES["gpt2"]["lo"] >= 0.98),
    ("spread the same pairs from about zero to zero point nine eight", abs(RANGES["mean"]["lo"]) < 0.05 and rnd(RANGES["mean"]["hiText"], 2) == "0.98"),
    # Short
    ("each ID becomes seven hundred sixty-eight learned numbers", G_COLS == 768),
    ("mid-sentence, strawberry is a single token", len(G1[" strawberry"]) == 1),
]
bad = [s for s, ok in SPOKEN if not ok]
assert not bad, bad
if SCRIPTS:
    long_md = read(SCRIPTS[0])
    short_md = read(SCRIPTS[1]) if len(SCRIPTS) > 1 else ""
    missing = [q for q in QUOTES_LONG if q not in long_md] + [q for q in QUOTES_SHORT if q not in short_md]
    for q in missing:
        print("MISSING in script:", q)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    for s, _ in SPOKEN[:-2]:
        if "..." not in s:
            assert s in long_md, ("narration", s)
    for s, _ in SPOKEN[-2:]:
        assert s in short_md, ("short narration", s)
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data; {len(SPOKEN)} spoken numbers round from it")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI13's converters)


def qs(v):
    if "'" in v:
        return json.dumps(v, ensure_ascii=False)
    return "'" + json.dumps(v, ensure_ascii=False)[1:-1].replace('\\"', '"') + "'"


TAB, NL = chr(9), chr(10)


def scalar(v):
    return v is None or isinstance(v, (bool, int, float, str))


def ts(v, indent=0, width=130):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        r_ = repr(v)
        return r_[:-2] if r_.endswith(".0") else r_
    if isinstance(v, str):
        return qs(v)
    if isinstance(v, (list, tuple)):
        one = "[" + ", ".join(ts(x, indent + 1, 10**9) for x in v) + "]"
        rows = all(scalar(x) for x in v) or all(isinstance(x, (list, tuple)) and all(scalar(y) for y in x) for x in v)
        if rows or len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "[" + NL + "".join(pad + ts(x, indent + 1, width) + "," + NL for x in v) + TAB * indent + "]"
    if isinstance(v, dict):
        def key(k):
            return k if re.fullmatch(r"[A-Za-z_$][\w$]*|\d+", str(k)) else qs(str(k))

        one = "{" + ", ".join(f"{key(k)}: {ts(x, indent + 1, 10**9)}" for k, x in v.items()) + "}"
        if len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "{" + NL + "".join(f"{pad}{key(k)}: {ts(x, indent + 1, width)}," + NL for k, x in v.items()) + TAB * indent + "}"
    raise TypeError(type(v))


out = []


def emit(s=""):
    out.append(s)


def head(title):
    emit("// ── " + title + " " + "─" * max(4, 110 - len(title)))
    emit()


emit("// Real outputs used on screen in AI14, generated from")
emit("// series/02-artificial-intelligence/ai14-words-as-numbers-tokens-and-embeddings/code/{visual_data,output_tokens_embeddings}.txt and")
emit("// tokens_and_embeddings.py (verbatim), plus AI01's code/visual_data.txt (GPT-2's printed tokens of 'Why is the sky blue?'; AI14 §6")
emit("// prints only their IDs), by the episode's converter (code/make_embedding_data.py <code dir> <this file> [<script.long.md> <script.short.md>]),")
emit("// which parses the saved outputs, re-checks every number that appears twice (the hands-on against §1 and §13, §3's merges re-applied")
emit("// to every printed split, the curve against the checkpoints, §7's one-hot row, §8's arithmetic and angles, §10's ranks, §11's")
emit("// centers, §13's matrix against its pairs, …), and checks that the strings the two scripts quote and the numbers the narration")
emit("// speaks are exactly what this data gives. GENERATED: never edit a number by hand. Do NOT re-run visual_data.py or")
emit("// tokens_and_embeddings.py: the narration quotes these saved runs.")
emit("// Tags (AI14_TAGS in the kit): GPT-2's tokenizer and table `real numbers · GPT-2`; MiniLM `real numbers · all-MiniLM-L6-v2`; Qwen3")
emit("// `real tokenizer · Qwen3`; §3 `real run · our BPE on AI01–AI13's narration`; our sentences (§6, §12–§14) add `sentences we wrote`")
emit("// (§6: `our translations`); the hands-on's output `real output · GPT-2 + all-MiniLM-L6-v2`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-'; show them with `minus()`, which swaps in U+2212).")
emit("// `show2` / `show3` / `…Show` fields are DERIVED displays of a printed number with exactly 2 / 3 decimals (zero-padded when the")
emit("// print was shorter, e.g. 0.58 -> '0.580', exact; rounded half-up when it was longer, e.g. 0.778 -> '0.78'), as the script quotes")
emit("// them. Tokens are written as printed: a leading space is part of the token (' strawberry'); TokenChip / the kit draw it as a")
emit("// faint '·'. Byte-fragment tokens print as '�' (U+FFFD): draw them as slate `byte` chips, never as '�'.")
emit()
emit("/** One token as printed: [text, ID] (a leading space is part of the text). */")
emit("export type Tok = readonly [text: string, id: number];")
emit("/** A text and its tokens (one tokenizer). */")
emit("export type Split = {text: string; tokens: readonly Tok[]};")
emit("/** A token with a printed score: `scoreText` as printed, `show2` / `show3` the 2- / 3-decimal displays the script quotes. */")
emit("export type Scored = {token: string; score: number; scoreText: string; show2: string; show3: string};")
emit("/** An embedding row of GPT-2's table (§7): its first 6 of 768 numbers as printed, and its length. */")
emit("export type EmbedRow = {id: number; token: string; first6Texts: string[]; first6: number[]; lengthText: string};")
emit("/** One word's split by our BPE after N merges (§3), at every checkpoint, plus GPT-2's own split. */")
emit("export type BpeWord = {word: string; count: number; steps: {merges: number; pieces: string[]}[]; gpt2: string[]; gpt2Space: string[]};")
emit("/** A point of a PCA map (§11: a word; §14: a sentence). */")
emit("export type MapPoint = {word: string; x: number; y: number};")
emit("/** A text, its token count, its tokens and the IDs the model receives. */")
emit("export type Tokenized = {text: string; n: number; tokens: readonly Tok[]; ids: readonly number[]};")
emit("/** §4: a text, its characters and UTF-8 bytes, GPT-2's byte-level IDs, Qwen3's and MiniLM's tokens. */")
emit("export type ByteCase = {text: string; chars: number; nBytes: number; bytes: readonly number[]; gpt2Ids: readonly number[]; gpt2Decodes: boolean;")
emit("\tqwen3: readonly Tok[]; minilm: readonly Tok[]};")
emit("/** §6: one language's version of the question. */")
emit("export type Lang = {lang: string; text: string; chars: number; bytes: number; gpt2Count: number; qwen3Count: number; gpt2Ids: readonly number[];")
emit("\tqwen3Tokens: readonly string[]; gpt2Tokens?: readonly Tok[]};")
emit()

head("§0 the models and their sizes")
emit("/** §0: library versions; GPT-2 (tokenizer: 50,257 = 256 byte tokens + 50,000 merges + '<|endoftext|>'; merges.txt's header and")
emit(" * first 5 merges, 'Ġ' = a leading space; 124,439,808 parameters, the table 50,257 × 768 = 38,597,376 = 31.0% of the model);")
emit(" * all-MiniLM-L6-v2 (WordPiece 30,522, lowercases, 6 layers, 384 numbers, 22,713,216 parameters, 1,170,060,424 training pairs);")
emit(" * Qwen3's tokenizer (151,669 = 151,643 + 26 special; its table 151,936 × 1,024, padded). */")
emit("export const MODELS = " + ts(MODELS) + ";")
emit()

head("§1 strawberry: what each model actually sees")
emit("/** §1: the word (10 letters, 3 r's at letters 3, 8, 9), GPT-2's r's per token (`counts`: st 0, raw 1, berry 2) and letters per")
emit(" * token, and its splits by GPT-2 / Qwen3 / MiniLM (WordPiece, lowercased; '##' marks a continuation): keys `plain` 'strawberry',")
emit(" * `space` ' strawberry' (mid-sentence), `cap` 'Strawberry', `capSpace`, `upper` 'STRAWBERRY', `plural`, `pluralSpace` (not every")
emit(" * tokenizer has every key). */")
emit("export const STRAWBERRY: {word: string; letters: number; char: string; count: number; positions: readonly number[];")
emit("\tcounts: readonly (readonly [token: string, count: number])[]; lettersPerToken: readonly number[];")
emit("\tgpt2: Record<'plain' | 'space' | 'cap' | 'capSpace' | 'upper' | 'plural' | 'pluralSpace', Split>;")
emit("\tqwen3: Record<'plain' | 'space' | 'upper' | 'plural', Split>; minilm: Record<'plain' | 'cap' | 'upper' | 'plural', Split>} = " + ts(STRAWBERRY) + ";")
emit("/** §1: GPT-2's 8 tokens of \"How many r's are in strawberry?\" (' strawberry' arrives as one token, 41236) and the IDs it receives. */")
emit("export const ASK: Tokenized = " + ts(ASK) + ";")
emit("/** §1: with 'the word \"strawberry\"' the word splits again (st · raw · berry): 13 tokens. */")
emit("export const ASK_WORD: Tokenized = " + ts(ASK_WORD) + ";")
emit("/** §1: the word spelled out with spaces: 10 GPT-2 tokens, 3 of them ' r' / 'r' (and Qwen3's). */")
emit("export const SPELLED: {text: string; gpt2: readonly Tok[]; rTokens: number; qwen3: readonly Tok[]} = " + ts({"text": SPELLED_TEXT, "gpt2": SPELLED_G, "rTokens": SPELLED_R, "qwen3": SPELLED_Q}) + ";")
emit()

head("§2 the corpus: the narration of AI01-AI13")
emit("/** §2: our narration (AI01–AI13) as characters (133,415 steps, a list of 73), whole words (22,969, a list of 4,535) and tokens")
emit(" * (GPT-2 30,665: 1.335 per word, 0.749 words per token; Qwen3 29,448; MiniLM 30,746; 4.35 characters per GPT-2 token). */")
emit("export const CORPUS = " + ts(CORPUS) + ";")
emit()

head("§3 byte pair encoding from scratch, on the corpus")
emit("/** §3: our BPE (lowercase letters only: 23,834 words, 2,454 different; 'strawberry' 0 times). `merges` 1–30 as printed")
emit(" * ('1. t + h -> th (2,700)'), new symbols of merges 31–60 and 991–1000, `checkpoints` (merges 0 … 1,000: vocabulary = 26 + merges,")
emit(" * tokens per word printed + `tpwShow` 2 decimals), the `curve` every 25 merges (41 points), `builds` (the merges that build")
emit(" * strawberry's pieces). */")
emit("export const BPE = " + ts(BPE) + ";")
emit("/** §3: six words re-split at every checkpoint (`steps`: merges 0, 1, 2, 5, 10, 25, 50, 100, 200, 500, 1,000), their corpus count,")
emit(" * and GPT-2's own split (`gpt2`, `gpt2Space` with a leading space). */")
emit("export const BPE_WORDS: Record<'strawberry' | 'learning' | 'network' | 'reinforcement' | 'backpropagation' | 'tokens', BpeWord> = " + ts(SPLITS) + ";")
emit()

head("§4 no unknown tokens: bytes vs a fixed word-piece list")
emit("/** §4: the strawberry emoji (1 character, 4 UTF-8 bytes 240 159 141 147; GPT-2: 3 byte tokens 8582 235 241, decoding back to it;")
emit(" * Qwen3: one token; MiniLM: [UNK] 100), the Hindi word for strawberry, and 'Strawberry 🍓'. Qwen3's '�' are byte fragments. */")
emit("export const BYTES: Record<'emoji' | 'hindiWord' | 'mixed', ByteCase> = " + ts(BYTES) + ";")
emit()

head("§5 tokenization quirks: numbers and code")
emit("/** §5: GPT-2 vs Qwen3 pieces: `digits` '1234567' (123 · 45 · 67 vs one per digit), `year`, `yearSpace`, `price`, `pi`, `sum`")
emit(" * '12345 + 67890 =', `loop`, `indent` (8 spaces + 'return x'). */")
emit("export const QUIRKS = " + ts(QUIRKS) + ";")
emit()

head("§6 the same question in three languages (translations are ours)")
emit("/** §6: 'Why is the sky blue?' in English / Hindi / Japanese (our translations): characters, UTF-8 bytes, GPT-2 tokens (6 / 31 / 18)")
emit(" * and IDs, Qwen3 tokens (6 / 19 / 8). `en.gpt2Tokens` (texts + IDs) are AI01's printed tokens, the same IDs. */")
emit("export const LANGS: Record<'en' | 'hi' | 'ja', Lang> = " + ts(LANGS) + ";")
emit()

head("§7 token ID -> embedding: a row of a learned table")
emit("/** §7: GPT-2's table (50,257 rows × 768, 38,597,376 numbers); `row[id]` for 301 'st', 1831 'raw', 8396 'berry', 41236 ' strawberry',")
emit(" * 6766 ' sky' (first 6 of 768 as printed, length); the one-hot lookup for 1831 (equals row 1831 exactly); row lengths min / median / max. */")
emit("export const TABLE: {rows: number; rowsText: string; cols: number; numbers: number; numbersText: string; pctText: string; row: Record<number, EmbedRow>;")
emit("\toneHot: {id: number; size: number; sizeText: string; equal: boolean; first6Texts: string[]}; lengths: {minText: string; medianText: string; maxText: string}} = " + ts(TABLE) + ";")
emit()

head("§8 cosine similarity, worked on GPT-2's table")
emit("/** §8: ' cat' vs ' dog' (dot 5.756, lengths 3.258 and 3.214, cosine 0.550, 56.6°) and ' cat' vs ' the' (0.206, 78.1°); after")
emit(" * scaling to length 1 (`unit`: distance 0.949, distance² = 2 − 2 × cosine: 0.9004 = 0.9004); ' cat''s nearest by raw dot")
emit(" * product vs by cosine (with each row's length, 2 decimals). */")
emit("export const COSINE = " + ts(COSINE) + ";")
emit()

head("§9 nearest neighbors in GPT-2's table")
emit("/** §9: the 8 nearest rows by cosine (own row excluded) of ' strawberry', ' king', ' seven', ' Monday', ' blue', ' Paris'. */")
emit("export const NEIGHBORS: Record<'strawberry' | 'king' | 'seven' | 'monday' | 'blue' | 'paris', {word: string; list: Scored[]}> = " + ts(NEIGHBORS) + ";")
emit()

head("§10 analogies by arithmetic on GPT-2's table")
emit("/** §10: a − b + c, cosine to every row: `top5` with the input words left out, `top3` with them in, and the wanted word's rank and")
emit(" * cosine: `kingQueen` (queen rank 1, 0.709; with inputs, king 0.776 first), `parisRome` (Rome rank 5, 0.580), `walkSwim`. */")
emit("export const ANALOGIES: Record<'kingQueen' | 'parisRome' | 'walkSwim', {a: string; b: string; c: string; top5: Scored[]; top3: Scored[]; want: string; rank: number; cosText: string}> = " + ts(ANALOGIES) + ";")
emit()

head("§11 a 2-D map of GPT-2 embeddings (PCA of 32 rows)")
emit("/** §11: PCA of 32 length-1 rows (' one' … ' mango'; words printed without their leading space): 4 groups of 8 points (x, y as")
emit(" * printed) with their printed centers; the 2 directions keep 19.6% + 13.9%; average cosine within a group 0.551, between 0.246")
emit(" * (`…Show` 0.55 / 0.25); every word's nearest of the other 31 is in its own group: 32 of 32. y up (countries at the bottom). */")
emit("export const MAP32: {varianceTexts: string[]; groups: {name: string; points: MapPoint[]; center: [number, number]}[]; withinText: string; betweenText: string;")
emit("\twithinShow: string; betweenShow: string; nnSame: number; n: number} = " + ts(MAP32) + ";")
emit()

head("§12 static vs contextual: the word 'bank'")
emit("/** §12: three sentences we wrote; GPT-2's table gives ' bank' one row (3331, cosine 1.0); MiniLM's output vectors after 6 layers:")
emit(" * river vs money 0.785, river vs loan 0.768, money vs loan 0.847 (texts); GPT-2's hidden states after layers 6 and 12, for comparison. */")
emit("export const BANK = " + ts(BANK) + ";")
emit()

head("§13 sentence embeddings (all-MiniLM-L6-v2; sentences we wrote)")
emit("/** §13: mean pooling for 'I forgot my password.': 7 word pieces ([CLS] … [SEP]), each piece's first 4 of 384 (`vectorTexts`), the")
emit(" * average (first 4, length 5.742) and the average scaled to length 1 (first 4, length 1.000; equals embed()). */")
emit("export const POOL = " + ts(POOL) + ";")
emit("/** §13: the 6 × 6 cosine matrix of six sentences (rows and columns in this order): `texts` as printed ('0.3'), `shows` with 2")
emit(" * decimals ('0.30', '1.00'), `values`. */")
emit("export const SIM6 = " + ts(SIM6) + ";")
emit("/** §13: seven pairs under three recipes: MiniLM mean pooling (its recipe), MiniLM's [CLS] vector only, GPT-2's last layer")
emit(" * averaged (`…Text` as printed). */")
emit("export const PAIRS = " + ts(PAIRS) + ";")
emit("/** §13: the range over all 55 pairs of 11 sentences under each recipe: MiniLM mean −0.039 to 0.978, [CLS] 0.494 to 0.986, GPT-2")
emit(" * averaged 0.983 to 1.000. */")
emit("export const RANGES = " + ts(RANGES) + ";")
emit("/** §13: search by meaning: the query and the 6 sentences ranked by cosine (`scoreText` as printed). */")
emit("export const SEARCH = " + ts(SEARCH) + ";")
emit()

head("§14 a 2-D map of sentence embeddings (PCA of 12 MiniLM vectors)")
emit("/** §14: 12 sentences we wrote in 3 topics (weather, food, tech support), PCA x / y as printed (`word` = the sentence); 16.4% +")
emit(" * 14.2%; average cosine within a topic 0.242, between 0.096. Not used by the script's visuals; here for completeness. */")
emit("export const MAP12: {varianceTexts: string[]; groups: {name: string; points: MapPoint[]}[]; withinText: string; betweenText: string} = " + ts({**MAP12, "groups": [{"name": g["name"], "points": [{"word": p["text"], "x": p["x"], "y": p["y"]} for p in g["points"]]} for g in GROUPS14]}) + ";")
emit()

head("§15 bias baked in: a small probe of GPT-2's table")
emit("/** §15: 12 job words sorted by (cosine with ' she') − (cosine with ' he'): nurse +0.125 … architect −0.009 (`…Text` as printed;")
emit(" * `projText` = the projection on an averaged she-minus-he direction); ' he' vs ' she' 0.636; four jobs that split into two")
emit(" * tokens (no single row). */")
emit("export const BIAS = " + ts(BIAS) + ";")
emit()

head("the hands-on: code/tokens_and_embeddings.py and its output")
emit("/** code/tokens_and_embeddings.py, every line verbatim (header comment and blank lines included; 31 lines). */")
emit("export const HANDS_ON_SOURCE = [")
for l in SRC_LINES:
    emit("\t" + qs(l) + ",")
emit("];")
emit(f"/** The lines shown on screen: the two-line header comment and blank lines dropped, the rest verbatim ({len(CODE_LINES)} lines; the")
emit(f" * longest is {MAX_CODE} characters, i.e. {MAX_CODE} × 0.6 × size px in the Notebook). */")
emit("export const HANDS_ON_CODE = [")
for l in CODE_LINES:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into HANDS_ON_CODE for S15's glows (single lines, or [first, last] ranges): gpt2 + forWord (cyan, 'tokenizes strawberry'),")
emit(" * sentences (cyan) + model (violet, 'embeds five sentences'), meanPool (cyan, 'averages'), normalize ('normalizes'), sim (amber,")
emit(" * 'three cosines'), and the rest. */")
emit("export const HANDS_ON_LINES = " + ts(HL) + " as const;")
emit("/** Two Notebook cells, as [first, last] indices into HANDS_ON_CODE: the tokens part (imports + section 1) and the embeddings part. */")
emit("export const HANDS_ON_CELLS = " + ts(CELLS) + " as const;")
emit(f"/** code/output_tokens_embeddings.txt, verbatim, one line each (7; the longest is {MAX_OUT} characters). */")
emit("export const HANDS_ON_OUTPUT = [")
for l in OUT_LINES:
    emit("\t" + qs(l) + ",")
emit("];")
emit("/** Indices into HANDS_ON_OUTPUT: the two token lines, the r counts, 384, the three cosine lines ([first, last]), the dog / man line. */")
emit("export const HANDS_ON_OUTPUT_LINES = " + ts(OUT_IDX) + " as const;")
emit("/** The five sentences the hands-on embeds, and its three printed cosines ('0.55', '0.30', '0.98'). */")
emit("export const HANDS_ON_PAIRS = " + ts({"sentences": HANDS_SENT, "pairs": HANDS_PAIRS}) + ";")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
