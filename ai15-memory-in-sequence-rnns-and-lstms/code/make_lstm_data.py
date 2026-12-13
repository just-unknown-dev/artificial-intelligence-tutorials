# AI15: convert the episode's real outputs into remotion/src/episodes/ai15/data.ts.
# Parses visual_data.txt (sections 0-9), output_char_lstm.txt, make_corpus.txt and the hands-on char_lstm.py (verbatim), reads
# corpus.txt (the text both scripts trained on) and re-checks them against each other wherever a number appears twice:
#   §0  the vocabulary = sorted(set(corpus.txt)) (73, newline id 0, space 1, 'a' 47, 'z' 72), the character / word / paragraph
#       counts against corpus.txt and make_corpus.txt (its 13 per-script rows add up; its frequencies add up to 133,415), the
#       split 120,415 + 13,000 and 9.7%, the unseen text's start, 'Just Known' / 'known' as ids, 133,415 / 30,665 = 4.35 / 4.4;
#   §1  every sum re-done from the printed word vectors, Wx, Wh, b and the previous memory, every memory = tanh(sum), the bag-of-
#       words averages, the worked first number, the largest difference of the final memories (1.1660);
#   §2  the four printed lines against output_char_lstm.txt (verbatim), the 2-decimal losses against the 4-decimal curve, ln(73),
#       e^loss for the four "fair pick" lines, the samples at 0 / 200 / 1,000 / 1,500 against the printed lines, every parameter
#       count from char_lstm.py's sizes (2,336 + 82,944 + 9,417 = 94,697);
#   §3  the 19 characters spell the sentence, each step's 'actual next' is the next character, its p against the top 3;
#   §4  the sentence's characters, the largest surprise ('d' in 'update', 5.93), the sentence sits in the unseen text;
#   §5  20,736 = (32 + 128) x 128 + 2 x 128, GRU = 3 x and LSTM = 4 x that, 32,489 = 2,336 + 20,736 + 9,417, LSTM 1.5524 = §2;
#   §6  each model's 11 "at k" values against its 100-value list, the "first k below 1%" against the list;
#   §7  chance 1 in 8 = 12.5%, GRU / LSTM weights = 3 x / 4 x the RNN's, "every gap right" steps (1,000 vs 1,500);
#   §8  unit 27's forget row = the top-4 table's first row, 32 = 1 + 30 + 1 steps, the ranges the script quotes;
#   §9  each per-position list averages to the length-20 figure, the x-marks against the digits, the 8 x 8 rows sum to ~1 and peak
#       on the diagonal (as printed), the attention model wrote the string back.
# With the two script files it also checks that the strings the scripts quote (chips, counters, readouts, bars, the hands-on's
# output) are exactly what the data gives.
#
# Do NOT re-run visual_data.py or char_lstm.py: the narration was written against these saved outputs. This only reads them.
#
#   python -I make_lstm_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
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


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
out_lstm = read("output_char_lstm.txt")
mk = read("make_corpus.txt")
hands_py = read("char_lstm.py")
corpus = (CODE / "corpus.txt").read_text(encoding="utf-8")  # exactly as the scripts read it (no newline translation needed: '\n' only)
assert "\r" not in corpus

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec, titles = {}, {}
cur = None
RUN_TIME = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        titles[cur] = m.group(2)
        continue
    m = re.match(r"^run time: (\d+) s$", line)
    if m:
        RUN_TIME = int(m.group(1))
        continue
    if cur is not None and line.strip():
        sec[cur].append(line)
assert sorted(sec) == list(range(10)), sorted(sec)
assert RUN_TIME == 2396


def find(s, pattern):
    """The first line of section s matching `pattern` (regex) and its match."""
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def find_all(s, pattern):
    return [(line, m) for line in sec[s] for m in [re.search(pattern, line)] if m]


def lines_after(s, pattern, count):
    for i, line in enumerate(sec[s]):
        if re.search(pattern, line):
            return sec[s][i + 1:i + 1 + count]
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def jspan(line, marker):
    """The JSON list or dict text that starts right after `marker` (balanced brackets; the line may continue)."""
    i = line.index(marker) + len(marker)
    while line[i] == " ":
        i += 1
    depth = 0
    instr = False
    for j in range(i, len(line)):
        ch = line[j]
        if ch == '"' and line[j - 1] != "\\":
            instr = not instr
        if instr:
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                return line[i:j + 1]
    raise AssertionError(f"unbalanced after {marker!r}: {line}")


def jafter(line, marker):
    return json.loads(jspan(line, marker))


def jtexts(line, marker):
    """The same JSON with every number kept as its printed text ('0.1', '-0.1', '0.0', '6.6e-09'); strings stay strings."""
    return json.loads(jspan(line, marker), parse_float=str, parse_int=str)


def unshow(s):
    """visual_data.py prints a newline as the two characters '\\' 'n' (its show()); the vocabulary has no backslash, so this is exact."""
    return s.replace("\\n", "\n")


def num(t):
    return int(t.replace(",", ""))


def rnd(v, places):
    """Round half-up (Decimal of the printed text / repr) to `places` decimals, as a float."""
    q = Decimal(1).scaleb(-places)
    return float(Decimal(repr(v) if isinstance(v, float) else str(v)).quantize(q, rounding=ROUND_HALF_UP))


def fix(t, places):
    """A printed number as text with exactly `places` decimals, half-up ('0.0155' -> '0.02', '-0.4' -> '-0.40')."""
    q = Decimal(1).scaleb(-places)
    s = str(Decimal(t).quantize(q, rounding=ROUND_HALF_UP))
    return "0." + "0" * places if s.startswith("-0.") and Decimal(s) == 0 else s


def pct1(p_text):
    """A printed fraction ('0.072', '0.01') as a percentage with 1 decimal, exact ('7.2', '1.0')."""
    return f"{Decimal(p_text) * 100:.1f}"


def sci(t):
    """'4.8e-05' -> '4.8 × 10^{-5}' (MathText; ASCII '-', minus() swaps in U+2212); other texts unchanged."""
    m = re.fullmatch(r"(-?[\d.]+)e([+-])0*(\d+)", t)
    if not m:
        return t
    return f"{m.group(1)} × 10^{{{'-' if m.group(2) == '-' else ''}{m.group(3)}}}"


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci_script(t):
    """'4.8e-05' as the script writes it: '4.8 × 10⁻⁵'."""
    m = re.fullmatch(r"(-?[\d.]+)e([+-])0*(\d+)", t)
    return f"{m.group(1)} × 10{(('-' if m.group(2) == '-' else '') + m.group(3)).translate(SUP)}"


def mins(s):
    """ASCII '-' -> U+2212 before digits (the on-screen minus, as minus() does)."""
    return re.sub(r"(^|[\s\[(,:={])-(?=\d|\.\d)", r"\1−", s)


def fi(n):
    return f"{n:,}"


QUOTES_LONG = []
QUOTES_SHORT = []

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the corpus and the vocabulary (+ make_corpus.txt, corpus.txt)
_, m = find(0, r"^torch (\S+); threads (\d+)$")
TORCH, THREADS = m.group(1), int(m.group(2))
assert THREADS == 8
_, m = find(0, r"corpus\.txt: the narration of AI01-AI13; ([\d,]+) characters, ([\d,]+) words, (\d+) paragraphs \(one per line\)")
N_CHARS, N_WORDS, N_PARAS = num(m.group(1)), num(m.group(2)), int(m.group(3))
assert len(corpus) == N_CHARS == 133415
assert len(corpus.split()) == N_WORDS == 22969
assert corpus.count("\n") == N_PARAS == 617 and corpus.endswith("\n")
line, m = find(0, r"^vocabulary: (\d+) distinct characters \(sorted, as the hands-on numbers them\): ")
VOCAB = json.loads(line[m.end():])
assert len(VOCAB) == int(m.group(1)) == 73
assert list(VOCAB) == sorted(set(corpus))
_, m = find(0, r"space = id (\d+), newline = id (\d+), 'a' = id (\d+), 'z' = id (\d+)")
SPACE_ID, NL_ID, A_ID, Z_ID = (int(m.group(i)) for i in range(1, 5))
assert (VOCAB.index(" "), VOCAB.index("\n"), VOCAB.index("a"), VOCAB.index("z")) == (SPACE_ID, NL_ID, A_ID, Z_ID) == (1, 0, 47, 72)
_, m = find(0, r"split: trains on the first ([\d,]+) characters; never trains on the last ([\d,]+) \(([\d.]+)% of the text\)")
TRAIN_CHARS, UNSEEN_CHARS, UNSEEN_PCT = num(m.group(1)), num(m.group(2)), m.group(3)
assert TRAIN_CHARS + UNSEEN_CHARS == N_CHARS and UNSEEN_CHARS == 13000
assert f"{100 * UNSEEN_CHARS / N_CHARS:.1f}" == UNSEEN_PCT == "9.7"
line, m = find(0, r"the unseen text starts: ")
UNSEEN_START = unshow(json.loads(line[m.end():]))
assert corpus[-13000:].startswith(UNSEEN_START) and len(UNSEEN_START) == 160
line, _ = find(0, r"'Just Known' as character ids: ")
JK_IDS = jafter(line, "character ids:")
assert JK_IDS == [VOCAB.index(c) for c in "Just Known"]
line, _ = find(0, r"'known' as character ids: ")
KNOWN_IDS = jafter(line, "character ids:")
assert KNOWN_IDS == [VOCAB.index(c) for c in "known"]
_, m = find(0, r"GPT-2's tokenizer turns the same text into ([\d,]+) tokens, ([\d.]+) characters per token; so a character model takes ([\d.]+) x as many steps")
GPT2_TOKENS, CPT, RATIO = num(m.group(1)), m.group(2), m.group(3)
assert f"{N_CHARS / GPT2_TOKENS:.2f}" == CPT == "4.35" and f"{N_CHARS / GPT2_TOKENS:.1f}" == RATIO == "4.4"
line, m = find(0, r"^  '(This is Just Known\.)': (\d+) characters = (\d+) steps for a character model; GPT-2 tokens: ")
SENT = m.group(1)
assert len(SENT) == int(m.group(2)) == int(m.group(3)) == 19
GPT2_PIECES = jafter(line, "GPT-2 tokens:")
assert "".join(GPT2_PIECES) == SENT and line.endswith(f"= {len(GPT2_PIECES)} steps") and len(GPT2_PIECES) == 5

# make_corpus.txt: one row per script, totals, the frequency table
mk_lines = mk.rstrip("\n").split("\n")
PER_SCRIPT = []
for l_ in mk_lines:
    m = re.match(r"^  (ai(\d\d)-[a-z0-9-]+): (\d+) paragraphs, ([\d,]+) words$", l_)
    if m:
        PER_SCRIPT.append({"code": f"AI{m.group(2)}", "slug": m.group(1), "paragraphs": int(m.group(3)), "words": num(m.group(4))})
assert [p["code"] for p in PER_SCRIPT] == [f"AI{i:02d}" for i in range(1, 14)]
m = re.search(r"^total: (\d+) paragraphs, ([\d,]+) words, ([\d,]+) characters$", mk, re.M)
assert (int(m.group(1)), num(m.group(2)), num(m.group(3))) == (N_PARAS, N_WORDS, N_CHARS)
assert sum(p["paragraphs"] for p in PER_SCRIPT) == N_PARAS and sum(p["words"] for p in PER_SCRIPT) == N_WORDS
m = re.search(r"^distinct characters \(the model's vocabulary\): (\d+)$", mk, re.M)
assert int(m.group(1)) == len(VOCAB)
fl = next(l_ for l_ in mk_lines if l_.startswith("characters by frequency: "))
FREQ = [[ast.literal_eval(a), int(b)] for a, b in re.findall(r"""('(?:[^'\\]|\\.)+'|"(?:[^"\\]|\\.)+"):(\d+)""", fl)]
assert len(FREQ) == 73 and sum(c for _, c in FREQ) == N_CHARS and sorted(ch for ch, _ in FREQ) == list(VOCAB)
assert all(corpus.count(ch) == c for ch, c in FREQ)
fl = next(l_ for l_ in mk_lines if l_.startswith("first 200 characters: "))
FIRST200 = ast.literal_eval(fl[len("first 200 characters: "):])
assert corpus.startswith(FIRST200) and len(FIRST200) == 200

CORPUS = {
    "chars": N_CHARS, "charsText": fi(N_CHARS), "words": N_WORDS, "wordsText": fi(N_WORDS), "paragraphs": N_PARAS,
    "perScript": PER_SCRIPT,
    "vocab": VOCAB, "vocabSize": len(VOCAB), "ids": {"newline": NL_ID, "space": SPACE_ID, "a": A_ID, "z": Z_ID},
    "trainChars": TRAIN_CHARS, "trainCharsText": fi(TRAIN_CHARS), "unseenChars": UNSEEN_CHARS, "unseenCharsText": fi(UNSEEN_CHARS),
    "unseenPctText": UNSEEN_PCT, "unseenStart": UNSEEN_START,
    "justKnownIds": JK_IDS, "knownIds": KNOWN_IDS,
    "gpt2Tokens": GPT2_TOKENS, "gpt2TokensText": fi(GPT2_TOKENS), "charsPerTokenText": CPT, "stepsRatioText": RATIO,
    "sentence": SENT, "sentenceChars": len(SENT), "gpt2Pieces": GPT2_PIECES,
    "freq": FREQ, "first200": FIRST200, "torch": TORCH, "threads": THREADS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 one RNN cell by hand
line, _ = find(1, r"^word vectors \(made up\): ")
WV_T = jtexts(line, "(made up):")
WV = {k: [float(x) for x in v] for k, v in WV_T.items()}
line, _ = find(1, r"^Wx \(3 x 2\): ")
WX_T = jtexts(line, "(3 x 2):")
line, _ = find(1, r"^Wh \(3 x 3\): ")
WH_T = jtexts(line, "(3 x 3):")
line, _ = find(1, r"^b: ")
B_T = jtexts(line, "b:")
WX = [[float(x) for x in r_] for r_ in WX_T]
WH = [[float(x) for x in r_] for r_ in WH_T]
B = [float(x) for x in B_T]
assert len(WX) == 3 and all(len(r_) == 2 for r_ in WX) and len(WH) == 3 and all(len(r_) == 3 for r_ in WH) and len(B) == 3


def read_order(label):
    line, _ = find(1, rf'^reading "{label}": ')
    steps_t = json.loads(jspan(line, f'"{label}":'), parse_float=str)
    h_old = [0.0, 0.0, 0.0]
    steps = []
    for st in steps_t:
        x = WV[st["word"]]
        s_exp = [sum(WX[i][k] * x[k] for k in range(2)) + sum(WH[i][k] * h_old[k] for k in range(3)) + B[i] for i in range(3)]
        s_pr = [float(v) for v in st["sum"]]
        h_pr = [float(v) for v in st["h"]]
        assert all(abs(a - b) < 2e-3 for a, b in zip(s_exp, s_pr)), (label, st, s_exp)
        assert all(abs(math.tanh(a) - b) < 6e-5 for a, b in zip(s_pr, h_pr)), (label, st)
        steps.append({"word": st["word"], "sumTexts": st["sum"], "hTexts": st["h"], "h": h_pr, "h2Shows": [fix(t, 2) for t in st["h"]]})
        h_old = h_pr
    assert " ".join(s["word"] for s in steps) == label
    return steps


DBM = read_order("dog bites man")
MBD = read_order("man bites dog")
avgs = [jtexts(l_, "no order):") for l_, _ in find_all(1, r"average of the word vectors \(a bag of words, no order\): ")]
assert len(avgs) == 2 and avgs[0] == avgs[1]
AVG_T = avgs[0]
assert all(abs(sum(WV[w][k] for w in WV) / 3 - float(AVG_T[k])) < 6e-5 for k in range(2))
_, m = find(1, r"^worked: first step, first memory number: (tanh\(([\d.-]+) x ([\d.-]+) \+ ([\d.-]+) x ([\d.-]+) \+ \(Wh \. 0 = 0\) \+ ([\d.-]+)\) = tanh\(([\d.-]+)\) = ([\d.-]+))$")
WORKED_TEXT = m.group(1)
w = [m.group(i) for i in range(2, 9)]
assert [float(w[0]), float(w[2])] == WX[0] and [float(w[1]), float(w[3])] == WV["dog"] and float(w[4]) == B[0]
assert abs(float(w[0]) * float(w[1]) + float(w[2]) * float(w[3]) + float(w[4]) - float(w[5])) < 1e-9 and w[5] == DBM[0]["sumTexts"][0]
assert w[6] == DBM[0]["hTexts"][0] and abs(math.tanh(float(w[5])) - float(w[6])) < 6e-5
WORKED_SHOW = f"tanh({w[0]} × {w[1]} + {w[2]} × ({w[3]}) + 0 + {w[4]}) = tanh({w[5]}) = {w[6]}"
_, m = find(1, r"^final memories differ by up to ([\d.]+); the bag-of-words averages are identical$")
DIFF_T = m.group(1)
assert abs(max(abs(a - b) for a, b in zip(DBM[-1]["h"], MBD[-1]["h"])) - float(DIFF_T)) < 2e-4
CELL = {
    "memory": 3, "wordVecTexts": WV_T, "wxTexts": WX_T, "whTexts": WH_T, "bTexts": B_T,
    "dogBitesMan": DBM, "manBitesDog": MBD, "avgTexts": AVG_T,
    "workedText": WORKED_TEXT, "workedShow": WORKED_SHOW, "diffText": DIFF_T,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 the hands-on run, step for step
m = re.fullmatch(r"the hands-on run, step for step \(char_lstm\.py: LSTM, (\d+) memory numbers, Adam ([\d.]+), (\d+) snippets of (\d+) characters per step, ([\d,]+) steps\)", titles[2])
HIDDEN, LR, BATCH, SNIP, STEPS = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), num(m.group(5))
_, m = find(2, r"^weights and biases: ([\d,]+) \(embedding ([\d,]+), LSTM ([\d,]+), output layer ([\d,]+)\); training took (\d+) s on our laptop's CPU \(timed on our machine\)$")
P_ALL, P_EMB, P_LSTM, P_HEAD, SECONDS = (num(m.group(i)) for i in range(1, 6))
EMB = 32
V = len(VOCAB)
assert P_EMB == V * EMB and P_LSTM == 4 * ((EMB + HIDDEN) * HIDDEN + 2 * HIDDEN) and P_HEAD == HIDDEN * V + V and P_ALL == P_EMB + P_LSTM + P_HEAD
# char_lstm.py states the same sizes
assert "hidden=128" in hands_py and "nn.Embedding(vocab, 32)" in hands_py and "lr=0.003" in hands_py and "range(1501)" in hands_py
assert "(64,)" in hands_py and "101" in hands_py and "13_000" in hands_py and HIDDEN == 128 and LR == "0.003" and (BATCH, SNIP, STEPS) == (64, 101, 1500)
PRINTED = lines_after(2, r"^the four printed lines, as in output_char_lstm\.txt:$", 4)
OUT_LINES = out_lstm.rstrip("\n").split("\n")
assert len(OUT_LINES) == 4 and [p[2:] for p in PRINTED] == OUT_LINES and all(p.startswith("  ") for p in PRINTED)
_, m = find(2, r"^match with output_char_lstm\.txt: (True|False)$")
assert m.group(1) == "True"
PRINTED_ROWS = []
for l_ in OUT_LINES:
    m = re.fullmatch(r"step ([\d,]+) \| loss on unseen text ([\d.]+) \| (.*)", l_)
    PRINTED_ROWS.append({"step": num(m.group(1)), "stepText": m.group(1), "lossText": m.group(2), "repr": m.group(3), "text": ast.literal_eval(m.group(3))})
assert [r_["step"] for r_ in PRINTED_ROWS] == [0, 200, 1000, 1500]
line, _ = find(2, r"^loss on unseen text, every 100 steps: ")
UNSEEN_T = jtexts(line, "every 100 steps:")
line, _ = find(2, r"^training loss, average of each block of 100 steps")
TRAIN_T = jtexts(line, "steps before it):")
UNSEEN_STEPS = [int(s) for s, _ in UNSEEN_T]
assert UNSEEN_STEPS == list(range(0, 1501, 100)) and [int(s) for s, _ in TRAIN_T] == list(range(100, 1501, 100))
unseen_at = {int(s): t for s, t in UNSEEN_T}
for r_ in PRINTED_ROWS:  # the 2-decimal printed loss is the 4-decimal curve, rounded
    assert fix(unseen_at[r_["step"]], 2) == r_["lossText"], r_
_, m = find(2, r"^a random guess among (\d+) characters scores ln\(\d+\) = ([\d.]+)$")
assert int(m.group(1)) == V and f"{math.log(V):.4f}" == m.group(2)
LN73 = m.group(2)
FAIR = []
for _, m in find_all(2, r"^  step ([\d,]+): loss ([\d.]+) = as unsure as a fair pick among e\^([\d.]+) = ([\d.]+) characters$"):
    st = num(m.group(1))
    assert m.group(2) == m.group(3) and float(m.group(2)) == float(unseen_at[st]) and fix(unseen_at[st], 4) == m.group(2)
    assert f"{math.exp(float(m.group(2))):.2f}" == m.group(4)
    FAIR.append({"step": st, "lossText": m.group(2), "picksText": m.group(4)})
assert [f["step"] for f in FAIR] == [0, 200, 1000, 1500]
SAMPLES = []
for l_ in lines_after(2, r"^samples \(prompt 'This is', 120 characters", 7):
    m = re.fullmatch(r"  step ([\d,]+): (.*)", l_)
    text = ast.literal_eval(m.group(2))
    assert text.startswith("This is") and len(text) == len("This is") + 120
    SAMPLES.append({"step": num(m.group(1)), "stepText": m.group(1), "repr": m.group(2), "text": text})
assert [s["step"] for s in SAMPLES] == [0, 50, 100, 200, 500, 1000, 1500]
for r_ in PRINTED_ROWS:
    s = next(s for s in SAMPLES if s["step"] == r_["step"])
    assert s["text"] == r_["text"]  # (§2 prints the samples JSON-quoted, the hands-on as Python repr)
S1500 = SAMPLES[-1]["text"]
UNDERLINES = []
for wd in ("bias", "downhill", "networks"):
    i = S1500.index(" " + wd) + 1
    assert S1500.count(wd) == 1
    UNDERLINES.append({"word": wd, "from": i, "to": i + len(wd)})
RUN = {
    "hidden": HIDDEN, "embed": EMB, "lrText": LR, "batch": BATCH, "snippet": SNIP, "steps": STEPS, "stepsText": fi(STEPS),
    "params": {"all": P_ALL, "allText": fi(P_ALL), "embedding": P_EMB, "lstm": P_LSTM, "lstmText": fi(P_LSTM), "head": P_HEAD},
    "seconds": SECONDS,
    "printed": [{k: r_[k] for k in ("step", "stepText", "lossText", "text")} for r_ in PRINTED_ROWS],
    "unseen": {"steps": UNSEEN_STEPS, "values": [float(t) for _, t in UNSEEN_T], "texts": [t for _, t in UNSEEN_T]},
    "train": {"steps": [int(s) for s, _ in TRAIN_T], "values": [float(t) for _, t in TRAIN_T], "texts": [t for _, t in TRAIN_T]},
    "ln73Text": LN73, "fair": FAIR,
    "samples": [{k: s[k] for k in ("step", "stepText", "text")} for s in SAMPLES],
    "underlines": UNDERLINES,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 the trained LSTM reads 'This is Just Known.'
READ_STEPS = []
for l_ in sec[3]:
    m = re.match(r'^\s*(\d+) ("(?:[^"\\]|\\.)*"): h (\[[^\]]*\]) c (\[[^\]]*\]) guesses (\[\[.*\]\]) actual next (null|"(?:[^"\\]|\\.)*") p (\S+)$', l_)
    if not m:
        continue
    ch = json.loads(m.group(2))
    guesses = [[unshow(g), t] for g, t in json.loads(m.group(5), parse_float=str)]
    actual = json.loads(m.group(6))
    actual = None if actual is None else unshow(actual)
    p_t = None if m.group(7) == "None" else m.group(7)
    st = {
        "step": int(m.group(1)), "ch": ch,
        "hTexts": json.loads(m.group(3), parse_float=str, parse_int=str), "cTexts": json.loads(m.group(4), parse_float=str, parse_int=str),
        "guesses": [{"ch": g, "pText": t, "pctShow": pct1(t), "right": g == actual} for g, t in guesses],
        "actual": actual, "pText": p_t, "pctShow": None if p_t is None else pct1(p_t),
    }
    assert len(st["hTexts"]) == 6 and len(st["cTexts"]) == 6 and len(st["guesses"]) == 3
    hit = [g for g in st["guesses"] if g["right"]]
    if actual is not None and hit:
        assert hit[0]["pText"] == p_t
    READ_STEPS.append(st)
assert "".join(s["ch"] for s in READ_STEPS) == SENT and [s["step"] for s in READ_STEPS] == list(range(1, 20))
for a, b in zip(READ_STEPS, READ_STEPS[1:]):
    assert a["actual"] == b["ch"]
assert READ_STEPS[-1]["actual"] is None
_, m = find(3, r"^the same weights at every step: the LSTM's ([\d,]+) weights are reused (\d+) times$")
assert num(m.group(1)) == P_LSTM and int(m.group(2)) == len(SENT)
READ = {"text": SENT, "steps": READ_STEPS, "rows": 6, "of": HIDDEN, "reusedText": m.group(1), "reusedTimes": int(m.group(2))}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 surprise per character
_, m = find(4, r"^average surprise \(loss\) on a word's first letter: ([\d.]+) \(([\d,]+) letters\); on its other letters: ([\d.]+) \(([\d,]+) letters\)$")
SUR = {"firstText": m.group(1), "firstCount": num(m.group(2)), "firstCountText": m.group(2), "otherText": m.group(3), "otherCount": num(m.group(4)), "otherCountText": m.group(4)}
_, m = find(4, r'^one sentence from the unseen text: "(.*)"$')
SUR_SENT = m.group(1)
assert SUR_SENT in corpus[-13000:]
line, _ = find(4, r"^  surprise per character")
SUR_CHARS = jtexts(line, "everything before it):")
assert "".join(c for c, _ in SUR_CHARS) == SUR_SENT
starts = [i for i, (c, _) in enumerate(SUR_CHARS) if c.isalpha() and (i == 0 or SUR_CHARS[i - 1][0] == " ")]
mx = max(range(len(SUR_CHARS)), key=lambda i: float(SUR_CHARS[i][1]))
assert SUR_CHARS[mx] == ["d", "5.93"] and SUR_SENT.index("update") + 2 == mx
SUR.update({"sentence": SUR_SENT, "chars": [{"ch": c, "text": t, "value": float(t)} for c, t in SUR_CHARS], "wordStarts": starts, "maxIndex": mx})
SURPRISE = SUR

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 the same run with a plain RNN
_, m = find(5, r"^RNN: ([\d,]+) weights in the recurrent layer \(([\d,]+) in all\); (\d+) s \(timed on our machine\)$")
R_REC, R_ALL, R_SEC = num(m.group(1)), num(m.group(2)), int(m.group(3))
assert R_REC == (EMB + HIDDEN) * HIDDEN + 2 * HIDDEN and R_ALL == P_EMB + R_REC + P_HEAD
line, _ = find(5, r"^  loss on unseen text, every 100 steps: ")
R_UNSEEN = jtexts(line, "every 100 steps:")
assert [int(s) for s, _ in R_UNSEEN] == UNSEEN_STEPS
_, m = find(5, r"^  step 1,500 sample: (.*)$")
R_SAMPLE = ast.literal_eval(m.group(1))
_, m = find(5, r"^LSTM \(from §2\): ([\d,]+) weights in the recurrent layer; loss on unseen text at step 1,500: ([\d.]+)$")
assert num(m.group(1)) == P_LSTM and m.group(2) == fix(unseen_at[1500], 4)
_, m = find(5, r"^sets of weights per step: plain RNN (\d), GRU (\d) \(reset, update, candidate\), LSTM (\d) \(input, forget, cell candidate, output\)$")
SETS = {"rnn": int(m.group(1)), "gru": int(m.group(2)), "lstm": int(m.group(3))}
assert SETS == {"rnn": 1, "gru": 3, "lstm": 4}
LAYER_W = {}
for _, m in find_all(5, r"^  a (RNN|GRU|LSTM) layer with (\d+) inputs and (\d+) memory numbers: ([\d,]+) weights$"):
    assert int(m.group(2)) == EMB and int(m.group(3)) == HIDDEN
    LAYER_W[m.group(1).lower()] = num(m.group(4))
assert LAYER_W == {k: SETS[k] * R_REC for k in SETS} and LAYER_W["lstm"] == P_LSTM
RNN_RUN = {
    "recurrent": R_REC, "recurrentText": fi(R_REC), "all": R_ALL, "allText": fi(R_ALL), "seconds": R_SEC,
    "unseen": {"steps": UNSEEN_STEPS, "values": [float(t) for _, t in R_UNSEEN], "texts": [t for _, t in R_UNSEEN]},
    "sample1500": R_SAMPLE, "lstmFinalText": fix(unseen_at[1500], 4),
    "setsPerStep": SETS, "layerWeights": LAYER_W, "layerWeightTexts": {k: fi(v) for k, v in LAYER_W.items()},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 vanishing gradients through time
_, m = find(6, r"^setup: (\d+) snippets of (\d+) characters from the unseen text; loss on the (\d+)\w\w character only")
assert (int(m.group(1)), int(m.group(2)), int(m.group(3))) == (64, 100, 101)
GRAD = {"snippets": 64, "length": 100}
blocks = [i for i, l_ in enumerate(sec[6]) if re.match(r"^(RNN|LSTM), (untrained|trained)", l_)]
assert len(blocks) == 4
for bi in blocks:
    head_l, all_l, raw_l = sec[6][bi:bi + 3]
    m = re.match(r"^(RNN|LSTM), (untrained|trained)(?: \(§\d\))?: relative to k = 0, at k = (\[[^\]]*\]): ", head_l)
    key = m.group(1).lower() + ("Trained" if m.group(2) == "trained" else "Untrained")
    ks = json.loads(m.group(3))
    at_t = jtexts(head_l, m.group(3) + ":")
    all_t = jtexts(all_l, "(3 significant digits):")
    assert len(all_t) == 100 and ks == [0, 1, 2, 5, 10, 20, 30, 40, 50, 75, 99]
    assert all(float(at_t[j]) == float(all_t[k]) for j, k in enumerate(ks)), key
    m2 = re.match(r"^  raw size at k = 0: ([\d.]+); first k below 1% of it: (\d+)$", raw_l)
    below = int(m2.group(2))
    vals = [float(t) for t in all_t]
    assert next(k for k, v in enumerate(vals) if v < 0.01) == below and vals[0] == 1.0
    last = max(k for k, v in enumerate(vals) if v > 0)
    GRAD[key] = {"ks": ks, "atTexts": at_t, "atShows": [sci(t) for t in at_t], "values": vals, "texts": all_t, "shows": [sci(t) for t in all_t],
                 "rawText": m2.group(1), "below1": below, "lastNonZero": last}
assert (GRAD["rnnUntrained"]["below1"], GRAD["lstmUntrained"]["below1"], GRAD["rnnTrained"]["below1"], GRAD["lstmTrained"]["below1"]) == (7, 9, 24, 17)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 remember the first symbol
_, m = find(7, r"one of (\d+) symbols, then a gap of random noise symbols \((\d+) others\), then '\?'; the model must name the first symbol\. Chance: 1 in (\d+) = ([\d.]+)%\. Memory of (\d+) numbers, Adam ([\d.]+), ([\d,]+) steps of (\d+) sequences; tested on ([\d,]+) new sequences per gap")
SYM, NOISE, CH_N, CHANCE = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
assert SYM == CH_N == 8 and f"{100 / SYM:.1f}" == CHANCE == "12.5"
MEM = {"symbols": SYM, "noiseSymbols": NOISE, "chanceText": CHANCE, "memory": int(m.group(5)), "lrText": m.group(6), "steps": num(m.group(7)), "batch": int(m.group(8)), "testN": num(m.group(9))}
FIXED = {}
for _, m in find_all(7, r"^  (RNN|LSTM): \(gap, % right after ([\d,]+) steps\): (\[\[.*\]\])$"):
    assert num(m.group(2)) == MEM["steps"]
    FIXED[m.group(1).lower()] = [{"gap": int(g), "text": t} for g, t in json.loads(m.group(3), parse_float=str, parse_int=str)]
assert list(FIXED) == ["rnn", "lstm"] and [x["gap"] for x in FIXED["rnn"]] == [5, 10, 20]
MIXED = {}
GAPS = None
names = {"RNN": "rnn", "GRU": "gru", "LSTM": "lstm", "LSTM, forget-gate bias 1": "lstmBias1"}
for i, l_ in enumerate(sec[7]):
    m = re.match(r"^  (RNN|GRU|LSTM|LSTM, forget-gate bias 1) \(([\d,]+) weights in the recurrent layer; (\d+) s\): \(step, \[\[gap, % right\], \.\.\.\]\); gap 200 is twice the longest it trained on$", l_)
    if not m:
        continue
    by_step = []
    for row in sec[7][i + 1:i + 6]:
        st, pairs = json.loads(row.strip(), parse_float=str, parse_int=str)
        by_step.append({"step": int(st), "texts": [t for _, t in pairs], "gaps": [int(g) for g, _ in pairs]})
    gaps = by_step[0]["gaps"]
    assert all(b["gaps"] == gaps for b in by_step) and [b["step"] for b in by_step] == [500, 1000, 1500, 2000, 3000]
    GAPS = GAPS or gaps
    assert gaps == GAPS == [5, 10, 20, 50, 100, 200]
    allright = next((b["step"] for b in by_step if all(t == "100.0" for t in b["texts"])), None)
    MIXED[names[m.group(1)]] = {"weights": num(m.group(2)), "weightsText": m.group(2), "seconds": int(m.group(3)),
                                 "byStep": [{"step": b["step"], "texts": b["texts"], "values": [float(t) for t in b["texts"]]} for b in by_step],
                                 "allRightFrom": allright}
assert list(MIXED) == ["rnn", "gru", "lstm", "lstmBias1"]
assert MIXED["gru"]["weights"] == 3 * MIXED["rnn"]["weights"] and MIXED["lstm"]["weights"] == MIXED["lstmBias1"]["weights"] == 4 * MIXED["rnn"]["weights"]
assert (MIXED["rnn"]["weights"] - 2 * MEM["memory"]) % MEM["memory"] == 0
assert (MIXED["lstm"]["allRightFrom"], MIXED["lstmBias1"]["allRightFrom"], MIXED["rnn"]["allRightFrom"], MIXED["gru"]["allRightFrom"]) == (1500, 1000, None, 500)
BLAME = {}
for _, m in find_all(7, r"^  (RNN|GRU|LSTM|LSTM, forget-gate bias 1): at k = (\[[^\]]*\]): (\[.*\])$"):
    ks = json.loads(m.group(2))
    assert ks == [0, 1, 10, 50, 100, 101]
    BLAME[names[m.group(1)]] = json.loads(m.group(3), parse_float=str, parse_int=str)
assert list(BLAME) == ["rnn", "gru", "lstm", "lstmBias1"] and all(v[0] == "1.0" for v in BLAME.values())
MEMORY = {**MEM, "gaps": GAPS, "fixed": FIXED, "mixed": MIXED, "blame": {"ks": [0, 1, 10, 50, 100, 101], **BLAME}}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 the gates at work
m = re.fullmatch(r"the gates at work: the trained LSTM from §7 B on one sequence with a gap of (\d+)", titles[8])
GAP8 = int(m.group(1))
_, m = find(8, r"^check: the hand-run LSTM gives the same answers as PyTorch's: (True|False); right on ([\d.]+)% of (\d+) sequences with a gap of (\d+)$")
assert m.group(1) == "True" and int(m.group(4)) == GAP8 == 30
G_RIGHT, G_N = m.group(2), int(m.group(3))
line, m = find(8, r"top 4: (\[\[.*?\]\]); median of all 32: ([\d.]+)$")
TOP4 = json.loads(m.group(1), parse_float=str)
TOP_UNITS = [int(u) for u, _ in TOP4]
line, _ = find(8, r"^forget gate, average over the 30 noise steps: ")
F_AVG = jtexts(line, "top-4 memory units")
_, m = find(8, r"all 32 units ([\d.]+)$")
F_ALL = m.group(1)
line, m = find(8, r"^input gate on the first symbol vs during the noise, top-4 units: (\[[^\]]*\]) vs (\[[^\]]*\])$")
IN_SYM, IN_NOISE = json.loads(m.group(1), parse_float=str), json.loads(m.group(2), parse_float=str)
line, m = find(8, r"^output gate at the '\?' vs during the noise, top-4 units: (\[[^\]]*\]) vs (\[[^\]]*\])$")
OUT_ASK, OUT_NOISE = json.loads(m.group(1), parse_float=str), json.loads(m.group(2), parse_float=str)
_, m = find(8, r"^one sequence: first symbol (\d), then (\d+) noise symbols, then '\?'; the model answered (\d) \((right|wrong)\)$")
SYMBOL, N_NOISE, ANSWER = int(m.group(1)), int(m.group(2)), int(m.group(3))
assert N_NOISE == GAP8 and m.group(4) == "right" and ANSWER == SYMBOL == 7
_, m = find(8, r"^  unit (\d+) \(the top memory unit\), step by step \(step 1 = the symbol, step (\d+) = '\?'\):$")
UNIT = int(m.group(1))
assert UNIT == TOP_UNITS[0] == 27 and int(m.group(2)) == 1 + N_NOISE + 1 == 32
U27 = {}
for g in "ifoc":
    line, _ = find(8, rf"^    {g}: \[")
    U27[g] = jtexts(line, f"{g}:")
    assert len(U27[g]) == 32
line, m = find(8, r"^  forget gate of the top 4 memory units at every step \(rows = units (\[[^\]]*\])\): ")
assert json.loads(m.group(1)) == TOP_UNITS == [27, 30, 0, 5]
F_TOP = jtexts(line, m.group(1) + "):")
assert len(F_TOP) == 4 and all(len(r_) == 32 for r_ in F_TOP) and F_TOP[0] == U27["f"]
GATES = {
    "gap": GAP8, "rightText": G_RIGHT, "n": G_N, "symbol": SYMBOL, "answer": ANSWER, "steps": 32,
    "topUnits": TOP_UNITS, "topScoreTexts": [t for _, t in TOP4], "medianText": None,
    "forgetAvgTexts": F_AVG, "forgetAllText": F_ALL,
    "inputSymbolTexts": IN_SYM, "inputNoiseTexts": IN_NOISE, "outputAskTexts": OUT_ASK, "outputNoiseTexts": OUT_NOISE,
    "unit": UNIT,
    "i": U27["i"], "f": U27["f"], "o": U27["o"], "c": U27["c"],
    "forgetTop": {"units": TOP_UNITS, "rows": F_TOP},
}
_, m = find(8, r"median of all 32: ([\d.]+)$")
GATES["medianText"] = m.group(1)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 the seq2seq bottleneck
_, m = find(9, r"^task: read a random digit string \(made-up data\), then write it back in the same order; trained on lengths (\d+)-(\d+), ([\d,]+) steps of (\d+) strings, Adam ([\d.]+); tested greedily \(no teacher forcing\) on ([\d,]+) new strings per length$")
S2S = {"trainFrom": int(m.group(1)), "trainTo": int(m.group(2)), "steps": num(m.group(3)), "batch": int(m.group(4)), "lrText": m.group(5), "testN": num(m.group(6)), "memory": 32, "chanceText": "10"}
m9 = re.fullmatch(r"the seq2seq bottleneck: copy a string of digits through one fixed vector of (\d+) numbers \(made-up task\)", titles[9])
assert int(m9.group(1)) == 32
MODELS9 = {}
for i, l_ in enumerate(sec[9]):
    m = re.match(r"^(plain|plain, input fed backwards|with attention): ([\d,]+) weights; trained in (\d+) s \(timed on our machine\)$", l_)
    if not m:
        continue
    key = {"plain": "plain", "plain, input fed backwards": "backwards", "with attention": "attention"}[m.group(1)]
    d_l, w_l, p_l = sec[9][i + 1:i + 4]
    assert "(length, %; chance 10%)" in d_l
    digits = json.loads(jspan(d_l, "chance 10%):"), parse_float=str)
    whole = json.loads(jspan(w_l, "by length:"), parse_float=str)
    pos = jtexts(p_l, "output position 1-20:")
    lens = [int(n) for n, _ in digits]
    assert lens == [4, 8, 12, 16, 20, 24] and [int(n) for n, _ in whole] == lens and len(pos) == 20
    d20 = float(dict((int(n), t) for n, t in digits)[20])
    assert abs(sum(float(t) for t in pos) / 20 - d20) < 0.06, (key, sum(float(t) for t in pos) / 20, d20)
    MODELS9[key] = {"weights": num(m.group(2)), "weightsText": m.group(2), "seconds": int(m.group(3)), "lengths": lens,
                    "digitTexts": [t for _, t in digits], "digits": [float(t) for _, t in digits],
                    "wholeTexts": [t for _, t in whole], "pos20Texts": pos, "pos20": [float(t) for t in pos]}
assert list(MODELS9) == ["plain", "backwards", "attention"] and MODELS9["plain"]["weights"] == MODELS9["backwards"]["weights"]
_, m = find(9, r"^one length-16 string: (\d{16})$")
EX16 = m.group(1)
EXAMPLE = {"input": EX16}
for _, m in find_all(9, r"^  (plain|plain, input fed backwards|with attention)\s+wrote (\d+)  \(x = wrong digit: ([.x]+)\)$"):
    key = {"plain": "plain", "plain, input fed backwards": "backwards", "with attention": "attention"}[m.group(1)]
    wrote, marks = m.group(2), m.group(3)
    assert len(wrote) == len(marks) == 16 and marks == "".join("." if a == b else "x" for a, b in zip(EX16, wrote))
    EXAMPLE[key] = {"wrote": wrote, "marks": marks, "right": [c == "." for c in marks], "rightCount": marks.count(".")}
assert EXAMPLE["plain"]["marks"] == "......." + "x" * 9 and EXAMPLE["attention"]["wrote"] == EX16
line, _ = find(9, r"the context vector \(32 numbers\): ")
CTX = jtexts(line, "(32 numbers):")
assert len(CTX) == 32
_, m = find(9, r"^attention weights for a length-8 string (\d{8}) \(it wrote (\d{8})\): row = output digit 1-8, column = input digit 1-8$")
A_IN, A_WROTE = m.group(1), m.group(2)
assert A_IN == A_WROTE
A_ROWS = []
for k in range(1, 9):
    line, _ = find(9, rf"^  output {k}: \[")
    A_ROWS.append(jtexts(line, f"output {k}:"))
assert all(len(r_) == 8 for r_ in A_ROWS) and all(abs(sum(float(x) for x in r_) - 1) < 0.012 for r_ in A_ROWS)
line, _ = find(9, r"^largest weight in each row falls on input position: ")
ARG = jafter(line, "input position:")
assert ARG == [max(range(8), key=lambda j: float(r_[j])) + 1 for r_ in A_ROWS] == list(range(1, 9))
SEQ2SEQ = {**S2S, **MODELS9, "example": EXAMPLE, "contextTexts": CTX,
           "attn": {"input": A_IN, "wrote": A_WROTE, "texts": A_ROWS, "weights": [[float(x) for x in r_] for r_ in A_ROWS], "argmax": ARG}}

TIMINGS = {"handsOn": SECONDS, "rnn": R_SEC, "memory": {k: v["seconds"] for k, v in MIXED.items()}, "copy": {k: v["seconds"] for k, v in MODELS9.items()}, "all": RUN_TIME}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: char_lstm.py and its output
SRC_LINES = hands_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 46 and SRC_LINES[0].startswith("# AI15 hands-on") and SRC_LINES[1].startswith("# Run:")
CODE_LINES = [l_ for l_ in SRC_LINES[2:] if l_.strip()]


def code_idx(prefix):
    hits = [i for i, l_ in enumerate(CODE_LINES) if l_.lstrip().startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


CLINES = {
    "imports": [0, 1],
    "seed": [code_idx("torch.manual_seed(0)"), code_idx("torch.set_num_threads")],
    "text": code_idx('text = open("corpus.txt"'),
    "chars": code_idx("chars = sorted(set(text))"),
    "data": code_idx("data = torch.tensor"),
    "split": code_idx("train, unseen = "),
    "model": [code_idx("class CharLSTM"), code_idx("return self.head(out), state")],
    "embed": code_idx("self.embed = nn.Embedding"),
    "lstm": code_idx("self.lstm = nn.LSTM"),
    "head": code_idx("self.head = nn.Linear"),
    "write": [code_idx("def write("), code_idx("return text")],
    "writeLoop": [code_idx("for _ in range(n):"), code_idx("text, x = text + chars[pick]")],
    "make": [code_idx("model = CharLSTM"), code_idx("opt = torch.optim.Adam")],
    "train": [code_idx("for step in range(1501):"), code_idx("opt.step()")],
    "print": code_idx('print(f"step {step:,}'),
    "snippets": [code_idx("starts = torch.randint"), code_idx("batch = torch.stack")],
    "loss": [code_idx("scores, _ = model(batch"), code_idx("loss = nn.functional.cross_entropy(scores")],
}
assert CODE_LINES[0] == "import torch" and CODE_LINES[1] == "import torch.nn as nn"
assert "AI01's loop" in CODE_LINES[CLINES["writeLoop"][0]] and CLINES["print"] > CLINES["train"][0]
OUTLINES = {"step0": 0, "step200": 1, "step1000": 2, "step1500": 3}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the strings the two scripts quote, built from the data (checked against script.long.md / script.short.md)
U = "−"
st = READ_STEPS
f2 = lambda t: mins(t)
QUOTES_LONG += [
    # §0
    f"`{CORPUS['charsText']} characters`", f"`our scripts: {CORPUS['charsText']} characters`", f"`GPT-2 tokens: {CORPUS['gpt2TokensText']}`",
    f"`{RATIO} × as many steps`", f"`{len(VOCAB)} characters`", f"`never trained on: the last {fi(UNSEEN_CHARS)} characters`",
    f"`{' · '.join(p.strip() for p in GPT2_PIECES)}`", f"`{SENT}`", f"last {UNSEEN_PCT}% hatched",
    # §1
    "`dog [" + ", ".join(mins(t) for t in WV_T["dog"]) + "]`", "`bites [" + ", ".join(mins(t) for t in WV_T["bites"]) + "]`",
    "`man [" + ", ".join(mins(t) for t in WV_T["man"]) + "]`",
    "`[" + ", ".join(mins(t) for t in AVG_T) + "]` = `[" + ", ".join(mins(t) for t in AVG_T) + "]`",
    "`" + mins(WORKED_SHOW) + "`", f"`differ by up to {DIFF_T}`",
] + [f"`{s['word']} → [" + ", ".join(mins(t) for t in s["h2Shows"]) + "]`" for s in DBM + MBD] + [
    # §2
    f"`step 0 · loss {PRINTED_ROWS[0]['lossText']}`", f"`step 1,500 · loss {PRINTED_ROWS[3]['lossText']}`", f"`{SECONDS} s · timed on our laptop`",
    f"`{S1500}`",
    f"`step 0: loss {PRINTED_ROWS[0]['lossText']}`", f"`ln(73) = {LN73}`",
    f"`step 1,500: loss {FAIR[3]['lossText']} ≈ a fair pick among {FAIR[3]['picksText']} characters`",
    f"`{fix(unseen_at[0], 2)} → … → {fix(unseen_at[1500], 2)}`", f"`a tiny LSTM · {HIDDEN} memory numbers`",
    # §3
    f"`{fi(P_LSTM)} LSTM weights, reused {len(SENT)} times`",
    " · ".join(f"`{g['ch']} {g['pctShow']}%`" + (" (green)" if g["right"] else "") for g in st[7]["guesses"]),
    " · ".join(f"`{g['ch']} {g['pctShow']}%`" + (" (green)" if g["right"] else "") for g in st[15]["guesses"]),
    # §4
    f"`a word's first letter: {SUR['firstText']}`", f"`its other letters: {SUR['otherText']}`", f"`{SUR_SENT}`",
    f"`5.93`", f"{SUR['firstCountText']} first letters, {SUR['otherCountText']} others",
    # §5
    f"`weights in a layer with 128 memory numbers: RNN {fi(LAYER_W['rnn'])} · GRU {fi(LAYER_W['gru'])} · LSTM {fi(LAYER_W['lstm'])}`",
    f"`{R_UNSEEN[0][1]} → {R_UNSEEN[-1][1]}`", f"`LSTM {fix(unseen_at[1500], 4)}` · `RNN {R_UNSEEN[-1][1]}`",
    f"`{fix(unseen_at[0], 2)} → {fix(unseen_at[1500], 2)}`",
    # §6
    f"`10 steps back: {GRAD['rnnTrained']['texts'][10]}` · `20: {GRAD['rnnTrained']['texts'][20]}` · `50: {sci_script(GRAD['rnnTrained']['texts'][50])}` · `99: {sci_script(GRAD['rnnTrained']['texts'][99])}`",
    f"`below 1% from {GRAD['rnnTrained']['below1']} steps back`", f"`below 1% from {GRAD['rnnUntrained']['below1']} steps back`",
    f"`on our scripts, the trained LSTM's blame falls below 1% from {GRAD['lstmTrained']['below1']} steps back`",
    # §7
    f"`plain RNN · a symbol 10 steps back: {FIXED['rnn'][1]['text']}%`", f"`20 steps back: {FIXED['rnn'][2]['text']}%`", f"`guessing: {CHANCE}%`",
    f"`plain RNN, trained on one gap: 5 steps back: {FIXED['rnn'][0]['text']}% · 10: {FIXED['rnn'][1]['text']}% · 20: {FIXED['rnn'][2]['text']}%`",
    f"`LSTM, trained on a gap of 20: {FIXED['lstm'][2]['text']}%`", f"chance `1 in 8 = {CHANCE}%`",
    "gaps `" + " · ".join(str(g) for g in GAPS) + "`", "plain RNN `" + " · ".join(MIXED["rnn"]["byStep"][-1]["texts"]) + "`",
    f"`blame reaching the symbol, 101 steps back (the \"?\" itself = 1): plain RNN {BLAME['rnn'][-1]} · GRU {BLAME['gru'][-1]} · LSTM {BLAME['lstm'][-1]}`",
    f"`every gap right: from step {fi(MIXED['lstmBias1']['allRightFrom'])} (bias 1) vs step {fi(MIXED['lstm']['allRightFrom'])} (PyTorch's default)`",
    f"`at step 500, gap 5: {MIXED['lstmBias1']['byStep'][0]['texts'][0]}% vs {MIXED['lstm']['byStep'][0]['texts'][0]}%`",
    # §8
    f"`input {U27['i'][0]}`", f"`{min(U27['f'][1:31], key=float)}–{max(U27['f'][1:31], key=float)}`", f"`{U27['c'][0]} → {U27['c'][-1]}`",
    f"`{F_TOP[2][1]}` on the first noise step", f"`answered {ANSWER} ✓ (the symbol was {SYMBOL})`",
    f"`right on {G_RIGHT}% of {G_N} sequences with a gap of {GAP8}`",
    "`averaged over 800 sequences, top 4 units, input gate on the symbol vs during the noise: " + " · ".join(f"{a} vs {b}" for a, b in zip(IN_SYM, IN_NOISE)) + "`",
    # §9
    "plain (rose) `" + " · ".join(f"{n}: {t}" for n, t in zip(MODELS9["plain"]["lengths"], MODELS9["plain"]["digitTexts"])) + "`",
    "`" + " · ".join(f"{k + 1}: {t}" for k, t in enumerate(MODELS9["plain"]["pos20Texts"][:5])) + f" … 20: {MODELS9['plain']['pos20Texts'][-1]}`",
    "`fed backwards: " + " · ".join(MODELS9["backwards"]["digitTexts"]) + "`",
    "`with attention: " + " · ".join(MODELS9["attention"]["digitTexts"]) + "`",
    f"`{EX16}`", f"`{EXAMPLE['plain']['wrote']}`", f"first {EXAMPLE['plain']['rightCount']} digits", "`guessing: 10%`",
    "`32 numbers`",
    # the hands-on output, verbatim
] + ["> " + l_ for l_ in OUT_LINES]
# §8's unit 0: 0.95 on the first noise step, then 0.99-1.0 at every one after it (noise steps = indices 1..30)
assert F_TOP[2][1] == "0.95" and all(t in ("0.99", "1.0") for t in F_TOP[2][2:31])
assert {float(t) for t in U27["f"][1:31]} <= {x / 100 for x in range(85, 96)}
# §2: "after two hundred steps ... spaces and word shapes", the script's checkpoints
assert [s["step"] for s in SAMPLES] == [0, 50, 100, 200, 500, 1000, 1500]
QUOTES_SHORT += [
    f"`{MODELS9['plain']['lengths'][0]} digits: {MODELS9['plain']['digitTexts'][0]}% right`",
    f"`20 digits: {MODELS9['plain']['digitTexts'][4]}% right`",
    f"`20 digits, fed backwards: {MODELS9['backwards']['digitTexts'][4]}%`",
    f"`20 digits, with attention: {MODELS9['attention']['digitTexts'][4]}%`",
    "`guessing: 10%`", "`copy a string of digits through 32 numbers`",
]
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
    missing = [q for q in QUOTES_LONG if q not in long_md] + [q for q in QUOTES_SHORT if q not in short_md]
    for q in missing:
        print("MISSING in script:", q)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI16's converters)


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
        if rows and len(one) + indent * 4 > width and all(isinstance(x, (list, tuple)) for x in v):
            pad = TAB * (indent + 1)
            return "[" + NL + "".join(pad + ts(x, indent + 1, 10**9) + "," + NL for x in v) + TAB * indent + "]"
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


emit("// Real outputs used on screen in AI15, generated from")
emit("// series/02-artificial-intelligence/ai15-memory-in-sequence-rnns-and-lstms/code/{visual_data,output_char_lstm,make_corpus}.txt,")
emit("// corpus.txt and char_lstm.py (verbatim) by the AI15 kit's converter (code/make_lstm_data.py <code dir> <this file> [<script.long.md>")
emit("// <script.short.md>]), which parses the saved outputs, re-checks every number that appears twice (the vocabulary and counts against")
emit("// corpus.txt; §1's sums and memories re-done from the printed weights; the four printed lines against output_char_lstm.txt; every")
emit("// weight count from char_lstm.py's sizes; §6's 'at k' values against the full lists; §9's per-position lists against the totals and")
emit("// the x-marks against the digits) and checks that the strings the two scripts quote are exactly what this data gives.")
emit("// GENERATED: never edit a number by hand. Do NOT re-run visual_data.py or char_lstm.py: the narration quotes these runs.")
emit("// Tags (SEQ_TAGS in components/ai15Kit.tsx): the character models (§0, §2–§6, the hands-on) `real run · trained on AI01–AI13's")
emit("// narration`; GPT-2's count (§0) `real numbers · GPT-2's tokenizer`; §1 `made-up word vectors · random weights (seed 0)`; the memory")
emit("// test (§7–§8) and the digit copier (§9) `made-up task · our tiny model`; every time `timed on our laptop`; the hands-on's output")
emit("// `real output · PyTorch`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-': show them with the kit's `minus()`, which swaps in")
emit("// U+2212, exponents included). `…Show` / `…Shows` fields are DERIVED on-screen forms of a printed number, exact and still ASCII '-'")
emit("// (a fraction as a 1-decimal percentage, '32.3'; a 2-decimal rounding the script quotes, '0.55'; '4.8e-05' as MathText")
emit("// '4.8 × 10^{-5}'). Percentages come without the '%'. Characters are real characters: a newline is '\\n' (draw it as ↵, the kit's")
emit("// CharChip / ReturnGlyph), a space ' ' (a faint '·').")
emit()
head("§0 the corpus (AI01–AI13's narration) and the vocabulary")
emit("/** §0 + make_corpus.txt: corpus.txt is the spoken narration of AI01–AI13, one paragraph per line: 133,415 characters, 22,969 words,")
emit(" * 617 paragraphs (`perScript`: AI01 … AI13 with paragraphs and words, for S01's 13 script cards). `vocab`: the 73 distinct characters,")
emit(" * sorted as the hands-on numbers them (index = id; newline 0, space 1, 'a' 47, 'z' 72). The split: trains on the first 120,415")
emit(" * characters, never on the last 13,000 (9.7%, the 'unseen text'; `unseenStart` its first 160 characters). GPT-2's tokenizer: 30,665")
emit(" * tokens (4.35 characters per token, so 4.4 × as many steps); 'This is Just Known.' = 19 characters vs GPT-2's 5 `gpt2Pieces` (leading")
emit(" * spaces kept). `freq`: every character with its count, most frequent first. `first200`: the corpus's first 200 characters. */")
emit("export const CORPUS = " + ts(CORPUS) + ";")
emit()
head("§1 one RNN cell by hand (made-up word vectors, random weights rounded to 1 decimal, seed 0)")
emit("/** §1: new memory h = tanh(Wx · x + Wh · h_old + b), memory size 3, word vectors of 2 numbers, h starts at 0. `wordVecTexts`")
emit(" * (dog [1.2, -0.2], bites [-1.7, 0.5], man [-0.9, -1.1]), `wxTexts` (3 × 2), `whTexts` (3 × 3), `bTexts`. Reading 'dog bites man'")
emit(" * and 'man bites dog' (`dogBitesMan` / `manBitesDog`): per word the sum and the new memory `hTexts` (4 decimals, as printed) and")
emit(" * `h2Shows` (2 decimals, as S04 shows them: '0.55', '-0.35', '-0.40'). `avgTexts`: both sentences' bag-of-words average,")
emit(" * [-0.4667, -0.2667]. `workedText` as printed / `workedShow` as S04 writes it ('tanh(0.3 × 1.2 + 0.7 × (-0.2) + 0 + 0.4) = tanh(0.62)")
emit(" * = 0.5511'). `diffText`: the two final memories differ by up to 1.1660. */")
emit("export const CELL = " + ts(CELL) + ";")
emit()
head("§2 the hands-on run, step for step (char_lstm.py: an LSTM with 128 memory numbers, 1,500 steps)")
emit("/** §2 (= the hands-on, step for step; its four printed lines match output_char_lstm.txt exactly): 128 memory numbers, 32 numbers per")
emit(" * character, Adam 0.003, 64 snippets of 101 characters per step, 1,500 steps. `params`: 94,697 = embedding 2,336 + LSTM 82,944 +")
emit(" * output layer 9,417. `seconds`: 285 (timed on our laptop). `printed`: the four printed lines' step, 2-decimal loss ('4.29', '1.96',")
emit(" * '1.56', '1.55') and sample. `unseen`: the loss on the unseen text every 100 steps (4.291 → 1.5524); `train`: the training loss, the")
emit(" * average of each block of 100 steps (x = the block's last step: 100 … 1,500). `ln73Text` '4.2905' (a fair pick among 73). `fair`: at")
emit(" * steps 0 / 200 / 1,000 / 1,500 the loss (4 decimals) and e^loss, 'as unsure as a fair pick among N characters' (73.04 … 4.72).")
emit(" * `samples`: the 120-character samples after the prompt 'This is' at steps 0, 50, 100, 200, 500, 1,000, 1,500 (the same dice each")
emit(" * time; `text` with real newlines). `underlines`: where 'bias', 'downhill', 'networks' sit in the step-1,500 sample [from, to). */")
emit("export const RUN = " + ts(RUN) + ";")
emit()
head("§3 the trained LSTM reads 'This is Just Known.' one character at a time")
emit("/** §3: after each of the 19 characters (`steps[k]`, step 1 = 'T'): the first 6 of its 128 memory numbers `hTexts` (h, the hidden")
emit(" * state) and `cTexts` (c, the cell state), its top 3 guesses for the next character (`pText` printed, `pctShow` '32.3', `right` when")
emit(" * it's the actual next character), the actual next character and its probability (step 2's 'i' isn't in the top 3; step 19 has no")
emit(" * next). Step 8 (the space after 'This is'): J 32.3% · t 16.8% · a 7.2%; step 16 ('o' of Known): w 93.9% · b 4.3% · r 1.0%.")
emit(" * `reusedText` '82,944' weights, reused 19 times. */")
emit("export const READ = " + ts(READ) + ";")
emit()
head("§4 surprise per character on the unseen text")
emit("/** §4: average surprise (loss) on a word's first letter 2.892 (2,192 letters) vs its other letters 1.364 (7,892). One sentence from")
emit(" * the unseen text, 'Here's a real update from our run.': each character's surprise (`text` printed, 2 decimals); `wordStarts` the")
emit(" * indices of words' first letters; `maxIndex` = 16, the 'd' in 'update' (5.93). */")
emit("export const SURPRISE = " + ts(SURPRISE) + ";")
emit()
head("§5 the same run with a plain RNN (nn.LSTM → nn.RNN)")
emit("/** §5: the plain RNN's recurrent layer has 20,736 weights (32,489 in all), trained in 141 s. `unseen`: its loss on the unseen text")
emit(" * every 100 steps (4.2961 → 1.599); `sample1500`; `lstmFinalText` '1.5524' (§2). Sets of weights per step: RNN 1, GRU 3, LSTM 4;")
emit(" * `layerWeights` for 32 inputs and 128 memory numbers: RNN 20,736 · GRU 62,208 · LSTM 82,944. */")
emit("export const RNN_RUN = " + ts(RNN_RUN) + ";")
emit()
head("§6 vanishing gradients through time: the gradient reaching the character k steps back")
emit("/** §6: 64 snippets of 100 characters from the unseen text, loss on the 101st character only; the size of the gradient on each input")
emit(" * character, relative to k = 0 (the character just read). Four models: `rnnUntrained`, `lstmUntrained`, `rnnTrained` (§5),")
emit(" * `lstmTrained` (§2). Each: `values` / `texts` for k = 0 … 99 (3 significant digits; '0.0' = underflow), `shows` ('4.8 × 10^{-5}'),")
emit(" * the 11 printed `ks` with `atTexts` / `atShows`, `rawText` (the size at k = 0), `below1` the first k below 1% (RNN untrained 7, LSTM")
emit(" * untrained 9, RNN trained 24, LSTM trained 17), `lastNonZero`. */")
emit("export const GRAD = " + ts(GRAD) + ";")
emit()
head("§7 remember the first symbol (made-up task): accuracy vs the gap")
emit("/** §7: a sequence starts with one of 8 symbols, then a gap of random noise symbols (8 others), then '?'; name the first symbol.")
emit(" * Chance 1 in 8 = 12.5%. Memory of 32 numbers, Adam 0.003, 3,000 steps of 64 sequences, 1,000 test sequences per gap.")
emit(" * A `fixed`: one gap per run, % right after 3,000 steps: RNN 5 → 100.0, 10 → 100.0, 20 → 10.7; LSTM 20 → 12.1.")
emit(" * B `mixed`: one run per model (rnn, gru, lstm, lstmBias1 = forget-gate bias 1), each step's gap drawn from 1 to 100; `byStep` at steps")
emit(" *   500 / 1,000 / 1,500 / 2,000 / 3,000, % right per gap (`gaps` 5 · 10 · 20 · 50 · 100 · 200; 200 is twice the longest it trained on);")
emit(" *   `allRightFrom`: the first printed step with every gap at 100.0 (GRU 500, LSTM 1,500, bias 1 1,000, RNN never).")
emit(" * C `blame`: the gradient reaching k = 0, 1, 10, 50, 100, 101 steps back from the '?' (k = 101 = the symbol), gap 100. */")
emit("export const MEMORY = " + ts(MEMORY) + ";")
emit()
head("§8 the gates at work: §7 B's trained LSTM on one sequence with a gap of 30")
emit("/** §8: right on 100.0% of 800 sequences with a gap of 30; one sequence: symbol 7, 30 noise symbols, '?', answered 7. Unit 27 (the top")
emit(" * memory unit) step by step (index 0 = the symbol, 1–30 = the noise, 31 = '?'): `i`, `f`, `o` gates and the cell value `c`")
emit(" * (0.87 → 7.81), as printed (2 decimals, '0.9', '1.0'). `forgetTop`: the forget gate of units 27, 30, 0, 5 at every step (unit 0:")
emit(" * 0.95 on the first noise step, then 0.99–1.0). Averages over the 800 sequences, top-4 units: input gate on the symbol vs during the")
emit(" * noise, output gate at the '?' vs during the noise, the forget gate over the noise (all 32 units 0.769). `topScoreTexts` / `medianText`:")
emit(" * the printed ranking score of the top-4 units (not quoted by the script). */")
emit("export const GATES = " + ts(GATES) + ";")
emit()
head("§9 the seq2seq bottleneck: copy a string of digits through one fixed vector of 32 numbers (made-up task)")
emit("/** §9: read a random digit string, write it back in order; trained on lengths 2–20 (3,000 steps of 64 strings, Adam 0.003), tested")
emit(" * greedily on 1,000 new strings per length (chance 10%). `plain`, `backwards` (input fed backwards) and `attention`: weights, seconds,")
emit(" * `lengths` 4 · 8 · 12 · 16 · 20 · 24 with % of digits right (`digitTexts`) and whole strings right (`wholeTexts`), and at length 20")
emit(" * the % right at each output position 1–20 (`pos20Texts`). `example`: the length-16 string 1475602384901288 and what each model wrote,")
emit(" * `marks` ('.' right, 'x' wrong) / `right`. `contextTexts`: the plain model's 32-number summary of it (2 decimals). `attn`: the")
emit(" * attention model on 30799729 (it wrote it back): `texts` / `weights` 8 × 8, row = output digit, column = input digit; `argmax`. */")
emit("export const SEQ2SEQ = " + ts(SEQ2SEQ) + ";")
emit()
head("timings (every one: timed on our laptop, busy with other jobs)")
emit("/** Seconds: the hands-on's 1,500 steps 285 (inside §2), the plain RNN 141, §7 B's runs, §9's copiers, all of visual_data.py 2,396.")
emit(" * Tag every time `timed on our laptop`. */")
emit("export const TIMINGS = " + ts(TIMINGS) + ";")
emit()
head("the hands-on: char_lstm.py and output_char_lstm.txt")
emit("/** char_lstm.py, all 46 lines, verbatim. */")
emit("export const CHAR_LSTM_SOURCE = [")
for l_ in SRC_LINES:
    emit(TAB + qs(l_) + ",")
emit("] as const;")
emit(f"/** The lines S15 shows: CHAR_LSTM_SOURCE without the two header comment lines and the blank lines (verbatim otherwise; {len(CODE_LINES)} lines). */")
emit("export const CHAR_LSTM_CODE = [")
for l_ in CODE_LINES:
    emit(TAB + qs(l_) + ",")
emit("] as const;")
emit("/** Indices into CHAR_LSTM_CODE for S15's glows ([a, b] = lines a…b): text + chars (cyan, 'reads the text'), embed / lstm / head")
emit(" * ('builds'), write + writeLoop (amber, the `AI01's loop` comment), train (violet, 'fifteen hundred steps'), print (green). */")
emit("export const CHAR_LSTM_LINES = " + ts(CLINES) + " as const;")
emit("/** output_char_lstm.txt, verbatim (4 lines: step 0, 200, 1,000, 1,500; the samples as Python prints them, '\\n' as two characters). */")
emit("export const CHAR_LSTM_OUTPUT = [")
for l_ in OUT_LINES:
    emit(TAB + qs(l_) + ",")
emit("] as const;")
emit("export const CHAR_LSTM_OUTPUT_LINES = " + ts(OUTLINES) + " as const;")
emit()

OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines)")
