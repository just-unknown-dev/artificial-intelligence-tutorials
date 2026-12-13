# AI16: convert the episode's real outputs into remotion/src/episodes/ai16/data.ts.
# Parses visual_data.txt (sections 0-10), output_attention.txt and the hands-on attention_from_scratch.py (verbatim), and
# re-checks them against each other wherever a number appears twice:
#   §0  64 = 768 / 12, 3,072 = 4 x 768, 144 = 12 x 12, sqrt(64) = 8, sqrt(2) = 1.4142;
#   §1  Q = X Wq, K = X Wk, V = X Wv re-multiplied from the printed X and W (2 decimals), Q K^T re-multiplied from Q and K,
#       scaled = Q K^T / sqrt(2), every 2-decimal table against its 4-decimal one, the mask (upper triangle), softmax re-done
#       row by row, each row sums to 1, the outputs re-multiplied (weights x V), the worked score / softmax / output against
#       the tables, the largest weight per row; and all of it against output_attention.txt (the hands-on's own print);
#   §2  the example row's weights re-done from its scores (softmax), the spread / slope numbers' scale (7.957 / 8 ~ 0.995);
#   §3  the guesses' losses (-ln p) and their average 3.3268, the changes (0 at the first three positions);
#   §4  the 14 x 14 matrix (lower triangle, rows ~ 1), ' it' row against the 4-decimal row and the top-5 lists, the head counts;
#   §5  every 6 x 6 matrix (lower triangle, rows sum to 1), blue -> sky against the top-5 list, the previous-token average;
#   §6  the 144 labels against the three 12 x 12 averages and the printed counts (2 + 67 + 5 + 70 = 144), the top-5 heads;
#   §7  the sinusoids re-computed from the 2017 formula (heatmap, positions 0-2, the hands-on's 4 x 4, the wavelengths), the
#       reversed outputs (the same rows in reverse order), the cosine table's diagonal;
#   §8  every parameter count re-derived from GPT-2's sizes, the sums, 1.999 and the shares;
#   §9  n^2, the ratios, the shares, the MB of one head's table, 15.8 / 3.7 / x16, the 100,000-token arithmetic;
#   §10 the from-scratch 6 x 6 = §5's layer 0, head 0.
# With the two script files it also checks that the strings the scripts quote (chips, counters, matrices, the worked sums, the
# hands-on's output) are exactly what the data gives.
#
# Do NOT re-run visual_data.py or attention_from_scratch.py: the narration was written against these saved outputs. This only
# reads them.
#
#   python -I make_attention_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Standard library only.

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
out_attn = read("output_attention.txt")
hands_py = read("attention_from_scratch.py")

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
assert sorted(sec) == list(range(11)), sorted(sec)


def find(s, pattern):
    """The first line of section s matching `pattern` (regex) and its match."""
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def lines_after(s, pattern, count):
    """The `count` lines of section s after the first line matching `pattern`."""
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
    """The same JSON with every number kept as its printed text ('0.1', '-0.1', '0.0'); strings stay strings."""
    return json.loads(jspan(line, marker), parse_float=str, parse_int=str)


def lrow(line):
    """A printed matrix row after its token label ("   ' it'        [0.15, 0.1, …]"), numbers as printed text."""
    return json.loads(line[line.index("["):], parse_float=str, parse_int=str)


def fnum(t):
    """A printed number (or '-inf') as a float."""
    return float(t)


def mapf(texts):
    if isinstance(texts, list):
        return [mapf(x) for x in texts]
    return fnum(texts)


def inum(s):
    return int(s.replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def close(a, b, tol):
    return abs(a - b) <= tol


def rnd(v, places):
    """Round half-up (Decimal of the printed text / repr) to `places` decimals, as a float."""
    q = Decimal(1).scaleb(-places)
    return float(Decimal(repr(v) if isinstance(v, float) else str(v)).quantize(q, rounding=ROUND_HALF_UP))


def trim(t):
    """'7.20' -> '7.2', '15.200' -> '15.2', '4.00' -> '4'."""
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return "0" if t in ("-0", "") else t


def pct_show(p_text):
    """A printed fraction ('0.072') as the percentage the script writes ('7.2'), exact (Decimal x 100, trailing zeros dropped)."""
    return trim(str(Decimal(p_text) * 100))


def m2(v):
    """'{:.2f}', as the hands-on prints (output_attention.txt)."""
    return f"{v:.2f}"


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def transpose(a):
    return [list(r) for r in zip(*a)]


def softmax(row):
    fin = [x for x in row if x != -math.inf]
    mx = max(fin)
    e = [0.0 if x == -math.inf else math.exp(x - mx) for x in row]
    s = sum(e)
    return [x / s for x in e]


def mins(s):
    """ASCII '-' -> U+2212 before digits (the on-screen minus, as minus() does)."""
    return re.sub(r"-(?=[\d.∞])", "−", s)


TOL2 = 0.005 + 1e-9
TOL4 = 0.00005 + 1e-9
QUOTES_LONG = []
QUOTES_SHORT = []

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 GPT-2 small's sizes
_, m = find(0, r"layers \(transformer blocks\): (\d+); attention heads per layer: (\d+); heads in all: (\d+)")
LAYERS, HEADS, HEADS_ALL = int(m.group(1)), int(m.group(2)), int(m.group(3))
assert LAYERS * HEADS == HEADS_ALL == 144
_, m = find(0, r"model width \(numbers per token\): (\d+); numbers per head \(query, key and value\): (\d+) = (\d+) / (\d+)")
WIDTH, HEAD_DIM = int(m.group(1)), int(m.group(2))
assert WIDTH // HEADS == HEAD_DIM == 64 and int(m.group(3)) == WIDTH and int(m.group(4)) == HEADS
_, m = find(0, r"context: (\d+) tokens; vocabulary: (\d+) tokens")
CONTEXT, VOCAB = int(m.group(1)), int(m.group(2))
_, m = find(0, r"MLP width inside each block: (\d+) = 4 x (\d+); activation: (\S+) \(a GELU\)")
MLP_WIDTH, ACT = int(m.group(1)), m.group(3)
assert MLP_WIDTH == 4 * WIDTH and int(m.group(2)) == WIDTH
_, m = find(0, r"position embeddings: a learned table, \((\d+), (\d+)\)")
assert (int(m.group(1)), int(m.group(2))) == (CONTEXT, WIDTH)
_, m = find(0, r"sqrt\(64\) = (\d+); in the hands-on example: sqrt\(2\) = ([\d.]+)")
SQRT_HEAD, SQRT2_TEXT = int(m.group(1)), m.group(2)
assert SQRT_HEAD == math.isqrt(HEAD_DIM) == 8 and SQRT2_TEXT == f"{math.sqrt(2):.4f}"
_, m = find(0, r"python ([\d.]+), numpy ([\d.]+), torch (\S+), transformers ([\d.]+)")
VERSIONS = {"python": m.group(1), "numpy": m.group(2), "torch": m.group(3), "transformers": m.group(4)}
GPT2 = {
    "layers": LAYERS, "heads": HEADS, "headsAll": HEADS_ALL, "width": WIDTH, "headDim": HEAD_DIM, "context": CONTEXT,
    "contextText": fmt_int(CONTEXT), "vocab": VOCAB, "vocabText": fmt_int(VOCAB), "mlpWidth": MLP_WIDTH, "mlpWidthText": fmt_int(MLP_WIDTH),
    "activation": ACT, "positionTable": [CONTEXT, WIDTH], "sqrtHeadDim": SQRT_HEAD, "sqrt2Text": SQRT2_TEXT, "versions": VERSIONS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 the hands-on example, step by step
line, _ = find(1, r"^tokens: ")
TOKENS = jafter(line, "tokens:")
CHIPS = [{"text": t, "id": i} for t, i in jafter(line, "(for the chips):")]
assert TOKENS == ["The", "sky", "is", "blue"] and [c["text"].strip() for c in CHIPS] == TOKENS
N = 4


def tbl(pattern, marker):
    line, _ = find(1, pattern)
    t = jtexts(line, marker)
    return t, mapf(t)


X_T, X = tbl(r"^X, made-up embeddings", "(4 tokens x 4 numbers):")
WQ_T, WQ = tbl(r"^Wq \(4 x 2\)", "Wq (4 x 2):")
WK_T, WK = tbl(r"^Wk \(4 x 2\)", "Wk (4 x 2):")
WV_T, WV = tbl(r"^Wv \(4 x 2\)", "Wv (4 x 2):")
Q_T, Q = tbl(r"^Q = X Wq", "Q = X Wq:")
K_T, K = tbl(r"^K = X Wk", "K = X Wk:")
V_T, V = tbl(r"^V = X Wv", "V = X Wv:")
QK_T, QK = tbl(r"^Q K\^T \(raw", "column = the token asked):")
QK2_T, QK2 = tbl(r"^Q K\^T, 2 decimals", "Q K^T, 2 decimals:")
SC_T, SC = tbl(r"^scaled, Q K\^T / sqrt\(2\)", "Q K^T / sqrt(2):")
SC2_T, SC2 = tbl(r"^scaled, 2 decimals", "scaled, 2 decimals:")
MASK_T, MASK = tbl(r"^causal mask", "blocked):")
MS_T, MS = tbl(r"^masked scores", "masked scores:")
W_T, W = tbl(r"^attention weights, softmax", "row by row:")
W2_T, W2 = tbl(r"^attention weights, 2 decimals", "2 decimals:")
SUMS_T, SUMS = tbl(r"^each row sums to", "each row sums to:")
O_T, O = tbl(r"^outputs = weights x V", "outputs = weights x V:")
O2_T, O2 = tbl(r"^outputs, 2 decimals", "outputs, 2 decimals:")
NOMASK_T, NOMASK = tbl(r"^for comparison, weights with no mask", "earlier rows would see the future):")

# Q, K, V from the printed X and W (2 decimals, as printed)
for name, W_, R_ in (("Q", WQ, Q), ("K", WK, K), ("V", WV, V)):
    re_ = matmul(X, W_)
    assert all(close(re_[i][j], R_[i][j], TOL2) for i in range(N) for j in range(2)), name
# Q K^T from the printed Q and K, and every 2-decimal table against its 4-decimal one
qk = matmul(Q, transpose(K))
assert all(close(qk[i][j], QK[i][j], TOL4) for i in range(N) for j in range(N))
for full, two in ((QK, QK2), (SC, SC2), (W, W2), (O, O2)):
    assert all(close(rnd(full[i][j], 2), two[i][j], 1e-9) for i in range(len(two)) for j in range(len(two[0])))
assert all(close(QK[i][j] / math.sqrt(2), SC[i][j], TOL4 * 2) for i in range(N) for j in range(N))
MASK = [[int(x) for x in r] for r in MASK]
assert MASK == [[1 if j > i else 0 for j in range(N)] for i in range(N)]
assert all((MS_T[i][j] == "-inf") == bool(MASK[i][j]) for i in range(N) for j in range(N))
assert all(MASK[i][j] or MS[i][j] == SC[i][j] for i in range(N) for j in range(N))
for i in range(N):
    sm = softmax(MS[i])
    assert all(close(sm[j], W[i][j], TOL4 * 4) for j in range(N)), i
    assert all(W[i][j] == 0 for j in range(N) if MASK[i][j])
assert SUMS == [1.0] * N and all(close(sum(r), 1, 0.0003) for r in W)
o = matmul(W, V)
assert all(close(o[i][j], O[i][j], 0.0006) for i in range(N) for j in range(2))
# no mask: blue's row is the same
assert NOMASK_T[3] == W2_T[3]
for i in range(N):
    sm = softmax(SC[i])
    assert all(close(rnd(sm[j], 2), NOMASK[i][j], 0.0100001) for j in range(N))

# the worked score: blue's query . sky's key
line, m = find(1, r"^worked score, blue's query \. sky's key: \(([-\d.]+) x ([-\d.]+)\) \+ \(([-\d.]+) x ([-\d.]+)\) = ([-\d.]+) \+ ([-\d.]+) = ([-\d.]+); / sqrt\(2\) = ([-\d.]+)$")
WS = [m.group(i) for i in range(1, 9)]
assert (fnum(WS[0]), fnum(WS[2])) == tuple(Q[3]) and (fnum(WS[1]), fnum(WS[3])) == tuple(K[1])
assert close(fnum(WS[0]) * fnum(WS[1]), fnum(WS[4]), 1e-9) and close(fnum(WS[2]) * fnum(WS[3]), fnum(WS[5]), 1e-9)
assert close(fnum(WS[4]) + fnum(WS[5]), fnum(WS[6]), 1e-9) and fnum(WS[6]) == QK[3][1] and fnum(WS[7]) == SC[3][1]
WORKED_SCORE = {
    "q": WS[0:4:2], "k": WS[1:4:2], "productTexts": [WS[4], WS[5]], "sumText": WS[6], "scaledText": WS[7], "sum2Text": QK2_T[3][1],
    "scaled2Text": SC2_T[3][1],
    "show": mins(f"({WS[0]} × {WS[1]}) + ({WS[2]} × {WS[3]}) = {WS[4]} + {WS[5]} = {WS[6]}"),
}
# the worked softmax, blue's row
line, _ = find(1, r"^worked softmax, blue's row")
ws_scores = jtexts(line, "scores")
ws_e = jtexts(line, "e^score")
m = re.search(r"sum ([\d.]+) -> weights", line)
ws_sum = m.group(1)
ws_w = jtexts(line, "-> weights")
assert ws_scores == SC2_T[3]
assert all(close(math.exp(s), fnum(e), 0.0001) for s, e in zip(SC[3], ws_e))      # e^ of the unrounded scores
assert close(sum(mapf(ws_e)), fnum(ws_sum), 0.0002)
assert mapf(ws_w) == W[3] and all(close(fnum(e) / fnum(ws_sum), fnum(w), 0.0002) for e, w in zip(ws_e, ws_w))
# sky's row
line, _ = find(1, r"^worked softmax, sky's row")
sk_scores = jtexts(line, "scores")
sk_e = jtexts(line, "e^score of the first two")
sk_sum = re.search(r"sum ([\d.]+) -> weights", line).group(1)
sk_w = jtexts(line, "-> weights")
assert sk_scores == SC2_T[1][:2] + ["-inf", "-inf"] and mapf(sk_w) == W[1][:2]
assert close(fnum(sk_e[0]) + fnum(sk_e[1]), fnum(sk_sum), 0.0002)
WORKED_SOFTMAX = {
    "blue": {"scoreTexts": ws_scores, "expTexts": ws_e, "sumText": ws_sum, "weightTexts": ws_w},
    "sky": {"scoreTexts": sk_scores, "expTexts": sk_e, "sumText": sk_sum, "weightTexts": sk_w},
}
# the worked output, blue
line, m = find(1, r"^worked output, blue: (.*) = \[([-\d.]+), ([-\d.]+)\]$")
terms = re.findall(r"([\d.]+) x \[([-\d.]+), ([-\d.]+)\]", m.group(1))
assert len(terms) == 4
assert [fnum(t[0]) for t in terms] == W[3] and all(t[0] == f"{W[3][i]:.4f}" for i, t in enumerate(terms))
assert all(t[1] == m2(V[i][0]) and t[2] == m2(V[i][1]) for i, t in enumerate(terms))
assert [fnum(m.group(2)), fnum(m.group(3))] == O[3]
WORKED_OUTPUT = {
    "terms": [{"weightText": t[0], "valueTexts": [t[1], t[2]]} for t in terms], "resultTexts": [m.group(2), m.group(3)],
    "show": mins(" + ".join(f"{t[0]} × [{t[1]}, {t[2]}]" for t in terms)),
}
# the largest weight per row
line, _ = find(1, r"^largest weight in each row")
LARGEST = jtexts(line, "looks at most):")
for i, (tok, at, w) in enumerate(LARGEST):
    j = max(range(N), key=lambda c: W[i][c])
    assert tok == TOKENS[i] and at == TOKENS[j] and fnum(w) == W[i][j]

# output_attention.txt: the hands-on's own print, against §1
OUT_LINES = out_attn.rstrip("\n").split("\n")
assert len(OUT_LINES) == 20
assert OUT_LINES[0] == "token   query          key            value"
for i in range(N):
    parts = OUT_LINES[1 + i].split()
    assert parts[0] == TOKENS[i] and parts[1:] == [m2(x) for x in Q[i] + K[i] + V[i]], OUT_LINES[1 + i]
assert OUT_LINES[5] == "scores, scaled and masked (rows look at columns):"
for i in range(N):
    parts = OUT_LINES[6 + i].split()
    assert parts[0] == TOKENS[i] and parts[1:] == ["-inf" if MASK[i][j] else m2(SC[i][j]) for j in range(N)]
assert OUT_LINES[10] == "attention weights (each row sums to 1):"
for i in range(N):
    parts = OUT_LINES[11 + i].split()
    assert parts[0] == TOKENS[i] and parts[1:] == [m2(W[i][j]) for j in range(N)]
assert OUT_LINES[15] == "outputs:"
for i in range(N):
    parts = OUT_LINES[16 + i].split()
    assert parts[0] == TOKENS[i] and parts[1:] == [m2(x) for x in O[i]]
QKV_FIXED = [[OUT_LINES[1 + i].split()[1 + k] for k in range(6)] for i in range(N)]      # '0.70', '0.20': 2 fixed decimals

# display forms for the AttnMatrix stages (texts as printed; masked cells '-inf' before softmax, '0' after, as the script shows)
MASKED2 = [["-inf" if MASK[i][j] else SC2_T[i][j] for j in range(N)] for i in range(N)]
WEIGHT_SHOWS = [["0" if MASK[i][j] else W2_T[i][j] for j in range(N)] for i in range(N)]
EX = {
    "tokens": TOKENS, "chips": CHIPS, "d": 2, "sqrtDText": SQRT2_TEXT,
    "x": X, "xTexts": X_T, "wq": WQ, "wqTexts": WQ_T, "wk": WK, "wkTexts": WK_T, "wv": WV, "wvTexts": WV_T,
    "q": Q, "qTexts": Q_T, "k": K, "kTexts": K_T, "v": V, "vTexts": V_T,
    "qkvFixedTexts": QKV_FIXED,
    "qk": QK, "qkTexts": QK_T, "qk2Texts": QK2_T, "scaled": SC, "scaledTexts": SC_T, "scaled2Texts": SC2_T,
    "mask": MASK, "maskedTexts": MS_T, "masked2Texts": MASKED2,
    "weights": W, "weightsTexts": W_T, "weights2Texts": W2_T, "weightShows": WEIGHT_SHOWS, "rowSumTexts": SUMS_T,
    "outputs": O, "outputsTexts": O_T, "outputs2Texts": O2_T,
    "noMaskWeights2Texts": NOMASK_T,
    "largest": [{"token": a, "looksAt": b, "weightText": c} for a, b, c in LARGEST],
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 why divide by sqrt(d)
_, m = find(2, r"^not scaled: spread \(standard deviation\) of the ([\d,]+) scores ([\d.]+); with 8 keys per row, the largest weight averages ([\d.]+); rows where one key takes over 99%: ([\d.]+)%; average slope .*: ([\d.]+)$")
NS = {"scoresText": m.group(1), "spreadText": m.group(2), "maxWeightText": m.group(3), "over99PctText": m.group(4), "slopeText": m.group(5)}
_, m = find(2, r"^scaled by sqrt\(64\) = 8: spread \(standard deviation\) of the ([\d,]+) scores ([\d.]+); with 8 keys per row, the largest weight averages ([\d.]+); rows where one key takes over 99%: ([\d.]+)%; average slope .*: ([\d.]+)$")
SS = {"scoresText": m.group(1), "spreadText": m.group(2), "maxWeightText": m.group(3), "over99PctText": m.group(4), "slopeText": m.group(5)}
assert NS["scoresText"] == SS["scoresText"] == "80,000"
assert close(fnum(NS["spreadText"]) / 8, fnum(SS["spreadText"]), 0.001)
row = lambda k: jtexts(find(2, r"^\s+" + re.escape(k) + r":")[0], k + ":")
EXR = {"scoresTexts": row("scores, not scaled"), "weightsTexts": row("weights, not scaled"), "scaledScoresTexts": row("scores, scaled"), "scaledWeightsTexts": row("weights, scaled")}
assert all(len(v) == 8 for v in EXR.values())
for sk, wk in (("scoresTexts", "weightsTexts"), ("scaledScoresTexts", "scaledWeightsTexts")):
    sm = softmax(mapf(EXR[sk]))
    assert all(close(a, b, 0.003) for a, b in zip(sm, mapf(EXR[wk]))), sk
    assert close(sum(mapf(EXR[wk])), 1, 0.0006)
assert all(close(fnum(a) / 8, fnum(b), TOL2 + 0.0013) for a, b in zip(EXR["scoresTexts"], EXR["scaledScoresTexts"]))
SQRT_D = {"keysPerRow": 8, "rows": 10000, "rowsText": "10,000", "notScaled": NS, "scaled": SS, "example": EXR,
          "slopeRatio": round(fnum(SS["slopeText"]) / fnum(NS["slopeText"]), 2)}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 the causal mask
line, _ = find(3, r"^\(a\) hands-on example")
C3A = {"newEmbeddingTexts": jtexts(line, "embedding"), "changeTexts": jtexts(line, "outputs change by")}
assert mapf(C3A["changeTexts"])[:3] == [0.0, 0.0, 0.0] and fnum(C3A["changeTexts"][3]) > 0
line, _ = find(3, r"^\(b\) GPT-2, 'The sky is blue' vs 'The sky is green'")
blue_toks, green_toks = json.loads(re.search(r"\(4 tokens each: (\[.*?\]) / (\[.*?\])\)", line).group(1)), json.loads(re.search(r"\(4 tokens each: (\[.*?\]) / (\[.*?\])\)", line).group(2))
ch = jtexts(line, "at each position:")
line2, _ = find(3, r"largest change in the next-token scores at each position")
ch2 = jtexts(line2, "at each position:")
assert mapf(ch)[:3] == [0.0] * 3 and mapf(ch2)[:3] == [0.0] * 3
C3B = {"blueTokens": blue_toks, "greenTokens": green_toks, "changeTexts": ch, "changeShows": [trim(f"{rnd(fnum(x), 2):.2f}") if fnum(x) else "0.0" for x in ch],
       "logitChangeTexts": ch2}
assert C3B["changeShows"] == ["0.0", "0.0", "0.0", "7.68"]
GUESSES = []
for l_ in sec[3]:
    s = l_.strip()
    if s.startswith('{"after"'):
        GUESSES.append(json.loads(s, parse_float=str))
assert len(GUESSES) == 6
for g in GUESSES[:5]:
    assert close(math.exp(-fnum(g["loss -ln p"])), fnum(g["p(actual)"]), TOL4 + 1e-6), g      # p = e^-loss, to the printed 4 decimals
    if g["top guess"] == g["actual next"]:
        assert g["p"] == g["p(actual)"]
_, m = find(3, r"training loss for this sentence = the average of the 5 losses: ([\d.]+) \(PyTorch's own: ([\d.]+)\)")
LOSS_TEXT = m.group(1)
assert LOSS_TEXT == m.group(2) and close(sum(fnum(g["loss -ln p"]) for g in GUESSES[:5]) / 5, fnum(LOSS_TEXT), 0.0001)
SKY_TOKENS = ["Why", " is", " the", " sky", " blue", "?"]
assert [g["after"] for g in GUESSES] == ["".join(SKY_TOKENS[:i + 1]) for i in range(6)]
PASS = {
    "tokens": SKY_TOKENS,
    "guesses": [{
        "afterText": g["after"], "position": i, "top": g["top guess"], "pText": g["p"], "pctShow": pct_show(g["p"]),
        **({"actual": g["actual next"], "pActualText": g["p(actual)"], "pctActualShow": pct_show(g["p(actual)"]), "lossText": g["loss -ln p"],
            "correct": g["top guess"] == g["actual next"]} if "actual next" in g else {}),
    } for i, g in enumerate(GUESSES)],
    "lossText": LOSS_TEXT,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 the trophy sentence
_, m = find(4, r"^sentence: (.*)$")
SENT = m.group(1)
line, _ = find(4, r"^tokens: ")
TT = jafter(line, "tokens:")
TROPHY_TOKENS = [t for _, t in TT]
assert [i for i, _ in TT] == list(range(14)) and "".join(TROPHY_TOKENS) == SENT
IT = TROPHY_TOKENS.index(" it")
assert IT == 9 and find(4, r"^' it' is token 9; it can see tokens 0-9")
_, m = find(4, r"lands on the first token 'The': (\d+); on ' suitcase': (\d+); on ' trophy': (\d+); on ' it' itself: (\d+)")
IT_TOP = {"first": int(m.group(1)), "suitcase": int(m.group(2)), "trophy": int(m.group(3)), "itself": int(m.group(4))}
assert sum(IT_TOP.values()) <= HEADS_ALL
_, m = find(4, r"on 'The' ([\d.]+), on ' trophy' ([\d.]+), on ' suitcase' ([\d.]+); heads with more on ' trophy' than ' suitcase': (\d+)")
IT_AVG = {"firstText": m.group(1), "trophyText": m.group(2), "suitcaseText": m.group(3), "moreTrophyHeads": int(m.group(4))}
line, _ = find(4, r"^top 5 heads by weight on ' suitcase'")
TOP_SUIT = jtexts(line, "on ' suitcase':")
line, _ = find(4, r"^top 5 heads by weight on ' trophy'")
TOP_TROPHY = jtexts(line, "on ' trophy':")
line, _ = find(4, r"^the strongest: layer 9, head 0, the full row")
L9_ROW = jtexts(line, "(tokens 0-9):")
line, _ = find(4, r"^the strongest on trophy: layer 5, head 10")
L5_ROW = jtexts(line, "from ' it':")
assert [t for t, _ in L9_ROW] == TROPHY_TOKENS[:IT + 1] == [t for t, _ in L5_ROW]
assert close(sum(fnum(w) for _, w in L9_ROW), 1, 0.0006) and close(sum(fnum(w) for _, w in L5_ROW), 1, 0.0006)
assert TOP_SUIT[0][0] == "layer 9, head 0" and TOP_SUIT[0][1] == L9_ROW[7][1] and TOP_SUIT[0][2] == L9_ROW[1][1]
assert TOP_TROPHY[0][0] == "layer 5, head 10" and TOP_TROPHY[0][1] == L5_ROW[1][1] and TOP_TROPHY[0][2] == L5_ROW[7][1]
M14_T = []
for l_ in lines_after(4, r"its full 14 x 14 weight matrix", 14):
    M14_T.append(lrow(l_))
M14 = mapf(M14_T)
assert len(M14) == 14 and all(len(r) == 14 for r in M14)
assert all(M14[i][j] == 0 for i in range(14) for j in range(14) if j > i)
assert all(close(sum(r), 1, 0.05) for r in M14)
assert all(close(fnum(w), M14[IT][j], TOL2 + TOL4) for j, (_, w) in enumerate(L9_ROW))
_, m = find(4, r"^swap 'big' for 'small': largest change in any head's weights from ' it' \(all 144 heads\): ([\d.]+)$")
SWAP_TEXT = m.group(1)
assert fnum(SWAP_TEXT) == 0
_, m = find(4, r"from the last word ' big' .*: heads with more on ' trophy' than ' suitcase': (\d+) of 144; average weight on trophy ([\d.]+), on suitcase ([\d.]+)")
BIG = {"moreTrophyHeads": int(m.group(1)), "trophyText": m.group(2), "suitcaseText": m.group(3)}
_, m = find(4, r"from the last word ' small' .*: heads with more on ' trophy' than ' suitcase': (\d+) of 144; average weight on trophy ([\d.]+), on suitcase ([\d.]+)")
SMALL = {"moreTrophyHeads": int(m.group(1)), "trophyText": m.group(2), "suitcaseText": m.group(3)}
_, m = find(4, r"^we read these as weights, not as decisions: (.*)$")
TROPHY = {
    "sentence": SENT, "tokens": TROPHY_TOKENS, "itIndex": IT, "bigIndex": TROPHY_TOKENS.index(" big"), "suitcaseIndex": 7, "trophyIndex": 1,
    "itTop": IT_TOP, "itAvg": IT_AVG,
    "topSuitcase": [{"head": h, "suitcaseText": a, "trophyText": b} for h, a, b in TOP_SUIT],
    "topTrophy": [{"head": h, "trophyText": a, "suitcaseText": b} for h, a, b in TOP_TROPHY],
    "l9h0ItRow": [{"token": t, "weightText": w} for t, w in L9_ROW],
    "l5h10ItRow": [{"token": t, "weightText": w} for t, w in L5_ROW],
    "l9h0": M14, "l9h0Texts": M14_T,
    "swapChangeText": SWAP_TEXT, "fromBig": BIG, "fromSmall": SMALL, "note": m.group(1),
}
assert TROPHY_TOKENS[7] == " suitcase" and TROPHY_TOKENS[1] == " trophy"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 one head's full matrix on AI01's question
line, _ = find(5, r"^tokens: ")
assert jafter(line, "tokens:") == SKY_TOKENS
line, _ = find(5, r"^top 5 heads by weight from ' blue' on ' sky'")
TOP_BLUE = jtexts(line, "on ' sky':")
_, m = find(5, r"^the strongest previous-token head on this sentence: layer (\d+), head (\d+) \(average weight on the token just before: ([\d.]+)\)$")
PREV = {"layer": int(m.group(1)), "head": int(m.group(2)), "avgText": m.group(3)}
assert (PREV["layer"], PREV["head"]) == (4, 11) and TOP_BLUE[0][0] == "layer 4, head 11" and TOP_BLUE[0][2] == PREV["avgText"]


def six(pattern):
    rows = lines_after(5, pattern, 6)
    t = [lrow(r_) for r_ in rows]
    labels = [re.match(r"^\s*'(.*?)'", r_).group(1) for r_ in rows]
    assert labels == SKY_TOKENS, labels
    M = mapf(t)
    assert all(M[i][j] == 0 for i in range(6) for j in range(6) if j > i)
    assert all(close(sum(r), 1, 0.0006) for r in M)
    return t, M


L4H11_T, L4H11 = six(r"^layer 4, head 11 \(previous-token head\)")
L0H0_T, L0H0 = six(r"^layer 0, head 0 \(the very first head\)")
L3H6_T, L3H6 = six(r"^layer 3, head 6 \(second strongest")
assert fnum(TOP_BLUE[0][1]) == L4H11[4][3] and fnum(TOP_BLUE[1][1]) == L3H6[4][3] and TOP_BLUE[1][0] == "layer 3, head 6"
prev_avg = sum(L4H11[i][i - 1] for i in range(1, 6)) / 5
assert close(prev_avg, fnum(PREV["avgText"]), 0.0002)
_, m = find(5, r"^heads \(of 144\) that put over half their weight on the first token, on average over tokens 1-5: (\d+); average over all heads: ([\d.]+)$")
SKY = {
    "tokens": SKY_TOKENS,
    "topBlueSky": [{"head": h, "blueSkyText": a, "prevAvgText": b} for h, a, b in TOP_BLUE],
    "prevHead": PREV,
    "heads": {
        "l4h11": {"label": "layer 4, head 11", "m": L4H11, "texts": L4H11_T},
        "l0h0": {"label": "layer 0, head 0", "m": L0H0, "texts": L0H0_T},
        "l3h6": {"label": "layer 3, head 6", "m": L3H6, "texts": L3H6_T},
    },
    "firstOverHalf": int(m.group(1)), "firstAvgText": m.group(2),
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 all 144 heads on a paragraph of AI01's narration
_, m = find(6, r'^text: "(.*)" \((\d+) tokens\)$')
PARA, PARA_N = m.group(1), int(m.group(2))
line, _ = find(6, r"^per head, the average weight \(over tokens 1 to the end\) on the previous token")
PREV12 = jafter(line, "column = head 0-11:")
line, _ = find(6, r"^per head, the average weight on the first token")
FIRST12 = jafter(line, "on the first token:")
line, _ = find(6, r"^per head, the average weight on the token itself")
SELF12 = jafter(line, "on the token itself:")
line, _ = find(6, r"^labels \(P:")
LABELS = jafter(line, ". mixed):")
assert len(LABELS) == 12 and all(len(r) == 12 for r in LABELS)
for L in range(12):
    for H in range(12):
        lab = LABELS[L][H]
        p, f, s = PREV12[L][H], FIRST12[L][H], SELF12[L][H]
        # the labels come from the full-precision averages; the printed ones are 2 decimals
        if lab == "P":
            assert p >= 0.5 - TOL2, (L, H)
        elif lab == "F":
            assert f >= 0.5 - TOL2, (L, H)
        elif lab == "S":
            assert s >= 0.5 - TOL2, (L, H)
        else:
            assert max(p, f, s) <= 0.5 + TOL2, (L, H)
_, m = find(6, r"^counts: previous-token (\d+), first-token (\d+), itself (\d+), mixed (\d+)$")
COUNTS = {"P": int(m.group(1)), "F": int(m.group(2)), "S": int(m.group(3)), ".": int(m.group(4))}
flat = "".join(LABELS)
assert all(flat.count(k) == v for k, v in COUNTS.items()) and sum(COUNTS.values()) == HEADS_ALL
line, _ = find(6, r"^top 5 previous-token heads")
TOP_PREV = jtexts(line, "previous-token heads:")
for h, v in TOP_PREV:
    L, H = map(int, re.match(r"layer (\d+), head (\d+)", h).groups())
    assert close(rnd(fnum(v), 2), PREV12[L][H], 1e-9), h
assert TOP_PREV[0] == ["layer 4, head 11", "0.9998"] and TOP_PREV[1] == ["layer 2, head 2", "0.5738"]
_, m = find(6, r"^one layer's query, key and value weights in GPT-2: c_attn \((\d+), (\d+)\) = \[Wq \| Wk \| Wv\], each (\d+) x (\d+); head h uses columns h x (\d+) .*c_proj \((\d+), (\d+)\)")
CATTN = [int(m.group(1)), int(m.group(2))]
assert CATTN == [WIDTH, 3 * WIDTH] and int(m.group(5)) == HEAD_DIM and [int(m.group(6)), int(m.group(7))] == [WIDTH, WIDTH]
BLUE_TOPS = {}
for l_ in lines_after(6, r"^from ' Blue' \(token 68\)", 4):
    mm = re.match(r"^\s+(layer \d+, head \d+): (\[.*\])$", l_)
    BLUE_TOPS[mm.group(1)] = [{"index": a, "token": b, "weightText": c} for a, b, c in json.loads(mm.group(2), parse_float=str)]
HEADS6 = {
    "paragraph": PARA, "paragraphTokens": PARA_N,
    "prev": PREV12, "first": FIRST12, "self": SELF12, "labels": LABELS, "counts": COUNTS,
    "topPrev": [{"head": h, "avgText": v} for h, v in TOP_PREV],
    "cAttn": CATTN, "cAttnText": f"{WIDTH} × {fmt_int(3 * WIDTH)}", "cProj": [WIDTH, WIDTH], "cProjText": f"{WIDTH} × {WIDTH}",
    "blueTops": BLUE_TOPS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 word order: positions


def pe(pos, i, d):
    ang = pos / (10000 ** (2 * (i // 2) / d))
    return math.sin(ang) if i % 2 == 0 else math.cos(ang)


line, _ = find(7, r"^\(a\) plain attention, no mask, no positions")
REV_TOKENS = jafter(line, "reverse the order (")
A_ORIG = jtexts(line, "original order")
A_REV = jtexts(line, "reversed")
m = re.search(r"largest difference for the same word: ([\d.e+-]+)$", line)
A_DIFF = m.group(1)
assert REV_TOKENS == TOKENS[::-1] and A_REV == A_ORIG[::-1] and fnum(A_DIFF) < 1e-12
assert A_ORIG[3] == O_T[3]      # blue sees everything with or without the mask: the same output
line, m = find(7, r"^\s+add the 2017 paper's position numbers .*: largest difference for the same word: ([\d.]+) \(order now matters\)")
B_DIFF = m.group(1)
PE4_T = jtexts(line, "the 4 x 4 position numbers:")
assert all(close(pe(p, i, 4), fnum(PE4_T[p][i]), TOL4) for p in range(4) for i in range(4))
line, _ = find(7, r"^\(b\) the 2017 paper's sinusoidal encoding: (.*)$")
FORMULA = re.match(r"^\(b\) the 2017 paper's sinusoidal encoding: (.*)$", line).group(1)
assert FORMULA == "PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))"
line, _ = find(7, r"^\s+heatmap, 32 positions")
HEAT = jafter(line, "the paper used 512):")
assert len(HEAT) == 32 and all(len(r) == 32 for r in HEAT)
assert all(close(pe(p, i, 32), HEAT[p][i], TOL2) for p in range(32) for i in range(32))
line, _ = find(7, r"^\s+position 0, first 8 numbers")
P0 = jtexts(line, "first 8 numbers:")
P1 = jtexts(line, "; position 1:")
P2 = jtexts(line, "; position 2:")
for p, t in ((0, P0), (1, P1), (2, P2)):
    assert all(close(pe(p, i, 32), fnum(x), TOL4) for i, x in enumerate(t)), p
    assert all(close(rnd(fnum(x), 2), HEAT[p][i], 1e-9) for i, x in enumerate(t)), p
line, _ = find(7, r"^\s+wavelength of each sine/cosine pair")
WAVE_T = jtexts(line, "d = 32:")
assert len(WAVE_T) == 16 and all(close(2 * math.pi * 10000 ** (2 * i / 32), fnum(w), 0.05 + 1e-9) for i, w in enumerate(WAVE_T))
_, m = find(7, r"with the paper's d = 512: wavelengths from 2 pi = ([\d.]+) to 2 pi x 10000\^\(510/512\) = ([\d,]+) positions")
W512 = [m.group(1), m.group(2)]
assert close(2 * math.pi * 10000 ** (510 / 512), inum(W512[1]), 0.5)
line, m = find(7, r"^\(c\) GPT-2's learned position table \((\d+), (\d+)\): cosine similarity of each position with the next one, average ([\d.]+) \(positions 0-1: ([\d.]+), 1-2: ([\d.]+), 100-101: ([\d.]+)\); position 100 with 600: ([\d.]+)$")
assert [int(m.group(1)), int(m.group(2))] == [CONTEXT, WIDTH]
LEARNED = {"adjAvgText": m.group(3), "adj01Text": m.group(4), "adj12Text": m.group(5), "adj100Text": m.group(6), "p100v600Text": m.group(7)}
line, _ = find(7, r"^\s+cosine similarity between positions 0, 32, 64")
COS = jafter(line, "(32 x 32):")
assert len(COS) == 32 and all(COS[i][i] == 1.0 for i in range(32)) and all(COS[i][j] == COS[j][i] for i in range(32) for j in range(32))
line, _ = find(7, r"^\s+first 16 numbers of positions 0-31")
FIRST16 = jafter(line, "for a picture:")
assert len(FIRST16) == 32 and all(len(r) == 16 for r in FIRST16)
POS = {
    "reversedTokens": REV_TOKENS, "plainOutputsTexts": A_ORIG, "plainReversedTexts": A_REV, "plainDiffText": A_DIFF,
    "withPositionsDiffText": B_DIFF, "pe4Texts": PE4_T,
    "formula": FORMULA, "d": 32, "paperD": 512, "heat": HEAT, "first8Texts": [P0, P1, P2],
    "wavelengthTexts": WAVE_T, "wavelengthShows": [f"{fnum(w):,.1f}" for w in WAVE_T], "paperWavelengthTexts": W512,
    "learned": {**LEARNED, "positionsCos": [32 * i for i in range(32)], "cos": COS, "first16": FIRST16},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 the transformer block and the parameters
line, _ = find(8, r"^one block: \{")
B1 = jafter(line, "one block:")
assert B1 == {"layer norm 1": 2 * WIDTH, "attention: Wq, Wk, Wv (c_attn)": WIDTH * 3 * WIDTH + 3 * WIDTH, "attention: output mix (c_proj)": WIDTH * WIDTH + WIDTH,
              "layer norm 2": 2 * WIDTH, "MLP: up, 768 -> 3072 (c_fc)": WIDTH * MLP_WIDTH + MLP_WIDTH, "MLP: down, 3072 -> 768 (c_proj)": MLP_WIDTH * WIDTH + WIDTH}
_, m = find(8, r"^one block: attention ([\d,]+), MLP ([\d,]+), layer norms ([\d,]+), total ([\d,]+); MLP / attention = ([\d.]+)$")
ATT_B, MLP_B, LN_B, TOT_B, RATIO = inum(m.group(1)), inum(m.group(2)), inum(m.group(3)), inum(m.group(4)), m.group(5)
assert ATT_B == B1["attention: Wq, Wk, Wv (c_attn)"] + B1["attention: output mix (c_proj)"]
assert MLP_B == B1["MLP: up, 768 -> 3072 (c_fc)"] + B1["MLP: down, 3072 -> 768 (c_proj)"] and LN_B == 4 * WIDTH and TOT_B == sum(B1.values())
assert RATIO == f"{MLP_B / ATT_B:.3f}"
line, m = find(8, r"^whole model: (\{.*\}) ; total ([\d,]+) \(sum of the groups: ([\d,]+)\)$")
WM = json.loads(m.group(1))
TOTAL = inum(m.group(2))
assert TOTAL == inum(m.group(3)) == sum(WM.values()) == 124439808
assert WM["token embeddings (50,257 x 768)"] == VOCAB * WIDTH and WM["position embeddings (1,024 x 768)"] == CONTEXT * WIDTH
assert WM["attention, 12 blocks"] == LAYERS * ATT_B and WM["MLPs, 12 blocks"] == LAYERS * MLP_B and WM["layer norms (24 + final)"] == 25 * 2 * WIDTH
line, _ = find(8, r"^shares: ")
SH = jafter(line, "shares:")
assert all(SH[k] == f"{100 * v / TOTAL:.1f}%" for k, v in WM.items())
_, m = find(8, r"^the output layer reuses the token embeddings \(tied weights\): (True|False)$")
TIED = m.group(1) == "True"
_, m = find(8, r"^pre-norm block by hand .*: largest gap to the model's own vectors: ([\d.e+-]+)$")
GAP_TEXT = m.group(1)
assert fnum(GAP_TEXT) == 0
line, _ = find(8, r"^the last token '\?' through the stack, per block")
NORMS = jafter(line, "(Euclidean length):")
assert len(NORMS) == 12 and all(NORMS[i][3] == NORMS[i + 1][0] for i in range(11))
KEYS = [("tokenEmbeddings", "token embeddings (50,257 x 768)", "token embeddings"), ("positions", "position embeddings (1,024 x 768)", "positions"),
        ("attention", "attention, 12 blocks", "attention"), ("mlps", "MLPs, 12 blocks", "MLPs"), ("layerNorms", "layer norms (24 + final)", "layer norms")]
PARAMS = {
    "block": {"rows": [{"label": k, "count": v, "countText": fmt_int(v)} for k, v in B1.items()],
              "attention": ATT_B, "attentionText": fmt_int(ATT_B), "mlp": MLP_B, "mlpText": fmt_int(MLP_B), "layerNorms": LN_B, "layerNormsText": fmt_int(LN_B),
              "total": TOT_B, "totalText": fmt_int(TOT_B), "ratioText": RATIO},
    "model": {"total": TOTAL, "totalText": fmt_int(TOTAL),
              "groups": [{"key": key, "label": short, "printedLabel": lab, "count": WM[lab], "countText": fmt_int(WM[lab]), "shareText": SH[lab][:-1]} for key, lab, short in KEYS]},
    "tied": TIED, "byHandGapText": GAP_TEXT, "byHandGapShow": "0.0", "norms": NORMS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 the quadratic cost
_, m = find(9, r"^setup: NumPy float32, (\d+) threads, random weights \(seed 3\), .*best of (\d+) runs$")
SETUP9 = {"threads": int(m.group(1)), "bestOf": int(m.group(2))}
ROWS9 = [json.loads(l_.strip(), parse_float=str) for l_ in sec[9] if l_.strip().startswith('{"n"')]
assert [r["n"] for r in ROWS9] == [256, 512, 1024, 2048, 4096]
t0 = fnum(ROWS9[0]["attention, 12 heads (s)"])
for r in ROWS9:
    n = r["n"]
    assert r["n^2 (scores per head)"] == n * n and fnum(r["n^2 ratio"]) == (n / 256) ** 2
    a, p = fnum(r["attention, 12 heads (s)"]), fnum(r["projections + MLP (s)"])
    assert close(a / t0, fnum(r["time ratio"]), 0.06 * fnum(r["time ratio"]) + 0.05), n
    assert abs(100 * a / (a + p) - int(r["attention share"][:-1])) < 1.0, n
    assert fnum(r["one head's score table, float32 (MB)"]) == round(n * n * 4 / 1e6, 1) and fnum(r["all 12 heads' tables at once (MB)"]) == round(12 * n * n * 4 / 1e6, 1)
line, _ = find(9, r"^each doubling of n")
DOUBLING = json.loads(jspan(line, "how many times longer / bigger:"), parse_float=str)
_, m = find(9, r"^from 1,024 tokens .*: attention ([\d.]+) s -> ([\d.]+) s \(x([\d.]+); n\^2 grows x16\), projections \+ MLP ([\d.]+) s -> ([\d.]+) s \(x([\d.]+); n grows x4\), one head's score table ([\d.]+) MB -> ([\d.]+) MB \(x16\)$")
FROM1K = {"attFromText": m.group(1), "attToText": m.group(2), "attRatioText": m.group(3), "restFromText": m.group(4), "restToText": m.group(5),
          "restRatioText": m.group(6), "tableFromText": m.group(7), "tableToText": m.group(8)}
r1, r4 = ROWS9[2], ROWS9[4]
assert FROM1K["attFromText"] == r1["attention, 12 heads (s)"] and FROM1K["attToText"] == r4["attention, 12 heads (s)"]
assert FROM1K["restFromText"] == r1["projections + MLP (s)"] and FROM1K["restToText"] == r4["projections + MLP (s)"]
assert FROM1K["tableFromText"] == r1["one head's score table, float32 (MB)"] and FROM1K["tableToText"] == r4["one head's score table, float32 (MB)"]
assert FROM1K["attRatioText"] == f"{fnum(FROM1K['attToText']) / fnum(FROM1K['attFromText']):.1f}" and FROM1K["restRatioText"] == f"{fnum(FROM1K['restToText']) / fnum(FROM1K['restFromText']):.1f}"
_, m = find(9, r"^GPT-2's full context \(1,024 tokens\): 12 layers x 12 heads x 1,024\^2 = ([\d,]+) attention weights per pass$")
FULL_CTX = m.group(1)
assert inum(FULL_CTX) == LAYERS * HEADS * CONTEXT ** 2
ARITH = []
for l_ in sec[9]:
    mm = re.match(r"^arithmetic: at ([\d,]+) tokens, one head's table has ([\d,]+) entries; stored in float32: ([\d,]+) GB, per head, per layer$", l_)
    if mm:
        n = inum(mm.group(1))
        assert inum(mm.group(2)) == n * n and inum(mm.group(3)) == n * n * 4 // 10**9
        ARITH.append({"n": n, "nText": mm.group(1), "entriesText": mm.group(2), "gbText": mm.group(3)})
assert [a["n"] for a in ARITH] == [100000, 1000000]
COST = {
    "setup": SETUP9,
    "rows": [{
        "n": r["n"], "nText": fmt_int(r["n"]), "n2": r["n^2 (scores per head)"], "n2Text": fmt_int(r["n^2 (scores per head)"]),
        "attText": r["attention, 12 heads (s)"], "att": fnum(r["attention, 12 heads (s)"]), "restText": r["projections + MLP (s)"], "rest": fnum(r["projections + MLP (s)"]),
        "timeRatioText": r["time ratio"], "shareText": r["attention share"][:-1], "peakMbText": r["peak memory, one head (MB)"],
        "tableMbText": r["one head's score table, float32 (MB)"], "tables12MbText": r["all 12 heads' tables at once (MB)"],
    } for r in ROWS9],
    "doubling": DOUBLING, "from1k": FROM1K, "fullContextWeightsText": FULL_CTX, "arithmetic": ARITH,
    "small": [{"n": 4, "nText": "4", "n2": 16, "n2Text": "16"}],
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 the same few lines with GPT-2's real weights
_, m = find(10, r"largest difference over all 12 heads x 6 x 6 weights: ([\d.e+-]+)$")
DIFF10 = m.group(1)
line, _ = find(10, r"^layer 0, head 0, from scratch:")
L0_SCRATCH_T = jtexts(line, "from scratch:")
assert L0_SCRATCH_T == L0H0_T
REAL = {"diffText": DIFF10, "l0h0Texts": L0_SCRATCH_T}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: attention_from_scratch.py and its output
SRC_LINES = hands_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 33 and SRC_LINES[0].startswith("# AI16 hands-on")
CODE_LINES = [l_ for l_ in SRC_LINES[3:] if l_.strip()]


def code_idx(prefix):
    hits = [i for i, l_ in enumerate(CODE_LINES) if l_.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


CLINES = {
    "import": code_idx("import numpy"),
    "rng": code_idx("rng = "),
    "tokens": code_idx("tokens = "),
    "x": code_idx("X = rng.normal"),
    "w": code_idx("Wq, Wk, Wv = "),
    "d": code_idx("d = 2"),
    "qkv": code_idx("Q, K, V = "),
    "scores": code_idx("scores = Q @ K.T"),
    "future": code_idx("future = "),
    "mask": code_idx("scores[future] = -np.inf"),
    "softmax": [code_idx("weights = np.exp"), code_idx("weights /= ")],
    "out": code_idx("out = weights @ V"),
    "print": [code_idx("nums = lambda"), len(CODE_LINES) - 1],
}
assert CLINES["softmax"][1] == CLINES["softmax"][0] + 1
OUTLINES = {"header": 0, "qkv": [1, 4], "scoresHead": 5, "scores": [6, 9], "weightsHead": 10, "weights": [11, 14], "outputsHead": 15, "outputs": [16, 19]}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the strings the two scripts quote, built from the data (checked against script.long.md / script.short.md)
f2 = lambda v: f"{v:.2f}"
chip_txt = lambda t: t.strip()
QUOTES_LONG += [
    "`" + " · ".join(chip_txt(t) for t in TROPHY_TOKENS) + "`",
    f"`suitcase {rnd(fnum(L9_ROW[7][1]), 2)}`", f"`The {M14_T[IT][0]}`", f"`trophy {M14_T[IT][1]}`",
    f"`1 of {HEADS_ALL} heads · layer 9, head 0`",
    f"`largest change, all {HEADS_ALL} heads: {SWAP_TEXT}`",
    " ".join(f"`{c['text'].strip()} {c['id']}`" for c in CHIPS),
    " · ".join("`" + mins(" ".join(r)) + "`" for r in X_T),
    *[f"`{n}` `[" + mins(" / ".join(" ".join(r) for r in t)) + "]`" for n, t in (("Wq", WQ_T), ("Wk", WK_T), ("Wv", WV_T))],
    mins(f"`query {QKV_FIXED[3][0]} {QKV_FIXED[3][1]}` · `key {QKV_FIXED[3][2]} {QKV_FIXED[3][3]}` · `value {QKV_FIXED[3][4]} {QKV_FIXED[3][5]}`"),
    f"`GPT-2: {WIDTH} numbers in → {HEAD_DIM} per query, key and value, in each head`",
    mins(f"`({QKV_FIXED[3][0]}, {QKV_FIXED[3][1]})`"),
    mins(" · ".join(f"`{TOKENS[i]} ({QKV_FIXED[i][2]}, {QKV_FIXED[i][3]})`" for i in range(N))),
    "`" + WORKED_SCORE["show"] + "`",
    "`" + mins(" / ".join(" ".join(r) for r in QK2_T)) + "`",
    "`" + mins(QK2_T[3][1]) + "`",
    mins(f"`{QK2_T[3][1]} → {SC2_T[3][1]}`"),
    mins("scores `" + " ".join(EXR["scoresTexts"]) + "` → weights `" + " ".join(EXR["weightsTexts"]) + "`"),
    mins("scores `" + " ".join(EXR["scaledScoresTexts"]) + "` → weights `" + " ".join(EXR["scaledWeightsTexts"]) + "`"),
    f"`spread of the scores: {NS['spreadText']} → {SS['spreadText']}`",
    f"`rows where one key takes over 99%: {NS['over99PctText']}% → {SS['over99PctText']}%`",
    f"`average slope w(1 − w): {NS['slopeText']} → {SS['slopeText']}`",
    mins("scores `" + " ".join(ws_scores) + "` → `e^score " + " ".join(ws_e) + f"` → `/ {ws_sum}` → weights `" + " ".join(ws_w) + "`"),
    "`" + " / ".join(" ".join(r) for r in WEIGHT_SHOWS) + "`",
    "`" + " · ".join(chip_txt(t) for t in SKY_TOKENS) + "`",
]
g = PASS["guesses"]
QUOTES_LONG += [
    f"`Why → \"{g[0]['top']}\" {g[0]['pctShow']}%` (real: `{g[0]['actual'].strip()}`, {g[0]['pctActualShow']}%)",
    f"`Why is → {g[1]['top'].strip()} {g[1]['pctShow']}%` (real: `{g[1]['actual'].strip()}`, {g[1]['pctActualShow']}%)",
    f"`Why is the → {g[2]['top'].strip()} {g[2]['pctShow']}%` (real: `{g[2]['actual'].strip()}`, {g[2]['pctActualShow']}%)",
    f"`Why is the sky → {g[3]['top'].strip()} {g[3]['pctShow']}%`",
    f"`Why is the sky blue → {g[4]['top'].strip()} {g[4]['pctShow']}%`",
    f"`training loss = the average of the 5: {LOSS_TEXT}`",
    "`" + " · ".join(C3B["changeShows"]) + "`",
    "`The sky is blue` / `The sky is green`",
    mins(" · ".join(f"`{TOKENS[i]} ({QKV_FIXED[i][4]}, {QKV_FIXED[i][5]})`" for i in range(N))),
    "`" + " · ".join(ws_w) + "`",
    mins(f"`({O_T[3][0]}, {O_T[3][1]})`"),
    "`" + WORKED_OUTPUT["show"] + "`",
    mins(f"`The ({O2_T[0][0]}, {O2_T[0][1]})`") + " exactly on its own value point · " + mins(" · ".join(f"`{TOKENS[i]} ({O2_T[i][0]}, {O2_T[i][1]})`" for i in range(1, N))),
    f"`{W2_T[3][1]}`",
    f"`layer {PREV['layer']}, head {PREV['head']}`",
    f"`{L4H11_T[1][0]}`–`{L4H11_T[3][2]}`",
    f"`sky {L4H11_T[4][3]}`",
    f"`average weight on the token just before: {PREV['avgText']}`",
    f"`{TOP_PREV[0][0]}: {TOP_PREV[0][1]}` · `{TOP_PREV[1][0]}: {TOP_PREV[1][1]}`",
    "`" + " · ".join(f"{SKY_TOKENS[j].strip()} {L3H6_T[4][j]}" for j in range(5)) + "`",
    f"`{IT_TOP['first']} of {HEADS_ALL} heads: their largest weight from \"it\" lands on \"The\"`",
    f"`c_attn: {HEADS6['cAttnText']} = [Wq | Wk | Wv]`",
    f"`c_proj {HEADS6['cProjText']}`",
    "`" + ", ".join(json.dumps(r) for r in LABELS[:2]) + ", …`",
    f"`previous token {COUNTS['P']}` (amber) · `itself {COUNTS['S']}` (cyan) · `first token {COUNTS['F']}` (slate) · `mixed {COUNTS['.']}` (outline)",
    "`" + " · ".join(t for t in REV_TOKENS) + "`",
    "`largest difference: " + mins(A_DIFF) + "`",
    f"`{POS['wavelengthShows'][0]} positions` … `{POS['wavelengthShows'][-1]} positions`",
    "`PE(pos, 2i) = sin(pos / 10000^(2i/d))`",
    f"`d = {POS['d']} for the picture; the paper used {POS['paperD']}`",
    "`" + " ".join(P1) + "`",
    f"`largest difference: {B_DIFF}`",
    f"`GPT-2: a learned table, {fmt_int(CONTEXT)} positions × {WIDTH}`",
    f"`next-door positions: {LEARNED['adjAvgText']} on average` · `position 100 vs 600: {LEARNED['p100v600Text']}`",
    f"`MLP: {WIDTH} → {fmt_int(MLP_WIDTH)} → {WIDTH}, GELU`",
    f"`our hand-built block vs GPT-2: gap {PARAMS['byHandGapShow']}`",
    f"`attention {fmt_int(ATT_B)}` (amber) · `MLP {fmt_int(MLP_B)}` (violet) · `× {RATIO}`",
    f"`{fmt_int(TOTAL)}`",
    f"`MLPs {fmt_int(WM['MLPs, 12 blocks'])} · {SH['MLPs, 12 blocks']}` (violet) · `token embeddings {fmt_int(WM['token embeddings (50,257 x 768)'])} · {SH['token embeddings (50,257 x 768)']}` (cyan) · "
    f"`attention {fmt_int(WM['attention, 12 blocks'])} · {SH['attention, 12 blocks']}` (amber) · `positions {fmt_int(WM['position embeddings (1,024 x 768)'])} · {SH['position embeddings (1,024 x 768)']}` · "
    f"`layer norms {fmt_int(WM['layer norms (24 + final)'])}` (slate)",
    "`n = 4 → 16 scores` · " + " · ".join(f"`{fmt_int(r['n'])} → {fmt_int(r['n^2 (scores per head)'])}`" for r in (ROWS9[0], ROWS9[2], ROWS9[4])),
    "`" + " · ".join(fmt_int(r["n"]) for r in ROWS9) + "`",
    "`" + " · ".join(r["attention, 12 heads (s)"] for r in ROWS9) + " s`",
    "`" + " · ".join(r["projections + MLP (s)"] for r in ROWS9) + " s`",
    f"`rest of the block × {FROM1K['restRatioText']}` (slate) · `attention × {FROM1K['attRatioText']}` (rose) · `one head's table: {FROM1K['tableFromText']} MB → {FROM1K['tableToText']} MB`",
    f"`attention's share: {ROWS9[0]['attention share']} (256) → {ROWS9[2]['attention share']} (1,024) → {ROWS9[4]['attention share']} (4,096)`",
    f"`{ARITH[0]['nText']} tokens: {ARITH[0]['entriesText']} scores · {ARITH[0]['gbText']} GB in float32 · per head, per layer`",
    "`from scratch vs GPT-2's own weights: largest difference " + mins(DIFF10) + "`",
]
for l_ in OUT_LINES:
    QUOTES_LONG.append("> " + l_)
QUOTES_LONG += [l_.split("  #")[0].strip() for l_ in (CODE_LINES[CLINES["x"]], CODE_LINES[CLINES["w"]], CODE_LINES[CLINES["qkv"]], CODE_LINES[CLINES["mask"]], CODE_LINES[CLINES["out"]])]
QUOTES_SHORT += [
    "`" + " · ".join(chip_txt(t) for t in SKY_TOKENS[:3]) + "` over `" + " · ".join(chip_txt(t) for t in SKY_TOKENS[3:]) + "`",
    "`" + mins(" ".join(X_T[3])) + "`",
    mins(f"`query {QKV_FIXED[3][0]} {QKV_FIXED[3][1]}` (amber) · `key {QKV_FIXED[3][2]} {QKV_FIXED[3][3]}` (green) · `value {QKV_FIXED[3][4]} {QKV_FIXED[3][5]}` (cyan)"),
    "`" + mins(" ".join(SC2_T[3])) + "`",
    "`" + " ".join(W2_T[3]) + "`",
    "`" + " · ".join(W2_T[3]) + "`",
    mins(f"`({O2_T[3][0]}, {O2_T[3][1]})`"),
    f"`{W2_T[3][1]} · random weights`",
    f"`sky {L3H6_T[4][3]}`",
    f"`{fmt_int(ROWS9[2]['n'])}` to `{fmt_int(ROWS9[4]['n'])}`",
    f"`{fmt_int(ROWS9[2]['n^2 (scores per head)'])} → {fmt_int(ROWS9[4]['n^2 (scores per head)'])} scores per head`",
    f"`attention: {FROM1K['attFromText']} s → {FROM1K['attToText']} s (× {FROM1K['attRatioText']})`",
    f"`rest of the block: × {FROM1K['restRatioText']}`",
    f"`GPT-2: {LAYERS} layers × {HEADS} heads`",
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


emit("// Real outputs used on screen in AI16, generated from")
emit("// series/02-artificial-intelligence/ai16-attention-and-the-transformer/code/{visual_data,output_attention}.txt and")
emit("// attention_from_scratch.py (verbatim) by the AI16 kit's converter (code/make_attention_data.py <code dir> <this file> [<script.long.md>")
emit("// <script.short.md>]), which parses the saved outputs, re-checks every number that appears twice (Q, K, V, the scores, the softmax")
emit("// and the outputs re-computed from the printed tables and against output_attention.txt; the GPT-2 matrices' triangles and row sums;")
emit("// the 144 head labels against their averages and counts; the sinusoids against the 2017 formula; every parameter count from GPT-2's")
emit("// sizes; the timings' ratios and shares) and checks that the strings the two scripts quote are exactly what this data gives.")
emit("// GENERATED: never edit a number by hand. Do NOT re-run visual_data.py or attention_from_scratch.py: the narration quotes these runs.")
emit("// Tags: the four-token example (§1, §3a, §7a) `made-up embeddings · random weights (seed 0)`; §2 `made-up random vectors (seed 1)`;")
emit("// everything from GPT-2 (§0, §3b–c, §4–§8, §10) `real numbers · GPT-2`; §9's timings `timed on our laptop · NumPy, CPU`, its")
emit("// 100,000-token line `arithmetic`; the hands-on's output `real output · NumPy` (ATTN_TAGS in components/ai16Kit.tsx).")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-'; show them with `minus()`, which swaps in U+2212;")
emit("// '-inf' is a masked score: draw it with the kit's NegInf glyph). `…Show` / `…Shows` fields are DERIVED on-screen forms of a printed")
emit("// number, exact (a fraction as the percentage the script writes, '7.2'; a 2-decimal rounding the script quotes, '7.68'; masked")
emit("// weights as '0'). Layers and heads count from 0, as in the code ('layer 9, head 0'). GPT-2 tokens keep their leading space (' sky').")
emit()
head("§0 GPT-2 small: its sizes")
emit("/** §0: GPT-2 small, read from its config: 12 layers × 12 heads (144), 768 numbers per token, 64 per head (768 / 12), a context of")
emit(" * 1,024 tokens, 50,257 tokens in the vocabulary, an MLP of 3,072 (4 × 768, gelu_new), a learned position table (1,024 × 768);")
emit(" * √64 = 8 (and the hands-on's √2 = 1.4142); the library versions. */")
emit("export const GPT2 = " + ts(GPT2) + ";")
emit()
head("§1 the hands-on example: 'The sky is blue', four tokens, made-up embeddings, random weights (seed 0)")
emit("/** §1, every step (rows = tokens The, sky, is, blue; `…Texts` as printed):")
emit(" * - `chips`: GPT-2's tokens and IDs for the chips (The 464, ' sky' 6766, ' is' 318, ' blue' 4171); `d` = 2 numbers per query / key.")
emit(" * - `x` the made-up embeddings (4 × 4, 1 decimal), `wq` / `wk` / `wv` the random 4 × 2 matrices, `q` / `k` / `v` = X W (4 × 2,")
emit(" *   2 decimals as printed by §1: '0.7', '0.2'); `qkvFixedTexts` the same as the hands-on prints them (2 fixed decimals, '0.70',")
emit(" *   '0.20'; per token [q0, q1, k0, k1, v0, v1]): the S05 / S06 / S09 chips quote these.")
emit(" * - `qk` Q Kᵀ (4 decimals) / `qk2Texts` (2 decimals, S06's table); `scaled` / `scaled2Texts` = Q Kᵀ / √2; `mask` (1 = a later")
emit(" *   token, blocked); `maskedTexts` (4 decimals, '-inf') / `masked2Texts` (2 decimals, '-inf'); `weights` (softmax, 4 decimals) /")
emit(" *   `weights2Texts` (2 decimals, '1.0', '0.0') / `weightShows` (the masked cells as '0', as S08 shows them); `outputs` = weights × V")
emit(" *   (4 decimals) / `outputs2Texts`; `noMaskWeights2Texts` the weights without the mask (blue's row is the same).")
emit(" * - `largest`: the earlier token each token looks at most. */")
emit("export const EX = " + ts(EX) + ";")
emit("/** §1: blue's query · sky's key, worked: (1.68 × −2.28) + (−1.47 × −0.33) = −3.8304 + 0.4851 = −3.3453; / √2 = −2.3655 (`show` has")
emit(" * '×' and U+2212 in; the 2-decimal cells '-3.35' / '-2.37'). */")
emit("export const WORKED_SCORE = " + ts(WORKED_SCORE) + ";")
emit("/** §1: softmax worked for blue's row (scores → e^score → / 1.9768 → weights 0.309 0.0475 0.3638 0.2797) and sky's row (the masked")
emit(" * ones: e^−∞ = 0). */")
emit("export const WORKED_SOFTMAX = " + ts(WORKED_SOFTMAX) + ";")
emit("/** §1: blue's output worked: 0.3090 × [−0.38, 0.10] + … = [0.1871, −0.8143] (`terms` as printed; `show` the sum with × and U+2212). */")
emit("export const WORKED_OUTPUT = " + ts(WORKED_OUTPUT) + ";")
emit()
head("§2 why divide by √d (made-up random vectors, seed 1)")
emit("/** §2: 10,000 rows of 8 random keys with GPT-2's head size (64). Not scaled: spread 7.957, the largest weight averages 0.8744, 37.2%")
emit(" * of rows give one key over 99%, average slope w(1 − w) 0.0222. Scaled by 8: 0.995, 0.3586, 0.0%, 0.0961 (`slopeRatio` 4.33, the")
emit(" * script's 'about a quarter'). `example`: the first row's 8 scores and weights, not scaled and scaled (as printed). */")
emit("export const SQRT_D = " + ts(SQRT_D) + ";")
emit()
head("§3 the causal mask: no looking ahead")
emit("/** §3a (hands-on example): give 'blue' a different made-up embedding: the outputs change by [0, 0, 0, 2.294707]. */")
emit("export const MASK_CHECK = " + ts(C3A) + ";")
emit("/** §3b (GPT-2): 'The sky is blue' vs 'The sky is green': the largest change in the final vectors at each position (`changeShows`")
emit(" * '0.0 · 0.0 · 0.0 · 7.68', 2 decimals as S08 shows them) and in the next-token scores. */")
emit("export const SWAP_GREEN = " + ts(C3B) + ";")
emit("/** §3c (GPT-2): one pass over 'Why is the sky blue?' (6 tokens) = a next-token guess at every position at once: after each prefix,")
emit(" * the top guess and its probability (`pText` printed, `pctShow` the percentage the script writes: '4.19'), the real next token and")
emit(" * its probability, the loss −ln p; `correct` when the top guess is the real next token. The 6th guess (after '?') has no real next")
emit(" * token. The sentence's training loss = the average of the 5 losses, 3.3268 (PyTorch's own). */")
emit("export const PASS = " + ts(PASS) + ";")
emit()
head("§4 GPT-2 on the trophy sentence: where does ' it' look?")
emit("/** §4: 'The trophy didn't fit in the suitcase because it was too big.' (14 tokens; ' it' = 9, ' big' = 12, ' suitcase' = 7, ' trophy'")
emit(" * = 1). From ' it', over all 144 heads: whose largest weight lands on 'The' (105), ' suitcase' (6), ' trophy' (1), itself (8); the")
emit(" * average weights; the top 5 heads on suitcase / trophy (layer 9, head 0: 0.6121 on suitcase); layer 9, head 0's ' it' row (4")
emit(" * decimals) and its full 14 × 14 matrix (`l9h0` / `l9h0Texts`, 2 decimals as printed, upper triangle 0); swapping 'big' for 'small'")
emit(" * changes no weight from ' it' (`swapChangeText` '0.0'); from the last word (big / small) both nouns are visible. */")
emit("export const TROPHY = " + ts(TROPHY) + ";")
emit()
head("§5 one head's full matrix on AI01's question, 'Why is the sky blue?'")
emit("/** §5: the 6 tokens; the top 5 heads by weight from ' blue' on ' sky' (with each head's average weight on the previous token);")
emit(" * the strongest previous-token head, layer 4, head 11 (0.9998); three full 6 × 6 matrices (4 decimals, rows = asking): `l4h11`")
emit(" * (previous token: blue → sky 1.0), `l0h0` (layer 0, head 0, spread out; = §10's from-scratch matrix), `l3h6` (blue → sky 0.7197);")
emit(" * 125 heads put over half their weight on the first token (average 0.7307). */")
emit("export const SKY = " + ts(SKY) + ";")
emit()
head("§6 multi-head: all 144 heads on a paragraph of AI01's narration")
emit("/** §6: the paragraph (87 tokens); per head (12 × 12, row = layer 0–11, column = head 0–11, 2 decimals) the average weight on the")
emit(" * previous token (`prev`), the first token (`first`) and itself (`self`); `labels` (12 strings of 12: 'P' over half on the previous")
emit(" * token, 'F' the first token, 'S' itself, '.' mixed) and `counts` (P 2, F 67, S 5, mixed 70 = 144); the top 5 previous-token heads")
emit(" * (layer 4, head 11: 0.9998; layer 2, head 2: 0.5738); c_attn (768 × 2,304 = [Wq | Wk | Wv], 64 columns per head) and c_proj (768 ×")
emit(" * 768); the top 3 tokens from ' Blue' for four heads. */")
emit("export const HEADS = " + ts(HEADS6) + ";")
emit()
head("§7 word order: positions")
emit("/** §7a (hands-on example, plain attention, no mask, no positions): reversed (blue · is · sky · The), each word's output is the same")
emit(" * (`plainDiffText` '1.11e-16'); with the 2017 position numbers added (`pe4Texts`, 4 per position) they differ by 2.3381.")
emit(" * §7b: the 2017 formula; `heat` 32 positions × 32 numbers (d = 32 for the picture; the paper used 512), 2 decimals, −1 … 1;")
emit(" * positions 0–2's first 8 numbers (4 decimals); the wavelength of each sine / cosine pair (`wavelengthShows` '6.3' … '35,332.9');")
emit(" * the paper's range (6.28 … 60,611). §7c: GPT-2's learned table (1,024 × 768): next-door cosine similarity 0.9974 on average,")
emit(" * position 100 vs 600: 0.4726; `cos` the 32 × 32 similarity of positions 0, 32, … 992 (2 decimals); `first16` positions 0–31's")
emit(" * first 16 numbers (3 decimals). */")
emit("export const POS = " + ts(POS) + ";")
emit()
head("§8 the transformer block, and where the parameters are")
emit("/** §8: one block's parameters (layer norm 1 1,536; c_attn 1,771,776; c_proj 590,592; layer norm 2 1,536; MLP up 2,362,368; MLP")
emit(" * down 2,360,064): attention 2,362,368, MLP 4,722,432, layer norms 3,072, total 7,087,872, MLP / attention 1.999. The whole model,")
emit(" * 124,439,808, in five groups (`shareText` as printed, without the '%': MLPs 45.5, token embeddings 31.0, attention 22.8, positions")
emit(" * 0.6, layer norms 0.0); tied output weights; our hand-built pre-norm stack vs GPT-2: gap 0.00e+00 (`byHandGapShow` '0.0'); the last")
emit(" * token's vector length through the 12 blocks [in, attention adds, MLP adds, out]. */")
emit("export const PARAMS = " + ts(PARAMS) + ";")
emit()
head("§9 what can go wrong: the quadratic cost (timed on our laptop's CPU)")
emit("/** §9: one layer the size of GPT-2's, NumPy float32, 8 threads, best of 5, for n = 256 … 4,096 tokens: scores per head (n²), the")
emit(" * time for attention over 12 heads (`attText`, s) and for the projections + MLP (`restText`, s), attention's share (%), one head's")
emit(" * score table (MB) and all 12 heads'. `from1k`: 1,024 → 4,096 tokens: attention 0.1204 → 1.9042 s (× 15.8), the rest 0.0965 → 0.3563")
emit(" * s (× 3.7), one head's table 4.2 → 67.1 MB. `arithmetic`: 100,000 tokens = 10,000,000,000 scores, 40 GB per head per layer (and")
emit(" * 1,000,000). `small`: the 4-token example's 16 scores (S14's first counter step). */")
emit("export const COST = " + ts(COST) + ";")
emit()
head("§10 the same lines with GPT-2's real weights")
emit("/** §10: NumPy from scratch with GPT-2's layer-0 weights vs GPT-2's own attention, all 12 heads × 6 × 6: largest difference 2.65e-07;")
emit(" * layer 0, head 0 from scratch (= SKY.heads.l0h0). */")
emit("export const REAL_CHECK = " + ts(REAL) + ";")
emit()
head("the hands-on: code/attention_from_scratch.py and its output")
emit("/** code/attention_from_scratch.py, every line verbatim (the 3-line header comment and blank lines included; 33 lines). */")
emit("export const ATTN_SOURCE = [")
for l_ in SRC_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** The lines shown on screen: the 3-line header comment and the blank lines dropped, the rest verbatim (trailing comments in). */")
emit("export const ATTN_CODE = [")
for l_ in CODE_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into ATTN_CODE for S15's glows: x (`X = rng.normal…`, cyan), w (`Wq, Wk, Wv = …`, violet), qkv (`Q, K, V = …`, amber),")
emit(" * scores, future, mask (`scores[future] = -np.inf`, rose), softmax (the two `weights` lines, amber), out (`out = weights @ V`, cyan),")
emit(" * print ([first, last] range), and the rest. */")
emit("export const ATTN_LINES = " + ts(CLINES) + " as const;")
emit("/** code/output_attention.txt, verbatim, one line each (20). */")
emit("export const ATTN_OUTPUT = [")
for l_ in OUT_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Index ranges into ATTN_OUTPUT: the header, the query / key / value rows, the masked scores (heading + 4 rows), the weights")
emit(" * (heading + 4 rows), the outputs (heading + 4 rows). */")
emit("export const ATTN_OUTPUT_LINES = " + ts(OUTLINES) + " as const;")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({len(out)} lines, {OUT.stat().st_size:,} bytes)")
