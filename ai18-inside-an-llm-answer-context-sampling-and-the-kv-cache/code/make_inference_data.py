# AI18: convert the episode's real outputs into remotion/src/episodes/ai18/data.ts.
# Parses visual_data.txt (sections 0-13), output_temperature.txt and the hands-on temperature.py (verbatim), plus the four
# made-up needle facts from visual_data.py's source (a literal list, read as text: never run), and re-checks them against each
# other wherever a number appears twice:
#   §0  the prompt = the 23 tokens joined, 23 IDs, the stop token's ID in them, the model card's quotes = the configs (28 layers,
#       16 / 8 heads, 32,768), the tokenizer's 151,669 < 151,936 rows, the card's sampling settings;
#   §1  the greedy text = the 24 passes joined, pass 1 = the top 10's first three, 'everything else' = 100 - the top 10,
#       50,247 = 50,257 - 10, GPT-2's 124,439,808 parameters = §6's;
#   §2  AI04's example re-done (softmax of scores / T), the scaled scores = scores / T, every T's top-5 ratios = e^(score gap / T),
#       the ratio chip = top 1 / top 2 = e^(gap / T), 'outside the top 10' = 100 - the top 10, T = 1 = §1's top 10;
#   §3  top-k's 'before' = §1's top 5 (1 decimal), 'after' = before / their sum, the sum 65.7, top-p's 222 = §2's 90% cover,
#       top-p 0.5's 3 tokens and 56.0%, the per-pass tokens = §1's passes, a nucleus of 1 exactly where the top token has >= 90%;
#   §5  the ratios = without / with;
#   §6  float32 / bfloat16 sizes = 4 / 2 bytes x §1's parameters, int4 = half a byte + a 2-byte scale per 32 weights, perplexity =
#       e^loss, 211 = 17.102 / 0.0811;
#   §8  each answer = its tokens joined = output_temperature.txt's line; the greedy passes = the greedy tokens + the stop token;
#       the first token's top 2 at T = 1 = pass 1; the expected rolls = the per-pass sum / 100; T = 1.5's first per-pass value =
#       the first token's 'outside the top 20'; a nucleus of 1 exactly where the top token has >= 90%; the weight sizes =
#       596,049,920 x 4 / 2 / 1 / 0.5 bytes; the embedding table = 151,936 x 1,024;
#   §9  23 + 21 + 1 = 45, 23 + 66 = 89, the running totals, 3,466 = 32,768 - 29,302, 3.7 windows, the total passes the window at
#       AI05, the newest files that fit (AI12 + AI13 = 22,555) = dropping from the front; §10's pool of 5,167 = AI01 + AI02;
#   §10 tokens per second = n / prefill and 1000 / decode ms, 16 GB/s = 2.38 GB / 149.3 ms, 2.38 = §8's float32 size;
#   §11 the formula re-multiplied (5,275,648; 229,376 / 114,688 bytes; 112 KiB; 3.76 GB / 3.50 GiB; 7.52 GB; GPT-2's 73,728 and
#       75.5 MB; every growth point), 1.19 GB and 497.8 MB = §8 / §6;
#   §12 each question = the .py's, each answer holds its fact's key, 4 of 4 per position;
#   §13 151,936 scores, the top token 98.766476% ~ pass 1's 98.77%, all three answers = the greedy answer.
# With the two script files it also checks that the strings the scripts quote (chips, counters, bars, answers, the hands-on's
# output) are exactly what the data gives (curly apostrophes and the story's line breaks compared loosely; see QUOTES_LOOSE).
#
# Do NOT re-run visual_data.py or temperature.py: the narration was written against these saved outputs. This only reads them.
#
#   python -I make_inference_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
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
out_temp = read("output_temperature.txt")
hands_py = read("temperature.py")
vd_py = read("visual_data.py")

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
assert sorted(sec) == list(range(14)), sorted(sec)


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
    """The same JSON with every number kept as its printed text ('0.1', '28.2'); strings stay strings."""
    return json.loads(jspan(line, marker), parse_float=str, parse_int=str)


def jstr_after(line, marker):
    """The JSON string literal ("…") right after `marker`."""
    i = line.index(marker) + len(marker)
    while line[i] == " ":
        i += 1
    assert line[i] == '"', line
    j = i + 1
    while True:
        if line[j] == "\\":
            j += 2
            continue
        if line[j] == '"':
            break
        j += 1
    return json.loads(line[i:j + 1]), j + 1


def inum(s):
    return int(str(s).replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def close(a, b, tol):
    return abs(a - b) <= tol


def r_half(v, places):
    """Round half-up to `places` decimals (Decimal of the repr), as a string with exactly that many decimals."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(v)).quantize(q, rounding=ROUND_HALF_UP))


def comma_text(t):
    """'3758.1' → '3,758.1', '1144.8' → '1,144.8' (the script writes thousands separators)."""
    if "." in t:
        a, b = t.split(".")
        return f"{int(a):,}.{b}"
    return f"{int(t):,}"


def dotted(tok):
    """A token as the script writes it: a leading space as '·', newlines as '↵'."""
    t = tok.replace("\n", "↵")
    return "·" + t[1:] if t.startswith(" ") else t


def bar(token, pct_text):
    return {"token": token, "pct": float(pct_text), "pctText": pct_text}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the models and the prompt

line, m = find(0, r"^python ([\d.]+) · torch (\S+) · transformers (\S+) · CPU threads: (\d+)")
VERSIONS = {"python": m.group(1), "torch": m.group(2), "transformers": m.group(3), "threads": int(m.group(4))}


def model_line(name):
    line, m = find(0, rf"^{re.escape(name)}: layers")
    g = {}
    for key, pat in [
        ("layers", r"layers (\d+)"),
        ("qHeads", r"query heads (\d+)"),
        ("kvHeads", r"KV heads (\d+)"),
        ("headDim", r"head size (\d+)"),
        ("hidden", r"hidden size (\d+)"),
        ("mlp", r"MLP size (\d+)"),
        ("vocabRows", r"vocabulary rows ([\d,]+)"),
        ("maxPositions", r"max_position_embeddings ([\d,]+)"),
    ]:
        g[key] = inum(re.search(pat, line).group(1))
    g["tied"] = re.search(r"tied embeddings (True|False)", line).group(1) == "True"
    g["dtype"] = re.search(r"stored as (\S+)", line).group(1)
    return g


QW = model_line("Qwen3-0.6B")
QB = model_line("Qwen3-0.6B-Base")
line, m = find(0, r"Qwen's model card \(published\): '([^']+)' · '([^']+)' · '([^']+)'")
CARD_QUOTES = [m.group(1), m.group(2), m.group(3)]
assert CARD_QUOTES[0] == "Context Length: 32,768"
CONTEXT = inum(CARD_QUOTES[0].split(": ")[1])
assert CARD_QUOTES[1] == f"Number of Attention Heads (GQA): {QW['qHeads']} for Q and {QW['kvHeads']} for KV", CARD_QUOTES[1]
assert CARD_QUOTES[2] == f"Number of Layers: {QW['layers']}"
assert QB["maxPositions"] == CONTEXT and QW["maxPositions"] == 40960
for k in ("layers", "qHeads", "kvHeads", "headDim", "hidden", "mlp", "vocabRows"):
    assert QW[k] == QB[k], k
assert QW["qHeads"] * QW["headDim"] != QW["hidden"] or True  # Qwen3's heads x head size (2,048) needn't equal its hidden size

line, m = find(0, r"^GPT-2 small: layers (\d+) · heads (\d+) .* head size (\d+) · hidden size (\d+) · vocabulary ([\d,]+) · context ([\d,]+)")
G2 = {"layers": int(m.group(1)), "heads": int(m.group(2)), "headDim": int(m.group(3)), "hidden": int(m.group(4)), "vocab": inum(m.group(5)), "context": inum(m.group(6))}
assert G2["heads"] * G2["headDim"] == G2["hidden"]

line, m = find(0, r"^Qwen tokenizer: ([\d,]+) tokens \(the model scores ([\d,]+) rows.*stop token '([^']+)' = (\d+)")
TOKENIZER = {"size": inum(m.group(1)), "stopToken": m.group(3), "stopId": int(m.group(4))}
assert inum(m.group(2)) == QW["vocabRows"] and TOKENIZER["size"] < QW["vocabRows"]

line, _ = find(0, r"^the hands-on's prompt after the chat template")
PROMPT_TEXT, _ = jstr_after(line, "(thinking off):")
line, m = find(0, r"^its tokens \((\d+)\): ")
PROMPT_TOKENS = jafter(line, f"its tokens ({m.group(1)}):")
PROMPT_N = int(m.group(1))
line, _ = find(0, r"^their IDs: ")
PROMPT_IDS = jafter(line, "their IDs:")
assert len(PROMPT_TOKENS) == len(PROMPT_IDS) == PROMPT_N == 23
assert "".join(PROMPT_TOKENS) == PROMPT_TEXT
assert PROMPT_IDS[PROMPT_TOKENS.index(TOKENIZER["stopToken"])] == TOKENIZER["stopId"]
QUESTION = "Why is the sky blue? Answer in one sentence."
assert QUESTION in PROMPT_TEXT and "".join(PROMPT_TOKENS[3:14]) == QUESTION
SPECIAL = sorted({t for t in PROMPT_TOKENS if re.fullmatch(r"<[^>]+>", t)})
assert SPECIAL == ["</think>", "<think>", "<|im_end|>", "<|im_start|>"], SPECIAL

line, _ = find(0, r"generation_config\.json")
GEN_CONFIG = jtexts(line, "(its default sampling settings):")
assert GEN_CONFIG == {"do_sample": True, "temperature": "0.6", "top_k": "20", "top_p": "0.95"}, GEN_CONFIG
line, m = find(0, r"non-thinking mode: '([^']+)'; thinking mode: '([^']+)'")
CARD_SAMPLING = {"nonThinking": m.group(1), "thinking": m.group(2)}
mm = re.fullmatch(r"Temperature=([\d.]+), TopP=([\d.]+), TopK=(\d+), and MinP=(\d+)", CARD_SAMPLING["nonThinking"])
CARD_NON_THINKING = {"temperature": mm.group(1), "topP": mm.group(2), "topK": mm.group(3), "minP": mm.group(4)}
mm = re.fullmatch(r"Temperature=([\d.]+), TopP=([\d.]+), TopK=(\d+)", CARD_SAMPLING["thinking"])
CARD_THINKING = {"temperature": mm.group(1), "topP": mm.group(2), "topK": mm.group(3)}
assert CARD_THINKING == {"temperature": GEN_CONFIG["temperature"], "topP": GEN_CONFIG["top_p"], "topK": GEN_CONFIG["top_k"]}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 the loop: GPT-2 on AI01's prompt

line, m = find(1, r"^GPT-2 parameters: ([\d,]+)")
G2["params"] = inum(m.group(1))
line, _ = find(1, r"^tokens: \[")
LOOP_TOKENS = jafter(line, "tokens:")
LOOP_IDS = jafter(line, "IDs:")
LOOP_PROMPT = "The sky looks blue because"
assert "".join(LOOP_TOKENS) == LOOP_PROMPT and len(LOOP_IDS) == 5
line, _ = find(1, r"^next-token probabilities, top 10")
TOP10_T1 = [bar(t, p) for t, p in jtexts(line, "(temperature 1, as in AI01):")]
line, m = find(1, r"everything else: ([\d.]+)% spread over ([\d,]+) other tokens")
REST_T1 = m.group(1)
assert inum(m.group(2)) == G2["vocab"] - 10
assert close(100 - sum(b["pct"] for b in TOP10_T1), float(REST_T1), 0.06)
line, m = find(1, r"^greedy, (\d+) passes \(always the top token\), the text: ")
N_PASSES = int(m.group(1))
GREEDY_G2, _ = jstr_after(line, "the text:")
PASSES = []
for l_ in lines_after(1, r"^pass by pass:", N_PASSES):
    p, tok, pct, n1, n2 = json.loads(l_.strip(), parse_float=str, parse_int=str)
    PASSES.append({"pass": int(p), "token": tok, "pct": float(pct), "pctText": pct, "next": [bar(*n1), bar(*n2)]})
assert [p["pass"] for p in PASSES] == list(range(1, N_PASSES + 1))
assert "".join(p["token"] for p in PASSES) == GREEDY_G2
assert PASSES[0]["token"] == TOP10_T1[0]["token"] and r_half(TOP10_T1[0]["pct"], 1) == PASSES[0]["pctText"]
assert [b["pctText"] for b in PASSES[0]["next"]] == [TOP10_T1[1]["pctText"], TOP10_T1[2]["pctText"]]
for p in PASSES:
    assert p["pct"] >= p["next"][0]["pct"] >= p["next"][1]["pct"], p

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 temperature

line, _ = find(2, r"^AI04's softmax example")
SM_SCORES = jtexts(line, "scores")
SM_BY_T = jtexts(line, "probabilities % at each temperature:")
SM_LABELS = ["spam", "promotion", "personal"]
assert "(spam, promotion, personal)" in line
for key, probs in SM_BY_T.items():
    T = float(key.split("=")[1])
    e = [math.exp(float(s) / T) for s in SM_SCORES]
    want = [r_half(100 * x / sum(e), 1) for x in e]
    assert want == probs, (key, want, probs)

line, _ = find(2, r"^the top 5 raw scores")
TOP5_SCORES = [{"token": t, "score": float(s), "scoreText": s} for t, s in jtexts(line, "(logits):")]
assert [s["token"] for s in TOP5_SCORES] == [b["token"] for b in TOP10_T1[:5]]
line, m = find(2, r"^gap between ' of' and ' the': ([\d.]+)")
GAP = m.group(1)
assert close(TOP5_SCORES[0]["score"] - TOP5_SCORES[1]["score"], float(GAP), 0.0015)

TEMP_STATES = {}
for line, m in find_all(2, r"^T = ([\d.]+): scores / [\d.]+ -> top 5 scores "):
    tkey = m.group(1)
    T = float(tkey)
    scaled = jtexts(line, "-> top 5 scores")
    for s, sc in zip(TOP5_SCORES, scaled):
        assert close(s["score"] / T, float(sc), 0.002), (tkey, s, sc)
    idx = sec[2].index(line)
    l1, l2 = sec[2][idx + 1], sec[2][idx + 2]
    top10 = [bar(t, p) for t, p in jtexts(l1, "top 10 probabilities %:")]
    m2 = re.search(r"' of' / ' the' = ([\d.]+) \(e\^\(([\d.]+) / ([\d.]+)\) = ([\d.]+)\) · everything outside the top 10: ([\d.]+)% · outside the top 100: ([\d.]+)% · tokens needed to cover 90%: ([\d,]+)", l2)
    ratio, g_, t_, ratio2, out10, out100, cover = m2.groups()
    assert ratio == ratio2 and g_ == GAP and float(t_) == T
    assert close(math.exp(float(GAP) / T), float(ratio), 0.011)  # the printed gap is rounded (0.4918…)
    assert close(top10[0]["pct"] / top10[1]["pct"], float(ratio), 0.012 * float(ratio))
    assert close(100 - sum(b["pct"] for b in top10), float(out10), 0.06)
    for i in range(5):  # the top-5 probabilities keep e^(score gap / T)
        for j in range(i + 1, 5):
            want = math.exp((TOP5_SCORES[i]["score"] - TOP5_SCORES[j]["score"]) / T)
            got = top10[i]["pct"] / top10[j]["pct"]
            assert close(got, want, 0.03 * want + 0.02), (tkey, i, j, got, want)
    TEMP_STATES[tkey] = {
        "t": T,
        "tText": tkey if tkey != "1.0" else "1",
        "scaledTexts": scaled,
        "top10": top10,
        "ratioText": ratio,
        "outside10Text": out10,
        "outside100Text": out100,
        "cover90": inum(cover),
        "cover90Text": fmt_int(inum(cover)),
    }
assert sorted(TEMP_STATES) == ["0.5", "1.0", "1.5"]
assert [(b["token"], b["pctText"]) for b in TEMP_STATES["1.0"]["top10"]] == [(b["token"], b["pctText"]) for b in TOP10_T1]
assert TEMP_STATES["1.0"]["outside10Text"] == REST_T1
line, _ = find(2, r"^T -> 0: all the probability goes to the top token \(' of'\)")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 top-k and top-p

line, _ = find(3, r"^top-k = 5 keeps: ")
TOPK_KEPT = [{"token": t, "beforeText": b, "afterText": a, "before": float(b), "after": float(a)} for t, b, a in jtexts(line, "top-k = 5 keeps:")]
line, m = find(3, r"the 5 kept add up to ([\d.]+)% before renormalizing")
TOPK_SUM = m.group(1)
s5 = sum(b["pct"] for b in TOP10_T1[:5])
assert close(s5, float(TOPK_SUM), 0.06)
for k, b in zip(TOPK_KEPT, TOP10_T1[:5]):
    assert k["token"] == b["token"]
    assert close(float(k["beforeText"]), b["pct"], 0.051), (k, b)
    assert close(b["pct"] / s5 * 100, k["after"], 0.06), (k, b)
line, m = find(3, r"^top-p = 0\.9 keeps .*: ([\d,]+) tokens \(they add up to ([\d.]+)%; the last one kept: '([^']+)' at ([\d.]+)%\)")
TOPP9 = {"p": 0.9, "pText": "0.9", "count": inum(m.group(1)), "sumText": m.group(2), "last": m.group(3), "lastPctText": m.group(4)}
assert TOPP9["count"] == TEMP_STATES["1.0"]["cover90"] == 222
line, m = find(3, r"^top-p = 0\.5 keeps .*: ([\d,]+) tokens \(they add up to ([\d.]+)%; the last one kept: '([^']+)' at ([\d.]+)%\)")
TOPP5 = {"p": 0.5, "pText": "0.5", "count": inum(m.group(1)), "sumText": m.group(2), "last": m.group(3), "lastPctText": m.group(4)}
assert TOPP5["count"] == 3 and TOPP5["last"] == TOP10_T1[2]["token"]
assert close(sum(b["pct"] for b in TOP10_T1[:3]), float(TOPP5["sumText"]), 0.06)
assert close(float(TOPP5["lastPctText"]), TOP10_T1[2]["pct"], 0.006)
line, _ = find(3, r"^top-p = 0\.9, how many tokens it keeps at each pass")
per = jafter(sec[3][sec[3].index(line) + 1], "")
NUCLEUS_G2 = [{"token": t, "count": c, "countText": fmt_int(c)} for t, c in per]
assert [n["token"] for n in NUCLEUS_G2] == [p["token"] for p in PASSES]
for n, p in zip(NUCLEUS_G2, PASSES):
    assert (n["count"] == 1) == (p["pct"] >= 90.0), (n, p)
    if n["count"] == 2:
        assert p["pct"] + p["next"][0]["pct"] >= 89.99, (n, p)
assert NUCLEUS_G2[0]["count"] == TOPP9["count"]
find(3, r"^top-k = 5 at the same passes always keeps 5$")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 too cold, too hot

assert "== 4. too cold, too hot: GPT-2 continues 'The sky looks blue because' for 30 tokens ==" in vd
COLD_HOT = []
for line, m in find_all(4, r"^T = ([\d.]+)( \(greedy\))?(?:, seed (\d+))?: "):
    text, _ = jstr_after(line, line[: line.index(": ") + 1])
    t = m.group(1)
    COLD_HOT.append({"t": float(t), "tText": t, "seed": int(m.group(3)) if m.group(3) else None, "label": line[: line.index(": ")], "text": text})
assert [(c["tText"], c["seed"]) for c in COLD_HOT] == [("0", None), ("0.7", 1), ("0.7", 2), ("0.7", 3), ("1.5", 1), ("1.5", 2), ("1.5", 3)]
# the greedy run (30 tokens) starts the same as §1's 24 greedy passes
assert COLD_HOT[0]["text"].startswith(GREEDY_G2)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 the KV cache on and off (GPT-2)

line, m = find(5, r"^(\d+) greedy tokens after 'The sky looks blue because', with and without the cache, identical: (True|False)")
KV_SAME = {"tokens": int(m.group(1)), "identical": m.group(2) == "True"}
assert KV_SAME == {"tokens": 60, "identical": True}
KV_ROWS = []
for l_ in lines_after(5, r"^\s+\[L, with the cache", 5):
    L, w, wo, r = json.loads(l_.strip(), parse_float=str)
    assert close(float(wo) / float(w), float(r), 0.055 * float(r) + 0.05), (L, w, wo, r)
    KV_ROWS.append({"len": int(L), "lenText": fmt_int(L), "withText": w, "withoutText": wo, "ratioText": r, "with": float(w), "without": float(wo), "withoutShow": comma_text(wo)})
assert [r["len"] for r in KV_ROWS] == [16, 128, 256, 512, 1000]
assert "fastest of 5 tries, milliseconds" in sec[5][1]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 quantization (GPT-2)

line, _ = find(6, r"^fixed text: ")
FIXED_START, _ = jstr_after(line, "starts")
line, m = find(6, r"^parameters: ([\d,]+) · in weight matrices \((\d+)\): ([\d,]+) \(([\d.]+)%\) · biases and norms: ([\d,]+)")
Q_PARAMS, Q_MATS, Q_MAT_PARAMS, Q_MAT_SHARE, Q_REST = inum(m.group(1)), int(m.group(2)), inum(m.group(3)), m.group(4), inum(m.group(5))
assert Q_PARAMS == G2["params"] and Q_MAT_PARAMS + Q_REST == Q_PARAMS
QUANT = []
for l_ in lines_after(6, r"^\[weights, size in MB", 4):
    name, mb, ch, loss, ppl = json.loads(l_.strip(), parse_float=str)
    assert close(math.exp(float(loss)), float(ppl), 0.0006 * float(ppl) + 0.01), (name, loss, ppl)
    QUANT.append({"name": name, "mbText": mb, "mb": float(mb), "changeText": ch, "lossText": loss, "loss": float(loss), "pplText": ppl})
assert [q["name"] for q in QUANT] == ["float32", "bfloat16", "int8, one scale per row", "int4, one scale per 32 weights"]
assert r_half(Q_PARAMS * 4 / 1e6, 1) == QUANT[0]["mbText"] and r_half(Q_PARAMS * 2 / 1e6, 1) == QUANT[1]["mbText"]
assert close(Q_MAT_PARAMS * 0.5 / 1e6 + Q_MAT_PARAMS / 32 * 2 / 1e6 + Q_REST * 4 / 1e6, QUANT[3]["mb"], 0.06)
line, m = find(6, r"largest weight in GPT-2's matrices is ([\d.]+) in size; a typical one \(median size\): ([\d.]+); the largest is (\d+) times")
Q_LARGEST, Q_MEDIAN, Q_TIMES = m.group(1), m.group(2), int(m.group(3))
assert round(float(Q_LARGEST) / float(Q_MEDIAN)) == Q_TIMES

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 base vs post-trained

line, _ = find(7, r"^Qwen3-0\.6B-Base, prompt \"Why is the sky blue")
BASE_PLAIN, _ = jstr_after(line, "as plain text, 40 tokens max:")
line, _ = find(7, r"^Qwen3-0\.6B-Base, the same chat-template prompt")
BASE_TEMPLATE, _ = jstr_after(line, "the same chat-template prompt as the hands-on:")
GEARS = BASE_TEMPLATE.count("⚙")
assert GEARS == 13 and BASE_TEMPLATE == " " + " ".join(["⚙"] * 13) + " �"
assert BASE_PLAIN.endswith("<|endoftext|>")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 the hands-on, step by step (Qwen3-0.6B)

line, m = find(8, r"^Qwen3-0\.6B parameters: ([\d,]+) \(embedding table ([\d,]+), shared with the output layer; the rest ([\d,]+)\)")
QW_PARAMS, QW_EMBED, QW_REST = inum(m.group(1)), inum(m.group(2)), inum(m.group(3))
assert QW_EMBED + QW_REST == QW_PARAMS and QW_EMBED == QW["vocabRows"] * QW["hidden"]
line, m = find(8, r"^its weights: float32 ([\d.]+) GB · bfloat16 ([\d.]+) GB · int8 about ([\d.]+) GB · int4 about ([\d.]+) GB")
WEIGHTS_GB = {"float32": m.group(1), "bfloat16": m.group(2), "int8": m.group(3), "int4": m.group(4)}
for k, b in (("float32", 4), ("bfloat16", 2), ("int8", 1), ("int4", 0.5)):
    assert r_half(QW_PARAMS * b / 1e9, 2) == WEIGHTS_GB[k], (k, WEIGHTS_GB[k])

# the hands-on's own print (output_temperature.txt)
OUT_LINES = out_temp.rstrip("\n").split("\n")
assert len(OUT_LINES) == 8 and OUT_LINES[0] == f"prompt tokens: {PROMPT_N}"
OUT_RUNS = []
for l_ in OUT_LINES[1:]:
    m = re.match(r"^temperature ([\d.]+)( \(greedy\))?(?:, seed (\d+))?: (.*)$", l_)
    OUT_RUNS.append((m.group(1), int(m.group(3)) if m.group(3) else None, ast.literal_eval(m.group(4))))

RUNS = []
for line, m in find_all(8, r"^T = ([\d.]+)( \(greedy\))?(?:, seed (\d+))?: \".*\" \((\d+) tokens, then the stop token\)$"):
    text, _ = jstr_after(line, line[: line.index(": ") + 1])
    toks = jafter(sec[8][sec[8].index(line) + 1], "tokens:")
    assert "".join(toks) == text and len(toks) == int(m.group(4)), line
    t = m.group(1)
    RUNS.append({"t": float(t), "tText": t, "seed": int(m.group(3)) if m.group(3) else None, "label": line[: line.index(": ")], "text": text, "tokens": toks, "count": len(toks)})
assert [(r["tText"], r["seed"]) for r in RUNS] == [("0", None), ("0.7", 1), ("0.7", 2), ("0.7", 3), ("1.5", 1), ("1.5", 2), ("1.5", 3)]
for r, (t, seed, text) in zip(RUNS, OUT_RUNS):
    assert r["text"] == text and r["seed"] == seed and r["t"] == float(t), (r, t, seed)
GREEDY = RUNS[0]
assert RUNS[1]["text"] == GREEDY["text"]

QPASSES = []
for l_ in lines_after(8, r"^the greedy answer pass by pass:", 22):
    p, tok, pct, (rt, rp) = json.loads(l_.strip(), parse_float=str, parse_int=str)
    QPASSES.append({"pass": int(p), "token": tok, "pct": float(pct), "pctText": pct, "runner": bar(rt, rp)})
assert [q["token"] for q in QPASSES] == GREEDY["tokens"] + [TOKENIZER["stopToken"]]
for q in QPASSES:
    assert q["pct"] >= q["runner"]["pct"], q

FIRST = {}
for line, m in find_all(8, r"^first answer token, T = ([\d.]+): top 5 .* · outside the top 20: ([\d.]+)%$"):
    FIRST[m.group(1)] = {"top5": [bar(t, p) for t, p in jtexts(line, "top 5")], "outside20Text": m.group(2)}
assert sorted(FIRST) == ["0.7", "1.0", "1.5"]
assert FIRST["1.0"]["top5"][0]["token"] == QPASSES[0]["token"] and FIRST["1.0"]["top5"][0]["pctText"] == QPASSES[0]["pctText"]
assert FIRST["1.0"]["top5"][1]["token"] == QPASSES[0]["runner"]["token"] and FIRST["1.0"]["top5"][1]["pctText"] == QPASSES[0]["runner"]["pctText"]

OUTSIDE20 = {}
for line, m in find_all(8, r"^\s+T = ([\d.]+): per pass % \[.*\] · expected over (\d+) passes: ([\d.]+)$"):
    per = jtexts(line, "per pass %")
    assert len(per) == int(m.group(2)) == 22
    assert close(sum(float(x) for x in per) / 100, float(m.group(3)), 0.0006), (m.group(1), sum(float(x) for x in per) / 100)
    mx = max(range(22), key=lambda i: float(per[i]))
    OUTSIDE20[m.group(1)] = {"perPassTexts": per, "expectedText": m.group(3), "maxIndex": mx}
assert OUTSIDE20["1.5"]["perPassTexts"][0] == FIRST["1.5"]["outside20Text"] == "0.683"
assert OUTSIDE20["0.7"]["perPassTexts"][0] == FIRST["0.7"]["outside20Text"] + "" or float(OUTSIDE20["0.7"]["perPassTexts"][0]) == float(FIRST["0.7"]["outside20Text"])
assert OUTSIDE20["1.5"]["maxIndex"] == 19 and QPASSES[19]["token"] == " atmosphere"

line, _ = find(8, r"^top-p = 0\.9 at each pass of the greedy answer keeps: ")
NUCLEUS_Q = jafter(line, "keeps:")
assert len(NUCLEUS_Q) == 22
for n, q in zip(NUCLEUS_Q, QPASSES):
    assert (n == 1) == (q["pct"] >= 90.0), (n, q)
    if n == 2:
        assert q["pct"] + q["runner"]["pct"] >= 89.99, (n, q)

line, m = find(8, r"^a longer, open-ended request: '([^']+)' \(first (\d+) tokens of the answer\)")
STORY_PROMPT, STORY_N = m.group(1), int(m.group(2))
STORY = []
for l_ in lines_after(8, r"^a longer, open-ended request", 3):
    mm = re.match(r"^\s+(T = ([\d.]+)( \(greedy\))?(?:, seed (\d+))?): ", l_)
    text, _ = jstr_after(l_, mm.group(1) + ":")
    STORY.append({"label": mm.group(1), "tText": mm.group(2), "seed": int(mm.group(4)) if mm.group(4) else None, "text": text})
assert [(s["tText"], s["seed"]) for s in STORY] == [("0", None), ("0.7", 1), ("1.5", 1)]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 the context window

line, m = find(9, r"^Qwen3-0\.6B: 'Context Length: ([\d,]+)' \(model card\); GPT-2: ([\d,]+) positions")
assert inum(m.group(1)) == CONTEXT and inum(m.group(2)) == G2["context"]
line, m = find(9, r"^the hands-on: (\d+) input tokens \+ (\d+) answer tokens \+ (\d+) stop token = (\d+) of ([\d,]+)")
H_IN, H_ANS, H_STOP, H_TOT = (int(m.group(i)) for i in range(1, 5))
assert H_IN == PROMPT_N and H_ANS == GREEDY["count"] and H_STOP == 1 and H_IN + H_ANS + H_STOP == H_TOT and inum(m.group(5)) == CONTEXT
line, m = find(9, r"^turn 2 \(made-up follow-up \"([^\"]+)\"\): the app sends the whole chat again: (\d+) input tokens; greedy answer ")
FOLLOW_UP, T2_IN = m.group(1), int(m.group(2))
T2_ANSWER, j = jstr_after(line, "greedy answer")
T2_OUT = int(re.search(r"\((\d+) tokens with the stop token\)", line[j:]).group(1))
line, m = find(9, r"input tokens per turn: turn 1 (\d+), turn 2 (\d+); output tokens: turn 1 (\d+), turn 2 (\d+); input tokens across both turns: (\d+)")
PER_TURN_IN = [int(m.group(1)), int(m.group(2))]
PER_TURN_OUT = [int(m.group(3)), int(m.group(4))]
IN_TOTAL = int(m.group(5))
assert PER_TURN_IN == [H_IN, T2_IN] and PER_TURN_OUT == [H_ANS + H_STOP, T2_OUT] and IN_TOTAL == sum(PER_TURN_IN)
assert T2_IN > H_TOT  # turn 2 resends question 1 + answer 1 (+ the new question)
SCRIPTS_ROWS = []
for l_ in lines_after(9, r"^this series' scripts so far, in Qwen3 tokens", 13):
    ep, nar, nar_tot, fil, fil_tot, g2 = json.loads(l_.strip())
    SCRIPTS_ROWS.append({"ep": ep, "narration": nar, "narrationTotal": nar_tot, "file": fil, "fileTotal": fil_tot, "gpt2": g2, "fileText": fmt_int(fil), "fileTotalText": fmt_int(fil_tot)})
assert [r["ep"] for r in SCRIPTS_ROWS] == [f"AI{i:02d}" for i in range(1, 14)]
run_n = run_f = 0
for r in SCRIPTS_ROWS:
    run_n += r["narration"]
    run_f += r["file"]
    assert r["narrationTotal"] == run_n and r["fileTotal"] == run_f, r
line, m = find(9, r"^all 13 narrations: ([\d,]+) tokens, which fits ([\d,]+) and leaves ([\d,]+) for the answer · GPT-2's 1,024 is smaller than any one episode's narration")
NAR_ALL, LEFT = inum(m.group(1)), inum(m.group(3))
assert NAR_ALL == run_n and LEFT == CONTEXT - NAR_ALL and all(r["narration"] > G2["context"] for r in SCRIPTS_ROWS)
line, m = find(9, r"^all 13 whole script files: ([\d,]+) tokens \(([\d.]+) windows\); the running total passes ([\d,]+) at (AI\d+)")
FILES_ALL, WINDOWS, PASSES_AT = inum(m.group(1)), m.group(2), m.group(4)
assert FILES_ALL == run_f and r_half(FILES_ALL / CONTEXT, 1) == WINDOWS
first_over = next(r for r in SCRIPTS_ROWS if r["fileTotal"] > CONTEXT)
assert first_over["ep"] == PASSES_AT
line, m = find(9, r"^if an app keeps only the newest whole script files that fit ([\d,]+) tokens: ")
KEPT = jafter(line, "tokens:")
KEPT_TOKENS = inum(re.search(r"\] \(([\d,]+) tokens\)", line).group(1))
DROPPED = jafter(line, "dropped from the front:")
# drop from the front until the newest files fit
win = []
for r in SCRIPTS_ROWS:
    win.append(r)
    while sum(x["file"] for x in win) > CONTEXT:
        win.pop(0)
assert [x["ep"] for x in win] == KEPT and sum(x["file"] for x in win) == KEPT_TOKENS
assert DROPPED == [r["ep"] for r in SCRIPTS_ROWS if r["ep"] not in KEPT]
# the drop sequence, file by file (for ContextBar's overflow): after each file arrives, which files are in the window
WINDOW_STEPS = []
win = []
for r in SCRIPTS_ROWS:
    win.append(r["ep"])
    while sum(x["file"] for x in SCRIPTS_ROWS if x["ep"] in win) > CONTEXT:
        win.pop(0)
    WINDOW_STEPS.append(list(win))

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 prefill vs decode, timed

line, m = find(10, r"^prompts: the first n tokens of AI01-AI02's narration \(pool ([\d,]+) tokens\)")
POOL = inum(m.group(1))
assert POOL == SCRIPTS_ROWS[1]["narrationTotal"]
PHASE_ROWS = []
for l_ in lines_after(10, r"^\[prompt tokens, prefill seconds", 5):
    n, pf, pt, dm, dt, (mp, md) = json.loads(l_.strip(), parse_float=str, parse_int=str)
    assert abs(int(n) / float(pf) - int(pt)) <= 1.0, (n, pf, pt)
    assert close(1000 / float(dm), float(dt), 0.051), (dm, dt)
    PHASE_ROWS.append({"n": int(n), "nText": fmt_int(int(n)), "prefillText": pf, "prefill": float(pf), "prefillTpsText": pt, "decodeMsText": dm, "decodeMs": float(dm), "decodeTpsText": dt, "medianPrefillText": mp, "medianDecodeMsText": md})
assert [r["n"] for r in PHASE_ROWS] == [16, 64, 256, 1024, 2048]
line, m = find(10, r"^each decode pass reads all ([\d.]+) GB of float32 weights to make one token: at ([\d.]+) ms per token that is (\d+) GB of weights read per second \(arithmetic\)")
READ_GB, READ_MS, READ_RATE = m.group(1), m.group(2), m.group(3)
assert READ_GB == WEIGHTS_GB["float32"] and READ_MS == PHASE_ROWS[0]["decodeMsText"] and round(float(READ_GB) / (float(READ_MS) / 1000)) == int(READ_RATE)
assert "fastest of 3" in sec[10][1] and "fastest of 16" in sec[10][1]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §11 the KV cache's size

line, m = find(11, r"^after reading the hands-on's (\d+)-token prompt: (\d+) layers; each layer keeps keys (\[[\d, ]+\]) and values (\[[\d, ]+\]) .*, (torch\.\w+)$")
KV_PROMPT, KV_LAYERS = int(m.group(1)), int(m.group(2))
KV_SHAPE = json.loads(m.group(3))
assert json.loads(m.group(4)) == KV_SHAPE == [1, QW["kvHeads"], PROMPT_N, QW["headDim"]] and KV_PROMPT == PROMPT_N and KV_LAYERS == QW["layers"]
KV_DTYPE = m.group(5)
line, m = find(11, r"^measured: ([\d,]+) bytes · formula 2 x (\d+) layers x (\d+) KV heads x (\d+) x (\d+) bytes x (\d+) tokens = ([\d,]+) · equal: (True|False)")
MEASURED = inum(m.group(1))
assert MEASURED == inum(m.group(7)) == 2 * QW["layers"] * QW["kvHeads"] * QW["headDim"] * 4 * PROMPT_N and m.group(8) == "True"
line, m = find(11, r"^per token: float32 ([\d,]+) bytes · bfloat16 ([\d,]+) bytes \((\d+) KiB\)")
PT_F32, PT_BF16, KIB = inum(m.group(1)), inum(m.group(2)), int(m.group(3))
assert PT_F32 == 2 * QW["layers"] * QW["kvHeads"] * QW["headDim"] * 4 and PT_BF16 == PT_F32 // 2 and KIB * 1024 == PT_BF16
line, m = find(11, r"^a full ([\d,]+)-token window, bfloat16: ([\d,]+) bytes = ([\d.]+) GB \(([\d.]+) GiB\) · the model's own weights in bfloat16: ([\d.]+) GB")
FULL_BYTES = inum(m.group(2))
FULL_GB, FULL_GIB, W_BF16 = m.group(3), m.group(4), m.group(5)
assert inum(m.group(1)) == CONTEXT and FULL_BYTES == PT_BF16 * CONTEXT and r_half(FULL_BYTES / 1e9, 2) == FULL_GB and r_half(FULL_BYTES / 2**30, 2) == FULL_GIB
assert W_BF16 == WEIGHTS_GB["bfloat16"]
line, m = find(11, r"^without grouped-query attention \((\d+) KV heads, one per query head\): ([\d,]+) bytes per token, ([\d.]+) GB for the full window")
NOGQA_HEADS, NOGQA_PT, NOGQA_GB = int(m.group(1)), inum(m.group(2)), m.group(3)
assert NOGQA_HEADS == QW["qHeads"] and NOGQA_PT == 2 * QW["layers"] * NOGQA_HEADS * QW["headDim"] * 2 and r_half(NOGQA_PT * CONTEXT / 1e9, 2) == NOGQA_GB
line, m = find(11, r"^GPT-2, float32: ([\d,]+) bytes per token; its full ([\d,]+)-token window: ([\d.]+) MB; its weights: ([\d.]+) MB")
G2_PT, G2_WIN_MB, G2_W_MB = inum(m.group(1)), m.group(3), m.group(4)
assert G2_PT == 2 * G2["layers"] * G2["heads"] * G2["headDim"] * 4 and r_half(G2_PT * G2["context"] / 1e6, 1) == G2_WIN_MB and G2_W_MB == QUANT[0]["mbText"]
line, _ = find(11, r"^growth with the conversation")
GROWTH = []
for t, mb in jtexts(line, "[tokens, MB]:"):
    assert r_half(PT_BF16 * int(t) / 1e6, 1) == mb, (t, mb)
    GROWTH.append({"tokens": int(t), "tokensText": fmt_int(int(t)), "mbText": mb, "mbShow": comma_text(mb), "mb": float(mb)})
assert GROWTH[-1]["tokens"] == CONTEXT and r_half(GROWTH[-1]["mb"] / 1000, 2) == FULL_GB

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §12 lost in the middle

line, m = find(12, r"^filler: (\d+) paragraphs of AI02-AI13's narration \((\d+)-(\d+) words each, picked with default_rng\(0\) from (\d+)\); one made-up fact inserted; (\d+) facts x (\d+) positions")
N_PARAS, POOL_P, N_FACTS, N_POS = int(m.group(1)), int(m.group(4)), int(m.group(5)), int(m.group(6))
WORDS = [int(m.group(2)), int(m.group(3))]
assert N_PARAS == 20 and N_FACTS == 4 and N_POS == 3
py_needles = re.search(r"needles = \[  # made-up facts and questions\n((?:    \(.*\),\n){4})\]", vd_py)
FACTS = [ast.literal_eval(l_.strip().rstrip(",")) for l_ in py_needles.group(1).strip("\n").split("\n")]
NEEDLE_RUNS = []
for line, m in find_all(12, r"^\s+(start|middle|end) \(([^)]+)\), ([\d,]+) tokens, Q \"([^\"]+)\": \"([^\"]+)\" -> (found|missed)$"):
    NEEDLE_RUNS.append({"pos": m.group(1), "posLabel": f"{m.group(1)} ({m.group(2)})", "tokens": inum(m.group(3)), "tokensText": m.group(3), "question": m.group(4), "answer": m.group(5), "found": m.group(6) == "found"})
assert len(NEEDLE_RUNS) == 12
for i, r in enumerate(NEEDLE_RUNS):
    fact, q, key = FACTS[i % 4]
    assert r["question"] == q and key.lower() in r["answer"].lower() and r["found"], r
    r["fact"] = fact
line, _ = find(12, r"^hits per position: ")
HITS = jafter(line, "hits per position:")
HITS_BY_POS = {k.split(" ")[0]: v for k, v in HITS.items()}
for pos in ("start", "middle", "end"):
    n = sum(1 for r in NEEDLE_RUNS if r["pos"] == pos and r["found"])
    assert HITS_BY_POS[pos] == f"{n} of 4" == "4 of 4"
NEEDLE_TOKENS = sorted({r["tokens"] for r in NEEDLE_RUNS})

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §13 why temperature 0 can still change

line, m = find(13, r"batch of (\d+) \(same tokens, same positions; the batch padded to (\d+) tokens\): largest difference among its ([\d,]+) first-step scores: ([\d.e-]+); scores bit-for-bit identical: (True|False); top token's probability ([\d.]+)% vs ([\d.]+)%; same top token: (True|False)")
BATCH = {"batch": int(m.group(1)), "paddedTo": int(m.group(2)), "scores": inum(m.group(3)), "scoresText": m.group(3), "diffText": m.group(4), "identical": m.group(5) == "True", "topAloneText": m.group(6), "topBatchText": m.group(7), "sameTop": m.group(8) == "True"}
assert BATCH["scores"] == QW["vocabRows"] and not BATCH["identical"] and BATCH["sameTop"]
assert r_half(float(BATCH["topAloneText"]), 2) == QPASSES[0]["pctText"]
for pat in (r"^greedy answer alone: ", r"^greedy answer in batch: ", r"^greedy answer, weights and math in bfloat16 instead of float32: "):
    line, _ = find(13, pat)
    t, _ = jstr_after(line, line[: line.index(": ") + 1])
    assert t == GREEDY["text"], pat
line, m = find(13, r"identical to the float32 greedy answer: (True|False); the first (\d+) tokens match")
assert m.group(1) == "True" and int(m.group(2)) == GREEDY["count"]
BATCH["sameAnswer"] = True
BATCH["bf16SameAnswer"] = True

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: temperature.py and its output

SRC_LINES = hands_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 39 and SRC_LINES[0].startswith("# AI18 hands-on")
CODE_LINES = [l_ for i, l_ in enumerate(SRC_LINES) if i >= 3 and l_.strip()]


def cl(pattern, n=1):
    idx = [i for i, l_ in enumerate(CODE_LINES) if re.search(pattern, l_)]
    assert len(idx) == n, (pattern, idx)
    return idx[0] if n == 1 else idx


CLINES = {
    "imports": [cl(r"^import torch$"), cl(r"^from transformers import")],
    "load": cl(r"from_pretrained\(", 2),
    "chat": cl(r"^chat = "),
    "template": cl(r"apply_chat_template\(.*enable_thinking=False\)"),
    "prompt": cl(r"^prompt = tok\(text"),
    "printPrompt": cl(r'^print\("prompt tokens:"'),
    "def": cl(r"^def answer\("),
    "seed": cl(r"torch\.manual_seed\(seed\)"),
    "init": cl(r"ids, cache, new = prompt, None, \[\]"),
    "loop": cl(r"^    for _ in range\(max_new_tokens\):"),
    "model": cl(r"out = model\(ids, past_key_values=cache, use_cache=True\)"),
    "scores": cl(r"scores, cache = out\.logits\[0, -1\], out\.past_key_values"),
    "greedyIf": cl(r"if temperature == 0:"),
    "argmax": cl(r"next_id = scores\.argmax\(\)"),
    "softmax": cl(r"probs = torch\.softmax\(scores / temperature, dim=-1\)"),
    "multinomial": cl(r"next_id = torch\.multinomial\(probs, 1\)\[0\]"),
    "stop": cl(r"if next_id == tok\.eos_token_id:"),
    "append": cl(r"new\.append\(next_id\.item\(\)\)"),
    "feed": cl(r"ids = next_id\.view\(1, 1\)"),
    "decode": cl(r"return tok\.decode\(new\)"),
    "prints": [cl(r'^print\("temperature 0 \(greedy\):"'), len(CODE_LINES) - 1],
}
CLINES["loopBody"] = [CLINES["loop"], CLINES["feed"]]
CLINES["cache"] = [CLINES["model"], CLINES["feed"]]
assert "past_key_values=cache" in CODE_LINES[CLINES["model"]] and "the cache remembers the rest" in CODE_LINES[CLINES["feed"]]
OUTLINES = {"header": 0, "greedy": 1, "t07": [2, 4], "t15": [5, 7]}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# objects for the TS file

MODELS = {
    "qwen": {
        "name": "Qwen3-0.6B",
        **QW,
        "vocabRowsText": fmt_int(QW["vocabRows"]),
        "maxPositionsText": fmt_int(QW["maxPositions"]),
        "context": CONTEXT,
        "contextText": fmt_int(CONTEXT),
        "cardQuotes": CARD_QUOTES,
        "params": QW_PARAMS,
        "paramsText": fmt_int(QW_PARAMS),
        "embedParams": QW_EMBED,
        "embedParamsText": fmt_int(QW_EMBED),
        "restParams": QW_REST,
        "restParamsText": fmt_int(QW_REST),
        "weightsGb": WEIGHTS_GB,
    },
    "qwenBase": {"name": "Qwen3-0.6B-Base", **QB, "maxPositionsText": fmt_int(QB["maxPositions"])},
    "gpt2": {"name": "GPT-2 small", **G2, "vocabText": fmt_int(G2["vocab"]), "contextText": fmt_int(G2["context"]), "paramsText": fmt_int(G2["params"])},
    "tokenizer": {**TOKENIZER, "sizeText": fmt_int(TOKENIZER["size"])},
    "versions": VERSIONS,
}
PROMPT = {"question": QUESTION, "text": PROMPT_TEXT, "tokens": PROMPT_TOKENS, "ids": PROMPT_IDS, "count": PROMPT_N, "thinkSpan": [PROMPT_TOKENS.index("<think>"), PROMPT_TOKENS.index("</think>")], "special": SPECIAL}
SAMPLING = {"genConfig": {"temperature": GEN_CONFIG["temperature"], "topK": GEN_CONFIG["top_k"], "topP": GEN_CONFIG["top_p"], "doSample": GEN_CONFIG["do_sample"]}, "cardNonThinking": CARD_NON_THINKING, "cardThinking": CARD_THINKING, "cardQuotes": CARD_SAMPLING}
LOOP = {"prompt": LOOP_PROMPT, "tokens": LOOP_TOKENS, "ids": LOOP_IDS, "top10": TOP10_T1, "restText": REST_T1, "restCount": G2["vocab"] - 10, "restCountText": fmt_int(G2["vocab"] - 10), "greedyText": GREEDY_G2, "passes": PASSES}
SOFTMAX_EX = {"labels": SM_LABELS, "scoreTexts": SM_SCORES, "byT": {k.split("= ")[1]: v for k, v in SM_BY_T.items()}}
TEMP = {"top5Scores": TOP5_SCORES, "gapText": GAP, "byT": {("1" if k == "1.0" else k): v for k, v in TEMP_STATES.items()}}
TOP_K = {"k": 5, "kept": TOPK_KEPT, "keptSumText": TOPK_SUM}
TOP_P = {"p09": TOPP9, "p05": TOPP5, "perPass": NUCLEUS_G2}
KV_TIMING = {"sameTokens": KV_SAME["tokens"], "identical": KV_SAME["identical"], "rows": KV_ROWS}
QUANT_OBJ = {"params": Q_PARAMS, "paramsText": fmt_int(Q_PARAMS), "matrices": Q_MATS, "matrixParamsText": fmt_int(Q_MAT_PARAMS), "matrixShareText": Q_MAT_SHARE, "restText": fmt_int(Q_REST), "fixedStart": FIXED_START, "rows": QUANT, "largestText": Q_LARGEST, "medianText": Q_MEDIAN, "largestTimes": Q_TIMES}
BASE = {"plain": BASE_PLAIN, "template": BASE_TEMPLATE, "gears": GEARS}
HANDS = {
    "runs": RUNS,
    "greedyPasses": QPASSES,
    "firstToken": {("1" if k == "1.0" else k): v for k, v in FIRST.items()},
    "outside20": OUTSIDE20,
    "nucleus": NUCLEUS_Q,
    "story": {"prompt": STORY_PROMPT, "tokens": STORY_N, "runs": STORY},
}
CONTEXT_OBJ = {
    "qwen": CONTEXT,
    "qwenText": fmt_int(CONTEXT),
    "gpt2": G2["context"],
    "gpt2Text": fmt_int(G2["context"]),
    "handsOn": {"input": H_IN, "answer": H_ANS, "stop": H_STOP, "total": H_TOT},
    "turn2": {"followUp": FOLLOW_UP, "input": T2_IN, "answer": T2_ANSWER, "output": T2_OUT},
    "perTurnIn": PER_TURN_IN,
    "perTurnOut": PER_TURN_OUT,
    "inputTotal": IN_TOTAL,
    "scripts": SCRIPTS_ROWS,
    "narrationAll": NAR_ALL,
    "narrationAllText": fmt_int(NAR_ALL),
    "leftover": LEFT,
    "leftoverText": fmt_int(LEFT),
    "filesAll": FILES_ALL,
    "filesAllText": fmt_int(FILES_ALL),
    "windowsText": WINDOWS,
    "passesAt": PASSES_AT,
    "passesAtTotalText": first_over["fileTotalText"],
    "kept": KEPT,
    "keptTokens": KEPT_TOKENS,
    "keptTokensText": fmt_int(KEPT_TOKENS),
    "dropped": DROPPED,
    "windowSteps": WINDOW_STEPS,
}
PHASES = {"pool": POOL, "rows": PHASE_ROWS, "readGbText": READ_GB, "readMsText": READ_MS, "readRateText": READ_RATE}
KV_SIZE = {
    "prompt": KV_PROMPT,
    "layers": KV_LAYERS,
    "shape": KV_SHAPE,
    "shapeText": json.dumps(KV_SHAPE).replace(",", ", ").replace(",  ", ", "),
    "dtype": KV_DTYPE,
    "measured": MEASURED,
    "measuredText": fmt_int(MEASURED),
    "perTokenF32": PT_F32,
    "perTokenF32Text": fmt_int(PT_F32),
    "perTokenBf16": PT_BF16,
    "perTokenBf16Text": fmt_int(PT_BF16),
    "kibText": str(KIB),
    "fullBytesText": fmt_int(FULL_BYTES),
    "fullGbText": FULL_GB,
    "fullGibText": FULL_GIB,
    "weightsBf16GbText": W_BF16,
    "noGqaKvHeads": NOGQA_HEADS,
    "noGqaPerTokenText": fmt_int(NOGQA_PT),
    "noGqaGbText": NOGQA_GB,
    "gpt2PerTokenText": fmt_int(G2_PT),
    "gpt2WindowMbText": G2_WIN_MB,
    "gpt2WeightsMbText": G2_W_MB,
    "growth": GROWTH,
}
KV_SIZE["shapeText"] = "[" + ", ".join(str(x) for x in KV_SHAPE) + "]"
NEEDLE = {"paragraphs": N_PARAS, "pool": POOL_P, "words": WORDS, "facts": [{"fact": f, "question": q, "key": k} for f, q, k in FACTS], "runs": NEEDLE_RUNS, "hits": HITS_BY_POS, "tokensRange": [NEEDLE_TOKENS[0], NEEDLE_TOKENS[-1]], "tokensShow": "1,320"}
assert NEEDLE_TOKENS[0] <= 1320 <= NEEDLE_TOKENS[-1]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the scripts' quotes against the data


def mins(s):
    return re.sub(r"(^|[\s(\[,:=·])-(?=\d)", "\\1−", s).replace("e-0", "e−0")


T1, T05, T15 = TEMP["byT"]["1"], TEMP["byT"]["0.5"], TEMP["byT"]["1.5"]
G = GREEDY["text"]
q = lambda s: "`" + s + "`"  # noqa: E731
QUOTES_LONG = [
    q(QUESTION),
    G,
    RUNS[2]["text"],
    RUNS[3]["text"],
    q(COLD_HOT[5]["text"].strip()[: len("people surf there down between angry increase holovi posts else People EncShell pervasive uses javascript CVE")] + " …"),
    q(LOOP_PROMPT),
    " ".join(q(dotted(t)) for t in LOOP_TOKENS),
    " · ".join(q(f"{k['token'].strip()} {k['beforeText']}%") for k in TOPK_KEPT),
    f"{q(dotted(PASSES[0]['token']))} ({PASSES[0]['pctText']}%) → {q(dotted(PASSES[1]['token']))} ({PASSES[1]['pctText']}%) → {q(dotted(PASSES[2]['token']))} ({PASSES[2]['pctText']}%) → {q(dotted(PASSES[3]['token']))} ({PASSES[3]['pctText']}%) → {q(dotted(PASSES[4]['token']))} → {q(dotted(PASSES[5]['token']))}",
    " ".join(q(dotted(t)) for t in PROMPT_TOKENS),
    q(f"{PROMPT_N} tokens"),
    f"amber `<|im_end|>` chip with its bar `{QPASSES[21]['pctText']}%`",
    q(" ".join(["⚙"] * GEARS)),
    q(" · ".join(f"{l} {s}" for l, s in zip(SM_LABELS, SM_SCORES))) + " → " + q(" · ".join(f"{p}%" for p in SOFTMAX_EX["byT"]["1.0"])),
    q(" · ".join(f"{p}%" for p in SOFTMAX_EX["byT"]["0.5"])),
    q(" · ".join(f"{p}%" for p in SOFTMAX_EX["byT"]["2.0"])),
    " · ".join(q(mins(f"{s['token'].strip()} {s['scoreText']}")) for s in TOP5_SCORES),
    q(f"gap {GAP}"),
    f"{q('T = 1')}: " + " · ".join(q(f"{b['token'].strip()} {b['pctText']}%") for b in T1["top10"][:3]) + f" · ratio {q(T1['ratioText'])} · outside the top 10 {q(T1['outside10Text'] + '%')}",
    f"{q('T = 0.5')}: " + " · ".join(q(f"{b['token'].strip()} {b['pctText']}%") for b in T05["top10"][:3]) + f" · ratio {q(T05['ratioText'])} · outside {q(T05['outside10Text'] + '%')}",
    f"{q('T = 1.5')}: " + " · ".join(q(f"{b['token'].strip()} {b['pctText']}%") for b in T15["top10"][:3]) + f" · ratio {q(T15['ratioText'])} · outside {q(T15['outside10Text'] + '%')}",
    q(COLD_HOT[0]["text"].strip().replace("\n\n", " ↵↵ ")),
    q(COLD_HOT[4]["text"].strip()[: len("up yet 32 holes have 2 UNDER 40 granite proofs Inside Science Track AUT TRA MISCELLANEOUS BIG")] + " …"),
    q(f"first word \"{QPASSES[0]['token']}\": {FIRST['1.0']['top5'][0]['pctText']}% at T = 1 · {FIRST['1.5']['top5'][0]['pctText']}% at T = 1.5"),
    f"`{OUTSIDE20['1.5']['perPassTexts'][0]}% … {OUTSIDE20['1.5']['perPassTexts'][19]}%` (pass 20, `{dotted(QPASSES[19]['token'])}`)",
    q(f"expected rolls outside the top 20 in one answer: T 0.7: {OUTSIDE20['0.7']['expectedText']} · T 1.5: {OUTSIDE20['1.5']['expectedText']}"),
    q(f"{STORY_PROMPT} · T = 1.5 · seed 1"),
    " · ".join(q(f"{k['token'].strip()} {k['beforeText']} → {k['afterText']}%") for k in TOPK_KEPT),
    q(f"top-p 0.9 keeps {TOPP9['count']} tokens") + f" (last one kept: {q(dotted(TOPP9['last']) + ' ' + TOPP9['lastPctText'] + '%')})",
    " · ".join(q(f"{n['token'].strip()} {n['countText']}") for n in NUCLEUS_G2[:4]) + " · … · " + q(f"{NUCLEUS_G2[7]['token'].strip()} {NUCLEUS_G2[7]['countText']}") + " · … · " + " · ".join(q(f"{n['token'].strip()} {n['countText']}") for n in NUCLEUS_G2[21:23]),
    q(f"Qwen model card · without thinking: temperature {CARD_NON_THINKING['temperature']} · top-p {CARD_NON_THINKING['topP']} · top-k {CARD_NON_THINKING['topK']}"),
    q(f"its generation_config.json: temperature {GEN_CONFIG['temperature']} · top-k {GEN_CONFIG['top_k']} · top-p {GEN_CONFIG['top_p']}"),
    q(" ".join(str(n) for n in NUCLEUS_Q)),
    q(f"Qwen3-0.6B · {fmt_int(CONTEXT)} tokens"),
    f"{q(f'template + question: {H_IN}')} (cyan) · {q(f'answer: {H_ANS} + stop {H_STOP}')} (amber) · {q(f'{H_TOT} of {fmt_int(CONTEXT)}')}",
    q(f"GPT-2 · {fmt_int(G2['context'])}"),
    f'"{FOLLOW_UP}"',
    q(f"{T2_IN} input tokens"),
    q(f"{T2_OUT} output tokens"),
    q(f"input tokens across 2 turns: {H_IN} + {T2_IN} = {IN_TOTAL}"),
    q(f"pass 1: all {PROMPT_N} tokens at once"),
    q(" · ".join(r["nText"] for r in PHASE_ROWS)),
    q(" · ".join(r["prefillText"] for r in PHASE_ROWS)),
    q(" · ".join(r["prefillTpsText"] for r in PHASE_ROWS)),
    q(" · ".join(r["decodeMsText"] for r in PHASE_ROWS)),
    q(" · ".join(r["decodeTpsText"] for r in PHASE_ROWS)),
    q(f"Qwen3-0.6B · float32 · {WEIGHTS_GB['float32']} GB"),
    q(f"read per new token: {READ_GB} GB") + " → " + q(f"at {READ_MS} ms per token: {READ_RATE} GB of weights read per second"),
    q(" · ".join(r["lenText"] for r in KV_ROWS)),
    q(" · ".join(r["withoutShow"] for r in KV_ROWS)),
    q(" · ".join(r["withText"] for r in KV_ROWS)),
    q(" · ".join(r["ratioText"] + "×" for r in KV_ROWS)),
    q(f"same {KV_SAME['tokens']} tokens with and without the cache"),
    q(f"2 (keys, values) × {QW['layers']} layers × {QW['kvHeads']} KV heads × {QW['headDim']} numbers × 2 bytes = {fmt_int(PT_BF16)} bytes per token"),
    q(f"≈ {KIB} KiB"),
    q(f"after our {PROMPT_N}-token prompt, float32: keys {KV_SIZE['shapeText']} and values {KV_SIZE['shapeText']} in each of {KV_LAYERS} layers · measured {fmt_int(MEASURED)} bytes = formula"),
    q(f"{GROWTH[1]['tokensText']} tokens: {GROWTH[1]['mbShow']} MB") + " · " + q(f"{GROWTH[3]['tokensText']}: {GROWTH[3]['mbShow']} MB") + " · " + q(f"{GROWTH[5]['tokensText']}: {GROWTH[5]['mbShow']} MB") + f" ({q(FULL_GB + ' GB')})",
    q(f"the model's weights (bfloat16): {W_BF16} GB"),
    q(f"without it ({NOGQA_HEADS} KV heads): {NOGQA_GB} GB"),
    q(f"float32 · {QUANT[0]['mbText']} MB · loss {QUANT[0]['lossText']}"),
    q(f"bfloat16 · {QUANT[1]['mbText']} MB · loss {QUANT[1]['lossText']}"),
    q(f"int8, one scale per row · {QUANT[2]['mbText']} MB · loss {QUANT[2]['lossText']}"),
    q(f"int4, one scale per 32 weights · {QUANT[3]['mbText']} MB · loss {QUANT[3]['lossText']}"),
    " · ".join(q(r["changeText"]) for r in QUANT[1:]),
    q(f"float32 {WEIGHTS_GB['float32']} GB · bfloat16 {WEIGHTS_GB['bfloat16']} GB · int8 ≈ {WEIGHTS_GB['int8']} GB · int4 ≈ {WEIGHTS_GB['int4']} GB"),
    q(FACTS[1][0]),
    q(FACTS[1][1]),
    q(NEEDLE_RUNS[1]["answer"]),
    q(f"start {HITS_BY_POS['start']}") + " · " + q(f"middle {HITS_BY_POS['middle']}") + " · " + q(f"end {HITS_BY_POS['end']}"),
    q(f"about {NEEDLE['tokensShow']} tokens"),
    q(f"one labeled fact · {NEEDLE['tokensShow']} tokens: easy"),
    q(f"AI01 {SCRIPTS_ROWS[0]['fileText']}") + " · " + q(f"AI02 {SCRIPTS_ROWS[1]['fileText']}"),
    f"{q(PASSES_AT)} ({q(first_over['fileTotalText'])})",
    f"only {q(KEPT[0])} and {q(KEPT[1])} remain ({q(fmt_int(KEPT_TOKENS) + ' tokens')})",
    q(f"dropped from the front: {DROPPED[0]}–{DROPPED[-1]}"),
    *[("> " + l_) for l_ in OUT_LINES],
    q(f"{dotted(QPASSES[2]['token'])} {QPASSES[2]['pctText']}%") + " vs " + q(f"{dotted(QPASSES[2]['runner']['token'])} {QPASSES[2]['runner']['pctText']}%"),
    q(mins(f"alone vs in a batch of {BATCH['batch']}: scores changed by up to {BATCH['diffText']} · top token {BATCH['topAloneText']}% vs {BATCH['topBatchText']}% · same answer")),
]
QUOTES_SHORT = [
    " ".join(q(dotted(t)) for t in LOOP_TOKENS),
    " · ".join(q(f"{k['token'].strip()} {k['beforeText']}%") for k in TOPK_KEPT),
    " · ".join(q(mins(s["scoreText"])) for s in TOP5_SCORES),
    " · ".join(q(f"{b['token'].strip()} {b['pctText']}%") for b in T05["top10"][:3]),
    " · ".join(q(f"{b['token'].strip()} {b['pctText']}%") for b in T15["top10"][:3]),
    q(f"everything outside the top 10: {T15['outside10Text']}%"),
    q(COLD_HOT[0]["text"].strip().replace("\n\n", " / ")[: len("of the sun. / The sky is blue because of the sun. / The sky is blue because of the sun.")]),
    q(COLD_HOT[5]["text"].strip()[: len("people surf there down between angry increase holovi posts else People EncShell pervasive uses javascript CVE")]),
    q(f"top-p 0.9 keeps {TOPP9['count']} tokens here"),
    f"`{dotted(PASSES[22]['token'])}` at `{PASSES[22]['pctText']}%`",
    q(f"top-p 0.9 keeps {NUCLEUS_G2[22]['count']} token"),
]


def loose(s):
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("\\n", " ")).strip()


# the story quote: the printed text has curly apostrophes (’) and line breaks; the script writes ' and runs the lines together
STORY15 = STORY[2]["text"]
QUOTES_LOOSE = [
    "**The Lighthouse Keeper's Tale** In a fog-hidden Isle of Gardner beyond the ocean's waves, Lord Cromhryn hid there between crofts and\"wild earth with discretion once whispered sacred by sailors.",
]
assert loose(QUOTES_LOOSE[0]) in loose(STORY15)
assert "there lived a lighthouse keeper named Elias." in STORY[1]["text"]
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
    missing = [x for x in QUOTES_LONG if x not in long_md] + [x for x in QUOTES_SHORT if x not in short_md]
    missing += [x for x in QUOTES_LOOSE if x not in long_md]
    for x in missing:
        print("MISSING in script:", x)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG) + len(QUOTES_LOOSE)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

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


emit("// Real outputs used on screen in AI18, generated from")
emit("// series/02-artificial-intelligence/ai18-inside-an-llm-answer-context-sampling-and-the-kv-cache/code/{visual_data,output_temperature}.txt,")
emit("// temperature.py (verbatim) and visual_data.py's needle facts (read as text, never run) by the AI18 kit's converter")
emit("// (code/make_inference_data.py <code dir> <this file> [<script.long.md> <script.short.md>]), which parses the saved outputs, re-checks every")
emit("// number that appears twice (the prompt against its tokens; the greedy texts against their passes; AI04's example and every")
emit("// temperature row against the softmax of the printed scores; top-k's renormalized values; top-p's counts against the passes; the")
emit("// ratios, sizes, perplexities and tokens per second against their parts; the KV cache formula against the measured tensors; the")
emit("// context arithmetic and the drop-from-the-front window; the hands-on's answers against output_temperature.txt) and checks that")
emit("// the strings the two scripts quote are exactly what this data gives.")
emit("// GENERATED: never edit a number by hand. Do NOT re-run visual_data.py or temperature.py: the narration quotes these runs.")
emit("// Tags (AI18_TAGS in components/ai18Kit.tsx): Qwen3-0.6B's runs (§0, §8–§13) `real run · Qwen3-0.6B`; §7 `real run · Qwen3-0.6B-Base`;")
emit("// GPT-2 (§1–§6) `real numbers · GPT-2`; the timings (§5, §10) `timed on our laptop · CPU`; sizes multiplied out from a config (§8's")
emit("// weight sizes, §11's full-window and no-GQA lines) `arithmetic`; §12's facts `made-up facts`; §9's follow-up `made-up follow-up`;")
emit("// the hands-on's output `real output · Qwen3-0.6B`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-': show them with the kit's `minus()`, which swaps in")
emit("// U+2212, exponents too). `…Show` fields are DERIVED on-screen forms of a printed number, exact (thousands separators the script")
emit("// writes: '3,758.1', '1,144.8'). Percentages come without the '%'. Tokens keep their leading space (' sky') and newlines ('\\n');")
emit("// the kit's chips draw them as a faint '·' and a faint '↵'. Pass numbers count from 1, as printed.")
emit()
emit("/** One next-token bar: the token as printed (leading space kept), its probability % as a number and exactly as printed. */")
emit("export type Bar = {token: string; pct: number; pctText: string};")
emit()
head("§0 the models and the prompt")
emit("/** §0: the three models, read from their real configs and tokenizers, and §8's parameter counts / weight sizes.")
emit(" * - `qwen` Qwen3-0.6B: 28 layers, 16 query heads, 8 KV heads (grouped-query attention), head size 128, hidden 1,024, MLP 3,072,")
emit(" *   151,936 vocabulary rows, max_position_embeddings 40,960 in its config (the model card says 'Context Length: 32,768': `context`),")
emit(" *   tied embeddings, stored as bfloat16; 596,049,920 parameters (the embedding table 155,582,464 = 151,936 × 1,024, shared with")
emit(" *   the output layer); `weightsGb` (§8, arithmetic: parameters × 4 / 2 / 1 / 0.5 bytes) float32 '2.38', bfloat16 '1.19', int8")
emit(" *   '0.60', int4 '0.30' GB; `cardQuotes` the model card's three published lines.")
emit(" * - `qwenBase` Qwen3-0.6B-Base (the same sizes; its config's max_position_embeddings is 32,768). `gpt2` GPT-2 small: 12 layers ×")
emit(" *   12 heads (each its own keys and values), head size 64, hidden 768, vocabulary 50,257, context 1,024, 124,439,808 parameters.")
emit(" * - `tokenizer`: Qwen's 151,669 tokens (the model scores 151,936 rows; the rest is padding), the stop token '<|im_end|>' = 151645.")
emit(" * - `versions`: python, torch, transformers, CPU threads. */")
emit("export const MODELS = " + ts(MODELS) + ";")
emit("/** §0: the hands-on's question through Qwen's chat template with thinking off: `text` (the exact template text), its 23 `tokens`")
emit(" * ('<|im_start|>', 'user', '\\n', 'Why', ' is', …, '<think>', '\\n\\n', '</think>', '\\n\\n') and `ids`; `thinkSpan` the indices of")
emit(" * '<think>' and '</think>' (S03's bracket 'empty: thinking off'); `special` the four special tokens (slate; '<|im_end|>' amber). */")
emit("export const PROMPT = " + ts(PROMPT) + ";")
emit("/** §0: Qwen3-0.6B's default sampling settings (generation_config.json: temperature 0.6, top-k 20, top-p 0.95) and the model card's")
emit(" * published recommendations (`cardNonThinking`: temperature 0.7, top-p 0.8, top-k 20, min-p 0; `cardThinking`: 0.6 / 0.95 / 20). */")
emit("export const SAMPLING = " + ts(SAMPLING) + ";")
emit()
head("§1 the loop: GPT-2 on AI01's prompt")
emit("/** §1: GPT-2 on 'The sky looks blue because' (5 tokens, `ids`): the next-token top 10 at temperature 1 (as in AI01; `pctText` 2")
emit(" * decimals as printed: ' of' 28.22, ' the' 17.26, …), 'everything else' 25.1% over 50,247 other tokens; 24 greedy passes (`passes`:")
emit(" * the chosen token, its % as printed (1 decimal: '28.2'), and the next two (2 decimals)); `greedyText` the 24 tokens joined. */")
emit("export const LOOP = " + ts(LOOP) + ";")
emit()
head("§2 temperature: divide the scores, then softmax")
emit("/** §2: AI04's softmax example: scores 2.0 / 1.0 / 0.1 (spam, promotion, personal) → % at T = 0.5, 1.0, 1.5, 2.0 (1 decimal, as")
emit(" * printed; re-computed here). */")
emit("export const SOFTMAX_EX = " + ts(SOFTMAX_EX) + ";")
emit("/** §2: GPT-2's real scores on the same prompt: `top5Scores` (' of' '-66.47', ' the' '-66.961', …: show with `minus()`), the gap")
emit(" * between ' of' and ' the' '0.492' (ratio = e^(gap / T)). `byT['0.5' | '1' | '1.5']`: the scaled top-5 scores (`scaledTexts`), the")
emit(" * top 10 (2 decimals as printed), ' of' / ' the' (`ratioText` '2.67' / '1.63' / '1.39'), everything outside the top 10")
emit(" * (`outside10Text` '0.3' / '25.1' / '79.8') and the top 100, the tokens needed to cover 90% (3 / 222 / 12,558). T → 0 is greedy:")
emit(" * all of it on ' of' (argmax, no division by 0). */")
emit("export const TEMP = " + ts(TEMP) + ";")
emit()
head("§3 top-k and top-p (nucleus), GPT-2, temperature 1")
emit("/** §3: top-k = 5 keeps ' of' ' the' ' it' ' we' ' there' (`beforeText` 1 decimal as printed: 28.2 17.3 10.6 5.4 4.2; `afterText`")
emit(" * renormalized: 43.0 26.3 16.1 8.2 6.4); they add up to 65.7% before. */")
emit("export const TOP_K = " + ts(TOP_K) + ";")
emit("/** §3: top-p 0.9 keeps 222 tokens (adding up to 90.0%; the last kept ' another' at 0.012%); top-p 0.5 keeps 3 (56.0%; the last ' it'")
emit(" * 10.554%). `perPass`: how many tokens top-p 0.9 keeps at each of §1's 24 greedy passes (`countText` with commas: ' of' 222, ' the'")
emit(" * 555, ' sun' 3,186, '.' 71, '\\n' 785, '\\n' 1, 'The' 1,326, ' sky' 4,009, …, ' because' 1, ' of' 1, ' the' 16); top-k 5 always keeps 5. */")
emit("export const TOP_P = " + ts(TOP_P) + ";")
emit()
head("§4 too cold, too hot: GPT-2 continues 'The sky looks blue because' for 30 tokens")
emit("/** §4: seven runs (`label` as printed: 'T = 0 (greedy)', 'T = 0.7, seed 1', …, 'T = 1.5, seed 3'; `seed` null for greedy), each")
emit(" * `text` exactly as printed (leading space and '\\n' kept: the kit's AnswerCard draws '\\n' as a faint ↵). */")
emit("export const COLD_HOT = " + ts(COLD_HOT) + ";")
emit()
head("§5 the KV cache on and off (GPT-2, greedy; timed on our laptop's CPU)")
emit("/** §5: the same 60 greedy tokens with and without the cache (`identical` true). `rows`: the time (ms, fastest of 5) for one new token")
emit(" * when the text is already 16 / 128 / 256 / 512 / 1,000 tokens long: `withText` (50.0 … 68.0), `withoutText` (92.5 … 2067.9;")
emit(" * `withoutShow` with commas '2,067.9'), `ratioText` (1.8 … 30.4). */")
emit("export const KV_TIMING = " + ts(KV_TIMING) + ";")
emit()
head("§6 quantization: GPT-2's weights in fewer bits")
emit("/** §6: 124,439,808 parameters (50 weight matrices: 124,318,464, 99.9%; biases and norms 121,344); the fixed text (the first 1,024")
emit(" * GPT-2 tokens of AI02's narration, `fixedStart`). `rows`: float32 / bfloat16 / 'int8, one scale per row' / 'int4, one scale per 32")
emit(" * weights': size in MB ('497.8', '248.9', '125.1', '70.4'), the largest change to any weight (`changeText` '0.0', '0.0304', '0.0673',")
emit(" * '1.21'), the loss on the fixed text (nats per token, `lossText` '3.6268' … '7.3369') and its perplexity. The largest weight 17.102,")
emit(" * the median 0.0811 (211 times). */")
emit("export const QUANT = " + ts(QUANT_OBJ) + ";")
emit()
head("§7 base vs post-trained (AI17), greedy, Qwen3-0.6B-Base")
emit("/** §7: the base model asked the plain question without the template (`plain`, ending '<|endoftext|>'), and fed the hands-on's 23")
emit(" * chat-template tokens (`template`: ' ⚙ ⚙ … ⚙ �', 13 gears then U+FFFD; the kit's TokText draws them: GearGlyph, ReplacementGlyph). */")
emit("export const BASE = " + ts(BASE) + ";")
emit()
head("§8 the hands-on, step by step (Qwen3-0.6B, float32, chat template, thinking off)")
emit("/** §8 (matches output_temperature.txt word for word):")
emit(" * - `runs`: T = 0 (greedy), 0.7 seeds 1–3, 1.5 seeds 1–3, each `text`, `tokens` and `count` (21, 21, 25, 19, 30, 16, 24 tokens,")
emit(" *   then the stop token). Seed 1 at 0.7 = the greedy answer; seed 2 says 'refracted' (' refr' + 'acted'); 1.5 seed 1 says 'water vapor'.")
emit(" * - `greedyPasses`: the greedy answer pass by pass (22, the last the stop token '<|im_end|>' 99.99%): the chosen token, its % at T = 1")
emit(" *   (`pctText` as printed) and the runner-up (pass 3: ' appears' 51.69 vs ' is' 48.21; pass 4's runner-up is '蓝色' 0.0, pass 22's ' �').")
emit(" * - `firstToken['0.7' | '1' | '1.5']`: the first answer token's top 5 ('The' 99.81 / 98.77 / 93.77) and the chance outside the top 20.")
emit(" * - `outside20['0.7' | '1.5']`: the chance at each of the 22 passes of rolling outside the top 20 (`perPassTexts`, %) and the expected")
emit(" *   number of such rolls per answer (`expectedText` '0.006' / '1.717'); `maxIndex` 19 (pass 20, ' atmosphere', 30.528%).")
emit(" * - `nucleus`: how many tokens top-p 0.9 keeps at each greedy pass (1 1 2 1 1 3 1 3 5 1 4 1 1 4 3 5 5 2 2 9 1 1).")
emit(" * - `story`: 'Write a short story about a lighthouse keeper.', the first 50 tokens at T = 0, 0.7 (seed 1) and 1.5 (seed 1), as printed")
emit(" *   (curly ’ and '\\n' kept). */")
emit("export const HANDS = " + ts(HANDS) + ";")
emit()
head("§9 the context window, and what a chat costs in tokens")
emit("/** §9: Qwen3-0.6B's window 32,768 (model card), GPT-2's 1,024. The hands-on: 23 input + 21 answer + 1 stop = 45 of 32,768. Turn 2")
emit(" * (`followUp`, made-up: 'Then why are sunsets red? Answer in one sentence.'): the app resends the whole chat, 66 input tokens; the")
emit(" * greedy answer (36 output tokens with the stop token); `perTurnIn` [23, 66], `perTurnOut` [22, 36], `inputTotal` 89.")
emit(" * `scripts`: AI01–AI13 in Qwen3 tokens (narration only and the whole script.long.md file, each with its running total; GPT-2 tokens")
emit(" * of the narration): all 13 narrations 29,302 (fits, 3,466 left); all 13 files 119,697 (3.7 windows), the running total passes")
emit(" * 32,768 at AI05 (33,650). Keeping only the newest files that fit: AI12 + AI13 (22,555); `dropped` AI01–AI11. `windowSteps[i]`:")
emit(" * the files in the window after file i arrives, dropping from the front (for ContextBar's overflow). */")
emit("export const CONTEXT = " + ts(CONTEXT_OBJ) + ";")
emit()
head("§10 prefill vs decode, timed (Qwen3-0.6B, float32, this laptop's CPU, shared with other jobs)")
emit("/** §10: prompts of 16 / 64 / 256 / 1,024 / 2,048 tokens (the first n of AI01–AI02's narration, a pool of 5,167). Per row: prefill")
emit(" * seconds = time to first token (fastest of 3: `prefillText` 0.519 … 24.301) and tokens per second (31 … 84); decode ms per new token")
emit(" * (fastest of 16: 149.3 … 419.7) and tokens per second (6.7 … 2.4); the medians (`medianPrefillText`, `medianDecodeMsText`). The script")
emit(" * shows the fastest (as narrated: 'two to seven tokens a second'). Each decode pass reads all 2.38 GB of float32 weights: at 149.3 ms")
emit(" * per token, 16 GB read per second (arithmetic). */")
emit("export const PHASES = " + ts(PHASES) + ";")
emit()
head("§11 the KV cache's size: formula vs the real tensors")
emit("/** §11: after the 23-token prompt, 28 layers each keep keys and values of shape [1, 8, 23, 128] ([batch, KV heads, tokens, head")
emit(" * size]) in float32: measured 5,275,648 bytes = 2 × 28 × 8 × 128 × 4 × 23. Per token: float32 229,376 bytes, bfloat16 114,688 (112")
emit(" * KiB). A full 32,768-token window in bfloat16: 3,758,096,384 bytes = 3.76 GB (3.50 GiB) vs the weights' 1.19 GB; without grouped-query")
emit(" * attention (16 KV heads) 229,376 bytes per token, 7.52 GB (arithmetic). GPT-2 float32: 73,728 bytes per token, 75.5 MB for its window,")
emit(" * weights 497.8 MB. `growth` [tokens, MB] for 100 … 32,768 tokens (`mbShow` with commas: '3,758.1'). */")
emit("export const KV_SIZE = " + ts(KV_SIZE) + ";")
emit()
head("§12 lost in the middle, a small probe (Qwen3-0.6B, greedy, thinking off)")
emit("/** §12: 20 paragraphs of AI02–AI13's narration (40–90 words each, picked with default_rng(0) from 236) and one made-up fact")
emit(" * (`facts`: the note, its question and the key the answer must hold; made-up facts, read from visual_data.py's source), at the start")
emit(" * (before paragraph 1), the middle (after paragraph 10) or the end (after paragraph 20): 12 `runs` (1,316–1,323 tokens; the script")
emit(" * says 'about 1,320', `tokensShow`), each answer as printed and found; `hits` start / middle / end '4 of 4'. */")
emit("export const NEEDLE = " + ts(NEEDLE) + ";")
emit()
head("§13 why temperature 0 can still change: batching and number formats")
emit("/** §13: the hands-on prompt alone vs in a batch of 3 (padded to 28 tokens): its 151,936 first-step scores differ by up to")
emit(" * '2.38e-05' (show with `minus()`: 2.38e−05), not bit-for-bit identical; the top token's probability 98.766476% vs 98.766464%; the")
emit(" * same top token and the same greedy answer, alone, in the batch and in bfloat16. */")
emit("export const BATCH = " + ts(BATCH) + ";")
emit()
head("the hands-on: code/temperature.py and its output")
emit("/** code/temperature.py, every line verbatim (the 3-line header comment and blank lines included; 39 lines). */")
emit("export const TEMP_SOURCE = [")
for l_ in SRC_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** The lines shown on screen: the 3-line header comment and the blank lines dropped, the rest verbatim (trailing comments in; 31 lines). */")
emit("export const TEMP_CODE = [")
for l_ in CODE_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into TEMP_CODE for S15's glows: `load` the two from_pretrained lines (violet), `template` apply_chat_template(…,")
emit(" * enable_thinking=False) (cyan), `loop` the for line and `loopBody` its range, `softmax` (scores / temperature + torch.softmax, amber),")
emit(" * `multinomial` (the dice, amber + DieIcon), `argmax` (greedy, amber), `cache` [model(ids, past_key_values=cache …), ids =")
emit(" * next_id.view(1, 1)] (green), `stop` (the eos check), `prints` [first, last], and the rest. */")
emit("export const TEMP_LINES = " + ts(CLINES) + " as const;")
emit("/** code/output_temperature.txt, verbatim, one line each (8: 'prompt tokens: 23', then the seven answers). */")
emit("export const TEMP_OUTPUT = [")
for l_ in OUT_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Index ranges into TEMP_OUTPUT: the header, the greedy line, T = 0.7 (seeds 1–3), T = 1.5 (seeds 1–3). */")
emit("export const TEMP_OUTPUT_LINES = " + ts(OUTLINES) + " as const;")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.read_text(encoding="utf-8").count(chr(10)):,} lines, {OUT.stat().st_size:,} bytes)")
