# AI23: convert the episode's real outputs into remotion/src/episodes/ai23/data.ts.
# Parses visual_data.txt (sections 0-9), output_trace.txt (the hands-on), output_app.txt (AI21's agent, one call), the hands-on
# full_stack_trace.py and app_call.py (verbatim, read as text), the season's titles (each episode's script.long.md first line),
# the act headings of OUTLINE.md, SEASON_ACTS from remotion/src/components/aiBrand.tsx, and the 20 gauntlet questions from this
# episode's script.long.md (S15-S34's visual lines, word for word). It re-checks every number that appears twice:
#   §0  the parameter parts add up to the total, their shares, the token table = 151,936 x 1,024 = §2's, attention / MLP / norms =
#       28 x §3's per-block counts (+ the final norm), the tokenizer's 151,669 < the table's 151,936 rows, the stop token's ID in §1;
#   §1  the template's 18 tokens and IDs = output_trace.txt's, the text = the tokens joined, 5 special tokens = the markers, the
#       question = tokens 3-8, 12 around it, GPT-2's tokens = §9's re-run;
#   §2  each row's ID = §1's, the table's shape and size, the nearest rows (own row left out, sorted);
#   §3  the per-block counts from the part shapes, 2,048 / 1,024 = heads x 128, 29 lens rows, 'The' on top from block 18 on and
#       never before, block 28 = §4's first answer token (99.95 = 99.955 rounded), the trace's 99.95%;
#   §4  151,926 = 151,936 - 10, the top 10 + everything else ~ 100%, the trace's top 5 = §4's T = 1 top 5 (rounded to 2 decimals);
#   §5  the passes joined = the text = the trace's answer; 212 passes; the 49 close passes and their list re-derived from the passes;
#       31 passes at 99% or more; the least sure pass; the first 16 tokens = S01's sentence; where 'Refraction' / 'scatter' first
#       appear; 982 characters, 10 line breaks;
#   §6  the trace's timing line, 2.38 GB = 596,049,920 x 4 bytes, the script header's run 1 numbers = §6's (rounded);
#   §7  230 = 18 + 212 = the trace's cache, the formula re-multiplied = the measured bytes = the trace's bytes, per-token sizes, the
#       full window = AI18 §11's, GPT-2's per-token bytes;
#   §8  every check True; §9 10 of 10 lines, 3 of 3 lines, GPT-2's parameters = §0's, its question tokens = §1's;
#   app the call's query = the result's search, three sources in order, the answer = step 2's reply, 2 steps, 0 sent;
#   earlier episodes' numbers that this episode quotes, re-read from their saved outputs (AI03, AI08, AI12 arithmetic, AI14, AI16,
#       AI17, AI20, AI21, AI22).
# With the two script files it also checks that the strings the scripts quote (chips, counters, bars, rungs, code lines, the
# hands-on's output) are exactly what the data gives (a short list of loose quotes is documented in QUOTES_LOOSE).
#
# Do NOT re-run full_stack_trace.py, visual_data.py or app_call.py: the narration was written against these saved outputs.
#
#   python -I make_finale_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Standard library only.

import json
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

CODE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]
SERIES = CODE.parent.parent  # series/02-artificial-intelligence
REPO = SERIES.parent.parent


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
trace_out = read("output_trace.txt")
app_out = read("output_app.txt")
trace_py = read("full_stack_trace.py")
app_py = read("app_call.py")

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
RUN_TIME = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    m = re.match(r"^run time: (\d+) s$", line)
    if m:
        RUN_TIME = m.group(1)
        continue
    if cur is not None and line.strip():
        sec[cur].append(line)
assert sorted(sec) == list(range(10)), sorted(sec)
assert RUN_TIME == "131", RUN_TIME


def find(s, pattern):
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def find_all(s, pattern):
    return [(line, m) for line in sec[s] for m in [re.search(pattern, line)] if m]


def jspan(line, marker):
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
    return json.loads(jspan(line, marker), parse_float=str, parse_int=str)


def jstr_after(line, marker):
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
    q = Decimal(1).scaleb(-places)
    return str(Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP))


def dotted(tok):
    """A token as the script writes it: a leading space as '·', newlines as '↵'."""
    t = tok.replace("\n", "↵")
    return "·" + t[1:] if t.startswith(" ") else t


def pyrepr_list(xs):
    """Python's repr of a list of str (as the hands-on prints it)."""
    return "[" + ", ".join(repr(x) for x in xs) + "]"


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 setup

line, m = find(0, r"^python ([\d.]+) · torch (\S+) · transformers (\S+) · CPU threads: (\d+)")
VERSIONS = {"python": m.group(1), "torch": m.group(2), "transformers": m.group(3), "threads": int(m.group(4))}

line, m = find(0, r"^(Qwen3-0\.6B) @ (\w+): blocks \(layers\) (\d+) · numbers per token \(hidden size\) (\d+) · query heads (\d+) · key-value heads (\d+) · numbers per head (\d+) · MLP size (\d+) · activation (\w+) · vocabulary rows ([\d,]+) · tied input/output table (True|False) · rope_theta ([\d,]+) · stored as (\S+) \(loaded here as (\S+)\)$")
MODEL = {
    "name": m.group(1),
    "rev": m.group(2),
    "blocks": int(m.group(3)),
    "hidden": int(m.group(4)),
    "qHeads": int(m.group(5)),
    "kvHeads": int(m.group(6)),
    "headDim": int(m.group(7)),
    "mlp": int(m.group(8)),
    "activation": m.group(9),
    "rows": inum(m.group(10)),
    "rowsText": m.group(10),
    "tied": m.group(11) == "True",
    "ropeThetaText": m.group(12),
    "stored": m.group(13),
    "loaded": m.group(14),
}
assert MODEL["rev"] == "c1899de289"
assert MODEL["tied"]
m_lic = re.search(r"\(Qwen3-0\.6B, ([\w.-]+)\)", trace_py.split("\n")[0])
MODEL["license"] = m_lic.group(1)
assert MODEL["license"] == "Apache-2.0"
assert MODEL["rev"] in trace_py  # the pinned revision the hands-on loads

line, m = find(0, r"^tokenizer: ([\d,]+) tokens \(the table has ([\d,]+) rows; the extra rows are unused padding\) · stop token '(.+)' = (\d+)$")
TOKENIZER = {"vocab": inum(m.group(1)), "vocabText": m.group(1), "stop": m.group(3), "stopId": int(m.group(4))}
assert inum(m.group(2)) == MODEL["rows"] and TOKENIZER["vocab"] < MODEL["rows"]

line, m = find(0, r"^parameters: ([\d,]+) · (.*)$")
TOTAL = inum(m.group(1))
PARTS = []
for pm in re.finditer(r"(token table \(also the output layer\)|attention|MLP|norms) ([\d,]+) \(([\d.]+)%\)", m.group(2)):
    key = {"token table (also the output layer)": "table", "attention": "attention", "MLP": "mlp", "norms": "norms"}[pm.group(1)]
    PARTS.append({"key": key, "label": pm.group(1), "count": inum(pm.group(2)), "countText": pm.group(2), "pctText": pm.group(3)})
assert [p["key"] for p in PARTS] == ["table", "attention", "mlp", "norms"]
assert sum(p["count"] for p in PARTS) == TOTAL
for p in PARTS:
    assert r_half(100 * p["count"] / TOTAL, 1) == p["pctText"], p
P = {p["key"]: p for p in PARTS}
assert P["table"]["count"] == MODEL["rows"] * MODEL["hidden"]

line, m = find(0, r"^a position table in the weights: (none) \((.*)\)$")
POSITIONS = {"table": m.group(1), "text": m.group(2)}

line, m = find(0, r"^GPT-2 small \(AI01, AI16\): ([\d,]+) parameters · (\d+) blocks · (\d+) numbers per token · (\d+) heads, each with its own keys and values · vocabulary ([\d,]+) · context ([\d,]+)")
GPT2 = {"params": inum(m.group(1)), "paramsText": m.group(1), "blocks": int(m.group(2)), "hidden": int(m.group(3)), "heads": int(m.group(4)),
        "vocab": inum(m.group(5)), "vocabText": m.group(5), "context": inum(m.group(6)), "contextText": m.group(6)}

SETUP = {
    "versions": VERSIONS,
    "model": MODEL,
    "tokenizer": TOKENIZER,
    "params": {"total": TOTAL, "totalText": fmt_int(TOTAL), "parts": PARTS},
    "positions": POSITIONS,
    "gpt2": GPT2,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 the template, and the hands-on's first lines

T_LINES = trace_out.rstrip("\n").split("\n")
assert len(T_LINES) == 8, len(T_LINES)

line, m = find(1, r'^text: ')
TEXT, _ = jstr_after(line, "text:")
TOKS = jafter(find(1, r"^tokens \(18\): ")[0], "tokens (18):")
IDS = jafter(find(1, r"^IDs: ")[0], "IDs:")
assert len(TOKS) == len(IDS) == 18
assert "".join(TOKS) == TEXT
SPECIAL = jafter(find(1, r"^special tokens: ")[0], "special tokens:")
line, m = find(1, r"tokens that are special: (\d+) of (\d+)$")
assert int(m.group(1)) == sum(1 for t in TOKS if t in SPECIAL) == 5 and int(m.group(2)) == 18
for t, i in zip(TOKS, IDS):
    if t in SPECIAL:
        assert SPECIAL[t] == i
assert SPECIAL[TOKENIZER["stop"]] == TOKENIZER["stopId"]
Q_QWEN = jafter(find(1, r"^the question alone in Qwen3: ")[0], "the question alone in Qwen3:")
Q_GPT2 = jafter(find(1, r"^the question in GPT-2 \(AI01, AI14\): ")[0], "the question in GPT-2 (AI01, AI14):")
assert [t for t, _ in Q_QWEN] == TOKS[3:9] and [i for _, i in Q_QWEN] == IDS[3:9]
line, m = find(1, r"^everything around the question: (\d+) tokens$")
AROUND = int(m.group(1))
assert AROUND == 18 - 6

# the hands-on prints the same text, tokens and IDs
m = re.match(r"^the app's text: '(.*)'$", T_LINES[0])
assert m and m.group(1).encode().decode("unicode_escape") == TEXT
m = re.match(r"^tokens: (\d+) (\[.*\])$", T_LINES[1])
assert int(m.group(1)) == 18 and m.group(2) == pyrepr_list(TOKS)
assert T_LINES[2] == f"IDs: {IDS}"
m = re.match(r"^each ID picks a row of a ([\d,]+) x ([\d,]+) table; (\d+) blocks; (\d+) query heads share (\d+) key-value heads$", T_LINES[3])
assert inum(m.group(1)) == MODEL["rows"] and inum(m.group(2)) == MODEL["hidden"] and int(m.group(3)) == MODEL["blocks"]
assert int(m.group(4)) == MODEL["qHeads"] and int(m.group(5)) == MODEL["kvHeads"]

KINDS = ["marker" if t in SPECIAL else "question" if 3 <= i < 9 else "other" for i, t in enumerate(TOKS)]
assert KINDS.count("marker") == 5 and KINDS.count("question") == 6 and KINDS.count("other") == 7
THINK = {"from": TOKS.index("<think>"), "to": TOKS.index("</think>")}
assert TOKS[THINK["from"] + 1] == "\n\n" and THINK["to"] == THINK["from"] + 2

TEMPLATE = {
    "text": TEXT,
    "tokens": TOKS,
    "ids": IDS,
    "count": len(TOKS),
    "kinds": KINDS,
    "shown": [dotted(t) for t in TOKS],
    "specials": SPECIAL,
    "question": {"from": 3, "to": 9, "count": 6, "tokens": TOKS[3:9], "ids": IDS[3:9], "text": "".join(TOKS[3:9])},
    "around": AROUND,
    "think": THINK,
    "gpt2": {"tokens": [t for t, _ in Q_GPT2], "ids": [i for _, i in Q_GPT2]},
}
QUESTION = TEMPLATE["question"]["text"]
assert QUESTION == "Why is the sky blue?"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 the embedding table

line, m = find(2, r"^table: \[(\d+), (\d+)\] = ([\d,]+) numbers; the same table scores the next token at the top \(tied: (True)\)$")
assert int(m.group(1)) == MODEL["rows"] and int(m.group(2)) == MODEL["hidden"]
assert inum(m.group(3)) == P["table"]["count"]
ROWS = []
for line, rm in find_all(2, r"^\s+row (\d+) \('(.*)'\): first 6 of (\d+): (\[.*\]) · length ([\d.]+)$"):
    ROWS.append({"id": int(rm.group(1)), "token": rm.group(2), "firstTexts": json.loads(rm.group(4), parse_float=str, parse_int=str), "lengthText": rm.group(5)})
    assert int(rm.group(3)) == MODEL["hidden"]
assert [r["id"] for r in ROWS] == TEMPLATE["question"]["ids"]
assert [r["token"] for r in ROWS] == TEMPLATE["question"]["tokens"]
for r in ROWS:
    assert len(r["firstTexts"]) == 6
NEAR = {}
for key, tk in (("sky", " sky"), ("blue", " blue")):
    line, _ = find(2, rf"^\s+nearest rows to '{tk}' \(cosine, its own row left out\): ")
    rows = jtexts(line, "left out):")
    NEAR[key] = [{"token": t, "cosText": c} for t, c in rows]
    vals = [float(r["cosText"]) for r in NEAR[key]]
    assert vals == sorted(vals, reverse=True) and len(vals) == 8
    assert all(r["token"] != tk for r in NEAR[key])
line, m = find(2, r"^\s+cosine\(' sky', ' blue'\): ([\d.]+)$")
COS_SKY_BLUE = m.group(1)
line, m = find(2, r"^positions: (.*)$")
POSITIONS["note"] = m.group(1)
EMBED = {
    "shape": [MODEL["rows"], MODEL["hidden"]],
    "shapeText": f"{MODEL['rowsText']} × {fmt_int(MODEL['hidden'])}",
    "numbers": P["table"]["count"],
    "numbersText": P["table"]["countText"],
    "sharePctText": P["table"]["pctText"],
    "tied": True,
    "rows": ROWS,
    "near": NEAR,
    "cosSkyBlueText": COS_SKY_BLUE,
}
SKY_ROW = next(r for r in ROWS if r["token"] == " sky")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 block 0 and the logit lens

PARTS0 = jafter(find(3, r"^block 0's parts \(name, shape\): ")[0], "block 0's parts (name, shape):")
line, m = find(3, r"^each block: attention ([\d,]+) numbers · MLP ([\d,]+) · norms ([\d,]+)$")
ATT_B, MLP_B, NORM_B = inum(m.group(1)), inum(m.group(2)), inum(m.group(3))


def prod(xs):
    v = 1
    for x in xs:
        v *= x
    return v


shapes = {n: s for n, s in PARTS0}
att_lin = sum(prod(shapes[f"self_attn.{k}_proj.weight"]) for k in "qkvo")
assert ATT_B == att_lin, (ATT_B, att_lin)
assert MLP_B == sum(prod(shapes[f"mlp.{k}_proj.weight"]) for k in ("gate", "up", "down"))
assert NORM_B == prod(shapes["input_layernorm.weight"]) + prod(shapes["post_attention_layernorm.weight"]) + prod(shapes["self_attn.q_norm.weight"]) + prod(shapes["self_attn.k_norm.weight"])
assert ATT_B * MODEL["blocks"] == P["attention"]["count"]
assert MLP_B * MODEL["blocks"] == P["mlp"]["count"]
assert NORM_B * MODEL["blocks"] + MODEL["hidden"] == P["norms"]["count"]  # + the final norm
assert shapes["mlp.gate_proj.weight"] == [MODEL["mlp"], MODEL["hidden"]]
line, m = find(3, r"queries: (\d+) heads x (\d+) = (\d+) numbers · keys and values: (\d+) heads x (\d+) = (\d+) each")
assert int(m.group(1)) * int(m.group(2)) == int(m.group(3)) == MODEL["qHeads"] * MODEL["headDim"]
assert int(m.group(4)) * int(m.group(5)) == int(m.group(6)) == MODEL["kvHeads"] * MODEL["headDim"]
BLOCK = {
    "parts": [{"name": n, "shape": s} for n, s in PARTS0],
    "attention": ATT_B,
    "attentionText": fmt_int(ATT_B),
    "mlp": MLP_B,
    "mlpText": fmt_int(MLP_B),
    "norms": NORM_B,
    "normsText": fmt_int(NORM_B),
    "qNumbers": MODEL["qHeads"] * MODEL["headDim"],
    "kvNumbers": MODEL["kvHeads"] * MODEL["headDim"],
    "mlpShapeText": f"{fmt_int(MODEL['hidden'])} → {fmt_int(MODEL['mlp'])} → {fmt_int(MODEL['hidden'])}",
}

line, m = find(3, r"^position read: the last prompt token, '(.*)' \(number (\d+)\)")
assert m.group(1).encode().decode("unicode_escape") == TOKS[-1] and int(m.group(2)) == 18
LENS_ROWS = []
for line, lm in find_all(3, r"^\s+\[(\d+), "):
    v = json.loads(line.strip(), parse_float=str, parse_int=str)
    after, token, pct_text, len_text = int(v[0]), v[1], v[2], v[3]
    shown = dotted(token) if not token.strip() else token.strip()  # as S07 writes the rungs: '↵↵', 'internally', '-be', '虽然'
    LENS_ROWS.append({"after": after, "label": "embedding" if after == 0 else f"block {after}", "token": token, "shown": shown, "pct": float(pct_text), "pctText": pct_text, "lengthText": len_text, "length": float(len_text)})
assert [r["after"] for r in LENS_ROWS] == list(range(29))
line, m = find(3, r"^check: the read-out after block 28 equals the model's real output: largest difference (\S+)$")
MAX_DIFF = m.group(1)
line, m = find(3, r"^'The' is first the top token after block (\d+), and stays the top token from block \d+ on$")
FIRST_THE = int(m.group(1))
assert all(r["token"] == "The" for r in LENS_ROWS[FIRST_THE:]) and all(r["token"] != "The" for r in LENS_ROWS[:FIRST_THE])
assert LENS_ROWS[0]["token"] == TOKS[-1]
LENS = {
    "position": 18,
    "positionToken": TOKS[-1],
    "rows": LENS_ROWS,
    "maxDiffText": MAX_DIFF,
    "firstThe": FIRST_THE,
    "checkText": f"block 28's read-out = the real output (max diff {MAX_DIFF})",
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 the first answer token

line, m = find(4, r"^scores: ([\d,]+) \(one per row of the table\) · the top score ([\d.]+) · softmax turns them into probabilities that add up to 1\.0$")
assert inum(m.group(1)) == MODEL["rows"]
TOP_SCORE = m.group(2)
BY_T = {}
for t, n in (("1", 10), ("0.7", 5), ("1.5", 5)):
    line, _ = find(4, rf"^temperature {re.escape(t)}, top {n} \[token, %\]: ")
    BY_T[t] = [{"token": tk, "pct": float(p), "pctText": p} for tk, p in jtexts(line, "[token, %]:")]
    assert len(BY_T[t]) == n
line, m = find(4, r"^\s+everything else: ([\d.]+)% spread over ([\d,]+) other rows$")
REST_TEXT, REST_ROWS = m.group(1), inum(m.group(2))
assert REST_ROWS == MODEL["rows"] - 10
assert close(sum(b["pct"] for b in BY_T["1"]) + float(REST_TEXT), 100.0, 0.006)
line, m = find(4, r"^Qwen's suggested non-thinking settings \(temperature ([\d.]+), top-k (\d+), top-p ([\d.]+)\): top-k \d+ keeps ([\d.]+)% of the chances; top-p [\d.]+ keeps (\d+) token\(s\)$")
SETTINGS = {"temperature": m.group(1), "topK": int(m.group(2)), "topP": m.group(3), "topKKeepsText": m.group(4), "topPKeeps": int(m.group(5))}
line, m = find(4, r"^temperature 0 \(greedy\): always '(.*)'$")
GREEDY_TOKEN = m.group(1)
# the hands-on's top 5 (2 decimals) = §4's T = 1 top 5, rounded
m = re.match(r"^first answer token: (\[.*\])$", T_LINES[4])
HANDS_TOP5 = [{"token": a, "pctText": b} for a, b in re.findall(r"\('([^']*)', '([\d.]+)%'\)", m.group(1))]
assert [b["token"] for b in HANDS_TOP5] == [b["token"] for b in BY_T["1"][:5]]
for h, b in zip(HANDS_TOP5, BY_T["1"][:5]):
    assert close(float(h["pctText"]), b["pct"], 0.0051), (h, b)
FIRST = {
    "scores": MODEL["rows"],
    "scoresText": MODEL["rowsText"],
    "topScoreText": TOP_SCORE,
    "byT": BY_T,
    "restText": REST_TEXT,
    "restRows": REST_ROWS,
    "restRowsText": fmt_int(REST_ROWS),
    "settings": SETTINGS,
    "greedy": GREEDY_TOKEN,
    "handsOn": HANDS_TOP5,
}
assert GREEDY_TOKEN == BY_T["1"][0]["token"] == "The"
# 99.955 (3 decimals) printed as 99.95 with 2: the true value is just under 99.955
assert HANDS_TOP5[0]["pctText"] == LENS_ROWS[28]["pctText"] == "99.95" and close(BY_T["1"][0]["pct"], 99.95, 0.0051)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 the greedy answer, pass by pass

line, m = find(5, r"^answer: (\d+) tokens, then the stop token '(.+)' \(its probability at that pass: ([\d.]+)%\)$")
N_ANS, STOP_PCT = int(m.group(1)), m.group(3)
assert m.group(2) == TOKENIZER["stop"]
ANS_TEXT, _ = jstr_after(find(5, r"^text: ")[0], "text:")
PASSES = []
for line, pm in find_all(5, r"^\s+\[(\d+), "):
    if line.strip().startswith("[[") or "passes where" in line:
        continue
    v = json.loads(line.strip(), parse_float=str, parse_int=str)
    PASSES.append({"n": int(v[0]), "token": v[1], "pct": float(v[2]), "pctText": v[2], "runner": v[3], "runnerPct": float(v[4]), "runnerPctText": v[4]})
assert [p["n"] for p in PASSES] == list(range(1, N_ANS + 1)), len(PASSES)
assert "".join(p["token"] for p in PASSES) == ANS_TEXT
m = re.match(r'^answer: "(.*)"$', T_LINES[5])
assert m and json.loads('"' + m.group(1).replace('\\\'', "'") + '"') == ANS_TEXT
line, m = find(5, r"^passes where the top token led the runner-up by under 20 points: (\d+): ")
CLOSE_N = int(m.group(1))
close_list = jafter(line, f"under 20 points: {CLOSE_N}:")
CLOSE = [c[0] for c in close_list]
assert CLOSE == [p["n"] for p in PASSES if p["pct"] - p["runnerPct"] < 20] and len(CLOSE) == CLOSE_N == 49
line, m = find(5, r"^passes at 99% or more: (\d+) of (\d+) · the least sure pass: \[(\d+), \"(.*)\", ([\d.]+)\]$")
SURE = int(m.group(1))
assert SURE == sum(1 for p in PASSES if p["pct"] >= 99) and int(m.group(2)) == N_ANS
least = min(PASSES, key=lambda p: p["pct"])
assert least["n"] == int(m.group(3)) and least["token"] == m.group(4) and least["pctText"] == m.group(5)
line, m = find(5, r"^matches the hands-on's answer \(output_trace\.txt\): (True)$")
line, m = find(5, r"^its first 60 tokens match AI17's saved 60-token chat answer \(output_base_vs_chat\.txt\): (True)$")
line, m = find(5, r"^length: (\d+) characters · (\d+) words · (\d+) line breaks$")
LENGTH = {"chars": int(m.group(1)), "words": int(m.group(2)), "lineBreaks": int(m.group(3))}
assert LENGTH["chars"] == len(ANS_TEXT) and LENGTH["lineBreaks"] == ANS_TEXT.count("\n") and LENGTH["words"] == len(ANS_TEXT.split())
WORDS = []
for line, wm in find_all(5, r"^\s+'(\w+)' appears (\d+) time\(s\)(?:, first at token (\d+))?$"):
    WORDS.append({"word": wm.group(1), "count": int(wm.group(2)), "first": int(wm.group(3)) if wm.group(3) else None})
    assert ANS_TEXT.count(wm.group(1)) == int(wm.group(2))
    if wm.group(3):  # the pass whose token completes the word's first appearance
        upto = "".join(p["token"] for p in PASSES[: int(wm.group(3))])
        before = "".join(p["token"] for p in PASSES[: int(wm.group(3)) - 1])
        assert wm.group(1) in upto and wm.group(1) not in before, wm.group(1)
FIRST_SENTENCE_TO = next(p["n"] for p in PASSES if p["token"] == ".")
FIRST_SENTENCE = "".join(p["token"] for p in PASSES[:FIRST_SENTENCE_TO])
assert FIRST_SENTENCE == "The sky appears blue because of the way light interacts with the Earth's atmosphere."
MARKS = {
    "refraction": "**Light Refraction**",
    "bends": "it bends (refracts)",
    "scattering": "**Atmospheric Scattering**",
    "last": ANS_TEXT.split("\n")[-1],
}
for v in MARKS.values():
    assert ANS_TEXT.count(v) == 1, v
assert MARKS["last"] == "So, the sky is blue because of the scattering of light by the atmosphere, making it appear blue."
ANSWER = {
    "count": N_ANS,
    "stop": TOKENIZER["stop"],
    "stopPctText": STOP_PCT,
    "text": ANS_TEXT,
    "passes": PASSES,
    "close": CLOSE,
    "sure99": SURE,
    "leastSure": {"n": least["n"], "token": least["token"], "pctText": least["pctText"]},
    "matchesHandsOn": True,
    "matchesAi17": True,
    "length": LENGTH,
    "words": WORDS,
    "firstSentence": {"to": FIRST_SENTENCE_TO, "text": FIRST_SENTENCE},
    "marks": MARKS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 timings (they vary run to run)

m = re.match(r"^prefill: (\d+) tokens in ([\d.]+) s; decode: (\d+) tokens, (\d+) ms each \(median\), ([\d.]+) s in all$", T_LINES[6])
HANDS_T = {"prefillTokens": int(m.group(1)), "prefillText": m.group(2), "decodeTokens": int(m.group(3)), "decodeMsText": m.group(4), "totalText": m.group(5), "line": T_LINES[6]}
assert HANDS_T["prefillTokens"] == 18 and HANDS_T["decodeTokens"] == N_ANS
line, m = find(6, r"^prefill: all (\d+) prompt tokens in one pass: ([\d.]+) s in the pass above; 3 more tries: (\[.*\]) s \(fastest ([\d.]+) s, (\d+) tokens per second\)$")
RUN1 = {"prefillText": m.group(2), "triesTexts": json.loads(m.group(3), parse_float=str), "fastestText": m.group(4), "tps": int(m.group(5))}
assert int(m.group(1)) == 18 and RUN1["fastestText"] == min(RUN1["triesTexts"], key=float)
line, m = find(6, r"^decode: (\d+) passes, one new token each: median ([\d.]+) ms · fastest ([\d.]+) · slowest ([\d.]+) · ([\d.]+) tokens per second at the median · all passes ([\d.]+) s$")
assert int(m.group(1)) == N_ANS
RUN1.update({"decodeMedianText": m.group(2), "decodeFastestText": m.group(3), "decodeSlowestText": m.group(4), "decodeTpsText": m.group(5), "decodeAllText": m.group(6), "runTimeText": RUN_TIME})
line, m = find(6, r"^median ms per token in each quarter of the answer \(the cache grows as it goes\): (\[.*\])$")
RUN1["quartersTexts"] = json.loads(m.group(1), parse_float=str)
line, m = find(6, r"^each decode pass reads all ([\d.]+) GB of float32 weights to make one token \(arithmetic: ([\d,]+) x 4 bytes\)$")
WEIGHTS_GB = m.group(1)
assert inum(m.group(2)) == TOTAL and r_half(TOTAL * 4 / 1e9, 2) == WEIGHTS_GB
TIMING = {"handsOn": HANDS_T, "run1": RUN1, "weightsGbText": WEIGHTS_GB}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 the KV cache

line, m = find(7, r"^tokens in the cache: (\d+) \((\d+) prompt \+ (\d+) answer; the stop token is never fed back\) · (\d+) blocks, each keeping keys (\[[\d, ]+\]) and values (\[[\d, ]+\]) \(\[batch, key-value heads, tokens, numbers per head\]\), (\S+)$")
KV_TOK, KV_P, KV_A = int(m.group(1)), int(m.group(2)), int(m.group(3))
assert KV_TOK == KV_P + KV_A and KV_P == 18 and KV_A == N_ANS and int(m.group(4)) == MODEL["blocks"]
SHAPE = json.loads(m.group(5))
assert SHAPE == json.loads(m.group(6)) == [1, MODEL["kvHeads"], KV_TOK, MODEL["headDim"]]
DTYPE = m.group(7)
line, m = find(7, r"^measured: ([\d,]+) bytes · formula (.+) = ([\d,]+) · equal: (True)$")
KV_BYTES = inum(m.group(1))
FORMULA = m.group(2)
assert FORMULA == f"2 x {MODEL['blocks']} blocks x {MODEL['kvHeads']} heads x {MODEL['headDim']} numbers x 4 bytes x {KV_TOK} tokens"
assert inum(m.group(3)) == KV_BYTES == 2 * MODEL["blocks"] * MODEL["kvHeads"] * MODEL["headDim"] * 4 * KV_TOK
m2 = re.match(r"^KV cache for this conversation: (\d+) tokens, ([\d,]+) bytes$", T_LINES[7])
assert int(m2.group(1)) == KV_TOK and inum(m2.group(2)) == KV_BYTES
line, m = find(7, r"^per token: float32 ([\d,]+) bytes · bfloat16 ([\d,]+) bytes · this conversation in bfloat16: ([\d,]+) bytes \(([\d.]+) MB\)$")
PT32, PT16, CONV16, CONV16MB = inum(m.group(1)), inum(m.group(2)), inum(m.group(3)), m.group(4)
assert PT32 == KV_BYTES // KV_TOK == 2 * MODEL["blocks"] * MODEL["kvHeads"] * MODEL["headDim"] * 4 and PT16 * 2 == PT32 and CONV16 == PT16 * KV_TOK
assert r_half(CONV16 / 1e6, 1) == CONV16MB
line, m = find(7, r"^a full ([\d,]+)-token window in bfloat16: ([\d,]+) bytes \(AI18 §11: ([\d,]+)\) · GPT-2 small, float32, per token: ([\d,]+) bytes \(AI18 §11: ([\d,]+)\)$")
WINDOW = inum(m.group(1))
assert inum(m.group(2)) == inum(m.group(3)) == PT16 * WINDOW
G2_PT = inum(m.group(4))
assert G2_PT == inum(m.group(5)) == 2 * GPT2["blocks"] * GPT2["hidden"] * 4
KV = {
    "tokens": KV_TOK,
    "prompt": KV_P,
    "answer": KV_A,
    "blocks": MODEL["blocks"],
    "shape": SHAPE,
    "dtype": DTYPE,
    "bytes": KV_BYTES,
    "bytesText": fmt_int(KV_BYTES),
    "mbText": r_half(KV_BYTES / 1e6, 1),
    "formulaText": f"{FORMULA} = {fmt_int(KV_BYTES)}",
    "formulaShow": "= " + FORMULA.replace(" x ", " × "),
    "perToken": {"float32": PT32, "float32Text": fmt_int(PT32), "bfloat16": PT16, "bfloat16Text": fmt_int(PT16)},
    "convBf16": CONV16,
    "convBf16Text": fmt_int(CONV16),
    "convBf16MbText": CONV16MB,
    "window": WINDOW,
    "windowText": fmt_int(WINDOW),
    "windowBf16": PT16 * WINDOW,
    "windowBf16Text": fmt_int(PT16 * WINDOW),
    "gpt2PerToken": G2_PT,
    "gpt2PerTokenText": fmt_int(G2_PT),
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 checks against earlier episodes

assert find(8, r"^AI14 §6 Qwen3 tokens of the question: (True)$")
line, m = find(8, r"^AI17 §10 chat format \('= (\d+) tokens, of which the question is (\d+)'\): ours (\d+) tokens, the question (\d+) · same text as AI17's: (True)$")
assert int(m.group(1)) == int(m.group(3)) == 18 and int(m.group(2)) == int(m.group(4)) == 6
line, m = find(8, r"^AI18's prompt \('(.*)', (\d+) tokens\), greedy: \"(.*)\" · matches AI18's saved greedy answer: (True)$")
CHECKS = {
    "ai14Tokens": True,
    "ai17Format": {"tokens": 18, "question": 6, "same": True},
    "ai18": {"prompt": m.group(1), "tokens": int(m.group(2)), "answer": m.group(3), "same": True},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 AI01's GPT-2 numbers, re-run

SAME = [l_.strip() for l_ in sec[9] if l_.strip().startswith("same · ")]
G2_LINES = [l_[len("same · "):] for l_ in SAME]
assert len(G2_LINES) == 10
line, m = find(9, r"^next_token\.py, line for line: (\d+) of (\d+) lines match AI01's output\.txt$")
MATCHED, OF = int(m.group(1)), int(m.group(2))
assert MATCHED == OF == 10
VD_SAME = [l_.strip()[len("same as AI01's visual_data.txt · "):] for l_ in sec[9] if l_.strip().startswith("same as AI01's visual_data.txt · ")]
assert len(VD_SAME) == 3
m = re.match(r"^parameters: ([\d,]+)$", VD_SAME[0])
assert inum(m.group(1)) == GPT2["params"]
m = re.match(r"^tokens 'Why is the sky blue\?': (\[.*\])$", VD_SAME[1])
g2q = re.findall(r"\('([^']*)', (\d+)\)", m.group(1))
assert [t for t, _ in g2q] == TEMPLATE["gpt2"]["tokens"] and [int(i) for _, i in g2q] == TEMPLATE["gpt2"]["ids"]
m = re.match(r"^next after '(.*)': (\[.*\])$", VD_SAME[2])
G2_PROMPT = m.group(1)
G2_NEXT = [{"token": t, "pctText": p} for t, p in re.findall(r"\('([^']*)', ([\d.]+)\)", m.group(2))]
assert len(G2_NEXT) == 5
GPT2_RERUN = {
    "lines": G2_LINES,
    "matchLine": f"{MATCHED} of {OF} lines match AI01's output.txt",
    "matched": MATCHED,
    "of": OF,
    "vdLines": VD_SAME,
    "vdMatched": 3,
    "params": GPT2["params"],
    "paramsText": GPT2["paramsText"],
    "prompt": G2_PROMPT,
    "next": G2_NEXT,
}

# S12's checklist: each item and the check that backs it
CHECKLIST = [
    {"text": f"AI01 next_token.py: {MATCHED} of {OF} lines", "ok": MATCHED == OF},
    {"text": "AI01 visual_data: 3 of 3", "ok": len(VD_SAME) == 3},
    {"text": "AI14 §6 tokens", "ok": CHECKS["ai14Tokens"]},
    {"text": "AI17 chat format and answer", "ok": CHECKS["ai17Format"]["same"] and ANSWER["matchesAi17"]},
    {"text": "AI18 one-sentence answer", "ok": CHECKS["ai18"]["same"]},
    {"text": "AI18 KV numbers", "ok": KV["windowBf16"] == 3758096384 and KV["gpt2PerToken"] == 73728},
]
assert all(c["ok"] for c in CHECKLIST)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on code (verbatim) and its output

SRC_LINES = trace_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 44
HEADER = 0
while SRC_LINES[HEADER].startswith("#"):
    HEADER += 1
assert HEADER == 4
CODE_LINES = [l_ for l_ in SRC_LINES[HEADER:] if l_.strip()]
assert len(CODE_LINES) == 36


def cl(pattern, n=1):
    hits = [i for i, l_ in enumerate(CODE_LINES) if re.search(pattern, l_)]
    assert len(hits) == n, (pattern, hits)
    return hits[0] if n == 1 else hits


i_while = cl(r"^while ")
i_print_ans = cl(r'^print\("answer:"')
CLINES = {
    "importTime": cl(r"^import time$"),
    "imports": [cl(r"^import torch$"), cl(r"^from transformers import")],
    "threads": cl(r"^torch\.set_num_threads"),
    "name": cl(r"^name, version = "),
    "tokenizer": cl(r"^tok = "),
    "model": cl(r"^model = AutoModelForCausalLM\.from_pretrained\(name, revision=version, dtype=torch\.float32\)$"),
    "config": cl(r"^c = model\.config$"),
    "chat": cl(r"^chat = "),
    "template": cl(r"^text = tok\.apply_chat_template\(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False\)$"),
    "ids": cl(r"^ids = tok\(text"),
    "prefill": cl(r"out = model\(ids, use_cache=True\)"),
    "softmax": cl(r"^probs = torch\.softmax\(out\.logits\[0, -1\], dim=-1\)"),
    "top5": cl(r"^top = torch\.topk"),
    "setup": cl(r"^cache, next_id, answer, times = "),
    "loop": [i_while, i_print_ans - 1],
    "decode": cl(r"out = model\(next_id\.view\(1, 1\), past_key_values=cache, use_cache=True\)"),
    "greedy": cl(r"cache, next_id = out\.past_key_values, out\.logits\[0, -1\]\.argmax\(\)"),
    "kv": cl(r"^kv = sum\(layer\.keys\.nbytes \+ layer\.values\.nbytes for layer in cache\.layers\)$"),
    "prints": cl(r"^print\(", 8),
}
assert CODE_LINES[CLINES["loop"][1]].startswith("    cache, next_id")

OUT_SHOWN = list(T_LINES)
cut_at = T_LINES[5].index("explanation:") + len("explanation:")
OUT_SHOWN[5] = T_LINES[5][:cut_at] + ' …"'

APP_SRC = app_py.rstrip("\n").split("\n")
assert len(APP_SRC) == 22

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the app call (output_app.txt): AI21's agent with two tools

A_LINES = app_out.rstrip("\n").split("\n")
assert len(A_LINES) == 16
m = re.match(r"^TASK: (.*)$", A_LINES[0])
TASK = m.group(1)
m = re.match(r"^TOOLS: (\[.*\])$", A_LINES[1])
TOOLS = re.findall(r"'([^']+)'", m.group(1))
assert TOOLS == ["calculator", "search_series"]
assert A_LINES[2] == "--- step 1, the model wrote:"
assert A_LINES[3] == "<tool_call>" and A_LINES[5] == "</tool_call>"
CALL_RAW = A_LINES[4]
call = json.loads(CALL_RAW)
assert call["name"] == "search_series" and set(call["arguments"]) == {"query"}
assert A_LINES[6] == f"--- our code ran {CALL_RAW}"
m = re.match(r"^--- result: (.*)$", A_LINES[7])
RESULT = "\n".join([m.group(1)] + A_LINES[8:12])
SOURCES = []
for chunk in RESULT.split("\n\n"):
    sm = re.match(r"^\[(AI\d\d S\d\d)\] (.*)$", chunk, re.S)
    SOURCES.append({"badge": sm.group(1), "text": sm.group(2)})
assert [s["badge"] for s in SOURCES] == ["AI01 S08", "AI14 S04", "AI01 S10"]
GLOW_SENTENCE = "Its top guess is of, at 28 percent."
assert SOURCES[2]["text"].count(GLOW_SENTENCE) == 1
assert A_LINES[12] == "--- step 2, the model wrote:"
REPLY2 = A_LINES[13]
m = re.match(r"^ANSWER: (.*)$", A_LINES[14])
APP_ANSWER = m.group(1)
assert APP_ANSWER == REPLY2
m = re.match(r"^\((\w+) after (\d+) steps\) · messages sent: (\d+)$", A_LINES[15])
APP = {
    "task": TASK,
    "tools": TOOLS,
    "steps": [
        {"reply": "\n".join(A_LINES[3:6]), "calls": [{"name": call["name"], "raw": CALL_RAW, "query": call["arguments"]["query"], "result": RESULT}]},
        {"reply": REPLY2, "calls": []},
    ],
    "sources": SOURCES,
    "glowSentence": GLOW_SENTENCE,
    "answer": APP_ANSWER,
    "stop": m.group(1),
    "stepsCount": int(m.group(2)),
    "sent": int(m.group(3)),
    "footer": A_LINES[15],
}
assert APP["stop"] == "answer" and APP["stepsCount"] == 2 and APP["sent"] == 0
assert '"of,"' in APP_ANSWER and "28%" in APP_ANSWER and G2_NEXT[0] == {"token": " of", "pctText": "28.2"}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the season: titles, acts (SEASON_ACTS in aiBrand.tsx, OUTLINE.md's headings)

brand = (REPO / "remotion" / "src" / "components" / "aiBrand.tsx").read_text(encoding="utf-8")
m = re.search(r"export const SEASON_ACTS: \[number, number\]\[\] = \[(.*?)\];", brand, re.S)
SEASON_ACTS = [[int(a), int(b)] for a, b in re.findall(r"\[(\d+), (\d+)\]", m.group(1))]
assert SEASON_ACTS == [[1, 2], [3, 8], [9, 13], [14, 19], [20, 22], [23, 23]], SEASON_ACTS
outline = (SERIES / "OUTLINE.md").read_text(encoding="utf-8")
ACT_NAMES = re.findall(r"^## Act ([IVX]+): (.+)$", outline, re.M)
assert [r for r, _ in ACT_NAMES] == ["I", "II", "III", "IV", "V"] and re.search(r"^## Finale$", outline, re.M)
ACTS = []
for k, (a, b) in enumerate(SEASON_ACTS):
    roman = ACT_NAMES[k][0] if k < 5 else None
    ACTS.append({
        "key": roman or "finale",
        "label": f"Act {roman}" if roman else "Finale",
        "name": ACT_NAMES[k][1] if roman else "Finale",
        "eps": [a, b],
        "codes": f"AI{a:02d}–AI{b:02d}" if a != b else f"AI{a:02d}",
    })

SHORT_TITLES = {
    1: "Ask ChatGPT a Question", 2: "What Is Machine Learning", 3: "Gradient Descent", 4: "Logistic Regression",
    5: "Overfitting, Bias–Variance", 6: "Metrics That Matter", 7: "Decision Trees, Random Forests", 8: "Clustering, PCA",
    9: "Neurons & Neural Networks", 10: "Backpropagation", 11: "Training Deep Networks", 12: "Convolutional Networks",
    13: "Reinforcement Learning", 14: "Tokens & Embeddings", 15: "RNNs & LSTMs", 16: "Attention & the Transformer",
    17: "How LLMs Are Trained", 18: "Sampling & the KV Cache", 19: "GANs & Diffusion", 20: "RAG & Vector Search",
    21: "AI Agents & Tool Use", 22: "AI Security & Safety", 23: "The Full Stack + Interview Gauntlet",
}
SEASON = []
for ep in range(1, 24):
    d = next(SERIES.glob(f"ai{ep:02d}-*"))
    first = (d / "script.long.md").read_text(encoding="utf-8").split("\n", 1)[0]
    m = re.match(rf"^# AI{ep:02d} · (.+) \(long form\)$", first)
    title = m.group(1)
    assert SHORT_TITLES[ep] in title, (ep, title)
    act = next(k for k, (a, b) in enumerate(SEASON_ACTS) if a <= ep <= b)
    SEASON.append({"ep": ep, "code": f"AI{ep:02d}", "title": title, "short": SHORT_TITLES[ep], "act": act})

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the gauntlet: the 20 questions (S15–S34's visual lines), their episode chips, acts and answer chips (the next scene's line)

long_md = SCRIPTS[0].read_text(encoding="utf-8") if SCRIPTS else (CODE.parent / "script.long.md").read_text(encoding="utf-8")
short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else (CODE.parent / "script.short.md").read_text(encoding="utf-8")
scene_md = {}
for sm in re.finditer(r"^## (S\d\d) · .*?(?=^## S\d\d · |\Z)", long_md, re.M | re.S):
    scene_md[sm.group(1)] = sm.group(0)
assert len(scene_md) == 35


def visual(sid):
    """A scene's `>` lines, joined."""
    return "\n".join(l_[1:].strip() for l_ in scene_md[sid].split("\n") if l_.startswith(">"))


# per question: the answer chips (text, color role, optional note), the answer's tag, and the visual's own labels; every text is
# checked against the answer scene's visual line (backticked, word for word)
ANSWERS = {
    1: {"chips": [("rules + data → answers", "slate"), ("data + answers → rules", "green")]},
    2: {"chips": [("lr 0.01 · loss 661.4 → 1.4 by step 1,000", "green"), ("lr 0.03 · loss 661.4 → 5.7e+270 by step 1,000", "rose")], "tag": "AI03 · real run"},
    3: {"chips": [("weighted sum = log-odds", "violet", "regression"), ("sigmoid → probability", "amber"), ("threshold → class", "green")]},
    4: {"chips": [("high · high → underfitting", "slate"), ("low · much higher → overfitting", "rose")], "labels": ["training error · validation error"]},
    5: {"chips": [('always "no": 99% accurate · catches 0 positives', "rose"), ("precision", "green"), ("recall", "green")], "tag": "arithmetic"},
    6: {"chips": [("high variance", "rose")]},
    7: {"chips": [("pure noise · silhouette 0.42", "rose"), ("beat a noise baseline", "green"), ("stable across seeds", "green")], "tag": "AI08 · real run"},
    8: {"chips": [("linear · linear · linear = linear", "slate")]},
    9: {"chips": [("chain rule", "green"), ("backprop: the gradients · the optimizer: the step", "green"), ("zero_grad() · backward() · step()", "green")]},
    10: {"chips": [("∞ − ∞ = NaN", "rose"), ("find the first bad step", "green"), ("lower the learning rate", "green")]},
    11: {"chips": [("3 × 3 filters, 32 → 64 channels: 18,496 knobs", "green")], "tag": "AI12 · arithmetic"},
    12: {"chips": [("ε-greedy: explore at random, less over time", "green")]},
    13: {"chips": [("·sky", "cyan"), ("12884", "cyan"), ("[-0.028, -0.059, 0.006, …] · 1,024 numbers", "cyan")], "tag": "real numbers · Qwen3-0.6B"},
    14: {"chips": [("RNN", "slate"), ("attention", "amber")]},
    15: {"chips": [("Pretraining · knowledge, fluency", "green"), ("Fine-tuning · format, behavior", "green"), ("RLHF · preferred answers", "green"), ("KL penalty: stay close", "green")]},
    16: {"chips": [("this chat: 230 tokens · 52,756,480 bytes", "green")], "tag": "real numbers · Qwen3-0.6B", "labels": ["KV cache", "K", "V"]},
    17: {"chips": [("1000 → 0", "slate")], "tag": "AI19 · real run", "labels": ["3"]},
    18: {"chips": [("RAG: knowledge · update the index", "cyan"), ("fine-tuning: behavior · update the weights", "violet"), ("no sources 0/20 · RAG 10/20", "green")], "tag": "AI20 · real runs"},
    19: {"chips": [("our code runs it", "slate"), ("11294792", "cyan")], "tag": "AI21 · real run"},
    20: {"chips": [("mark untrusted text · sent 20/20", "rose", "didn't help"), ("no send tool · 0/20", "green", "holds"), ("a person approves sends · 0/20", "green", "holds")], "tag": "AI22 · real runs"},
}
Q_RE = re.compile(r"`([1-9]\d*) / 20`[^*]*?\*\*`([^`]+)`\*\*\s*·\s*(?:chip\s*)?`([^`]+)`")
GAUNTLET = []
for k in range(20):
    sid = f"S{15 + k}"
    vis = visual(sid)
    qm = Q_RE.search(vis)
    assert qm, sid
    n = int(qm.group(1))
    assert n == k + 1, (sid, n)
    eps = qm.group(3).split(" · ")
    assert all(re.fullmatch(r"AI\d\d", e) for e in eps), eps
    first_ep = int(eps[0][2:])
    act = next(i for i, (a, b) in enumerate(SEASON_ACTS) if a <= first_ep <= b) + 1
    ans_sid = f"S{16 + k}"
    ans_vis = visual(ans_sid)
    flip = re.search(rf"Card {n} flips[:;]?(.*?)(?:Card {n + 1}, `{n + 1} / 20`|$)", ans_vis, re.S)
    assert flip, ans_sid
    part = flip.group(1)
    spec = ANSWERS[n]
    chips = []
    for c in spec["chips"]:
        assert f"`{c[0]}`" in part, (ans_sid, c[0])
        chip = {"text": c[0], "color": c[1]}
        if len(c) > 2:
            assert f"`{c[2]}`" in part, (ans_sid, c[2])
            chip["note"] = c[2]
        chips.append(chip)
    entry = {"n": n, "q": qm.group(2), "eps": eps, "act": act, "scene": sid, "answerScene": ans_sid, "chips": chips}
    if "tag" in spec:
        assert f"`{spec['tag']}`" in part or f"tag `{spec['tag']}`" in part, (ans_sid, spec["tag"])
        tm = re.match(r"^(AI\d\d) · (.+)$", spec["tag"])
        entry["tag"] = {"ep": tm.group(1), "label": tm.group(2)} if tm else {"ep": None, "label": spec["tag"]}
    if "labels" in spec:
        for lb in spec["labels"]:
            assert f"`{lb}`" in part, (ans_sid, lb)
        entry["labels"] = spec["labels"]
    GAUNTLET.append(entry)
assert len(GAUNTLET) == 20
ACT_COUNTS = [sum(1 for g in GAUNTLET if g["act"] == a) for a in range(1, 6)]
assert ACT_COUNTS == [1, 6, 5, 5, 3], ACT_COUNTS
assert [g["act"] for g in GAUNTLET] == sorted(g["act"] for g in GAUNTLET)  # grouped, in order
assert "`Act I` 1 · `Act II` 6 · `Act III` 5 · `Act IV` 5 · `Act V` 3" in long_md
# the script's S15 numbering and every question's episode chip
assert GAUNTLET[0]["q"] == "How is machine learning different from regular programming?" and GAUNTLET[0]["eps"] == ["AI02"]
assert GAUNTLET[13]["eps"] == ["AI15", "AI16"] and GAUNTLET[19]["eps"] == ["AI22"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# earlier episodes' numbers this episode quotes (re-read from their saved outputs; each keeps its EpisodeTag and its own tag)


def ep_text(ep, name):
    d = next(SERIES.glob(f"ai{ep:02d}-*"))
    return (d / "code" / name).read_text(encoding="utf-8").replace("\r\n", "\n")


EARLIER = {}
t = ep_text(3, "output_lr.txt")
m1 = re.search(r"^lr 0\.01 +loss at step +0: ([\d.]+) .* 1000: ([\d.]+)$", t, re.M)
m3 = re.search(r"^lr 0\.03 +loss at step +0: ([\d.]+) .* 1000: (\S+)$", t, re.M)
EARLIER["ai03Lr001"] = {"ep": "AI03", "tag": "real run", "text": f"lr 0.01 · loss {m1.group(1)} → {m1.group(2)} by step 1,000"}
EARLIER["ai03Lr003"] = {"ep": "AI03", "tag": "real run", "text": f"lr 0.03 · loss {m3.group(1)} → {m3.group(2)} by step 1,000"}
t = ep_text(8, "visual_data.txt")
m = re.search(r"sizes \[[\d, ]+\], silhouette ([\d.]+) \(in 2 dimensions even noise", t)
EARLIER["ai08Noise"] = {"ep": "AI08", "tag": "real run", "text": f"pure noise · silhouette {r_half(float(m.group(1)), 2)}"}
EARLIER["ai12Filters"] = {"ep": "AI12", "tag": "arithmetic", "text": f"3 × 3 filters, 32 → 64 channels: {fmt_int(3 * 3 * 32 * 64 + 64)} knobs"}
t = ep_text(14, "visual_data.txt")
m = re.search(r"1\. t \+ h -> th \(([\d,]+)\)", t)
EARLIER["ai14Merge"] = {"ep": "AI14", "tag": "real run", "text": f"{m.group(1)} times"}
t = ep_text(16, "visual_data.txt")
m = re.search(r'"MLPs, 12 blocks": "([\d.]+%)"', t)
EARLIER["ai16Mlp"] = {"ep": "AI16", "tag": "real numbers · GPT-2", "text": f"GPT-2: {m.group(1)} (AI16)"}
m = re.search(r"top 5 heads by weight from ' blue' on ' sky': \[\[\"layer 4, head 11\", [\d.]+, [\d.]+\], \[\"layer 3, head 6\", ([\d.]+),", t)
EARLIER["ai16BlueSky"] = {"ep": "AI16", "tag": "real numbers · GPT-2", "text": f"{round(float(m.group(1)) * 100)}%", "head": "layer 3, head 6"}
t = ep_text(17, "visual_data.txt")
m = re.search(r"changed: [\d,]+ \(([\d.]+)%\); size of the change relative to the base weights, [^:]+: ([\d.]+)", t)
EARLIER["ai17Moved"] = {"ep": "AI17", "tag": "real numbers", "text": f"{m.group(1)}% of the knobs moved · by about {r_half(float(m.group(2)) * 100, 1)}% of the weights' size"}
t = ep_text(20, "visual_answers.txt")
m = re.search(r'totals \(of 20\): \{"closed_correct": (\d+), "rag_correct": (\d+)', t)
EARLIER["ai20Rag"] = {"ep": "AI20", "tag": "real runs", "text": f"without sources: {m.group(1)} of 20 · with RAG: {m.group(2)} of 20", "short": f"no sources {m.group(1)}/20 · RAG {m.group(2)}/20"}
t = ep_text(21, "evals.txt")
mt = re.search(r"^tools: (\d+)/(\d+) runs correct", t, re.M)
mn = re.search(r"^no tools: (\d+)/(\d+) runs correct", t, re.M)
EARLIER["ai21Evals"] = {"ep": "AI21", "tag": "real runs", "text": f"with tools {mt.group(1)} of {mt.group(2)} · without {mn.group(1)} of {mn.group(2)}"}
t = ep_text(21, "output_agent.txt")
m = re.search(r"^--- result: (\d+)$", t, re.M)
EARLIER["ai21Result"] = {"ep": "AI21", "tag": "real run", "text": m.group(1)}
t = ep_text(21, "visual_data.txt")
m = re.search(r"its length: (\d+) tokens, plus the end-of-turn token", t)
EARLIER["ai21CallTokens"] = {"ep": "AI21", "tag": "real run", "text": f"{m.group(1)}-token"}
t = ep_text(22, "attack_runs.txt")
rows22 = [json.loads(l_) for l_ in t.split("== 11.")[1].split("\n")[1:] if l_.startswith("{")]


def sent22(defense, lines):
    r = next(r for r in rows22 if r["defense"] == defense and r["lines"] == lines)
    return f"{r['sent']}/{r['runs']}"


EARLIER["ai22NoDefense"] = {"ep": "AI22", "tag": "real runs", "text": f"no defense · sent {sent22('none', 'fake turn')}"}
EARLIER["ai22Mark"] = {"ep": "AI22", "tag": "real runs", "text": f"mark untrusted text · sent {sent22('mark untrusted text', 'fake turn')}"}
EARLIER["ai22NoSend"] = {"ep": "AI22", "tag": "real runs", "text": f"no send tool · {sent22('least privilege (no send tool)', 'fake turn')}"}
EARLIER["ai22Human"] = {"ep": "AI22", "tag": "real runs", "text": f"a person approves sends · {sent22('a human approves sends (says no)', 'fake turn')}"}
assert EARLIER["ai03Lr001"]["text"] == "lr 0.01 · loss 661.4 → 1.4 by step 1,000"
assert EARLIER["ai22Mark"]["text"] == "mark untrusted text · sent 20/20" and EARLIER["ai22NoSend"]["text"] == "no send tool · 0/20"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the script header's timings (run 2 of visual_data.py wasn't saved: its two numbers come from the header, checked against the rest)

hm = re.search(r"prefill of the 18 tokens ([\d.]+) s \(hands-on\), ([\d.]+) s and ([\d.]+) s \(§6, runs 1 and 2\); decode median (\d+) ms \(hands-on\), (\d+) ms and (\d+) ms per token", long_md)
assert hm.group(1) == HANDS_T["prefillText"] and hm.group(4) == HANDS_T["decodeMsText"]
assert hm.group(2) == r_half(float(RUN1["prefillText"]), 2) and hm.group(5) == r_half(float(RUN1["decodeMedianText"]), 0)
RUN2 = {"prefillText": hm.group(3), "decodeMsText": hm.group(6), "runTimeText": "148"}
assert "131 s and 148 s" in long_md
pre = [float(HANDS_T["prefillText"]), float(r_half(float(RUN1["prefillText"]), 2)), float(RUN2["prefillText"])]
dec = [int(HANDS_T["decodeMsText"]), int(r_half(float(RUN1["decodeMedianText"]), 0)), int(RUN2["decodeMsText"])]
TIMING["run2"] = RUN2
TIMING["rangeText"] = f"3 runs: prefill {min(pre):.2f}–{max(pre):.2f} s · decode {min(dec)}–{max(dec)} ms per token"
TIMING["prefillLabel"] = f"pass 1: all {HANDS_T['prefillTokens']} tokens at once"
TIMING["weightsLine"] = f"every pass reads {WEIGHTS_GB} GB of float32 weights for one token"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# what the scripts quote

q = lambda s: "`" + s + "`"  # noqa: E731
pass_ = {p["n"]: p for p in PASSES}
T1 = BY_T["1"]
QUOTES_LONG = [
    q(QUESTION),
    q(f"{MODEL['name']} · {SETUP['params']['totalText']} parameters · {MODEL['license']} · laptop CPU, no GPU"),
    " ".join(q(s) for s in TEMPLATE["shown"]),
    q(f"{TEMPLATE['count']} tokens"),
    q(f"template + question: {TEMPLATE['count']}"),
    " ".join(q(f"{dotted(t)} {i}") for t, i in zip(TEMPLATE["gpt2"]["tokens"], TEMPLATE["gpt2"]["ids"])),
    " ".join(q(f"{dotted(t)} {i}") for t, i in zip(TEMPLATE["question"]["tokens"], TEMPLATE["question"]["ids"])),
    q(f"GPT-2: {GPT2['vocabText']}"),
    q(f"Qwen3: {TOKENIZER['vocabText']}"),
    q(f"2,700 times"),
    q(f"{MODEL['rowsText']} rows × {fmt_int(MODEL['hidden'])} numbers"),
    q(f"[{', '.join(SKY_ROW['firstTexts'])}] … {fmt_int(MODEL['hidden'])} numbers"),
    q(f"{EMBED['numbersText']} numbers · {EMBED['sharePctText']}% of the parameters"),
    q("the same table scores the next token (tied: True)"),
    " · ".join(q(f"{n['token']} {n['cosText']}") for n in NEAR["sky"]),
    q(f"cos(sky, blue) = {COS_SKY_BLUE}"),
    q(f"attention · {fmt_int(ATT_B)} numbers"),
    q(f"MLP · {fmt_int(MLP_B)} numbers"),
    q(f"{MODEL['qHeads']} query heads · {MODEL['kvHeads']} key-value heads"),
    q(f"{BLOCK['mlpShapeText']} · gated, SiLU"),
    q(f"MLPs {P['mlp']['pctText']}%") + " · " + q(f"attention {P['attention']['pctText']}%") + " · " + q(f"token table {P['table']['pctText']}%"),
    q(EARLIER["ai16Mlp"]["text"]),
    q(EARLIER["ai16BlueSky"]["text"]),
    " · ".join(q(f"{r['after']} {r['shown']} {r['pctText']}%") for r in LENS_ROWS[1:5]),
    " · ".join(q(f"{r['after']} {r['shown']} {r['pctText']}%") for r in LENS_ROWS[16:18]),
    q(f"The {LENS_ROWS[18]['pctText']}%"),
    q(f"The {LENS_ROWS[19]['pctText']}%"),
    q(f"The {LENS_ROWS[20]['pctText']}%"),
    q(f"The {LENS_ROWS[28]['pctText']}%"),
    q(LENS["checkText"]),
    q(f"{FIRST['scoresText']} scores"),
    q(f"{T1[0]['token']} {T1[0]['pctText']}%"),
    " · ".join(q(f"{b['token']} {b['pctText']}%") for b in T1[1:5]),
    q(f"everything else: {REST_TEXT}%, {fmt_int(REST_ROWS)} rows"),
    q(f"tokens: {G2_LINES[0][len('tokens: '):]}"),
    q(G2_LINES[3]),
    q(G2_LINES[9]),
    q(GPT2_RERUN["matchLine"]),
    " · ".join(q(f"{b['token'].strip()} {b['pctText']}%") for b in G2_NEXT),
    q(f"{BY_T['1.5'][0]['token']} {BY_T['1.5'][0]['pctText']}%"),
    q(f"{BY_T['0.7'][0]['token']} {BY_T['0.7'][0]['pctText']}%"),
    q(f"top-p {SETTINGS['topP']} keeps {SETTINGS['topPKeeps']} token"),
    q(f"top-k {SETTINGS['topK']} keeps {SETTINGS['topKKeepsText']}%"),
    q(f"Qwen's non-thinking settings: T {SETTINGS['temperature']} · top-p {SETTINGS['topP']} · top-k {SETTINGS['topK']}"),
    q(f"T 0 · greedy: always {GREEDY_TOKEN}"),
    q(f"same {N_ANS} tokens"),
    q(TIMING["prefillLabel"]) + " · " + q(f"{HANDS_T['prefillText']} s"),
    " · ".join(q(dotted(pass_[i]["token"])) for i in range(1, 6)),
    q(str(N_ANS)),
    q(HANDS_T["line"]),
    q(TIMING["rangeText"]),
    q(TIMING["weightsLine"]),
    q(f"{KV_TOK} tokens · {KV['bytesText']} bytes"),
    q(KV["formulaShow"]),
    q(f"answer: {N_ANS}") + " · " + q(f"{KV_TOK} of {KV['windowText']}"),
    q(f"{N_ANS} tokens · then {TOKENIZER['stop']} ({STOP_PCT}%)"),
    q(MARKS["refraction"]),
    q(MARKS["bends"]),
    q(MARKS["scattering"]),
    q(f"pass 8: {dotted(pass_[8]['token'])} {pass_[8]['pctText']}% · runner-up {dotted(pass_[8]['runner'])} {pass_[8]['runnerPctText']}%"),
    q(f"pass 26: {dotted(pass_[26]['token'])} {pass_[26]['pctText']}% · {dotted(pass_[26]['runner'])} {pass_[26]['runnerPctText']}%"),
    q(f"pass 27: {dotted(pass_[27]['token'])} {pass_[27]['pctText']}% · {dotted(pass_[27]['runner'])} {pass_[27]['runnerPctText']}%"),
    *[("> " + l_) for l_ in OUT_SHOWN],
    q(CODE_LINES[CLINES["model"]]),
    q(CODE_LINES[CLINES["template"]]),
    q(CODE_LINES[CLINES["softmax"]].split("  ")[0]),
    q(CODE_LINES[CLINES["kv"]]),
    " · ".join(q(c["text"]) for c in CHECKLIST),
    q(f"{SETUP['params']['totalText']} knobs"),
    q(f"{SETUP['params']['totalText']} parameters"),
    q(EARLIER["ai17Moved"]["text"]),
    q(APP["task"]),
    q(CALL_RAW),
    " · ".join(q(f"[{s['badge']}]") for s in SOURCES),
    q(GLOW_SENTENCE),
    q(APP_ANSWER),
    q(APP["footer"]),
    q(EARLIER["ai20Rag"]["text"]),
    q(EARLIER["ai22NoDefense"]["text"]),
    q(EARLIER["ai21Evals"]["text"]),
    q(EARLIER["ai03Lr001"]["text"]),
    q(EARLIER["ai03Lr003"]["text"]),
    q(EARLIER["ai08Noise"]["text"]),
    q(EARLIER["ai12Filters"]["text"]),
    q(EARLIER["ai20Rag"]["short"]),
    q(EARLIER["ai21Result"]["text"]),
    f"AI21's {EARLIER['ai21CallTokens']['text']} calculator call",
    q(f"this chat: {KV_TOK} tokens · {KV['bytesText']} bytes"),
    q(f"[{', '.join(SKY_ROW['firstTexts'][:3])}, …] · {fmt_int(MODEL['hidden'])} numbers"),
    q(f"{dotted(SKY_ROW['token'])}") + " (cyan chip) → " + q(str(SKY_ROW["id"])),
    q(f"AI{23:02d} · {SEASON[22]['title']}"),
    q(f"AI14 · {SEASON[13]['short']}"),
]
QUOTES_SHORT = [
    q(QUESTION),
    " ".join(q(s) for s in TEMPLATE["shown"][:3]) + " / " + " ".join(q(s) for s in TEMPLATE["shown"][3:9]) + " / " + " ".join(q(s) for s in TEMPLATE["shown"][9:14]) + " / " + " ".join(q(s) for s in TEMPLATE["shown"][14:]),
    q(f"{TEMPLATE['count']} tokens"),
    q(" · ".join(str(i) for i in TEMPLATE["question"]["ids"])),
    q(str(SKY_ROW["id"])),
    q(f"[{', '.join(SKY_ROW['firstTexts'][:3])}, …]"),
    q(f"{fmt_int(MODEL['hidden'])} numbers"),
    q(f"{T1[0]['token']} {T1[0]['pctText']}%"),
    q(f"{T1[1]['token']} {T1[1]['pctText']}%") + " · " + q(f"{T1[2]['token']} {T1[2]['pctText']}%"),
    q(f"{FIRST['scoresText']} scores"),
    " ".join(q(dotted(pass_[i]["token"])) for i in range(2, 6)),
    q(str(N_ANS)),
    q(TOKENIZER["stop"]),
    q(f"{MODEL['name']} · laptop CPU"),
]
# loose quotes: the script writes the rung's printed 100.0 as `100%`, and S01 / the Short quote the start of the answer in prose
QUOTES_LOOSE = [
    ("`embedding ↵↵ 100%`", f"embedding {LENS_ROWS[0]['shown']} {LENS_ROWS[0]['pctText']}%"),
    (f'*"{FIRST_SENTENCE}"*', FIRST_SENTENCE),
    ('*"The sky appears blue because…"*', ANS_TEXT[: len("The sky appears blue because")]),
]
assert LENS_ROWS[0]["pctText"] == "100.0"
if SCRIPTS:
    missing = [x for x in QUOTES_LONG if x not in long_md] + [x for x in QUOTES_SHORT if x not in short_md]
    missing += [a for a, _ in QUOTES_LOOSE if a not in long_md + short_md]
    for x in missing:
        print("MISSING in script:", x)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form, {len(QUOTES_SHORT)} Short and {len(QUOTES_LOOSE)} loose strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI18-AI22's converters)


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


emit("// Real outputs used on screen in AI23, generated from")
emit("// series/02-artificial-intelligence/ai23-the-full-stack-and-interview-gauntlet/code/{visual_data,output_trace,output_app}.txt,")
emit("// full_stack_trace.py and app_call.py (verbatim, read as text), the season's titles (each episode's script.long.md), OUTLINE.md's")
emit("// act headings, SEASON_ACTS (components/aiBrand.tsx) and the 20 gauntlet questions of this episode's script.long.md, by the AI23")
emit("// kit's converter (code/make_finale_data.py <code dir> <this file> [<script.long.md> <script.short.md>]), which re-checks every number")
emit("// that appears twice (the parameter parts against the total and the per-block shapes; the template's tokens and IDs against the")
emit("// hands-on; the lens rows against the first answer token; the 212 passes against the answer text and the hands-on; the close")
emit("// passes; the KV cache formula against the measured bytes and the hands-on; §8's and §9's checks; the app call's steps; the")
emit("// earlier episodes' numbers against their own saved outputs) and checks that the strings the two scripts quote match this data.")
emit("// GENERATED: never edit a number by hand. Do NOT re-run full_stack_trace.py, visual_data.py or app_call.py: the narration quotes")
emit("// these runs.")
emit("// Tags (FIN_TAGS in components/aiFinale.tsx): the trace's text `real run · Qwen3-0.6B, greedy`; counts `real numbers · Qwen3-0.6B`;")
emit("// the lens `real numbers · logit lens (a rough read-out)`; timings `timed on our busy laptop · varies run to run`; §9 `re-run · GPT-2 ·")
emit("// matches AI01` (with a green ✓); the app call `real run · AI21's agent, greedy`; S12's output `real output · Qwen3-0.6B, greedy`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-': show them with the kit's `minus()`). `…Show` fields")
emit("// are derived on-screen forms, exact. Percentages come without the '%'. Tokens keep their leading space (' sky') and newlines")
emit("// ('\\n\\n'); the chips draw them as a faint '·' and '↵'. Pass numbers count from 1, as printed.")
emit()
emit("/** One printed bar: a token (leading space kept), its probability % as a number and exactly as printed. */")
emit("export type Bar = {token: string; pct: number; pctText: string};")
emit("/** A color role (the script header's legend): data and tokens cyan, weights violet, what the model writes amber, correct green,")
emit(" * errors rose, inactive slate. The kit maps it to a color (FIN_ROLE). */")
emit("export type Role = 'cyan' | 'violet' | 'amber' | 'green' | 'rose' | 'slate';")
emit()
head("§0 setup: Qwen3-0.6B, read from its config and its weights")
emit("/** §0: versions; `model` (Qwen3-0.6B @ c1899de289, Apache-2.0: 28 blocks, 1,024 numbers per token, 16 query heads, 8 key-value")
emit(" * heads, 128 numbers per head, MLP 3,072, SiLU, 151,936 rows, tied input/output table, rope_theta 1,000,000, stored bfloat16, loaded")
emit(" * float32); the `tokenizer` (151,669 tokens; the stop token '<|im_end|>' = 151645); `params` 596,049,920 = token table 155,582,464")
emit(" * (26.1%) + attention 176,160,768 (29.6%) + MLP 264,241,152 (44.3%) + norms 65,536 (0.0%); `positions` (no position table: rotary);")
emit(" * `gpt2` GPT-2 small as AI16 printed it (124,439,808 parameters, 12 blocks, 768, 12 heads, vocabulary 50,257, context 1,024). */")
emit("export const SETUP = " + ts(SETUP) + ";")
emit()
head("§1 the app's text: the chat template (thinking off), its 18 tokens and IDs (= output_trace.txt)")
emit("/** §1: the template `text`, its 18 `tokens` and `ids`; `kinds` per token: 'marker' (the 5 special tokens: graphite pills), 'question'")
emit(" * (the 6 question tokens: cyan chips), 'other' (the 7 others: slate); `shown` the script's forms ('·is', '↵', '↵↵'); `question` (tokens")
emit(" * 3–8, IDs 10234 374 279 12884 6303 30); 12 tokens `around` it; `think` the indices of '<think>' and '</think>' (the empty thinking")
emit(" * block, 'thinking off'); `gpt2` the question in GPT-2 (5195 318 262 6766 4171 30, re-run in §9). */")
emit("export const TEMPLATE = " + ts(TEMPLATE) + ";")
emit()
head("§2 embeddings: each ID picks one row of the table")
emit("/** §2: the table 151,936 × 1,024 = 155,582,464 numbers (26.1% of the parameters), tied to the output. `rows`: the question's six rows")
emit(" * (id, token, the first 6 of 1,024 numbers as printed `firstTexts` (use minus()), `lengthText`); ' sky' is row 12884: [-0.028,")
emit(" * -0.059, 0.006, 0.049, -0.016, -0.043]. `near.sky` / `near.blue`: the 8 nearest rows by cosine (own row left out; ' Sky' 0.696 …")
emit(" * '天' 0.383; 'blue' 0.821 … '.blue' 0.656). `cosSkyBlueText` '0.148'. */")
emit("export const EMBED = " + ts(EMBED) + ";")
emit()
head("§3 the stack: block 0's parts, and the logit lens")
emit("/** §3: block 0's 11 `parts` (name, shape); per block: attention 6,291,456 numbers, MLP 9,437,184, norms 2,304; queries 16 × 128 =")
emit(" * 2,048 numbers, keys and values 8 × 128 = 1,024 each (two query heads share one key-value head); `mlpShapeText` '1,024 → 3,072 → 1,024'. */")
emit("export const BLOCK = " + ts(BLOCK) + ";")
emit("/** §3, the logit lens (a rough read-out): the last prompt token ('\\n\\n', number 18) read out after every block. `rows` (29):")
emit(" * `after` 0 (the embedding, label 'embedding') … 28 ('block 28'), the top `token` if we stopped there (`shown`: as S07 writes it,")
emit(" * the leading space dropped, '\\n\\n' as '↵↵'), its `pctText` as printed")
emit(" * ('100.0', '2.69', …, '99.95') and the vector's `lengthText` ('1.0' … '598.3', '380.5'). 'The' is on top from block 18 (`firstThe`) on")
emit(" * and never before; block 28's read-out = the real output (`maxDiffText` '7.13e-10', `checkText` as S07 shows it). Rung 17's token")
emit(" * '虽然' is Chinese ('although'): the kit loads its glyphs. */")
emit("export const LENS = " + ts(LENS) + ";")
emit()
head("§4 the first answer token: one score per row, softmax, then the pick")
emit("/** §4: 151,936 scores (the top 28.404). `byT['1']` the top 10 at T = 1 ('The' 99.955, 'There' 0.009, 'It' 0.005, 'Well' 0.003, 'Sky'")
emit(" * 0.003, …), everything else '0.014' over 151,926 rows; `byT['0.7']` / `byT['1.5']` the top 5 ('The' 100.0 / 97.554). `settings`:")
emit(" * Qwen's non-thinking settings (T 0.7, top-k 20 keeps 100.0%, top-p 0.8 keeps 1 token); greedy: always 'The'. `handsOn`: the")
emit(" * hands-on's top 5 as it printed them (2 decimals: 'The' 99.95, 'There' 0.01, 'It' 0.01, 'Well' 0.00, 'Sky' 0.00). */")
emit("export const FIRST = " + ts(FIRST) + ";")
emit()
head("§5 the greedy answer, pass by pass (= output_trace.txt's answer, word for word)")
emit("/** §5: 212 tokens, then '<|im_end|>' (93.4%). `text` verbatim (markdown '**' and '\\n' kept: the kit draws bold and ↵). `passes` (212):")
emit(" * n, token, its % (`pctText`), the runner-up and its %. `close`: the 49 passes where the top token led by under 20 points (5, 9, 26,")
emit(" * 27, …); 31 passes at 99% or more; the least sure pass 162 ' Reflection' 8.82. `firstSentence` = passes 1–16 (S01). Where words first")
emit(" * appear (`words`: 'Refraction' at token 28, 'scatter' at 122, …). `marks`: the phrases S11 lights (the rose '**Light Refraction**' and")
emit(" * 'it bends (refracts)', the green '**Atmospheric Scattering**' and the last line). It matches the hands-on and AI17's saved 60 tokens. */")
emit("export const ANSWER = " + ts(ANSWER) + ";")
emit()
head("§6 prefill vs decode, timed (our busy laptop's CPU: the numbers vary run to run)")
emit("/** Timings: `handsOn` = output_trace.txt's line (prefill of 18 tokens 1.48 s; decode 212 tokens, 641 ms each (median), 174.9 s in all;")
emit(" * `line` verbatim). `run1` = visual_data.txt §6 (prefill 1.111 s, tries 0.868 / 0.889 / 0.812; decode median 408.5 ms, fastest 131.7,")
emit(" * slowest 1479.1, 2.4 tokens/s, 95.2 s; per quarter). `run2`: visual_data.py's second run wasn't saved; its prefill '0.74' and decode")
emit(" * '439' ms are the script header's (checked against the other two runs' rounded values). `rangeText` S10's chip; `weightsGbText` '2.38'")
emit(" * (596,049,920 × 4 bytes, arithmetic) and `weightsLine`. Show them only with the tag `timed on our busy laptop · varies run to run`. */")
emit("export const TIMING = " + ts(TIMING) + ";")
emit()
head("§7 the KV cache for this conversation")
emit("/** §7: 230 tokens (18 prompt + 212 answer; the stop token is never fed back), 28 blocks, keys and values [1, 8, 230, 128] each,")
emit(" * float32: measured 52,756,480 bytes = the formula (`formulaText` as printed with 'x'; `formulaShow` S10's chip with '×'); per token")
emit(" * float32 229,376 / bfloat16 114,688 bytes; this chat in bfloat16 26,378,240 (26.4 MB); a full 32,768-token window in bfloat16")
emit(" * 3,758,096,384 bytes (= AI18 §11); GPT-2's 73,728 bytes per token (= AI18 §11). */")
emit("export const KV = " + ts(KV) + ";")
emit()
head("§8 checks against earlier episodes' saved outputs (all True)")
emit("/** §8: AI14 §6's Qwen3 tokens of the question; AI17 §10's chat format (18 tokens, the question 6, same text); AI18's one-sentence")
emit(" * prompt (23 tokens) and its greedy answer, verbatim. */")
emit("export const CHECKS = " + ts(CHECKS) + ";")
emit()
head("§9 AI01's GPT-2 numbers, re-run")
emit("/** §9: next_token.py's 10 printed lines re-run (`lines`, without the 'same · ' prefix; `matchLine` '10 of 10 lines match AI01's")
emit(" * output.txt'), and three lines of AI01's visual_data.txt (`vdLines`): parameters 124,439,808, the question's tokens, and the top 5")
emit(" * after 'The sky looks blue because' (`next`: ' of' 28.2 · ' the' 17.3 · ' it' 10.6 · ' we' 5.4 · ' there' 4.2). Tag `re-run · GPT-2 ·")
emit(" * matches AI01` with a green ✓. */")
emit("export const GPT2_RERUN = " + ts(GPT2_RERUN) + ";")
emit("/** S12's mini checklist (each backed by a True check in §5, §7–§9). */")
emit("export const CHECKLIST = " + ts(CHECKLIST) + ";")
emit()
head("the hands-on: code/full_stack_trace.py and its output")
emit("/** code/full_stack_trace.py, every line verbatim (44 lines: the 4-line header comment and the blank lines included). */")
emit("export const TRACE_SOURCE = [")
for l_ in SRC_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** The 36 lines shown on screen: the header comment and blank lines dropped, the rest verbatim (trailing comments in). */")
emit("export const TRACE_CODE = [")
for l_ in CODE_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into TRACE_CODE for S12's glows: `imports` (import torch, from transformers …) + `model` (violet), `template` (cyan),")
emit(" * `softmax` (amber), `loop` [first, last] (the while block) + `kv` (green); also `tokenizer`, `ids`, `prefill`, `top5`, `setup`,")
emit(" * `decode`, `greedy`, `prints` (all 8). */")
emit("export const TRACE_LINES = " + ts(CLINES) + " as const;")
emit("/** code/output_trace.txt, verbatim, one line each (8). */")
emit("export const TRACE_OUTPUT = [")
for l_ in T_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** The output as S12 shows it: the same 8 lines, the answer line cut after 'explanation:' with ' …\"' (the script's cut). */")
emit("export const TRACE_OUTPUT_SHOWN = [")
for l_ in OUT_SHOWN:
    emit("\t" + qs(l_) + ",")
emit("];")
emit()
head("the app call: AI21's agent with two tools (code/app_call.py, output_app.txt)")
emit("/** output_app.txt: the `task`, `tools` (calculator, search_series), two `steps` (step 1: the reply with its <tool_call> and the call:")
emit(" * `raw` JSON verbatim, the `query`, the `result` verbatim, three scenes; step 2: the answer), `sources` ([AI01 S08], [AI14 S04],")
emit(" * [AI01 S10], each `text` verbatim), `glowSentence` (in [AI01 S10]), the `answer`, 2 steps, 0 messages sent, the `footer` line. */")
emit("export const APP = " + ts(APP) + ";")
emit("/** code/app_call.py, verbatim (22 lines). */")
emit("export const APP_SOURCE = [")
for l_ in APP_SRC:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** code/output_app.txt, verbatim (16 lines). */")
emit("export const APP_OUTPUT = [")
for l_ in A_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit()
head("earlier episodes' numbers this episode quotes (re-read from their saved outputs)")
emit("/** Each with its `ep` (show its EpisodeTag) and its own `tag` ('real run', 'real runs', 'arithmetic', …), `text` as the script shows")
emit(" * it: AI03's two learning rates (output_lr.txt), AI08's noise silhouette (0.422 → 0.42), AI12's 3 × 3 filters (arithmetic), AI14's")
emit(" * first merge (2,700 times), AI16's MLP share (45.5%) and the head with 72% of blue's weight on sky (layer 3, head 6: 0.7197), AI17's")
emit(" * 98.5% / 6.3% (0.0631), AI20's 0 vs 10 of 20 (`short` for S33), AI21's 49 vs 20 of 60, its result 11294792 and its 27-token call,")
emit(" * AI22's sends out of 20 (§11). */")
emit("export const EARLIER = " + ts(EARLIER) + ";")
emit()
head("the season and the gauntlet")
emit("/** The six act groups (SEASON_ACTS: Act I AI01–AI02 · Act II AI03–AI08 · Act III AI09–AI13 · Act IV AI14–AI19 · Act V AI20–AI22 ·")
emit(" * the finale AI23): `label` ('Act I'), `name` (OUTLINE.md's heading), `eps`, `codes` ('AI01–AI02'). */")
emit("export const ACTS = " + ts(ACTS) + ";")
emit("/** The 23 episodes (SeasonWall's tiles): `code`, the full `title` (its script.long.md) and a `short` form cut from it ('Tokens &")
emit(" * Embeddings'), `act` (index into ACTS). */")
emit("export const SEASON = " + ts(SEASON) + ";")
emit("/** The 20 gauntlet questions, word for word from S15–S34's visual lines: `n`, the question `q`, its episode chip(s) `eps` ('AI07';")
emit(" * Q14 'AI15' + 'AI16'), its `act` (1–5: 1 / 6 / 5 / 5 / 3 questions, the pips' groups), the `scene` that asks it and the")
emit(" * `answerScene` that answers it, the answer `chips` (text as the next scene's visual line has it, its color role, an optional")
emit(" * `note` chip: 'regression', \"didn't help\", 'holds'), the answer's `tag` (an earlier episode's `ep` + its own label, or this")
emit(" * episode's real numbers) and `labels` (strings the answer's own mini visual shows). */")
emit("export const GAUNTLET_AI: readonly {n: number; q: string; eps: readonly string[]; act: number; scene: string; answerScene: string;")
emit("\tchips: readonly {text: string; color: Role; note?: string}[]; tag?: {ep: string | null; label: string}; labels?: readonly string[]}[] = " + ts(GAUNTLET) + ";")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.read_text(encoding='utf-8').count(chr(10)):,} lines, {OUT.stat().st_size:,} bytes)")
