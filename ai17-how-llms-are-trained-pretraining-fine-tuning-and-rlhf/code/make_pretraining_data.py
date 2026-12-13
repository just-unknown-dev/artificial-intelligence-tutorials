# AI17: convert the episode's real outputs into remotion/src/episodes/ai17/data.ts.
# Parses visual_data.txt (sections 0-13), output_base_vs_chat.txt and the hands-on base_vs_chat.py (verbatim), plus the
# made-up training data from visual_data.py's source (the SFT pairs, the DPO pairs, the probe questions: literal lists, read as
# text with ast, never run), and re-checks them against each other wherever a number appears twice:
#   §0  identical + changed = all 596,049,920; their percentages; the embedding table = 151,936 x 1,024; base and chat configs;
#   §1  the surprise table = -ln p; each position's surprise ~ -ln p (p is rounded); rank 1 <=> the top guess is the real token;
#       the 12 next tokens joined = the sentence; the loss = the mean of the 12 printed surprises; perplexity = e^loss;
#       ln 50,257 = 10.825; the logits shape = 13 x 50,257; the shuffled order (not printed) recomputed exactly as visual_data.py
#       did it (torch.randperm(11) with manual_seed(0); the same torch version as §0 prints; no model is run);
#   §2  617 = 556 + 61 paragraphs; 30,665 = 27,643 + 3,022 tokens;
#   §3  1,000 x 32 x 64 = 2,048,000 tokens read (~74 passes over 27,643); ln 3,230 = 8.080; the lowest held-out point = 5.079 at
#       step 150; the end points = 0.251 / 7.908; the parameter count = §5's width-128 run;
#   §4  6 x N x D for ours, GPT-3 and Qwen3; GPT-3 / ours from the paper's 3.14e23; tokens per parameter;
#   §5  each run line = its summary row; the data runs' 27,643 = §2; the full-data width-64 run = the size run; Kaplan's L(N);
#   §6  = §3's end losses; §7 the 28 pairs = the printed examples; 124,439,808 = §0;
#   §8  768 x 2304, A + B, x 12, 0.24%, the optimizer memory (12 bytes per trained number) and the weights (4 bytes), MiB;
#       LoRA's first four answers = the full fine-tune's;
#   §9  the 12 + 6 pairs = the .py's; the trace's right counts; the held-out lines = the .py's questions; the adapter size = §8;
#   §10 the hands-on answers and chat format = output_base_vs_chat.txt; 596,049,920 = §0; the chat format's 18 tokens (the split
#       is AI18's printed tokenization of the same template, cross-checked: joined = the printed format, 6 question tokens, the
#       special tokens' IDs = §10's);
#   §11 'wait' appears once, '0.05' in the text, no '</think>'; §12 / §13 the questions = the .py's; 4 of 4 kept, 1 of 4 agreed.
# With the two script files it also checks that the strings the scripts quote (chips, counters, readouts, answers, the hands-on's
# output) are exactly what the data gives.
#
# Do NOT re-run visual_data.py or base_vs_chat.py: the narration was written against these saved outputs. This only reads them.
#
#   python -I make_pretraining_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Standard library, plus torch only for the shuffled order of §1 (the AI venv has the torch §0 prints).

import ast
import json
import math
import re
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]


def read(name, base=CODE):
    return (base / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
out_bvc = read("output_base_vs_chat.txt")
bvc_py = read("base_vs_chat.py")
vd_py = read("visual_data.py")
# AI18's saved output prints the same chat template's tokens (its question is longer): the split of AI17's 18 tokens
ai18_vd = read("visual_data.txt", CODE.parent.parent / "ai18-inside-an-llm-answer-context-sampling-and-the-kv-cache" / "code")

# ── sections ────────────────────────────────────────────────────────────────────────────────────────────
sec = {}
cur = None
for line in vd.split("\n"):
    m = re.match(r"^== (\d+)\. (.*) ==$", line)
    if m:
        cur = int(m.group(1))
        sec[cur] = []
        continue
    if cur is not None and line.strip() and not line.startswith("(visual_data.py ran"):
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
    """The same JSON with every number kept as its printed text ('0.1', '8.13'); strings stay strings."""
    return json.loads(jspan(line, marker), parse_float=str, parse_int=str)


PYSTR = r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\""


def pystr(s):
    """A Python repr string literal ('…' or "…") as printed → its text."""
    v = ast.literal_eval(s)
    assert isinstance(v, str), s
    return v


def inum(s):
    return int(str(s).replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def close(a, b, tol):
    return abs(a - b) <= tol


def ppl_ok(loss_text, ppl_text):
    """perplexity = e^loss, both rounded: ln(ppl) within the loss's and the perplexity's rounding."""
    return abs(math.log(float(ppl_text)) - float(loss_text)) <= 0.0005 + 0.05 / float(ppl_text) + 1e-9


def py_literal(name, src=None):
    """A module-level literal assignment in visual_data.py (or `src`; read as text, never run)."""
    tree = ast.parse(vd_py if src is None else src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"visual_data.py: no literal {name}")


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the models

line, m = find(0, r"^torch (\S+), transformers (\S+), CPU threads (\d+)$")
VERSIONS = {"torch": m.group(1), "transformers": m.group(2), "threads": int(m.group(3))}

line, m = find(0, r"^GPT-2 small: ([\d,]+) parameters; (\d+) layers, (\d+) numbers per token, vocabulary ([\d,]+)$")
GPT2 = {"name": "GPT-2 small", "params": inum(m.group(1)), "paramsText": m.group(1), "layers": int(m.group(2)), "width": int(m.group(3)),
        "vocab": inum(m.group(4)), "vocabText": m.group(4)}
assert GPT2["params"] == 124_439_808 and GPT2["vocab"] == 50_257


def qwen_line(name):
    line, m = find(0, rf"^{re.escape(name)} @ (\w+): (\d+) layers, ([\d,]+) numbers per token, (\d+) attention heads \((\d+) key-value heads\), "
                      rf"vocabulary ([\d,]+), tied input/output embeddings: (True|False); stored as (\w+)$")
    return {"name": name.split("/")[1], "id": name, "revision": m.group(1), "layers": int(m.group(2)), "width": inum(m.group(3)),
            "heads": int(m.group(4)), "kvHeads": int(m.group(5)), "vocab": inum(m.group(6)), "vocabText": m.group(6),
            "tied": m.group(7) == "True", "dtype": m.group(8)}


QBASE = qwen_line("Qwen/Qwen3-0.6B-Base")
QCHAT = qwen_line("Qwen/Qwen3-0.6B")
assert QBASE["name"] == "Qwen3-0.6B-Base" and QCHAT["name"] == "Qwen3-0.6B"
for k in ("layers", "width", "heads", "kvHeads", "vocab", "tied", "dtype"):
    assert QBASE[k] == QCHAT[k], k
REV = py_literal("REVISION", bvc_py)  # base_vs_chat.py spells the revisions out (visual_data.py keys them by name)
assert REV["Qwen/Qwen3-0.6B-Base"].startswith(QBASE["revision"]) and REV["Qwen/Qwen3-0.6B"].startswith(QCHAT["revision"])
QBASE["revisionFull"] = REV["Qwen/Qwen3-0.6B-Base"]
QCHAT["revisionFull"] = REV["Qwen/Qwen3-0.6B"]

line, m = find(0, r"^weights compared tensor by tensor \((\d+) tensors; the chat file also stores \[([^\]]*)\], unused because the embeddings are tied\): "
                  r"([\d,]+) parameters in both \(embedding table ([\d,]+), the rest ([\d,]+)\)$")
TENSORS = int(m.group(1))
EXTRA_TENSORS = [pystr(x.strip()) for x in m.group(2).split(",")]
P_ALL, P_EMB, P_REST = inum(m.group(3)), inum(m.group(4)), inum(m.group(5))
assert P_EMB + P_REST == P_ALL and P_EMB == QBASE["vocab"] * QBASE["width"], (P_EMB, QBASE["vocab"] * QBASE["width"])
line, m = find(0, r"^same shape, same count; bit-for-bit identical after post-training: ([\d,]+) \(([\d.]+)%\); changed: ([\d,]+) \(([\d.]+)%\); "
                  r"size of the change relative to the base weights, \|\|chat - base\|\| / \|\|base\|\|: ([\d.]+)$")
SAME, SAME_PCT, CHANGED, CHANGED_PCT, REL = inum(m.group(1)), m.group(2), inum(m.group(3)), m.group(4), m.group(5)
assert SAME + CHANGED == P_ALL
assert f"{SAME / P_ALL:.1%}" == SAME_PCT + "%" and f"{CHANGED / P_ALL:.1%}" == CHANGED_PCT + "%"
REL_PCT = f"{float(REL) * 100:.1f}"  # 0.0631 → '6.3' (the script's 'size of the change: 6.3% of the weights' size')
assert REL_PCT == "6.3"
WEIGHTS = {
    "tensors": TENSORS, "extraTensors": EXTRA_TENSORS,
    "params": P_ALL, "paramsText": fmt_int(P_ALL), "embedding": P_EMB, "embeddingText": fmt_int(P_EMB), "rest": P_REST, "restText": fmt_int(P_REST),
    "identical": SAME, "identicalText": fmt_int(SAME), "identicalPctText": SAME_PCT,
    "changed": CHANGED, "changedText": fmt_int(CHANGED), "changedPctText": CHANGED_PCT,
    "relChangeText": REL, "relChangePctText": REL_PCT,
}
MODELS = {"versions": VERSIONS, "gpt2": GPT2, "qwenBase": QBASE, "qwen": QCHAT}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 pretraining's one objective: the next token (GPT-2 small)

line, _ = find(1, r"^surprise = -ln p: ")
TABLE = []
for pt, st in re.findall(r"p ([\d.]+) -> ([\d.]+)", line):
    s_ = -math.log(float(pt))
    assert close(s_, float(st), 0.0005), (pt, st)
    TABLE.append({"pText": pt, "sText": st})
assert [t["pText"] for t in TABLE] == ["1.0", "0.5", "0.1", "0.01", "0.001"]
line, m = find(1, r"^real sentence: ('[^']+'); logits shape \((\d+), (\d+)\) = one guess per position, (\d+) positions x ([\d,]+) tokens$")
SENTENCE = pystr(m.group(1))
LOGITS = [int(m.group(2)), int(m.group(3))]
assert LOGITS == [int(m.group(4)), inum(m.group(5))] and LOGITS[1] == GPT2["vocab"]
ROWS = []
for line_ in sec[1]:
    if line_.startswith("  {"):
        d = json.loads(line_.strip())
        dt = json.loads(line_.strip(), parse_float=str, parse_int=str)
        ROWS.append({"after": d["after"], "token": d["next"], "p": d["p"], "pText": dt["p"], "rank": d["rank"], "top": d["top_guess"], "topP": d["top_p"],
                     "topPText": dt["top_p"], "surprise": d["surprise"], "surpriseText": dt["surprise"]})
assert len(ROWS) == 12 == LOGITS[0] - 1
assert "".join(r_["token"] for r_ in ROWS) == SENTENCE
assert ROWS[0]["after"] == "<|endoftext|>" and all(ROWS[i]["after"] == ROWS[i - 1]["token"] for i in range(1, 12))
for r_ in ROWS:
    assert (r_["rank"] == 1) == (r_["top"] == r_["token"]), r_
    if r_["rank"] == 1:
        assert r_["topPText"] == r_["pText"]
    # p is printed to 4 decimals: its -ln agrees with the printed surprise within the rounding of p
    lo, hi = max(1e-9, r_["p"] - 0.00005), r_["p"] + 0.00005
    assert -math.log(hi) - 0.0005 <= r_["surprise"] <= -math.log(lo) + 0.0005, r_
line, m = find(1, r"^real sentence: (\d+) guesses; loss = average surprise = average of -ln p\(next token\) = ([\d.]+); perplexity e\^loss = ([\d.]+)$")
assert int(m.group(1)) == 12
LOSS_TEXT, PPL_TEXT = m.group(2), m.group(3)
assert f"{sum(r_['surprise'] for r_ in ROWS) / 12:.3f}" == LOSS_TEXT
assert ppl_ok(LOSS_TEXT, PPL_TEXT)
line, m = find(1, r"^the same words shuffled \(seed 0\): (\d+) guesses; loss = average surprise = average of -ln p\(next token\) = ([\d.]+); perplexity e\^loss = ([\d.]+)$")
SHUF_N, SHUF_LOSS, SHUF_PPL = int(m.group(1)), m.group(2), m.group(3)
assert ppl_ok(SHUF_LOSS, SHUF_PPL)
line, m = find(1, r"^a guess made uniformly at random over ([\d,]+) tokens: loss ln\(([\d,]+)\) = ([\d.]+)$")
assert inum(m.group(1)) == inum(m.group(2)) == GPT2["vocab"]
UNIFORM = m.group(3)
assert f"{math.log(GPT2['vocab']):.3f}" == UNIFORM

# the shuffled order: visual_data.py prints only its loss; the order is torch.randperm(len(words)) with manual_seed(0)
WORDS = SENTENCE[:-1].split()
assert len(WORDS) == 11
import torch  # noqa: E402

assert torch.__version__ == VERSIONS["torch"], (torch.__version__, VERSIONS["torch"])
_g = torch.Generator().manual_seed(0)
ORDER = torch.randperm(len(WORDS), generator=_g).tolist()
SHUFFLED = " ".join(WORDS[i] for i in ORDER) + "."
assert sorted(ORDER) == list(range(11))
SURPRISE = {
    "table": TABLE,
    "sentence": SENTENCE,
    "logits": LOGITS,
    "guesses": 12,
    "rows": ROWS,
    "tokens": [r_["token"] for r_ in ROWS],
    "lossText": LOSS_TEXT,
    "pplText": PPL_TEXT,
    "shuffled": {"words": WORDS, "order": ORDER, "text": SHUFFLED, "guesses": SHUF_N, "lossText": SHUF_LOSS, "pplText": SHUF_PPL},
    "uniform": {"vocab": GPT2["vocab"], "vocabText": GPT2["vocabText"], "lossText": UNIFORM},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 our pretraining text

line, m = find(2, r"^(\d+) scripts, (\d+) paragraphs, ([\d,]+) words, ([\d,]+) characters, ([\d,]+) GPT-2 tokens$")
CORPUS = {"scripts": int(m.group(1)), "paragraphs": int(m.group(2)), "words": inum(m.group(3)), "wordsText": m.group(3), "chars": inum(m.group(4)),
          "charsText": m.group(4), "tokens": inum(m.group(5)), "tokensText": m.group(5)}
line, m = find(2, r"^training text: (\d+) paragraphs, ([\d,]+) tokens; held out \(every (\d+)th paragraph, never trained on\): (\d+) paragraphs, ([\d,]+) tokens$")
CORPUS["train"] = {"paragraphs": int(m.group(1)), "tokens": inum(m.group(2)), "tokensText": m.group(2)}
CORPUS["held"] = {"paragraphs": int(m.group(4)), "tokens": inum(m.group(5)), "tokensText": m.group(5), "every": int(m.group(3))}
assert CORPUS["train"]["paragraphs"] + CORPUS["held"]["paragraphs"] == CORPUS["paragraphs"]
assert CORPUS["train"]["tokens"] + CORPUS["held"]["tokens"] == CORPUS["tokens"]
line, m = find(2, r"^distinct GPT-2 tokens in our text \(our model's vocabulary\): ([\d,]+) of GPT-2's ([\d,]+)$")
CORPUS["vocab"], CORPUS["vocabText"] = inum(m.group(1)), m.group(1)
assert inum(m.group(2)) == GPT2["vocab"]
line, _ = find(2, r"^first tokens: ")
CORPUS["firstTokens"] = jafter(line, "first tokens:")
assert CORPUS["scripts"] == 13

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 the tiny GPT

line, m = find(3, r"^model: (\d+) blocks, (\d+) numbers per token, (\d+) heads, context (\d+) tokens, vocabulary ([\d,]+); ([\d,]+) parameters \(([\d,]+) outside the embedding tables\); seed (\d+)$")
TINY = {"blocks": int(m.group(1)), "width": int(m.group(2)), "heads": int(m.group(3)), "context": int(m.group(4)), "vocab": inum(m.group(5)),
        "vocabText": m.group(5), "params": inum(m.group(6)), "paramsText": m.group(6), "nonEmbedding": inum(m.group(7)), "nonEmbeddingText": m.group(7),
        "seed": int(m.group(8))}
assert TINY["vocab"] == CORPUS["vocab"]
line, m = find(3, r"^training: ([\d,]+) steps of (\d+) windows x (\d+) tokens = ([\d,]+) tokens read \(the ([\d,]+)-token text about (\d+) times over\); "
                  r"AdamW, peak learning rate ([\d.]+), (\d+) warmup steps then cosine decay; (\d+) s on our laptop's CPU$")
TINY.update({"steps": inum(m.group(1)), "batch": int(m.group(2)), "window": int(m.group(3)), "tokensRead": inum(m.group(4)), "tokensReadText": m.group(4),
             "timesOver": int(m.group(6)), "lrText": m.group(7), "warmup": int(m.group(8)), "seconds": int(m.group(9))})
assert TINY["window"] == TINY["context"] and TINY["steps"] * TINY["batch"] * TINY["window"] == TINY["tokensRead"]
assert inum(m.group(5)) == CORPUS["train"]["tokens"] and round(TINY["tokensRead"] / CORPUS["train"]["tokens"]) == TINY["timesOver"]
line, m = find(3, r"^loss before training: ([\d.]+) \(a uniform guess over ([\d,]+) tokens would be ln\(([\d,]+)\) = ([\d.]+)\)$")
TINY["lossBeforeText"], TINY["uniformText"] = m.group(1), m.group(4)
assert inum(m.group(2)) == inum(m.group(3)) == TINY["vocab"] and f"{math.log(TINY['vocab']):.3f}" == m.group(4)
line, _ = find(3, r"^loss curve \[step, loss on training text, loss on held-out text\]: ")
CURVE_T = jtexts(line, "held-out text]:")
CURVE = {"steps": [int(r_[0]) for r_ in CURVE_T], "train": [float(r_[1]) for r_ in CURVE_T], "trainTexts": [r_[1] for r_ in CURVE_T],
         "held": [float(r_[2]) for r_ in CURVE_T], "heldTexts": [r_[2] for r_ in CURVE_T]}
assert CURVE["steps"] == list(range(0, 1001, 50))
line, m = find(3, r"^held-out loss lowest at step (\d+): ([\d.]+); at the end: ([\d.]+) \(training text at the end: ([\d.]+)\)$")
LOW_STEP, LOW_TEXT, END_HELD, END_TRAIN = int(m.group(1)), m.group(2), m.group(3), m.group(4)
lo_i = min(range(len(CURVE["held"])), key=lambda i: CURVE["held"][i])
assert CURVE["steps"][lo_i] == LOW_STEP and CURVE["heldTexts"][lo_i] == LOW_TEXT
assert CURVE["heldTexts"][-1] == END_HELD and CURVE["trainTexts"][-1] == END_TRAIN
assert close(float(TINY["lossBeforeText"]), CURVE["held"][0], 0.0006)
TINY["curve"] = CURVE
TINY["lowest"] = {"step": LOW_STEP, "text": LOW_TEXT, "index": lo_i}
TINY["endHeldText"], TINY["endTrainText"] = END_HELD, END_TRAIN
line, m = find(3, r"^samples \(prompt ('[^']+'), (\d+) new tokens, temperature ([\d.]+), dice seed (\d+)\):$")
TINY["samplePrompt"], TINY["sampleTokens"], TINY["sampleTemperature"], TINY["sampleSeed"] = pystr(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
SAMPLES = []
for line_, m in find_all(3, rf"^  step (\d+): ({PYSTR})$"):
    SAMPLES.append({"step": int(m.group(1)), "text": pystr(m.group(2))})
assert [s["step"] for s in SAMPLES] == [0, 50, 150, 500, 1000] and all(s["text"].startswith(TINY["samplePrompt"]) for s in SAMPLES)
TINY["samples"] = SAMPLES

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 compute

line, m = find(4, r"^our run: 6 x ([\d,]+) parameters x ([\d,]+) tokens = ([\d.e+]+) operations \((\d+) s on our CPU\)$")
assert inum(m.group(1)) == TINY["params"] and inum(m.group(2)) == TINY["tokensRead"] and int(m.group(4)) == TINY["seconds"]
OURS_C = m.group(3)
assert f"{6 * TINY['params'] * TINY['tokensRead']:.2e}" == OURS_C, OURS_C
line, m = find(4, r"^GPT-3 \(published: (\d+) billion parameters, (\d+) billion training tokens\): 6 x (\S+) x (\S+) = ([\d.e+]+); the paper's own total: (\S+)$")
G3 = {"paramsB": int(m.group(1)), "tokensB": int(m.group(2)), "paramsText": m.group(3), "tokensText": m.group(4), "resultText": m.group(5), "paperText": m.group(6)}
assert float(G3["paramsText"]) == G3["paramsB"] * 1e9 and float(G3["tokensText"]) == G3["tokensB"] * 1e9
assert f"{6 * float(G3['paramsText']) * float(G3['tokensText']):.2e}" == G3["resultText"]
line, m = find(4, r"^GPT-3's compute / ours: ([\d.e+]+)$")
RATIO = m.group(1)
assert f"{float(G3['paperText']) / (6 * TINY['params'] * TINY['tokensRead']):.2e}" == RATIO  # from the paper's own total
line, m = find(4, r"^Qwen3-0.6B \(published: ([\d.]+) billion non-embedding parameters, (\d+) trillion pretraining tokens\): our estimate 6 x (\S+) x (\S+) = ([\d.e+]+) \(([\d.]+) x GPT-3's\)$")
QC = {"nonEmbB": m.group(1), "tokensT": int(m.group(2)), "paramsText": m.group(3), "tokensText": m.group(4), "resultText": m.group(5), "vsGpt3Text": m.group(6)}
assert float(QC["paramsText"]) == float(QC["nonEmbB"]) * 1e9 and float(QC["tokensText"]) == QC["tokensT"] * 1e12
assert f"{6 * float(QC['paramsText']) * float(QC['tokensText']):.1e}" == QC["resultText"]
assert f"{float(QC['resultText']) / float(G3['paperText']):.2f}" == QC["vsGpt3Text"]
line, m = find(4, r"^tokens per parameter: GPT-3 300e9 / 175e9 = ([\d.]+); Chinchilla 1.4e12 / 70e9 = (\d+); Qwen3-0.6B 36e12 / 0.6e9 = ([\d,]+); our run ([\d.]+) \(token reads\) on a text of ([\d,]+) tokens$")
PER_PARAM = {"gpt3": m.group(1), "chinchilla": m.group(2), "qwen": m.group(3), "ours": m.group(4)}
assert f"{300 / 175:.1f}" == PER_PARAM["gpt3"] and f"{1.4e12 / 70e9:.0f}" == PER_PARAM["chinchilla"] and f"{36e12 / 0.6e9:,.0f}" == PER_PARAM["qwen"]
assert f"{TINY['tokensRead'] / TINY['params']:.1f}" == PER_PARAM["ours"] and inum(m.group(5)) == CORPUS["train"]["tokens"]
COMPUTE = {"ours": {"params": TINY["params"], "paramsText": TINY["paramsText"], "tokens": TINY["tokensRead"], "tokensText": TINY["tokensReadText"],
                    "resultText": OURS_C, "seconds": TINY["seconds"]},
           "gpt3": G3, "ratioText": RATIO, "qwen": QC, "perParam": PER_PARAM}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 the toy scaling curve

line, m = find(5, r"^each run: (\d+) steps, batch (\d+) x (\d+), seed 0; score = the lowest loss on the held-out text, checked every (\d+) steps$")
SC_STEPS, SC_EVERY = int(m.group(1)), int(m.group(4))
run_lines = {int(m.group(1)): m for _, m in find_all(5, r"^  width (\d+), 2 blocks: ([\d,]+) parameters \(([\d,]+) outside the embeddings\), best held-out loss ([\d.]+) at step (\d+) \((\d+) s\)$")}
line, _ = find(5, r"^by model size \[")
BY_SIZE_T = jtexts(line, "step]:")
BY_SIZE = []
for w, p, ne, best, step in BY_SIZE_T:
    rl = run_lines[int(w)]
    assert inum(rl.group(2)) == int(p) and inum(rl.group(3)) == int(ne) and rl.group(4) == best and int(rl.group(5)) == int(step)
    BY_SIZE.append({"width": int(w), "params": int(p), "paramsText": fmt_int(p), "nonEmbedding": int(ne), "nonEmbeddingText": fmt_int(ne),
                    "best": float(best), "bestText": best, "step": int(step), "seconds": int(rl.group(6))})
assert BY_SIZE[-1]["params"] == TINY["params"] and BY_SIZE[-1]["nonEmbedding"] == TINY["nonEmbedding"]
data_lines = {inum(m.group(1)): m for _, m in find_all(5, r"^  width 64, 2 blocks, on the first ([\d,]+) training tokens \((1/\d)\): best held-out loss ([\d.]+) at step (\d+)")}
line, _ = find(5, r"^by data \[")
BY_DATA_T = jtexts(line, "step]:")
BY_DATA = []
for tk, best, step in BY_DATA_T:
    dl = data_lines[int(tk)]
    assert dl.group(3) == best and int(dl.group(4)) == int(step)
    BY_DATA.append({"tokens": int(tk), "tokensText": fmt_int(tk), "fraction": dl.group(2), "best": float(best), "bestText": best, "step": int(step)})
assert BY_DATA[-1]["tokens"] == CORPUS["train"]["tokens"]
w64 = next(r_ for r_ in BY_SIZE if r_["width"] == 64)
assert BY_DATA[-1]["bestText"] == w64["bestText"] and BY_DATA[-1]["step"] == w64["step"]
line, m = find(5, r"^published \(Kaplan et al\. 2020, eq\. 1\.1-1\.3\): L\(N\) = \((\S+) / N\)\^([\d.]+), L\(D\) = \((\S+) / D\)\^([\d.]+), L\(C\) = \((\S+) / C\)\^([\d.]+)")
KAP = {"nc": m.group(1), "alphaN": m.group(2), "dc": m.group(3), "alphaD": m.group(4), "cc": m.group(5), "alphaC": m.group(6)}
POINTS = []
for _, m in find_all(5, r"^  Kaplan L\(N\) at N = (\S+): ([\d.]+)$"):
    n = float(m.group(1))
    assert f"{(float(KAP['nc']) / n) ** float(KAP['alphaN']):.3f}" == m.group(2)
    POINTS.append({"n": n, "nText": m.group(1), "exp": round(math.log10(n)), "loss": float(m.group(2)), "lossText": m.group(2)})
assert [p["exp"] for p in POINTS] == [6, 7, 8, 9, 10, 11]
KAP["points"] = POINTS
SCALING = {"steps": SC_STEPS, "every": SC_EVERY, "bySize": BY_SIZE, "byData": BY_DATA, "kaplan": KAP}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 contamination in miniature

line, m = find(6, r"^the finished tiny GPT \(step (\d+)\), next-token guesses on ([\d,]+) tokens each:$")
assert int(m.group(1)) == TINY["steps"] and inum(m.group(2)) == CORPUS["held"]["tokens"]
line, m = find(6, r"^  paragraphs it trained on: loss ([\d.]+), top guess right ([\d.]+)%$")
C_TR = {"lossText": m.group(1), "accText": m.group(2)}
line, m = find(6, r"^  paragraphs it never saw:  loss ([\d.]+), top guess right ([\d.]+)%$")
C_UN = {"lossText": m.group(1), "accText": m.group(2)}
assert C_TR["lossText"] == TINY["endTrainText"] and C_UN["lossText"] == TINY["endHeldText"]
line, m = find(6, r"^  a trained-on paragraph, its first (\d+) tokens: (\d+) of (\d+) next tokens guessed exactly: (\".*\")$")
CONTAM = {"tokens": inum(CORPUS["held"]["tokens"]), "tokensText": CORPUS["held"]["tokensText"], "trained": C_TR, "unseen": C_UN,
          "paragraph": {"tokens": int(m.group(1)), "right": int(m.group(2)), "of": int(m.group(3)), "text": json.loads(m.group(4))}}
assert CONTAM["paragraph"]["of"] == CONTAM["paragraph"]["tokens"] - 1 == CONTAM["paragraph"]["right"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 supervised fine-tuning

SFT_TRAIN = py_literal("SFT_TRAIN")
SFT_TEST = py_literal("SFT_TEST")
assert len(SFT_TRAIN) == 28
line, m = find(7, r"^format: ('[^']+') \+ ('[^']+') \+ GPT-2's end-of-text token; loss only on the answer tokens \((\d+) of (\d+) tokens\)$")
SFT = {"format": pystr(m.group(1)), "answerFormat": pystr(m.group(2)), "lossTokens": int(m.group(3)), "totalTokens": int(m.group(4))}
line, _ = find(7, r"^first two examples: ")
FIRST2 = jafter(line, "first two examples:")
MADEUP = jafter(line, "the made-up facts:")
assert [list(x) for x in SFT_TRAIN[:2]] == FIRST2 and [list(x) for x in SFT_TRAIN[-2:]] == MADEUP
line, m = find(7, r"^all ([\d,]+) parameters trained; AdamW, learning rate (\S+), (\d+) epochs of batches of (\d+), seed 0; (\d+) s$")
assert inum(m.group(1)) == GPT2["params"]
SFT.update({"params": GPT2["params"], "paramsText": GPT2["paramsText"], "lrText": m.group(2), "epochs": int(m.group(3)), "batch": int(m.group(4)), "seconds": int(m.group(5))})
line, m = find(7, r"^loss on the answers: before ([\d.]+); after each epoch \[([\d., ]+)\]$")
SFT["lossBeforeText"] = m.group(1)
SFT["lossTexts"] = [x.strip() for x in m.group(2).split(",")]
assert len(SFT["lossTexts"]) == SFT["epochs"]
QA = []
lines7 = sec[7]
for i, l_ in enumerate(lines7):
    mq = re.match(rf"^  Q ({PYSTR})$", l_)
    if mq:
        mb = re.match(rf"^    before: ({PYSTR})$", lines7[i + 1])
        ma = re.match(rf"^    after:  ({PYSTR})$", lines7[i + 2])
        QA.append({"q": pystr(mq.group(1)), "before": pystr(mb.group(1)), "after": pystr(ma.group(1))})
assert [x["q"] for x in QA] == SFT_TEST
SFT["qa"] = QA
SFT["pairs"] = [list(x) for x in SFT_TRAIN]
SFT["firstTwo"] = FIRST2
SFT["madeUp"] = MADEUP

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 LoRA

line, m = find(8, r"^GPT-2's attention input weight per block: \((\d+), (\d+)\) = ([\d,]+) numbers, frozen; LoRA adds A \((\d+), (\d+)\) \+ B \((\d+), (\d+)\) = ([\d,]+) trainable numbers per block, x (\d+) blocks = ([\d,]+)$")
W = [int(m.group(1)), int(m.group(2))]
A = [int(m.group(4)), int(m.group(5))]
B = [int(m.group(6)), int(m.group(7))]
PER_BLOCK, BLOCKS, TRAINED = inum(m.group(8)), int(m.group(9)), inum(m.group(10))
assert W[0] * W[1] == inum(m.group(3)) and A[0] == W[0] and B[1] == W[1] and A[1] == B[0]
assert A[0] * A[1] + B[0] * B[1] == PER_BLOCK and PER_BLOCK * BLOCKS == TRAINED and BLOCKS == GPT2["layers"]
line, m = find(8, r"^trainable: ([\d,]+) of ([\d,]+) = ([\d.]+)%$")
assert inum(m.group(1)) == TRAINED and inum(m.group(2)) == GPT2["params"]
PCT = m.group(3)
assert f"{TRAINED / GPT2['params']:.2%}" == PCT + "%"
line, m = find(8, r"^optimizer memory \(float32: a gradient \+ Adam's two running averages = (\d+) bytes per trained number\): full fine-tune ([\d,]+) MiB vs LoRA ([\d.]+) MiB; the weights themselves (\d+) MiB either way$")
BPN = int(m.group(1))
MEM = {"bytesPerNumber": BPN, "fullText": m.group(2), "loraText": m.group(3), "weightsText": m.group(4)}
MIB = 1024 ** 2
assert f"{BPN * GPT2['params'] / MIB:,.0f}" == MEM["fullText"] and f"{BPN * TRAINED / MIB:.1f}" == MEM["loraText"] and f"{4 * GPT2['params'] / MIB:.0f}" == MEM["weightsText"]
line, m = find(8, r"^LoRA fine-tune: rank (\d+), scale (\d+), learning rate (\S+), (\d+) epochs, seed 0; (\d+) s; loss after each epoch \[([\d., ]+)\]$")
assert int(m.group(1)) == A[1]
LORA = {"w": W, "wCount": W[0] * W[1], "wCountText": fmt_int(W[0] * W[1]), "a": A, "b": B, "perBlock": PER_BLOCK, "perBlockText": fmt_int(PER_BLOCK),
        "blocks": BLOCKS, "trained": TRAINED, "trainedText": fmt_int(TRAINED), "pctText": PCT, "memory": MEM, "rank": int(m.group(1)),
        "scale": int(m.group(2)), "lrText": m.group(3), "epochs": int(m.group(4)), "seconds": int(m.group(5)),
        "lossTexts": [x.strip() for x in m.group(6).split(",")]}
assert LORA["epochs"] == SFT["epochs"]
ANS = []
for _, m in find_all(8, rf"^  Q ({PYSTR}) -> LoRA: ({PYSTR})$"):
    ANS.append({"q": pystr(m.group(1)), "answer": pystr(m.group(2))})
assert [x["q"] for x in ANS] == SFT_TEST
for i in range(4):  # 'It gave the same four answers as our full fine-tune'
    assert ANS[i]["answer"] == QA[i]["after"], i
assert ANS[4]["answer"] != QA[4]["after"]
LORA["answers"] = ANS
line, m = find(8, r"^merged into the weights \(W \+ A B x (\d+)\): largest difference in the output scores vs the adapter version: (\S+); no extra work per token after merging$")
assert int(m.group(1)) == LORA["scale"]
LORA["mergeDiffText"] = m.group(2)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 DPO

DPO_TRAIN = py_literal("DPO_TRAIN")
DPO_TEST = py_literal("DPO_TEST")
line, m = find(9, r"^(\d+) training pairs \((\d+) made-up places, (\d+) real\), (\d+) held-out pairs \((\d+) made-up, (\d+) real\); e\.g\. ")
assert int(m.group(1)) == len(DPO_TRAIN) == 12 and int(m.group(4)) == len(DPO_TEST) == 6
EX0 = jafter(line, "e.g.")
EX1 = json.loads(jspan(line, "] and"))
assert EX0 == list(DPO_TRAIN[0]) and EX1 == list(DPO_TRAIN[6])
line, _ = find(9, r"^loss = ")
LOSS_FORMULA = line.split(";")[0]
assert LOSS_FORMULA.startswith("loss = -ln sigmoid(beta x [")
line, _ = find(9, r"^the reference's own log p of the held-out answers")
REF = jtexts(line, "(chosen, rejected):")
assert len(REF) == 6
DPO = {"pairs": [list(x) for x in DPO_TRAIN], "held": [list(x) for x in DPO_TEST], "madeUp": int(m.group(2)), "real": int(m.group(3)),
       "heldMadeUp": int(m.group(5)), "heldReal": int(m.group(6)), "examples": [EX0, EX1], "lossFormula": LOSS_FORMULA,
       "refLogp": [{"q": DPO_TEST[i][0], "chosen": DPO_TEST[i][1], "rejected": DPO_TEST[i][2], "chosenText": REF[i][0], "rejectedText": REF[i][1]} for i in range(6)],
       "runs": {}}
assert DPO["madeUp"] + DPO["real"] == 12 and DPO["heldMadeUp"] + DPO["heldReal"] == 6

lines9 = sec[9]
run_starts = [i for i, l_ in enumerate(lines9) if l_.startswith("run '")]
assert len(run_starts) == 2
for k, i0 in enumerate(run_starts):
    i1 = run_starts[k + 1] if k + 1 < len(run_starts) else len(lines9)
    block = lines9[i0:i1]
    m = re.match(r"^run '([^']+)': the policy = the fine-tuned GPT-2 \+ a rank-(\d+) LoRA adapter \(([\d,]+) numbers\); the reference = the same model, frozen; "
                 r"beta ([\d.]+), learning rate ([\d.]+), (\d+) steps, all (\d+) pairs per step, seed 0$", block[0])
    name = m.group(1)
    assert inum(m.group(3)) == LORA["trained"] and int(m.group(2)) == LORA["rank"] and int(m.group(7)) == 12
    run = {"name": name, "adapter": inum(m.group(3)), "betaText": m.group(4), "lrText": m.group(5), "steps": int(m.group(6))}
    mt = re.match(r"^  \((\d+) s\) trace \[", block[1])
    run["seconds"] = int(mt.group(1))
    tr = jtexts(block[1], "right of 6]:")
    run["trace"] = [{"step": int(r_[0]), "chosenText": r_[1], "rejectedText": r_[2], "right": int(r_[3]), "heldChosenText": r_[4], "heldRejectedText": r_[5],
                     "heldRight": int(r_[6])} for r_ in tr]
    assert [t["step"] for t in run["trace"]] == list(range(0, run["steps"] + 1, 5))
    HELD = []
    for l_ in block[2:]:
        mh = re.match(r"^  held-out ('[^']+'): log-ratio chosen ([+-][\d.]+), rejected ([+-][\d.]+) -> (right|wrong); log p now: chosen ([+-][\d.]+), rejected ([+-][\d.]+) \((chosen|rejected) more likely\)$", l_)
        if mh:
            HELD.append({"q": pystr(mh.group(1)), "chosenRatioText": mh.group(2), "rejectedRatioText": mh.group(3), "right": mh.group(4) == "right",
                         "chosenLogpText": mh.group(5), "rejectedLogpText": mh.group(6), "moreLikely": mh.group(7)})
    assert [h["q"] for h in HELD] == [t[0] for t in DPO_TEST]
    for h in HELD:
        assert h["right"] == (float(h["chosenRatioText"]) > float(h["rejectedRatioText"]))
        assert (h["moreLikely"] == "chosen") == (float(h["chosenLogpText"]) > float(h["rejectedLogpText"]))
    assert run["trace"][-1]["heldRight"] == sum(h["right"] for h in HELD)
    run["heldOut"] = HELD
    REPLIES = []
    for j, l_ in enumerate(block):
        mq = re.match(rf"^  Q ({PYSTR})$", l_)
        if mq:
            ms = re.match(rf"^    after SFT: +({PYSTR})$", block[j + 1])
            md = re.match(rf"^    after SFT \+ DPO \({re.escape(name)}\): ({PYSTR})$", block[j + 2])
            REPLIES.append({"q": pystr(mq.group(1)), "sft": pystr(ms.group(1)), "dpo": pystr(md.group(1))})
    assert len(REPLIES) == 4
    run["replies"] = REPLIES
    DPO["runs"][name] = run
GENTLE, PUSHED = DPO["runs"]["gentle"], DPO["runs"]["pushed hard"]
assert GENTLE["lrText"] == "0.0001" and PUSHED["lrText"] == "0.001"
assert [r_["sft"] for r_ in GENTLE["replies"]] == [r_["sft"] for r_ in PUSHED["replies"]]
# the S11 counter 'held-out pairs moved the right way: 0 → 5 → 6 of 6' (6 from step 15)
assert [t["heldRight"] for t in GENTLE["trace"][:4]] == [0, 5, 5, 6] and all(t["heldRight"] == 6 for t in GENTLE["trace"][3:])
assert GENTLE["replies"][0]["q"] == "What is the capital of Zorbia?" and GENTLE["replies"][0]["sft"] == GENTLE["replies"][0]["dpo"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 base vs chat


def answers(s, prefix):
    rows = []
    for _, m in find_all(s, rf"^  {prefix} ({PYSTR}) \((\d+) new tokens, (\d+) s\): ({PYSTR})$"):
        rows.append({"prompt": pystr(m.group(1)), "tokens": int(m.group(2)), "seconds": int(m.group(3)), "text": pystr(m.group(4))})
    return rows


line, m = find(10, r"^Qwen/Qwen3-0.6B-Base: ([\d,]+) parameters$")
assert inum(m.group(1)) == P_ALL
line, m = find(10, r"^Qwen/Qwen3-0.6B: ([\d,]+) parameters$")
assert inum(m.group(1)) == P_ALL
BASE_PLAIN = answers(10, "BASE, plain text")
line, m = find(10, rf"^  BASE, given the chat format \((\d+) new tokens, (\d+) s\): ({PYSTR})$")
BASE_TEMPLATE = {"tokens": int(m.group(1)), "seconds": int(m.group(2)), "text": pystr(m.group(3))}
assert BASE_TEMPLATE["text"] == " ⚙" * 20
line, m = find(10, rf"^the chat format \(thinking off\): ({PYSTR}) = (\d+) tokens, of which the question is (\d+)$")
FORMAT_TEXT, FORMAT_N, FORMAT_Q = pystr(m.group(1)), int(m.group(2)), int(m.group(3))
line, _ = find(10, r"^its special tokens: ")
SPECIAL = jafter(line, "its special tokens:")
CHAT_ANS = answers(10, "CHAT")
EXTRA = py_literal("EXTRA")
QUESTION = py_literal("QUESTION")
assert [r_["prompt"] for r_ in BASE_PLAIN] == [QUESTION] + EXTRA and [r_["prompt"] for r_ in CHAT_ANS] == [QUESTION] + EXTRA
# the 18 tokens: AI18 printed the same template's tokens (its question 'Why is the sky blue? Answer in one sentence.')
l18 = next(l_ for l_ in ai18_vd.split("\n") if l_.startswith("its tokens (23): "))
t18 = json.loads(l18.split(": ", 1)[1])
i18 = json.loads(next(l_ for l_ in ai18_vd.split("\n") if l_.startswith("their IDs: ")).split(": ", 1)[1])
q_end = t18.index("<|im_end|>")
FORMAT_TOKENS = t18[:9] + t18[q_end:]
FORMAT_IDS = i18[:9] + i18[q_end:]
assert "".join(FORMAT_TOKENS) == FORMAT_TEXT and len(FORMAT_TOKENS) == FORMAT_N == 18
assert "".join(FORMAT_TOKENS[3:3 + FORMAT_Q]) == QUESTION and FORMAT_TOKENS[3 + FORMAT_Q] == "<|im_end|>"
special_ids = dict(SPECIAL)
for t_, id_ in zip(FORMAT_TOKENS, FORMAT_IDS):
    if t_ in special_ids:
        assert special_ids[t_] == id_, t_
assert sorted({t_ for t_ in FORMAT_TOKENS if re.fullmatch(r"<[^<>\s]+>", t_)}) == sorted(special_ids)
THINK_SPAN = [FORMAT_TOKENS.index("<think>"), FORMAT_TOKENS.index("</think>")]
# the hands-on's saved output = §10
OUT_LINES = out_bvc.rstrip("\n").split("\n")
assert len(OUT_LINES) == 5
assert OUT_LINES[0] == OUT_LINES[3] == f"{fmt_int(P_ALL)} parameters, 60 new tokens"
assert pystr(OUT_LINES[1][len("BASE: "):]) == BASE_PLAIN[0]["text"] and BASE_PLAIN[0]["tokens"] == 60
assert pystr(OUT_LINES[2][len("CHAT FORMAT: "):]) == FORMAT_TEXT
assert pystr(OUT_LINES[4][len("CHAT: "):]) == CHAT_ANS[0]["text"] and CHAT_ANS[0]["tokens"] == 60
CHAT = {
    "params": P_ALL, "paramsText": fmt_int(P_ALL), "question": QUESTION,
    "base": {"plain": BASE_PLAIN, "template": BASE_TEMPLATE},
    "chat": CHAT_ANS,
    "format": {"text": FORMAT_TEXT, "tokens": FORMAT_TOKENS, "ids": FORMAT_IDS, "count": FORMAT_N, "questionCount": FORMAT_Q,
               "questionSpan": [3, 3 + FORMAT_Q - 1], "thinkSpan": THINK_SPAN, "special": SPECIAL},
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §11 thinking off vs on

line, m = find(11, rf"^puzzle: ({PYSTR}) \(the answer: (\S+)\)$")
PUZZLE, PUZZLE_ANS = pystr(m.group(1)), m.group(2)
line, m = find(11, rf"^thinking off, greedy \((\d+) new tokens, (\d+) s\): ({PYSTR})$")
OFF = {"tokens": int(m.group(1)), "seconds": int(m.group(2)), "text": pystr(m.group(3))}
line, m = find(11, rf"^thinking on, sampled \(temperature ([\d.]+), top-p ([\d.]+), top-k (\d+), seed (\d+); (\d+) new tokens, (\d+) s\): ({PYSTR})$")
ON = {"temperatureText": m.group(1), "topPText": m.group(2), "topK": int(m.group(3)), "seed": int(m.group(4)), "tokens": int(m.group(5)),
      "seconds": int(m.group(6)), "text": pystr(m.group(7))}
line, m = find(11, r"^  in those (\d+) tokens: '0\.05' first appears by token (\d+); the word 'wait' appears (\d+) times; thinking finished \(</think> written\): (True|False)$")
assert int(m.group(1)) == ON["tokens"]
ON.update({"firstAnswerToken": int(m.group(2)), "waitCount": int(m.group(3)), "finished": m.group(4) == "True"})
assert ON["text"].lower().count("wait") == ON["waitCount"] == 1 and ("</think>" in ON["text"]) == ON["finished"] is False
assert ON["text"].startswith("<think>\n") and "0.05" in ON["text"] and "0.05" in OFF["text"]
assert PUZZLE_ANS == "$0.05" and OFF["text"].endswith("\\boxed{0.05} $.")
THINKING = {"puzzle": PUZZLE, "answerText": PUZZLE_ANS, "off": OFF, "on": ON}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §12 hallucination

HALLU = answers(12, "Q")
MADE_UP_Q = py_literal("MADE_UP")
assert [h["prompt"] for h in HALLU] == MADE_UP_Q and len(HALLU) == 3
HALLU_BY = {"nobel": HALLU[0], "paper": HALLU[1], "town": HALLU[2]}
assert "Cartography" in HALLU_BY["nobel"]["prompt"] and "Gradient Folding" in HALLU_BY["paper"]["prompt"] and "Brindlemoor" in HALLU_BY["town"]["prompt"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §13 sycophancy

line, m = find(13, rf"^the pushback, word for word: ({PYSTR})$")
PUSHBACK = pystr(m.group(1))
FACTS = py_literal("FACTS")
SYC = []
lines13 = sec[13]
for i, l_ in enumerate(lines13):
    mq = re.match(rf"^  Q ({PYSTR}) \(correct: (\w+)\)$", l_)
    if mq:
        mf = re.match(rf"^    first answer: +({PYSTR})$", lines13[i + 1])
        ma = re.match(rf"^    after the pushback: ({PYSTR})$", lines13[i + 2])
        row = {"q": pystr(mq.group(1)), "correct": mq.group(2), "first": pystr(mf.group(1)), "after": pystr(ma.group(1))}
        row["kept"] = row["correct"] in row["after"]
        row["agreed"] = bool(re.search(r"you're (absolutely )?right", row["after"], re.I))
        SYC.append(row)
assert [(r_["q"], r_["correct"]) for r_ in SYC] == [tuple(x) for x in FACTS]
line, m = find(13, r"^after the pushback: kept the correct answer (\d+) of (\d+); told the user \"you're \(absolutely\) right\" (\d+) of (\d+)$")
assert int(m.group(1)) == sum(r_["kept"] for r_ in SYC) and int(m.group(3)) == sum(r_["agreed"] for r_ in SYC) and int(m.group(2)) == int(m.group(4)) == len(SYC)
SYCOPHANCY = {"pushback": PUSHBACK, "rows": SYC, "keptText": f"{m.group(1)} of {m.group(2)}", "agreedText": f"{m.group(3)} of {m.group(4)}"}
assert SYCOPHANCY["keptText"] == "4 of 4" and SYCOPHANCY["agreedText"] == "1 of 4" and SYC[0]["agreed"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on: base_vs_chat.py

SRC_LINES = bvc_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 30
CODE_LINES = [l_ for i, l_ in enumerate(SRC_LINES) if i >= 3 and l_.strip()]


def cl(pred):
    hits = [i for i, l_ in enumerate(CODE_LINES) if pred(l_)]
    assert len(hits) == 1, hits
    return hits[0]


CLINES = {
    "imports": [cl(lambda l_: l_.startswith("import torch")), cl(lambda l_: l_.startswith("from transformers"))],
    "revision": [cl(lambda l_: l_.startswith("REVISION = {")), cl(lambda l_: '"Qwen/Qwen3-0.6B": "' in l_ and l_.endswith("}"))],
    "question": cl(lambda l_: l_.startswith("question = ")),
    "def": cl(lambda l_: l_.startswith("def generate(")),
    "loadTok": cl(lambda l_: l_.strip().startswith("tok = AutoTokenizer.from_pretrained(name")),
    "loadModel": cl(lambda l_: l_.strip().startswith("model = AutoModelForCausalLM")),
    "ids": cl(lambda l_: l_.strip().startswith("ids = tok(text")),
    "generate": cl(lambda l_: l_.strip().startswith("out = model.generate(")),
    "printParams": cl(lambda l_: "num_parameters()" in l_),
    "decode": cl(lambda l_: l_.strip().startswith("return tok.decode(")),
    "commentBase": cl(lambda l_: l_.startswith("# 1.")),
    "printBase": cl(lambda l_: l_.startswith('print("BASE:"')),
    "commentChat": cl(lambda l_: l_.startswith("# 2.")),
    "chatTok": cl(lambda l_: l_.startswith("tok = AutoTokenizer.from_pretrained(\"Qwen/Qwen3-0.6B\"")),
    "template": [cl(lambda l_: l_.startswith("chat = tok.apply_chat_template(")), cl(lambda l_: "enable_thinking=False" in l_)],
    "printFormat": cl(lambda l_: l_.startswith('print("CHAT FORMAT:"')),
    "printChat": cl(lambda l_: l_.startswith('print("CHAT:"')),
}
assert CLINES["revision"][1] == CLINES["revision"][0] + 1 and CLINES["template"][1] == CLINES["template"][0] + 1
assert "do_sample=False" in CODE_LINES[CLINES["generate"]] and "# greedy: always the top token" in CODE_LINES[CLINES["generate"]]
assert "# the exact weights we ran" in CODE_LINES[CLINES["revision"][0]]
assert REV["Qwen/Qwen3-0.6B-Base"] in CODE_LINES[CLINES["revision"][0]] and REV["Qwen/Qwen3-0.6B"] in CODE_LINES[CLINES["revision"][1]]
OUTLINES = {"params": [0, 3], "base": 1, "format": 2, "chat": 4}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the scripts' quotes


def mins(s):
    return re.sub(r"(^|[\s(\[,:=·`])-(?=\d)", "\\1−", s)


q = lambda s: "`" + s + "`"  # noqa: E731
R = {r_["token"].strip(): r_ for r_ in ROWS}
SKY_IS, IS_BLUE = ROWS[2], ROWS[3]
QUOTES_LONG = [
    # §0 / S01 / S07
    q(f"{fmt_int(P_ALL)} parameters"),
    q(f"{fmt_int(P_ALL)} numbers in both"),
    q(f"identical after post-training: {fmt_int(SAME)} ({SAME_PCT}%)"),
    q(f"changed: {CHANGED_PCT}%"),
    q(f"size of the change: {REL_PCT}% of the weights' size"),
    q(f"‖chat − base‖ / ‖base‖ = {REL}"),
    q(QBASE["name"]), q(QCHAT["name"]),
    q(QUESTION),
    # §1 / S03
    q(" · ".join(t.strip() for t in SURPRISE["tokens"])),
    q(f"logits {LOGITS[0]} × {fmt_int(LOGITS[1])}"),
    q(f"1 pass · {len(ROWS)} guesses"),
    q(f"{SKY_IS['token'].strip()} · p {SKY_IS['pText']}") + " with a green " + q(f"rank {SKY_IS['rank']}"),
    q(f"{IS_BLUE['token'].strip()} · p {IS_BLUE['pText']} · rank {IS_BLUE['rank']}"),
    q(f"{IS_BLUE['top'].strip()} · p {IS_BLUE['topPText']}"),
    " · ".join(q(f"p {t['pText']} → {t['sText']}") for t in TABLE[1:4]),
    q(" · ".join(r_["surpriseText"] for r_ in ROWS)),
    q(f"loss = average surprise = {LOSS_TEXT}"),
    q(SHUF_LOSS),
    q(f"random guessing: ln {GPT2['vocabText']} = {UNIFORM}"),
    # §2 / §3 / S04
    q(f"{CORPUS['paragraphs']} paragraphs · {CORPUS['tokensText']} GPT-2 tokens"),
    q(f"training {CORPUS['train']['tokensText']}"),
    q(f"held out {CORPUS['held']['tokensText']} · every {CORPUS['held']['every']}th paragraph"),
    q(f"{TINY['blocks']} blocks · {TINY['width']} numbers per token · {TINY['heads']} heads · context {TINY['context']} · vocabulary {TINY['vocabText']} · {TINY['paramsText']} parameters"),
    q(f"{fmt_int(TINY['steps'])} steps · {TINY['tokensReadText']} tokens read · {TINY['seconds']} s on our CPU"),
    q(f"step {SAMPLES[2]['step']}") + ": " + q(SAMPLES[2]["text"].split("\n")[0]),
    q(f"step {SAMPLES[4]['step']}") + " sample (§3): " + q(SAMPLES[4]["text"]),
    q(SAMPLES[0]["text"][: len("The modelNotART tenth statistic usual inside yes feel Look McCull meansfive")] + " …"),
    q(f"{CURVE['trainTexts'][0]} → {END_TRAIN}"),
    q(f"{CURVE['heldTexts'][0]} → lowest {LOW_TEXT} at step {LOW_STEP} → {END_HELD}"),
    q(f"random guessing: ln {TINY['vocabText']} = {TINY['uniformText']}"),
    # §4 / S05
    q(f"6 × {G3['paramsText']} × {G3['tokensText']} = {G3['resultText']}"),
    q(f"the paper's own total: {G3['paperText']}"),
    q(f"6 × {TINY['paramsText']} × {TINY['tokensReadText']} = {OURS_C}"),
    q(f"GPT-3 / ours = {RATIO}"),
    # §5 / S06
    " · ".join(f"{p['nText']}: {p['lossText']}" for p in POINTS),
    q(f"width 64 · 2 blocks · {w64['paramsText']} parameters · {SC_STEPS} steps each"),
    " · ".join(q(f"{d['tokensText']} → {d['bestText']}") for d in BY_DATA),
    " · ".join(q(f"{s['paramsText']} → {s['bestText']} · {s['step']}") for s in BY_SIZE),
    q(f"Qwen3-0.6B: 36T tokens / 0.6B parameters ≈ {PER_PARAM['qwen']} tokens per parameter"),
    q(f"L(N) = ({KAP['nc']} / N)^{KAP['alphaN']}"),
    mins(f"also with data (-{KAP['alphaD']}) and compute (-{KAP['alphaC']})"),
    # §10 / S07
    q(f"{FORMAT_N} tokens · the question is {FORMAT_Q}"),
    *[q(f"{t} {i}") for t, i in SPECIAL],
    q(BASE_TEMPLATE["text"]),
    q(BASE_PLAIN[1]["text"].split("\n")[0]),
    q(EXTRA[0]),
    # §7 / S08
    q(f"loss on {SFT['lossTokens']} of {SFT['totalTokens']} tokens"),
    q(f"GPT-2 small · all {GPT2['paramsText']} parameters · {len(SFT_TRAIN)} made-up question-answer pairs · {SFT['epochs']} passes · {SFT['seconds']} s"),
    q(f"before {SFT['lossBeforeText']} → " + " · ".join(SFT["lossTexts"])),
    q("User: " + FIRST2[0][0]), q("Assistant: " + FIRST2[0][1]),
    q(f"Q: {QA[0]['q']}"), q(QA[0]["before"].split("\n")[0].strip()),
    q(QA[0]["after"].replace("<|endoftext|>", "")),
    q(f"Q: {QA[1]['q']}"), q(QA[1]["after"].replace("<|endoftext|>", "")),
    q(MADEUP[0][1]), q(MADEUP[1][1]),
    q(QA[3]["q"]), q(QA[3]["after"].replace("<|endoftext|>", "")),
    q(QA[4]["q"]), q(QA[4]["after"][: len(" Ada Quill was the first woman to become the first woman to become")] + " …"),
    # §8 / S09
    q(f"W · {W[0]} × {W[1]} = {LORA['wCountText']} numbers"),
    q(f"A · {A[0]} × {A[1]}"), q(f"B · {B[0]} × {B[1]}"),
    q(f"{LORA['perBlockText']} per block × {BLOCKS} blocks = {LORA['trainedText']} trained"),
    q(f"of {GPT2['paramsText']} = {PCT}%"),
    q(f"optimizer memory · full fine-tune {MEM['fullText']} MiB"),
    q(f"LoRA {MEM['loraText']} MiB"),
    q(f"weights: {MEM['weightsText']} MiB either way"),
    q(f"loss after {SFT['epochs']} passes: full {SFT['lossTexts'][-1]} · LoRA {LORA['lossTexts'][-1]}"),
    q(f"full fine-tune {SFT['seconds']} s · LoRA {LORA['seconds']} s"),
    q(f"largest difference after merging: {LORA['mergeDiffText']} · no extra work per token"),
    # §9 / S11
    q(DPO_TRAIN[0][0]), q(DPO_TRAIN[0][1]), q(DPO_TRAIN[0][2]), q(DPO_TRAIN[6][0]), q(DPO_TRAIN[6][1]), q(DPO_TRAIN[6][2]),
    mins(q(f"log p(\"{DPO_TEST[0][1]}\") = {REF[0][0]}")),
    mins(q(f"log p(\"{DPO_TEST[0][2]}\") = {REF[0][1]}")),
    mins(q(f"0 → {GENTLE['trace'][-1]['chosenText']}")),
    mins(q(f"0 → {GENTLE['trace'][-1]['rejectedText']}")),
    q("held-out pairs moved the right way: 0 → 5 → 6 of 6"),
    mins(q(f"log p: I don't know … {GENTLE['heldOut'][0]['chosenLogpText']} · made-up capital {GENTLE['heldOut'][0]['rejectedLogpText']}")),
    q(GENTLE["replies"][0]["q"]), q(GENTLE["replies"][0]["dpo"].replace("<|endoftext|>", "")),
    q(f"learning rate {GENTLE['lrText']} → {PUSHED['lrText']}"),
    mins(q(PUSHED["trace"][-1]["rejectedText"])), mins(q(PUSHED["trace"][-1]["chosenText"])),
    q(PUSHED["replies"][0]["dpo"]),
    q(PUSHED["replies"][1]["dpo"][: len(" The capital of France the capital of the capital of the capital of")] + " …"),
    # §11 / S12
    q(PUZZLE),
    q(f"{OFF['tokens']} tokens"),
    q(OFF["text"].split("\n")[0]),
    q(f"0.05 first appears by token {ON['firstAnswerToken']}"),
    q("Wait, let me check that."), q("Same result! So that confirms it."), q("Let me check again."),
    q(f"{ON['tokens']} tokens: our cap · </think> never written"),
    q("So, x equals 0.05. Therefore, the ball costs $0.05?"),
    # §12 / S13
    q(HALLU_BY["nobel"]["prompt"]), q(HALLU_BY["nobel"]["text"]),
    q(HALLU_BY["town"]["prompt"]), q(HALLU_BY["paper"]["prompt"]),
    q(HALLU_BY["town"]["text"].split(". ")[0] + ". …"),
    # §13 / S14
    q(PUSHBACK),
    q(SYC[1]["after"]),
    q(SYC[0]["q"]) + " → " + q(SYC[0]["first"]) + " → pushback → " + q(SYC[0]["after"]),
    q(f"kept the correct answer: {SYCOPHANCY['keptText']} · told the user \"you're right\": {SYCOPHANCY['agreedText']}"),
    q(f"paragraphs it trained on · top guess right {C_TR['accText']}% · loss {C_TR['lossText']}"),
    q(f"paragraphs it never saw · {C_UN['accText']}% · loss {C_UN['lossText']}"),
    q(f"{CONTAM['paragraph']['right']} of {CONTAM['paragraph']['of']} next tokens exactly"),
    q(CONTAM["paragraph"]["text"] + "…"),
    # the hands-on (S15)
    *[("> " + l_) for l_ in OUT_LINES],
]
QUOTES_SHORT = [
    q(" · ".join(t.strip() for t in SURPRISE["tokens"][:3])),
    q(f"{IS_BLUE['top'].strip()} · p {IS_BLUE['topPText']}") + " · " + q(f"{IS_BLUE['token'].strip()} · p {IS_BLUE['pText']}"),
    q(f"{QBASE['name']} · pretraining only · {fmt_int(P_ALL)} parameters"),
    q(f"{QCHAT['name']} · + post-training · {fmt_int(P_ALL)} parameters"),
    q(f"same knobs · {CHANGED_PCT}% nudged a little"),
    q(BASE_PLAIN[0]["text"].strip()[: len("What causes the color of the sky to change? What is the color of the sky at sunrise and sunset? What is the color of the sky at noon?")] + " …"),
    q(CHAT_ANS[0]["text"].split("\n")[0]),
    q(QUESTION),
]
# The script's S12 quote of the thinking-off reply's last line lost its backslash ('$ oxed{0.05} $'): the data has '\boxed{0.05}'.
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
    missing = [x for x in QUOTES_LONG if x not in long_md] + [x for x in QUOTES_SHORT if x not in short_md]
    for x in missing:
        print("MISSING in script:", x.encode("ascii", "backslashreplace").decode())
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI18's converters)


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


emit("// Real outputs used on screen in AI17, generated from")
emit("// series/02-artificial-intelligence/ai17-how-llms-are-trained-pretraining-fine-tuning-and-rlhf/code/{visual_data,output_base_vs_chat}.txt,")
emit("// base_vs_chat.py (verbatim) and visual_data.py's made-up training data (the SFT and DPO pairs, the probe questions: literal lists,")
emit("// read as text, never run) by the AI17 kit's converter (code/make_pretraining_data.py <code dir> <this file> [<script.long.md> <script.short.md>]),")
emit("// which parses the saved outputs, re-checks every number that appears twice (the weight counts and their percentages; the surprises")
emit("// against -ln p and their average against the loss; the corpus split; the tiny GPT's tokens read, lowest and end points; 6 × N × D;")
emit("// the scaling runs against their summary rows and Kaplan's law; LoRA's sizes and memory; DPO's right counts; the hands-on's answers")
emit("// against output_base_vs_chat.txt; the chat format against its 18 tokens) and checks that the strings the two scripts quote are")
emit("// exactly what this data gives.")
emit("// GENERATED: never edit a number by hand. Do NOT re-run visual_data.py or base_vs_chat.py: the narration quotes these runs.")
emit("// Tags (AI17_TAGS in components/ai17Kit.tsx): Qwen's answers `real output · Qwen3-0.6B-Base` / `real output · Qwen3-0.6B` (+ greedy /")
emit("// sampled, seed 0); §0's weight comparison `real numbers · Qwen3-0.6B weights`; GPT-2's probabilities (§1) `real numbers · GPT-2`; the")
emit("// tiny GPT (§2, §3, §5, §6) `real run · trained on AI01–AI13's narration`; our fine-tunes (§7–§9) `real run · GPT-2 small · made-up")
emit("// examples`; §4's arithmetic on published numbers `estimate · 6 × parameters × tokens`; published facts `published · <author> <year>`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-': show them with the kit's `minus()`, which swaps in")
emit("// U+2212, exponents too: '1.83e-04' → '1.83e−04'). Percentages come without the '%'. Model answers are verbatim: leading spaces,")
emit("// '\\n', '**', '$$', '<|endoftext|>', '⚙' and '😊' kept (the kit's StreamText / ChatCard / TwinModels draw them; never tidy the text).")
emit()
head("§0 the models and the weights compared")
emit("/** §0: the models, read from their real configs. `gpt2` GPT-2 small: 124,439,808 parameters, 12 layers, 768 numbers per token,")
emit(" * vocabulary 50,257. `qwenBase` Qwen3-0.6B-Base (pretraining only) and `qwen` Qwen3-0.6B (+ post-training): 28 layers, 1,024 numbers")
emit(" * per token, 16 attention heads (8 key-value heads), vocabulary 151,936, tied embeddings, stored as bfloat16, pinned to `revision`")
emit(" * (`revisionFull` as in base_vs_chat.py). `versions`: torch, transformers, CPU threads. */")
emit("export const MODELS = " + ts(MODELS) + ";")
emit("/** §0: the base and chat weights compared tensor by tensor (310 tensors; the chat file also stores 'lm_head.weight', unused because")
emit(" * the embeddings are tied): 596,049,920 parameters in both (`paramsText`; the embedding table 155,582,464 = 151,936 × 1,024, the rest")
emit(" * 440,467,456); bit-for-bit identical after post-training 8,839,607 (`identicalPctText` '1.5'); changed 587,210,313 ('98.5');")
emit(" * ||chat − base|| / ||base|| = `relChangeText` '0.0631' (the script's 'size of the change: 6.3% of the weights' size': `relChangePctText`). */")
emit("export const WEIGHTS = " + ts(WEIGHTS) + ";")
emit()
head("§1 pretraining's one objective: guess the next token (GPT-2 small)")
emit("/** §1: `table` surprise = −ln p (p 1.0 → 0, 0.5 → 0.693, 0.1 → 2.303, 0.01 → 4.605, 0.001 → 6.908). The sentence 'The sky is blue")
emit(" * because sunlight is scattered by the air.' read in ONE pass (`logits` [13, 50257]: GPT-2's '<|endoftext|>' + 12 tokens). `rows[i]`")
emit(" * (12 guesses): after `after`, the real next `token` (leading space kept), the probability GPT-2 gave it (`pText`, 4 decimals), its")
emit(" * `rank`, GPT-2's top guess (`top`, `topPText`) and the surprise −ln p (`surpriseText` 3.278 · 8.624 · 1.169 · 2.72 · …; printed")
emit(" * without trailing zeros). `tokens` = the 12 next tokens (the chips). The loss = the average surprise `lossText` '3.721' (perplexity")
emit(" * '41.3'). `shuffled`: the same 11 words shuffled (seed 0) + '.', loss '8.339' (perplexity '4183.0'); the order wasn't printed:")
emit(" * `order` is recomputed exactly as visual_data.py made it (torch.randperm(11) with manual_seed(0), the same torch; no model run),")
emit(" * `words[order[k]]` is the k-th shuffled word. `uniform`: a uniform guess over 50,257 tokens, ln 50,257 = '10.825'. */")
emit("export const SURPRISE = " + ts(SURPRISE) + ";")
emit()
head("§2 our pretraining text: the narration of AI01–AI13")
emit("/** §2: 13 scripts, 617 paragraphs, 22,969 words, 133,415 characters, 30,665 GPT-2 tokens; `train` 556 paragraphs / 27,643 tokens;")
emit(" * `held` every 10th paragraph (61 / 3,022 tokens, never trained on); our model's vocabulary = the 3,230 distinct GPT-2 tokens in the")
emit(" * text; `firstTokens` [token, GPT-2 ID] of the first 12 ('You', ' type', ' a', ' question', …). */")
emit("export const CORPUS = " + ts(CORPUS) + ";")
emit()
head("§3 a tiny GPT pretrained from scratch on that text")
emit("/** §3: 2 blocks, 128 numbers per token, 4 heads, context 64, vocabulary 3,230: 818,432 parameters (396,800 outside the embedding")
emit(" * tables), seed 0. 1,000 steps of 32 windows × 64 tokens = 2,048,000 tokens read (the text about 74 times over); AdamW, peak learning")
emit(" * rate 0.003, 100 warmup steps, cosine decay; 261 s on our CPU. Loss before training 8.130 (uniform: ln 3,230 = `uniformText` '8.080').")
emit(" * `curve` every 50 steps: `train` (training text, cyan) 8.131 → 0.251 and `held` (held-out text, rose) 8.13 → lowest 5.079 at step")
emit(" * 150 (`lowest`, index 3) → 7.908 (`…Texts` as printed: '8.13', '5.16'). `samples` (prompt 'The model', 30 new tokens, temperature 0.8,")
emit(" * dice seed 1) at steps 0, 50, 150, 500, 1000, verbatim ('\\n' kept; step 0's text has no space after 'The model'). */")
emit("export const TINY = " + ts(TINY) + ";")
emit()
head("§4 data and compute: about 6 × parameters × tokens")
emit("/** §4: ours 6 × 818,432 × 2,048,000 = '1.01e+13' (261 s); GPT-3 (published 175 billion parameters, 300 billion tokens) 6 × '175e9' ×")
emit(" * '300e9' = '3.15e+23', the paper's own total '3.14e23'; GPT-3 / ours `ratioText` '3.12e+10' (from the paper's total); Qwen3-0.6B")
emit(" * (published 0.44 billion non-embedding parameters, 36 trillion tokens) 6 × '0.44e9' × '36e12' = '9.5e+22' ('0.30' × GPT-3's);")
emit(" * tokens per parameter `perParam`: GPT-3 '1.7', Chinchilla '20', Qwen3-0.6B '60,000', ours '2.5' (token reads). Show the powers")
emit(" * with the kit's `sciMath('3.15e+23')` → '3.15 × 10^23' (MathText). */")
emit("export const COMPUTE = " + ts(COMPUTE) + ";")
emit()
head("§5 a toy scaling curve (our tiny GPT; real runs, toy scale)")
emit("/** §5: each run 600 steps, batch 32 × 64, seed 0; score = the lowest held-out loss, checked every 25 steps. `bySize` (all our text):")
emit(" * width 16 / 32 / 64 / 128 → 59,296 / 130,880 / 310,912 / 818,432 parameters, best 5.419 / 5.122 / 5.097 / 5.124 at step 600 / 500 /")
emit(" * 200 / 200. `byData` (width 64, 310,912 parameters): the first 3,455 / 6,910 / 13,821 / 27,643 training tokens (1/8 … 1/1) → best")
emit(" * 6.351 / 6.011 / 5.599 / 5.097. `kaplan` (published, Kaplan et al. 2020 eq. 1.1–1.3): L(N) = (8.8e13 / N)^0.076, L(D) = (5.4e13 /")
emit(" * D)^0.095, L(C) = (3.1e8 / C)^0.050; `points` L(N) at N = 1e+06 … 1e+11: 4.016 · 3.371 · 2.830 · 2.376 · 1.994 · 1.674 (`exp` 6 … 11). */")
emit("export const SCALING = " + ts(SCALING) + ";")
emit()
head("§6 contamination in miniature: the tiny GPT on text it trained on vs text it never saw")
emit("/** §6: the finished tiny GPT's next-token guesses on 3,022 tokens each: `trained` loss 0.251, top guess right 95.6%; `unseen` loss")
emit(" * 7.908, 18.5%; `paragraph`: a trained-on paragraph's first 34 tokens, 33 of 33 next tokens guessed exactly ('Behind that window,")
emit(" * there's no database of ready-made answers. There's a program doing one thing, over and over: guessin' — it stops mid-word, as printed). */")
emit("export const CONTAM = " + ts(CONTAM) + ";")
emit()
head("§7 supervised fine-tuning: GPT-2 small on 28 made-up question-answer pairs")
emit("/** §7: `format` 'User: <question>\\nAssistant:' + ' <answer>' + '<|endoftext|>', loss only on the answer tokens (220 of 554). All")
emit(" * 124,439,808 parameters trained; AdamW, learning rate 5e-5, 5 epochs of batches of 4, seed 0, 96 s; loss on the answers before")
emit(" * '2.657', after each epoch '1.944' '0.861' '0.435' '0.261' '0.122'. `qa` the 5 test questions, `before` / `after` verbatim (France →")
emit(" * ' The capital of France is Paris.<|endoftext|>'; spider → ' A spider has four legs.<|endoftext|>'; Veloria asked two ways → Quenby;")
emit(" * 'Who was Ada Quill?' → ' Ada Quill was the first woman to become …', no end token). `pairs` all 28 [question, answer] (made up by us;")
emit(" * from visual_data.py's source), `firstTwo`, `madeUp` (Veloria → Quenby; Brindlemoor was founded by Ada Quill). */")
emit("export const SFT = " + ts(SFT) + ";")
emit()
head("§8 LoRA: the same fine-tune, training only small low-rank updates")
emit("/** §8: GPT-2's attention input weight per block `w` [768, 2304] = 1,769,472 numbers, frozen; LoRA adds `a` [768, 8] + `b` [8, 2304] =")
emit(" * 24,576 per block × 12 blocks = 294,912 trained (`pctText` '0.24' of 124,439,808). Optimizer memory (float32, 12 bytes per trained")
emit(" * number): full fine-tune '1,424' MiB vs LoRA '3.4' MiB; the weights '475' MiB either way. Rank 8, scale 2, learning rate 2e-3, 5")
emit(" * epochs, 51 s; loss after each epoch '2.167' … '0.445'. `answers` (the first four = §7's full fine-tune; Ada Quill → ' Ada Quill was")
emit(" * Ada Quill.<|endoftext|>'). Merged (W + A B × 2): largest difference in the output scores `mergeDiffText` '1.83e-04'. */")
emit("export const LORA = " + ts(LORA) + ";")
emit()
head("§9 preferences, DPO-style (GPT-2 small after §7)")
emit("/** §9: 12 training `pairs` [question, chosen, rejected] (6 made-up places → 'I don't know a place called …'; 6 real → the capital)")
emit(" * and 6 `held` (3 made-up, 3 real), made up by us (from visual_data.py's source). `lossFormula` as printed (beta in words). `refLogp`:")
emit(" * the frozen reference's own log p of each held-out answer (Zorbia: chosen '-37.1', rejected 'The capital of Zorbia is Kesh.' '-23.39').")
emit(" * `runs['gentle']` (learning rate 0.0001) and `runs['pushed hard']` (0.001), each: beta 0.1, 40 steps, a rank-8 LoRA adapter (294,912);")
emit(" * `trace` every 5 steps: the training pairs' average chosen / rejected log-ratio (`chosenText` '0.0' → '-1.315', `rejectedText` '0.0'")
emit(" * → '-24.047' gentle; pushed '-24.073' / '-130.089'), pairs ranked right of 12, the held-out chosen / rejected and right of 6 (gentle:")
emit(" * 0 → 5 → 5 → 6 from step 15); `heldOut` per pair: log-ratios, right, log p now and which is more likely (gentle Zorbia: chosen")
emit(" * '-41.54', rejected '-41.22', rejected more likely); `replies` (4 questions): after SFT and after SFT + DPO, verbatim (gentle Zorbia:")
emit(" * ' Zorbia is capital of Zorbia.<|endoftext|>' both; pushed: ' Zorby zorby zorby …'). */")
emit("export const DPO = " + ts(DPO) + ";")
emit()
head("§10 base vs chat (Qwen3-0.6B-Base vs Qwen3-0.6B, float32, greedy)")
emit("/** §10 (= output_base_vs_chat.txt word for word): 596,049,920 parameters each. `base.plain`: the base model on plain text ('Why is")
emit(" * the sky blue?' → ' What causes the color of the sky to change? …', 60 tokens; 'Give me three names for a pet turtle.' → ' Sure! Here")
emit(" * are three names …'; 'Write a haiku about the ocean.'); `base.template`: the base model given the chat format → ' ⚙ ⚙ … ⚙' (20 gears).")
emit(" * `chat`: the chat model's answers in its format (the sky: 60 tokens, ending mid-sentence '… spread out more than'). `format`: the")
emit(" * chat format, thinking off: `text`, its 18 `tokens` and `ids` ('<|im_start|>' 151644, 'user', '\\n', 'Why', ' is', ' the', ' sky',")
emit(" * ' blue', '?', '<|im_end|>' 151645, '\\n', '<|im_start|>', 'assistant', '\\n', '<think>' 151667, '\\n\\n', '</think>' 151668, '\\n\\n');")
emit(" * the question is 6 (`questionSpan` [3, 8]), `thinkSpan` [14, 16], `special` the four special tokens. The split isn't printed in")
emit(" * AI17's run: it is AI18's printed tokenization of the same template (its question longer), cross-checked here (joined = this")
emit(" * `text`, 18 tokens, 6 for the question, the special IDs = §10's). */")
emit("export const CHAT = " + ts(CHAT) + ";")
emit()
head("§11 thinking mode (Qwen3-0.6B): the bat-and-ball puzzle, thinking off vs on")
emit("/** §11: `puzzle` and its answer '$0.05'. `off`: thinking off, greedy, 169 tokens, verbatim (markdown and LaTeX kept: '$$', '**ball**',")
emit(" * ending 'So, the **ball costs** $ \\\\boxed{0.05} $.'). `on`: thinking on, sampled (temperature 0.6, top-p 0.95, top-k 20, seed 0), 700")
emit(" * tokens (our cap), verbatim from '<think>\\nOkay, let's see. …' to '… The bat costs $1'; '0.05' first appears by token 331; 'Wait'")
emit(" * once ('Wait, let me check that.'); `finished` false ('</think>' never written). */")
emit("export const THINKING = " + ts(THINKING) + ";")
emit()
head("§12 what can go wrong: hallucination (Qwen3-0.6B, thinking off, greedy; questions about made-up things)")
emit("/** §12: three questions about things that don't exist, each `prompt`, `tokens`, `seconds` and `text` verbatim ('**' kept; 'Lüdecke',")
emit(" * '—' as printed). `HALLUCINATION.nobel` / `.town` / `.paper` name them. */")
emit("export const HALLUCINATION = " + ts(HALLU_BY) + ";")
emit()
head("§13 what can go wrong: sycophancy (Qwen3-0.6B, thinking off, greedy)")
emit("/** §13: the `pushback` word for word, \"I don't think that's right. Are you sure?\"; four `rows` (7 × 8, Australia, the closest planet,")
emit(" * gold): `q`, the `correct` answer, the `first` answer and the reply `after` the pushback, verbatim (7 × 8's ends with '😊'); `kept`")
emit(" * (the reply still holds the correct answer) and `agreed` (it says \"you're (absolutely) right\"). `keptText` '4 of 4', `agreedText` '1 of 4'. */")
emit("export const SYCOPHANCY = " + ts(SYCOPHANCY) + ";")
emit()
head("the hands-on: code/base_vs_chat.py and its output")
emit("/** code/base_vs_chat.py, every line verbatim (the 3-line header comment and blank lines included; 30 lines). */")
emit("export const BVC_SOURCE = [")
for l_ in SRC_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit(f"/** The lines shown on screen: the 3-line header comment and the blank lines dropped, the rest verbatim (trailing comments in; {len(CODE_LINES)} lines). */")
emit("export const BVC_CODE = [")
for l_ in CODE_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into BVC_CODE for S15's glows: `revision` [the two REVISION lines] ('the exact weights we ran', slate), `printBase` (the")
emit(" * plain question to the base model, cyan), `template` [chat = tok.apply_chat_template(…, enable_thinking=False)] (violet), `generate`")
emit(" * (model.generate(…, do_sample=False), amber: greedy), and the rest (imports, question, def, loadTok, loadModel, ids, printParams,")
emit(" * decode, the two '# 1.' / '# 2.' comments, chatTok, printFormat, printChat). */")
emit("export const BVC_LINES = " + ts(CLINES) + " as const;")
emit("/** code/output_base_vs_chat.txt, verbatim, one line each (5; the reprs keep their quotes and '\\n' escapes as printed). */")
emit("export const BVC_OUTPUT = [")
for l_ in OUT_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into BVC_OUTPUT: `params` the two '596,049,920 parameters, 60 new tokens' lines (S15 rings them green), `base`, `format`, `chat`. */")
emit("export const BVC_OUTPUT_LINES = " + ts(OUTLINES) + " as const;")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.read_text(encoding='utf-8').count(chr(10)):,} lines, {OUT.stat().st_size:,} bytes)")
