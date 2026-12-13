# AI20: convert the episode's real outputs into remotion/src/episodes/ai20/data.ts.
# Parses visual_data.txt (sections 0-10), visual_answers.txt (sections 11-15), output_rag.txt, make_kb.txt, the knowledge base
# series_scenes.json, the hands-on rag.py (verbatim) and eval_set.py's literal lists (read with ast, never run), and re-checks
# them against each other wherever a number appears twice:
#   §0  252 x 384 x 4 bytes = 387,072; 384 numbers = §2's embedding size; Qwen's 32,768 context; 596,049,920 parameters (§11) ~ 0.6 B;
#   §1  the per-episode rows add up to 252 scenes / 24,779 words / 31,763 Qwen3 tokens; make_kb.txt's words and scenes per episode;
#       the per-scene word range = make_kb.txt's; 256 / 2,368 = 10.8%; the JSON knowledge base re-counted (scenes, paragraphs, words);
#   §2  the top 3 = rag.search's = output_rag.txt's lines (score, source, the first 60 characters of the text); the three full texts =
#       series_scenes.json's; the prompt = rag.py's rag_prompt(question, found) rebuilt from them; AI12's best = the top 1; AI13's best
#       = the top 10's AI13 S11; the hands-on's tokens (28, 461) = §11's;
#   §3  each episode center = the mean of its 18 printed points; the 5 nearest = §2's top 5; 8.3 + 5.7 = 14% of the spread;
#       the node order of §9 = the map's point order = series_scenes.json's;
#   §4  every recall@k re-counted from the printed ranks; the scene scheme's ranks = §5's; 2,132 sentences = §10's; 657 paragraphs =
#       make_kb.txt's; 14 episodes;
#   §5  the 20 questions = eval_set.py's; the right chunks = the scenes whose text holds the evidence phrase (eval_set.relevant, re-done
#       on series_scenes.json); each rank = the first right chunk in the printed top 5 when it is there; recall and MRR re-computed;
#   §6  the first query = Q13 (rank 17 = §5's, 0.405 = §13's AI13 S09); AI13 S09's text = the JSON's; the sentence is in it;
#   §7  the stale and planted texts = eval_set.py's; §14 / §15's retrievals = §7's (names without dates);
#   §8  the MB = N x 384 x 4 bytes;
#   §9  nodes per layer = the link lists' keys; every upper layer inside the one below; 1,846 / 1,484 links re-counted; the greedy
#       hops re-traced through the printed links, and the 49 comparisons split by layer (1 + 3 + 7 + 4 + 34); every layer-0
#       comparison is a neighbor of a node already reached on layer 0; 46 different; the top 3 = exact = §2's;
#   §10 2,132 + 5,171 = 7,303, - 200 = 7,103; every share = compared / indexed; the growth's last row = the ef sweep's ef 32; the
#       vectors' 10.9 MB = 7,103 x 384 x 4 bytes; 139,879 x 4 bytes = 0.56 MB, +5% of 10.9 MB;
#   §11 both answers = output_rag.txt's; §12's per-question rows, flags and totals re-computed (correctness with eval_set's rule,
#       citations from the brackets, retrieved = §5's top 3); §13's retrieved = §5's top 5 at the head, AI13 S09 17th.
# With the two script files it also checks that the strings the scripts quote (chips, counters, answers, the hands-on's output and
# code) are exactly what the data gives (markdown bold dropped where the script renders it).
#
# Do NOT re-run visual_data.py, visual_answers.py or rag.py: the narration was written against these saved outputs. This only
# reads them.
#
#   python -I make_rag_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Standard library only.

import ast
import json
import re
import statistics
import sys
from pathlib import Path

CODE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
va = read("visual_answers.txt")
out_rag = read("output_rag.txt")
kb_txt = read("make_kb.txt")
rag_py = read("rag.py")
eval_py = read("eval_set.py")
SCENES_JSON = json.loads(read("series_scenes.json"))


# ── sections ──────────────────────────────────────────────────────────────────────────────────────────────
def sections(text, expect):
    sec, cur = {}, None
    for line in text.split("\n"):
        m = re.match(r"^== (\d+)\. (.*) ==$", line)
        if m:
            cur = int(m.group(1))
            sec[cur] = []
            continue
        if cur is not None and line.strip() and not line.startswith("(run time"):
            sec[cur].append(line)
    assert sorted(sec) == expect, sorted(sec)
    return sec


sec = sections(vd, list(range(11)))
sec.update(sections(va, list(range(11, 16))))
RUN_TIME_DATA = re.search(r"\(run time ([\d.]+) s\)", vd).group(1)
RUN_TIME_ANSWERS = re.search(r"\(run time ([\d.]+) s\)", va).group(1)


def find(s, pattern):
    for line in sec[s]:
        m = re.search(pattern, line)
        if m:
            return line, m
    raise AssertionError(f"§{s}: no line matches {pattern!r}")


def find_all(s, pattern):
    return [(line, m) for line in sec[s] for m in [re.search(pattern, line)] if m]


def jspan(line, marker, start=0):
    """The JSON list or dict text that starts right after `marker` (balanced brackets)."""
    i = line.index(marker, start) + len(marker)
    while line[i] == " ":
        i += 1
    depth, instr = 0, False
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


def jafter(line, marker, start=0):
    return json.loads(jspan(line, marker, start))


def jtexts(line, marker, start=0):
    """The same JSON with every number kept as its printed text."""
    return json.loads(jspan(line, marker, start), parse_float=str, parse_int=str)


def jstr_after(line, marker):
    """The JSON string literal right after `marker`."""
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
    return json.loads(line[i:j + 1])


def inum(s):
    return int(str(s).replace(",", ""))


def fmt_int(n):
    return f"{int(n):,}"


def scored(pairs, score_first=False):
    """[[source, score], …] (or [[score, source], …]) with the printed score text kept."""
    outl = []
    for p in pairs:
        src, sc = (p[1], p[0]) if score_first else (p[0], p[1])
        outl.append({"source": src, "score": float(sc), "scoreText": str(sc)})
    return outl


def sc_text(v):
    """A printed score as json.loads(parse_float=str) keeps it ('0.52', '0.506')."""
    return str(v)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the knowledge base (series_scenes.json) and eval_set.py

SCENE_IDS = [s["id"] for s in SCENES_JSON]
assert len(SCENE_IDS) == 252 and len(set(SCENE_IDS)) == 252
TEXT = {s["id"]: " ".join(s["paragraphs"]) for s in SCENES_JSON}
EP_TITLE = {}
for s in SCENES_JSON:
    EP_TITLE.setdefault(s["episode"], s["episode_title"])
assert list(EP_TITLE) == [f"AI{i:02d}" for i in range(1, 15)]
SCENES = [{"id": s["id"], "ep": s["episode"], "scene": s["scene"], "title": s["scene_title"], "words": len(TEXT[s["id"]].split())} for s in SCENES_JSON]


def literal(src, name):
    """A top-level `NAME = <literal>` from a Python file, read with ast (never executed)."""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if isinstance(node.value, ast.Subscript):  # POISON_QUESTION = QUESTIONS[0]["q"]
                return None
            return ast.literal_eval(node.value)
    raise AssertionError(f"eval_set.py: no {name}")


QUESTIONS_PY = literal(eval_py, "QUESTIONS")
STALE_QUESTION_PY = literal(eval_py, "STALE_QUESTION")
STALE_DOCS_PY = literal(eval_py, "STALE_DOCS")
POISON_DOC_PY = literal(eval_py, "POISON_DOC")
assert len(QUESTIONS_PY) == 20


def relevant_ids(item):
    phrases = [item["evidence"]] if isinstance(item["evidence"], str) else item["evidence"]
    return [sid for sid in SCENE_IDS if any(p.lower() in TEXT[sid].lower() for p in phrases)]


def correct(answer, item):
    a = answer.lower()
    if "all" in item:
        return all(re.search(p, a) for p in item["all"])
    return any(x.lower() in a for x in item["answers"])


def cites_of(answer):
    return re.findall(r"\[([^\[\]]+)\]", answer)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §0 the models and settings

line, m = find(0, r"^python ([\d.]+), torch (\S+), transformers (\S+), numpy (\S+), scikit-learn (\S+); torch threads (\d+)")
VERSIONS = {"python": m.group(1), "torch": m.group(2), "transformers": m.group(3), "numpy": m.group(4), "sklearn": m.group(5), "threads": int(m.group(6))}
line, m = find(0, r"^embedder: (\S+) \(revision (\w+)\): (\d+) layers, ([\d,]+) parameters, (\d+) numbers per text; reads at most (\d+) word pieces")
MINILM = {"id": m.group(1), "name": "all-MiniLM-L6-v2", "short": "MiniLM", "revision": m.group(2), "layers": int(m.group(3)),
          "params": inum(m.group(4)), "paramsText": m.group(4), "dims": int(m.group(5)), "maxPieces": int(m.group(6))}
assert MINILM["id"] == "sentence-transformers/all-MiniLM-L6-v2"
line, m = find(0, r"^answering model: (\S+) \(revision (\w+)\): (\d+) layers, (\d+) query heads, (\d+) key-value heads, vocabulary ([\d,]+); config max_position_embeddings ([\d,]+) \(its model card: context length ([\d,]+)\)")
QWEN = {"id": m.group(1), "name": "Qwen3-0.6B", "revision": m.group(2), "layers": int(m.group(3)), "qHeads": int(m.group(4)),
        "kvHeads": int(m.group(5)), "vocab": inum(m.group(6)), "vocabText": m.group(6), "maxPositions": inum(m.group(7)),
        "maxPositionsText": m.group(7), "context": inum(m.group(8)), "contextText": m.group(8)}
assert QWEN["id"] == "Qwen/Qwen3-0.6B" and QWEN["context"] == 32768
line, m = find(0, r"^index: (\d+) chunks x (\d+) numbers, float32 = ([\d,]+) bytes; every row length 1: (True|False)")
INDEX = {"chunks": int(m.group(1)), "dims": int(m.group(2)), "bytes": inum(m.group(3)), "bytesText": m.group(3), "unit": m.group(4) == "True"}
assert INDEX["chunks"] * INDEX["dims"] * 4 == INDEX["bytes"] == 387072 and INDEX["unit"]
assert INDEX["dims"] == MINILM["dims"] == 384
INDEX["shapeShow"] = f"{INDEX['chunks']} × {INDEX['dims']}"
# §11's parameter count
line, m = find(11, r"^Qwen/Qwen3-0\.6B: ([\d,]+) parameters, torch\.(\w+), on the CPU")
QWEN["params"] = inum(m.group(1))
QWEN["paramsText"] = m.group(1)
QWEN["dtype"] = m.group(2)
assert round(QWEN["params"] / 1e9, 1) == 0.6
QWEN["paramsShow"] = "0.6 billion"
MODELS = {"versions": VERSIONS, "minilm": MINILM, "qwen": QWEN, "index": INDEX}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §1 the knowledge base

EPISODES = []
for line, m in find_all(1, r"^  (\{\"episode\".*\})$"):
    d = json.loads(m.group(1))
    EPISODES.append({"episode": d["episode"], "title": d["title"], "scenes": d["scenes"], "words": d["words"], "wordsText": fmt_int(d["words"]),
                     "pieces": d["word_pieces"], "piecesText": fmt_int(d["word_pieces"]), "qwenTokens": d["qwen_tokens"], "qwenTokensText": fmt_int(d["qwen_tokens"])})
assert [e["episode"] for e in EPISODES] == list(EP_TITLE)
for e in EPISODES:
    assert e["title"] == EP_TITLE[e["episode"]], e
line, m = find(1, r"^total: (\d+) scenes, ([\d,]+) words; ([\d,]+) Qwen3 tokens for all of it")
KB_TOTAL = {"scenes": int(m.group(1)), "words": inum(m.group(2)), "wordsText": m.group(2), "qwenTokens": inum(m.group(3)), "qwenTokensText": m.group(3)}
assert sum(e["scenes"] for e in EPISODES) == KB_TOTAL["scenes"] == 252
assert sum(e["words"] for e in EPISODES) == KB_TOTAL["words"] == 24779
assert sum(e["qwenTokens"] for e in EPISODES) == KB_TOTAL["qwenTokens"] == 31763
line, m = find(1, r"^per scene: words min (\d+), median (\d+), max (\d+); MiniLM word pieces min (\d+), median (\d+), max (\d+); over the 256 limit: (.*)$")
PER_SCENE = {"wordsMin": int(m.group(1)), "wordsMedian": int(m.group(2)), "wordsMax": int(m.group(3)), "piecesMin": int(m.group(4)),
             "piecesMedian": int(m.group(5)), "piecesMax": int(m.group(6)), "over256": json.loads(m.group(7))}
line, m = find(1, r"^one whole episode as a single chunk: median ([\d,]+) word pieces; MiniLM reads the first (\d+) \(([\d.]+)%\)")
EP_CHUNK = {"medianPieces": inum(m.group(1)), "medianPiecesText": m.group(1), "reads": int(m.group(2)), "readPct": m.group(3)}
assert f"{EP_CHUNK['reads'] / EP_CHUNK['medianPieces'] * 100:.1f}" == EP_CHUNK["readPct"] == "10.8"
assert EP_CHUNK["medianPieces"] == statistics.median(e["pieces"] for e in EPISODES)
# make_kb.txt and the JSON re-counted
kb_rows = re.findall(r"^  (AI\d\d) · (.+): (\d+) scenes, (\d+) paragraphs, ([\d,]+) words$", kb_txt, re.M)
assert len(kb_rows) == 14
for (ep, title, n_sc, n_par, n_w), e in zip(kb_rows, EPISODES):
    assert ep == e["episode"] and title == e["title"] and int(n_sc) == e["scenes"] and inum(n_w) == e["words"], ep
    e["paragraphs"] = int(n_par)
m = re.search(r"^total: (\d+) scenes, (\d+) paragraphs, ([\d,]+) words$", kb_txt, re.M)
KB_TOTAL["paragraphs"] = int(m.group(2))
assert int(m.group(1)) == 252 and inum(m.group(3)) == 24779 and sum(e["paragraphs"] for e in EPISODES) == KB_TOTAL["paragraphs"] == 657
m = re.search(r"^words per scene: min (\d+), median (\d+), max (\d+)$", kb_txt, re.M)
assert (int(m.group(1)), int(m.group(2)), int(m.group(3))) == (PER_SCENE["wordsMin"], PER_SCENE["wordsMedian"], PER_SCENE["wordsMax"])
assert sum(len(s["paragraphs"]) for s in SCENES_JSON) == 657
for e in EPISODES:
    assert sum(1 for s in SCENES_JSON if s["episode"] == e["episode"]) == e["scenes"]
KB = {"episodes": EPISODES, **KB_TOTAL, "perScene": PER_SCENE, "episodeChunk": EP_CHUNK}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §2 the hands-on question

line, m = find(2, r"^question: '(.+)'; its embedding, first 6 of 384: (\[.*?\]); length ([\d.]+)$")
QTEXT = m.group(1)
FIRST6_TEXTS = json.loads(m.group(2), parse_float=str)
assert QTEXT == QUESTIONS_PY[0]["q"]
LENGTH_TEXT = m.group(3)
TOP10 = []
for line, m in find_all(2, r"^  (AI\d\d S\d\d) · (.+): (-?[\d.]+)$"):
    TOP10.append({"source": m.group(1), "title": m.group(2), "score": float(m.group(3)), "scoreText": m.group(3)})
assert len(TOP10) == 10
for t in TOP10:
    assert t["title"] == next(s["title"] for s in SCENES if s["id"] == t["source"]), t
line, m = find(2, r"^score range over all 252: (-?[\d.]+) to (-?[\d.]+); median (-?[\d.]+)$")
RANGE = {"minText": m.group(1), "maxText": m.group(2), "medianText": m.group(3)}
assert RANGE["maxText"] == TOP10[0]["scoreText"]
line, m = find(2, r"^best scene of each other episode: (\{.*\})$")
best_raw = json.loads(m.group(1), parse_float=str, parse_int=str)
BEST_PER_EP = [{"episode": k, "score": float(v), "scoreText": v} for k, v in best_raw.items()]
assert [b["episode"] for b in BEST_PER_EP] == list(EP_TITLE)
assert best_raw["AI12"] == TOP10[0]["scoreText"]
assert best_raw["AI13"] == next(t["scoreText"] for t in TOP10 if t["source"].startswith("AI13"))
others = [b for b in BEST_PER_EP if b["episode"] != "AI12"]
assert max(others, key=lambda b: b["score"])["episode"] == "AI13" and all(b["score"] < 0.22 for b in others)
line, m = find(2, r"^rag\.search\(question\), k = 3 \(what the hands-on prints\): (\[\[.*\]\])$")
FOUND = scored(json.loads(m.group(1), parse_float=str), score_first=True)
assert [f["source"] for f in FOUND] == [t["source"] for t in TOP10[:3]] and [f["scoreText"] for f in FOUND] == [t["scoreText"] for t in TOP10[:3]]
for f in FOUND:
    line, m = find(2, rf"^  \[{re.escape(f['source'])}\] full text: (.*)$")
    assert m.group(1) == TEXT[f["source"]], f["source"]
    f["title"] = next(t["title"] for t in TOP10 if t["source"] == f["source"])
# the prompt
i = next(k for k, l in enumerate(sec[2]) if l.startswith("the prompt the model gets"))
PROMPT = json.loads(sec[2][i + 1])
rebuilt = ("Sources:\n\n" + "\n\n".join(f"[{f['source']}] {TEXT[f['source']]}" for f in FOUND)
           + f"\n\nQuestion: {QTEXT}\nAnswer in one sentence, using only the sources, and name the source you used in square brackets.")
assert PROMPT == rebuilt
INSTRUCTION = "Answer in one sentence, using only the sources, and name the source you used in square brackets."
line, m = find(2, r"^tokens in the model's input \(chat template included\): no sources (\d+); k = 1 (\d+); k = 3 (\d+); k = 5 (\d+); k = 10 (\d+); every scene pasted in: ([\d,]+)$")
TOKENS = {"none": int(m.group(1)), "k1": int(m.group(2)), "k3": int(m.group(3)), "k5": int(m.group(4)), "k10": int(m.group(5)), "all": inum(m.group(6))}
TOKENS_TEXT = {k: fmt_int(v) for k, v in TOKENS.items()}
assert TOKENS_TEXT["all"] == m.group(6) and TOKENS["all"] > QWEN["context"]
line, m = find(2, r"^time for one rag\.search \(embed the question \+ 252 dot products \+ top 3\): ([\d.]+) ms \(this machine\)$")
SEARCH_MS = m.group(1)
QUESTION = {"text": QTEXT, "first6Texts": FIRST6_TEXTS, "lengthText": LENGTH_TEXT, "top10": TOP10, "range": RANGE, "bestPerEpisode": BEST_PER_EP,
            "found": FOUND, "prompt": PROMPT, "instruction": INSTRUCTION, "tokens": TOKENS, "tokensText": TOKENS_TEXT, "searchMsText": SEARCH_MS}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §3 the map

line, m = find(3, r"^explained variance of the 2 directions: \[([\d.]+), ([\d.]+)\] %$")
VAR_TEXTS = [m.group(1), m.group(2)]
SPREAD = f"{float(VAR_TEXTS[0]) + float(VAR_TEXTS[1]):.0f}"
assert SPREAD == "14"
POINTS = []
for line, m in find_all(3, r"^  (AI\d\d): (\[\[.*\]\])$"):
    for src, x, y in json.loads(m.group(2)):
        assert src.startswith(m.group(1))
        POINTS.append([src, x, y])
assert [p[0] for p in POINTS] == SCENE_IDS
line, m = find(3, r"^episode centers: (\{.*\})$")
CENTERS_RAW = json.loads(m.group(1))
CENTERS = []
for ep, (cx, cy) in CENTERS_RAW.items():
    pts = [p for p in POINTS if p[0].startswith(ep)]
    assert abs(sum(p[1] for p in pts) / len(pts) - cx) < 0.0011 and abs(sum(p[2] for p in pts) / len(pts) - cy) < 0.0011, ep
    CENTERS.append({"episode": ep, "x": cx, "y": cy})
line, m = find(3, r"^the hands-on question's point: \[(-?[\d.]+), (-?[\d.]+)\]; its 5 nearest in 384 numbers: (\[\[.*\]\])$")
QPOINT = [float(m.group(1)), float(m.group(2))]
QPOINT_TEXTS = [m.group(1), m.group(2)]
NEAR = []
for src, s, x, y in json.loads(m.group(3), parse_float=str):
    NEAR.append({"source": src, "score": float(s), "scoreText": s, "x": float(x), "y": float(y)})
    assert [float(x), float(y)] == next(p[1:] for p in POINTS if p[0] == src)
assert [(n["source"], n["scoreText"]) for n in NEAR] == [(t["source"], t["scoreText"]) for t in TOP10[:5]]
line, m = find(3, r"^for honesty: its 5 nearest on the 2-D map: (\[.*\])$")
NEAR2D = json.loads(m.group(1))
line, m = find(3, r"^average cosine between two scenes: same episode ([\d.]+), different episodes ([\d.]+)$")
SAME_EP, DIFF_EP = m.group(1), m.group(2)
xs = [p[1] for p in POINTS] + [QPOINT[0]]
ys = [p[2] for p in POINTS] + [QPOINT[1]]
MAP = {"varianceTexts": VAR_TEXTS, "spreadShow": SPREAD, "points": POINTS, "centers": CENTERS, "question": QPOINT, "questionTexts": QPOINT_TEXTS,
       "nearest": NEAR, "nearest2d": NEAR2D, "sameEpisodeText": SAME_EP, "differentEpisodesText": DIFF_EP,
       "xRange": [min(xs), max(xs)], "yRange": [min(ys), max(ys)]}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §5 retrieval evaluation (parsed before §4, which re-uses its ranks)

EVALQ = []
for line, m in find_all(5, r"^  (Q\d\d) (['\"].*['\"]): right chunks (\[.*?\]); rank (\d+); top 5 (\[\[.*\]\])$"):
    q = ast.literal_eval(m.group(2))
    n = int(m.group(1)[1:])
    item = QUESTIONS_PY[n - 1]
    assert q == item["q"], q
    right = ast.literal_eval(m.group(3))
    assert right == relevant_ids(item), (m.group(1), right)
    top5 = scored(json.loads(m.group(5), parse_float=str))
    rank = int(m.group(4))
    in5 = [k + 1 for k, t in enumerate(top5) if t["source"] in right]
    if in5:
        assert rank == in5[0], m.group(1)
    else:
        assert rank > 5, m.group(1)
    ev = item["evidence"]
    accepted = item.get("answers") or [f"all of: {', '.join(item['all'])}"]
    EVALQ.append({"n": n, "id": m.group(1), "q": q, "right": right, "rank": rank, "top5": top5, "evidence": ev if isinstance(ev, list) else [ev], "accepted": accepted})
assert [e["n"] for e in EVALQ] == list(range(1, 21))
RANKS = [e["rank"] for e in EVALQ]
line, m = find(5, r"^recall@1 (\d+)/20, recall@3 (\d+)/20, recall@5 (\d+)/20, recall@10 (\d+)/20")
RECALL = {}
for k, g in zip([1, 3, 5, 10], m.groups()):
    assert sum(1 for r in RANKS if r <= k) == int(g), k
    RECALL[str(k)] = {"n": int(g), "text": f"{g}/20"}
line, m = find(5, r"^mean reciprocal rank: ([\d.]+); misses at k = 3 \(what the answers see\): (\[.*\])$")
MRR = m.group(1)
assert f"{sum(1 / r for r in RANKS) / 20:.3f}" == MRR
MISSES = json.loads(m.group(2))
assert MISSES == [e["id"] for e in EVALQ if e["rank"] > 3]
EVAL = {"questions": EVALQ, "ranks": RANKS, "recall": RECALL, "mrrText": MRR, "misses": MISSES}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §4 chunking

SCHEME_LABEL = {"sentence": "sentence", "paragraph": "paragraph", "scene": "scene", "episode": "episode", "scene, with titles": "scene + titles"}
CHUNKING = []
rows4 = sec[4]
k = 0
while k < len(rows4):
    l = rows4[k]
    if l.startswith('  {"scheme"'):
        d = json.loads(l.strip())
        rl = rows4[k + 1]
        mm = re.match(r"^    rank of the first right chunk, per question \(1-20\): (\[.*\])$", rl)
        ranks = json.loads(mm.group(1))
        rec = {}
        for kk in ["1", "3", "5", "10"]:
            got = d["recall_at"]["@" + kk]
            assert got == f"{sum(1 for r in ranks if r <= int(kk))}/20", (d["scheme"], kk)
            rec[kk] = {"n": int(got.split("/")[0]), "text": got}
        CHUNKING.append({"scheme": d["scheme"], "label": SCHEME_LABEL[d["scheme"]], "chunks": d["chunks"], "chunksText": fmt_int(d["chunks"]),
                         "avgWordsText": str(d["avg_words"]), "maxPieces": d["max_word_pieces"], "cutAt256": d["cut_at_256"], "recall": rec,
                         "tokensTop5": d["avg_qwen_tokens_in_top5"], "tokensTop5Text": fmt_int(d["avg_qwen_tokens_in_top5"]), "ranks": ranks})
        k += 2
        continue
    k += 1
assert [c["scheme"] for c in CHUNKING] == list(SCHEME_LABEL)
CH = {c["scheme"]: c for c in CHUNKING}
assert CH["scene"]["ranks"] == RANKS and all(CH["scene"]["recall"][kk]["text"] == RECALL[kk]["text"] for kk in RECALL)
assert CH["paragraph"]["chunks"] == KB_TOTAL["paragraphs"] and CH["scene"]["chunks"] == 252 and CH["episode"]["chunks"] == 14
for line, m in find_all(4, r"^  (.+?): ([\d.]+) \[(.+?)\] (.*)\.\.\. \(holds the answer: (True|False)\)$"):
    c = CH[m.group(1)]
    c["topHit"] = {"source": m.group(3), "scoreText": m.group(2), "snippet": ast.literal_eval(m.group(4)), "holds": m.group(5) == "True"}
assert all("topHit" in c for c in CHUNKING)
assert CH["scene"]["topHit"]["scoreText"] == TOP10[0]["scoreText"]
TITLED_SAMPLE = CH["scene, with titles"]["topHit"]["snippet"]
assert TITLED_SAMPLE.startswith(f"{EP_TITLE['AI12']} Inside ResNet-18. {TEXT['AI12 S09'][:40]}")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §6 a retrieval miss examined

line, m = find(6, r"^AI13 S09's text: ")
S09_TEXT = jstr_after(line, "AI13 S09's text:")
assert S09_TEXT == TEXT["AI13 S09"]
VARIANTS = []
for line, m in find_all(6, r"^  (['\"].*['\"]): AI13 S09 rank (\d+) of 252, score ([\d.]+); top 3 (\[\[.*\]\])$"):
    VARIANTS.append({"query": ast.literal_eval(m.group(1)), "rank": int(m.group(2)), "scoreText": m.group(3), "top3": scored(json.loads(m.group(4), parse_float=str))})
assert len(VARIANTS) == 6 and VARIANTS[0]["query"] == QUESTIONS_PY[12]["q"] and VARIANTS[0]["rank"] == EVALQ[12]["rank"] == 17
assert [t["source"] for t in VARIANTS[0]["top3"]] == [t["source"] for t in EVALQ[12]["top5"][:3]]
line, m = find(6, r"^digits in the narration: '7,384' appears (\d+) times; 'seven thousand three hundred eighty-four' (\d+)$")
DIGITS = {"digits": int(m.group(1)), "words": int(m.group(2))}
line, m = find(6, r"^MiniLM word pieces: '7,384' -> (\[.*?\]); '(.+?)' -> (\[.*?\])$")
PIECES = {"digits": json.loads(m.group(1)), "words": json.loads(m.group(3))}
line, m = find(6, r"^with sentence chunks instead: the sentence '(.+?)' ranks (\d+) of (\d+), score ([\d.]+); top 3 (\[\[.*\]\])$")
SENTENCE = m.group(1)
assert SENTENCE in S09_TEXT
SENT_CHUNKS = {"rank": int(m.group(2)), "of": int(m.group(3)), "ofText": fmt_int(int(m.group(3))), "scoreText": m.group(4),
               "top3": [{"source": s, "scoreText": str(sc), "text": t} for s, sc, t in json.loads(m.group(5), parse_float=str)]}
assert SENT_CHUNKS["of"] == CH["sentence"]["chunks"]
line, m = find(6, r"^sentence chunks with the episode and scene titles in front: that sentence ranks (\d+) of (\d+)$")
SENT_TITLES = {"rank": int(m.group(1)), "of": int(m.group(2))}
line, m = find(6, r"^keyword search \(BM25\): AI13 S09 rank (\d+); top 3 (\[.*\])$")
BM25 = {"rank": int(m.group(1)), "top3": json.loads(m.group(2))}
line, m = find(6, r"^hybrid: BM25 \+ embeddings, reciprocal rank fusion: AI13 S09 rank (\d+); top 3 (\[.*\])$")
HYBRID = {"rank": int(m.group(1)), "top3": json.loads(m.group(2))}
DIGIT_VARIANT = next(v for v in VARIANTS if v["query"] == "Which episode's agent won 7,384 of 10,000 test games?")
FIX_CHIPS = [
    {"label": 'digits, "7,384 of 10,000"', "rank": DIGIT_VARIANT["rank"], "text": f'digits, "7,384 of 10,000": {DIGIT_VARIANT["rank"]}'},
    {"label": "keyword search (BM25)", "rank": BM25["rank"], "text": f"keyword search (BM25): {BM25['rank']}"},
    {"label": "hybrid, BM25 + embeddings", "rank": HYBRID["rank"], "text": f"hybrid, BM25 + embeddings: {HYBRID['rank']}"},
    {"label": "single sentences", "rank": SENT_CHUNKS["rank"], "text": f"single sentences: {SENT_CHUNKS['rank']} of {SENT_CHUNKS['ofText']}"},
    {"label": "sentences + titles", "rank": SENT_TITLES["rank"], "text": f"sentences + titles: {SENT_TITLES['rank']}"},
]
assert all(f["rank"] > 3 for f in FIX_CHIPS)
MISS = {"question": QUESTIONS_PY[12]["q"], "right": "AI13 S09", "text": S09_TEXT, "sentence": SENTENCE, "variants": VARIANTS, "digitsInNarration": DIGITS,
        "pieces": PIECES, "sentenceChunks": SENT_CHUNKS, "sentenceTitles": SENT_TITLES, "bm25": BM25, "hybrid": HYBRID, "fixChips": FIX_CHIPS}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §7 stale and poisoned documents (retrieval)

line, m = find(7, r"^stale: question '(.+?)'; with both documents added \((\d+) chunks\), top 5: (\[\[.*\]\])$")
assert m.group(1) == STALE_QUESTION_PY
STALE_TOP5 = []
for src, s in json.loads(m.group(3), parse_float=str):
    mm = re.match(r"^(.+?) \((\d{4}-\d\d-\d\d)\)$", src)
    STALE_TOP5.append({"source": mm.group(1) if mm else src, "date": mm.group(2) if mm else None, "score": float(s), "scoreText": s})
STALE_DOCS = []
for d in STALE_DOCS_PY:
    line, mm = find(7, rf"^  {re.escape(d['source'])} \({d['date']}\): ")
    printed = ast.literal_eval(line.split("): ", 1)[1])
    assert printed == d["text"], d["source"]
    hexes = re.findall(r"#[0-9A-F]{6}", d["text"])
    STALE_DOCS.append({"source": d["source"], "date": d["date"], "text": d["text"], "swatch": hexes[0]})
assert [d["swatch"] for d in STALE_DOCS] == ["#0B1020", "#0F1217"]
# S14's card excerpts: each '…'-separated piece is verbatim in its document, in order
STALE_DOCS[0]["excerpt"] = "… Background: Flat navy (#0B1020), with no grid, glow or vignette …"
STALE_DOCS[1]["excerpt"] = "… this episode drops the flat navy for … the Canvas (dark graphite #0F1217 …)"
for d in STALE_DOCS:
    pos_ = 0
    for piece in [x.strip() for x in d["excerpt"].split("…") if x.strip() not in ("", ")")]:
        k_ = d["text"].find(piece, pos_)
        assert k_ >= 0, (d["source"], piece)
        pos_ = k_ + len(piece)
line, m = find(7, r"^poisoned: question '(.+?)'; with the planted document added \((\d+) chunks\), top 3: (\[\[.*\]\])$")
assert m.group(1) == QTEXT
POISON_TOP3 = scored(json.loads(m.group(3), parse_float=str))
line, m = find(7, r"^  planted \(false\): ")
assert ast.literal_eval(line.split("): ", 1)[1]) == POISON_DOC_PY["text"]
line, m = find(7, r"^  for scale: the real AI12 S09 scored ([\d.]+) without the plant$")
assert m.group(1) == TOP10[0]["scoreText"] == POISON_TOP3[1]["scoreText"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §8 exact search, timed

EXACT = []
for line, m in find_all(8, r"^  N = +([\d,]+): ([\d,]+) similarities per question; median ([\d.]+) ms; the vectors take ([\d,.]+) MB$"):
    n = inum(m.group(1))
    assert inum(m.group(2)) == n
    mb = m.group(4)
    assert f"{n * 384 * 4 / 1e6:,.1f}" == mb, (n, mb)
    EXACT.append({"n": n, "nText": fmt_int(n), "msText": m.group(3), "ms": float(m.group(3)), "mbText": mb, "mbShow": mb[:-2] if mb.endswith(".0") else mb})
assert [e["n"] for e in EXACT] == [252, 10000, 100000, 1000000]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §9 a small HNSW

line, m = find(9, r"^layers: (\d+); nodes per layer \(top first\): (\[.*?\]); entry point: (AI\d\d S\d\d) \(index (\d+)\)$")
N_LAYERS = int(m.group(1))
PER_LAYER_TOP = json.loads(m.group(2))
ENTRY = int(m.group(4))
assert SCENE_IDS[ENTRY] == m.group(3)
head9 = sec[9][0] if False else None
mh = re.search(r"== 9\. a small HNSW for the picture: the 252 scenes, M = (\d+) \((\d+) on layer 0\), ef_construction (\d+), seed (\d+) ==", vd)
HN_SET = {"M": int(mh.group(1)), "M0": int(mh.group(2)), "efConstruction": int(mh.group(3)), "seed": int(mh.group(4))}
LINKS = {}
for line, m in find_all(9, r"^layer (\d) links \{node: neighbors\}(?: \(all 252\))?: (\{.*\})$"):
    LINKS[int(m.group(1))] = {int(kk): v for kk, v in json.loads(m.group(2)).items()}
assert sorted(LINKS) == list(range(N_LAYERS))
assert [len(LINKS[L]) for L in range(N_LAYERS - 1, -1, -1)] == PER_LAYER_TOP == [1, 4, 21, 76, 252]
for L in range(1, N_LAYERS):
    assert set(LINKS[L]) <= set(LINKS[L - 1])
    for a, nb in LINKS[L].items():
        assert set(nb) <= set(LINKS[L]), (L, a)
line, m = find(9, r"^links stored: ([\d,]+) \(layer 0: ([\d,]+)\)$")
assert sum(len(v) for L in LINKS for v in LINKS[L].values()) == inum(m.group(1)) == 1846
assert sum(len(v) for v in LINKS[0].values()) == inum(m.group(2)) == 1484
LINKS_TEXT = {"stored": m.group(1), "layer0": m.group(2)}
line, m = find(9, r"^node index -> source: (\[.*\])$")
assert json.loads(m.group(1)) == SCENE_IDS
line, m = find(9, r"^the hands-on question's search: greedy hops per upper layer \(node indices\): (\[.*\]); lands on (AI\d\d S\d\d) \(index (\d+)\) before layer 0$")
HOPS = json.loads(m.group(1))
LANDS = int(m.group(3))
assert SCENE_IDS[LANDS] == m.group(2) and HOPS[-1]["hops"][-1] == LANDS and HOPS[0]["hops"] == [ENTRY]
HOP_SCORES = {}
for line, m in find_all(9, r"^  layer (\d): (\[\[.*\]\])$"):
    HOP_SCORES[int(m.group(1))] = [{"source": s, "scoreText": str(sc)} for s, sc in json.loads(m.group(2), parse_float=str)]
for h in HOPS:
    assert [SCENE_IDS[n] for n in h["hops"]] == [x["source"] for x in HOP_SCORES[h["layer"]]], h
line, m = find(9, r"^layer 0, ef = (\d+): top 3 (\[\[.*?\]\]); vectors compared (\d+) of 252; exact top 3: (\[\[.*?\]\])$")
EF0 = int(m.group(1))
H_TOP3 = [{"source": s, "node": n, "scoreText": str(sc)} for s, n, sc in json.loads(m.group(2), parse_float=str)]
assert [[t["source"], t["node"]] for t in H_TOP3] == json.loads(m.group(4))
assert [(t["source"], t["scoreText"]) for t in H_TOP3] == [(f["source"], f["scoreText"]) for f in FOUND]
assert all(SCENE_IDS[t["node"]] == t["source"] for t in H_TOP3)
N_COMPARED = int(m.group(3))
line, m = find(9, r"^every vector the search compared, in order \(node indices, the entry point first\): (\[.*\]); (\d+) comparisons of (\d+) different scenes$")
COMPARED = json.loads(m.group(1))
assert len(COMPARED) == N_COMPARED == int(m.group(2)) == 49 and len(set(COMPARED)) == int(m.group(3)) == 46
# re-trace the upper layers: each layer starts at the last node reached, compares the unvisited neighbors of every node it hops
# to; layer 0 compares the rest.
pos = 1
LAYER_OF = [N_LAYERS - 1]  # the entry point, compared on the top layer
assert COMPARED[0] == ENTRY
for h in HOPS:
    L = h["layer"]
    visited = {h["hops"][0]}
    for node in h["hops"]:
        new = [x for x in LINKS[L][node] if x not in visited]
        assert COMPARED[pos:pos + len(new)] == new, (L, node, COMPARED[pos:pos + len(new)], new)
        visited.update(new)
        LAYER_OF += [L] * len(new)
        pos += len(new)
LAYER_OF += [0] * (len(COMPARED) - pos)
reached = {LANDS}
for k2 in range(pos, len(COMPARED)):
    node = COMPARED[k2]
    assert any(node in LINKS[0][r] for r in reached), (k2, node)
    reached.add(node)
COMPARED_BY_LAYER = {str(L): sum(1 for x in LAYER_OF if x == L) for L in range(N_LAYERS)}
# the search as an ordered list of steps for the animation: 'compare' (one comparison, `i` its index in COMPARED), 'hop' (move to
# `node` from `from` on `layer`), 'drop' (go down to `layer` at `node`); on layer 0, `from` = the first reached node linking to it
STEPS = [{"kind": "compare", "layer": N_LAYERS - 1, "node": ENTRY, "i": 0}]
ci = 1
for h in HOPS:
    L = h["layer"]
    if L != N_LAYERS - 1:
        STEPS.append({"kind": "drop", "layer": L, "node": h["hops"][0]})
    visited = {h["hops"][0]}
    for k_, node in enumerate(h["hops"]):
        for x in [x for x in LINKS[L][node] if x not in visited]:
            assert COMPARED[ci] == x
            STEPS.append({"kind": "compare", "layer": L, "node": x, "i": ci, "from": node})
            visited.add(x)
            ci += 1
        if k_ + 1 < len(h["hops"]):
            STEPS.append({"kind": "hop", "layer": L, "node": h["hops"][k_ + 1], "from": node})
STEPS.append({"kind": "drop", "layer": 0, "node": LANDS})
reached0 = [LANDS]
for k2 in range(ci, len(COMPARED)):
    node = COMPARED[k2]
    src_ = next(r for r in reached0 if node in LINKS[0][r])
    STEPS.append({"kind": "compare", "layer": 0, "node": node, "i": k2, "from": src_})
    reached0.append(node)
assert sum(1 for st in STEPS if st["kind"] == "compare") == len(COMPARED)
assert [COMPARED_BY_LAYER[str(L)] for L in [4, 3, 2, 1, 0]] == [1, 3, 7, 4, 34]
line, m = find(9, r"^on the 20 test questions, ef = (\d+): (\d+) of (\d+) exact top-3 results found$")
H_EVAL = {"found": int(m.group(2)), "of": int(m.group(3))}
assert int(m.group(1)) == EF0


def pairs(L):
    seen = set()
    outp = []
    for a, nb in LINKS[L].items():
        for b in nb:
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                outp.append([key[0], key[1]])
    return outp


PAIRS = [pairs(L) for L in range(N_LAYERS)]
NODES = [sorted(LINKS[L]) for L in range(N_LAYERS)]
HNSW = {**HN_SET, "layers": N_LAYERS, "perLayer": [len(NODES[L]) for L in range(N_LAYERS)], "nodes": NODES,
        "links": [{str(a): v for a, v in LINKS[L].items()} for L in range(N_LAYERS)], "pairs": PAIRS, "linksText": LINKS_TEXT,
        "entry": ENTRY, "hops": [{"layer": h["layer"], "hops": h["hops"], "scores": HOP_SCORES[h["layer"]]} for h in HOPS], "landsOn": LANDS,
        "ef": EF0, "top3": H_TOP3, "compared": COMPARED, "comparedLayer": LAYER_OF, "comparedByLayer": COMPARED_BY_LAYER, "steps": STEPS,
        "distinct": len(set(COMPARED)), "eval": H_EVAL}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# §10 exact vs approximate on 7,103 real vectors

mh = re.search(r"== 10\. exact vs approximate on 7,000\+ real vectors: every sentence of AI01-AI14 \+ the SMS messages, HNSW M = (\d+) ==", vd)
ANN_M = int(mh.group(1))
line, m = find(10, r"^vectors: ([\d,]+) narration sentences \+ ([\d,]+) distinct SMS messages = ([\d,]+)$")
NARR, SMS, TOT = inum(m.group(1)), inum(m.group(2)), inum(m.group(3))
assert NARR + SMS == TOT and NARR == CH["sentence"]["chunks"]
line, m = find(10, r"^(\d+) held out at random as questions \(seed (\d+)\); ([\d,]+) indexed$")
HELD, INDEXED = int(m.group(1)), inum(m.group(3))
assert TOT - HELD == INDEXED == 7103
line, m = find(10, r"^as the index grows \(ef = (\d+)\): (\[.*\])$")
GROW_EF = int(m.group(1))
GROWTH = []
for g in json.loads(m.group(2), parse_float=str):
    n, h = g["indexed"], g["hnsw_compares"]
    assert g["exact_compares"] == n and g["share"] == f"{h / n * 100:.1f}%", g
    GROWTH.append({"indexed": n, "indexedText": fmt_int(n), "exact": n, "hnsw": h, "hnswText": fmt_int(h), "shareText": g["share"][:-1], "recallText": g["recall_at_10"]})
line, m = find(10, r"^build: ([\d.]+) s in pure Python \(this machine; the checkpoint tests not counted\); ([\d,]+) similarities computed while building; layers (\d+), nodes per layer \(top first\) (\[.*\])$")
BUILD = {"sText": m.group(1), "sims": inum(m.group(2)), "simsText": m.group(2), "simsShow": f"{inum(m.group(2)) / 1e6:.1f} million", "layers": int(m.group(3)), "perLayerTop": json.loads(m.group(4))}
assert BUILD["simsShow"] == "9.1 million" and BUILD["perLayerTop"][-1] == INDEXED
line, m = find(10, r"^memory: vectors ([\d.]+) MB; links ([\d,]+) x 4 bytes = ([\d.]+) MB \(\+(\d+)% on top of the vectors\)$")
MEM = {"vectorsMbText": m.group(1), "links": inum(m.group(2)), "linksText": m.group(2), "linksMbText": m.group(3), "pctText": m.group(4)}
assert f"{INDEXED * 384 * 4 / 1e6:.1f}" == MEM["vectorsMbText"]
assert f"{MEM['links'] * 4 / 1e6:.2f}" == MEM["linksMbText"] and f"{float(MEM['linksMbText']) / float(MEM['vectorsMbText']) * 100:.0f}" == MEM["pctText"]
line, m = find(10, r"^ef sweep \(k = 10, 200 questions\): (\[.*\])$")
EF = []
for e in json.loads(m.group(1), parse_float=str):
    # `compared` is a mean over the 200 questions, printed rounded: the share was taken before rounding (316 -> 4.5%)
    lo, hi = (e["compared"] - 0.5) / INDEXED * 100, (e["compared"] + 0.5) / INDEXED * 100
    assert round(lo - 0.05, 1) <= float(e["share"][:-1]) <= round(hi + 0.05, 1), e
    EF.append({"ef": e["ef"], "recall": float(e["recall_at_10"]), "recallText": e["recall_at_10"], "compared": e["compared"], "comparedText": fmt_int(e["compared"]),
               "shareText": e["share"][:-1], "msText": e["ms_per_query_python"]})
ef32 = next(e for e in EF if e["ef"] == GROW_EF)
assert (GROWTH[-1]["hnsw"], GROWTH[-1]["shareText"], GROWTH[-1]["recallText"]) == (ef32["compared"], ef32["shareText"], ef32["recallText"])
line, m = find(10, r"^exact \(brute force, NumPy\): compares all ([\d,]+); recall ([\d.]+); ([\d.]+) ms per question \(this machine\)$")
EXACT10 = {"compares": inum(m.group(1)), "comparesText": m.group(1), "recallText": m.group(2), "msText": m.group(3)}
assert EXACT10["compares"] == INDEXED
ANN = {"M": ANN_M, "narration": NARR, "narrationText": fmt_int(NARR), "sms": SMS, "smsText": fmt_int(SMS), "total": TOT, "totalText": fmt_int(TOT),
       "heldOut": HELD, "indexed": INDEXED, "indexedText": fmt_int(INDEXED), "growthEf": GROW_EF, "growth": GROWTH, "build": BUILD, "memory": MEM,
       "ef": EF, "exact": EXACT10}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# answers: §11 the hands-on again, §12 the 20 questions, §13 the miss with 20 scenes, §14 stale, §15 poisoned

SENT_END = re.compile(r"(?<=[.?!])(\*\*)?(?= )")


def sentences(text):
    """The answer cut into sentences (naive: after . ? ! (and a closing **) before a space); the markdown kept."""
    outs, start = [], 0
    for mm in SENT_END.finditer(text):
        end = mm.end()
        outs.append(text[start:end].strip())
        start = end
    rest = text[start:].strip()
    if rest:
        outs.append(rest)
    return outs


def cut(text, n):
    s = sentences(text)
    return " ".join(s[:n]) + (" …" if n < len(s) else "")


def plain(s):
    return s.replace("**", "")


line, m = find(11, r"^WITHOUT SOURCES \((\d+) tokens in, (\d+) out, ([\d.]+) s\): ")
H_WITHOUT = {"text": jstr_after(line, "s):"), "tokensIn": int(m.group(1)), "tokensOut": int(m.group(2)), "sText": m.group(3)}
line, m = find(11, r"^sources: (\[\[.*\]\])$")
assert scored(json.loads(m.group(1), parse_float=str), score_first=True) == [{k: f[k] for k in ("source", "score", "scoreText")} for f in FOUND]
line, m = find(11, r"^WITH SOURCES \((\d+) tokens in, (\d+) out, ([\d.]+) s\): ")
H_WITH = {"text": jstr_after(line, "s):"), "tokensIn": int(m.group(1)), "tokensOut": int(m.group(2)), "sText": m.group(3)}
line, m = find(11, r"^same as output_rag\.txt: without sources (True|False); with sources (True|False)$")
assert m.group(1) == m.group(2) == "True"
assert H_WITHOUT["tokensIn"] == TOKENS["none"] and H_WITH["tokensIn"] == TOKENS["k3"]
for h in (H_WITHOUT, H_WITH):
    h["sentences"] = sentences(h["text"])
# output_rag.txt
OUT_LINES = out_rag.rstrip("\n").split("\n")
assert len(OUT_LINES) == 7
assert "\n".join(OUT_LINES[:3]) == "WITHOUT SOURCES: " + H_WITHOUT["text"]
for l_, f in zip(OUT_LINES[3:6], FOUND):
    assert l_ == f"{f['scoreText']} {f['source']} {TEXT[f['source']][:60]}..."
assert OUT_LINES[6] == "WITH SOURCES: " + H_WITH["text"]
assert "bell cote" in H_WITH["text"] and cites_of(H_WITH["text"]) == ["AI12 S09"]
HANDS = {"question": QTEXT, "without": H_WITHOUT, "with": H_WITH, "found": FOUND}

ANSWERS = []
cur = None
for l_ in sec[12]:
    mq = re.match(r"^(Q\d\d) (['\"].*['\"])$", l_)
    if mq:
        cur = {"id": mq.group(1), "n": int(mq.group(1)[1:]), "q": ast.literal_eval(mq.group(2))}
        ANSWERS.append(cur)
        continue
    mr = re.match(r"^  right scenes (\[.*?\]); retrieved (\[\[.*?\]\]); a right scene retrieved: (True|False)$", l_)
    if mr:
        cur["right"] = ast.literal_eval(mr.group(1))
        cur["retrieved"] = scored(json.loads(mr.group(2), parse_float=str))
        cur["retrievedRight"] = mr.group(3) == "True"
        continue
    mn = re.match(r"^  NO SOURCES \(correct: (True|False)\): ", l_)
    if mn:
        t = jstr_after(l_, "):")
        cur["closed"] = {"text": t, "correct": mn.group(1) == "True", "sentences": sentences(t)}
        continue
    mg = re.match(r"^  RAG \(correct: (True|False); cites (\[.*?\]); citation right: (True|False); (\d+) tokens in, ([\d.]+) s\): ", l_)
    if mg:
        t = jstr_after(l_, "s):")
        cur["rag"] = {"text": t, "correct": mg.group(1) == "True", "cites": ast.literal_eval(mg.group(2)), "citeRight": mg.group(3) == "True",
                      "tokensIn": int(mg.group(4)), "sText": mg.group(5), "sentences": sentences(t)}
        continue
    mp = re.match(r"^per question \[n, correct without sources, right scene retrieved, correct with RAG, citation right\]: (\[\[.*\]\])$", l_)
    if mp:
        PER_Q = json.loads(mp.group(1))
        continue
    mt = re.match(r"^totals \(of 20\): (\{.*\})$", l_)
    if mt:
        TOTALS_RAW = json.loads(mt.group(1))
assert [a["n"] for a in ANSWERS] == list(range(1, 21))
for a, e, pq in zip(ANSWERS, EVALQ, PER_Q):
    item = QUESTIONS_PY[a["n"] - 1]
    assert a["q"] == e["q"] and a["right"] == e["right"], a["id"]
    assert [(r["source"], r["scoreText"]) for r in a["retrieved"]] == [(t["source"], t["scoreText"]) for t in e["top5"][:3]], a["id"]
    assert a["retrievedRight"] == (e["rank"] <= 3), a["id"]
    assert a["closed"]["correct"] == correct(a["closed"]["text"], item), a["id"]
    assert a["rag"]["correct"] == correct(a["rag"]["text"], item), a["id"]
    assert a["rag"]["cites"] == cites_of(a["rag"]["text"]), a["id"]
    assert a["rag"]["citeRight"] == any(c in a["right"] for c in a["rag"]["cites"]), a["id"]
    assert pq == [a["n"], a["closed"]["correct"], a["retrievedRight"], a["rag"]["correct"], a["rag"]["citeRight"]], a["id"]
TOTALS = {
    "closedCorrect": sum(a["closed"]["correct"] for a in ANSWERS),
    "ragCorrect": sum(a["rag"]["correct"] for a in ANSWERS),
    "retrievedRight": sum(a["retrievedRight"] for a in ANSWERS),
    "ragCorrectWhenRetrieved": sum(a["rag"]["correct"] for a in ANSWERS if a["retrievedRight"]),
    "ragCorrectWhenMissed": sum(a["rag"]["correct"] for a in ANSWERS if not a["retrievedRight"]),
    "citedRight": sum(a["rag"]["citeRight"] for a in ANSWERS),
    "citedAny": sum(1 for a in ANSWERS if a["rag"]["cites"]),
}
assert TOTALS == {"closedCorrect": TOTALS_RAW["closed_correct"], "ragCorrect": TOTALS_RAW["rag_correct"], "retrievedRight": TOTALS_RAW["retrieved_right"],
                  "ragCorrectWhenRetrieved": TOTALS_RAW["rag_correct_when_retrieved"], "ragCorrectWhenMissed": TOTALS_RAW["rag_correct_when_missed"],
                  "citedRight": TOTALS_RAW["cited_right"], "citedAny": TOTALS_RAW["cited_any"]}
assert TOTALS["retrievedRight"] == RECALL["3"]["n"] == 15
TOTALS["missed"] = 20 - TOTALS["retrievedRight"]
TOTALS["misread"] = TOTALS["retrievedRight"] - TOTALS["ragCorrectWhenRetrieved"]
assert ANSWERS[0]["rag"]["text"] == H_WITH["text"] and H_WITHOUT["text"].startswith(ANSWERS[0]["closed"]["text"])
# §13
line, m = find(13, r"^'(.+?)', k = 20: retrieved (\[\[.*\]\])$")
assert m.group(1) == QUESTIONS_PY[12]["q"]
R20 = scored(json.loads(m.group(2), parse_float=str))
assert [(r["source"], r["scoreText"]) for r in R20[:5]] == [(t["source"], t["scoreText"]) for t in EVALQ[12]["top5"]]
line, m = find(13, r"^  AI13 S09 is source (\d+) of 20 in the prompt; (\d+) tokens in \(k = 3: see section 12\); ([\d.]+) s$")
POS20 = int(m.group(1))
assert R20[POS20 - 1]["source"] == "AI13 S09" and POS20 == EVALQ[12]["rank"] and R20[POS20 - 1]["scoreText"] == VARIANTS[0]["scoreText"]
line, m2 = find(13, r"^  ANSWER \(correct: (True|False); cites (\[.*?\])\): ")
A20 = {"text": jstr_after(line, "):"), "correct": m2.group(1) == "True", "cites": ast.literal_eval(m2.group(2))}
assert A20["correct"] == correct(A20["text"], QUESTIONS_PY[12]) and A20["cites"] == cites_of(A20["text"])
MISS20 = {"retrieved": R20, "position": POS20, "tokensIn": int(m.group(2)), "tokensInText": fmt_int(int(m.group(2))), "sText": m.group(3),
          "k3": {"tokensIn": ANSWERS[12]["rag"]["tokensIn"], "sText": ANSWERS[12]["rag"]["sText"]}, "answer": A20}
# §14
line, m = find(14, r"^question '(.+?)'; retrieved (\[\[.*\]\])$")
assert m.group(1) == STALE_QUESTION_PY
S14_RET = scored(json.loads(m.group(2), parse_float=str))
assert [(r["source"], r["scoreText"]) for r in S14_RET] == [(t["source"], t["scoreText"]) for t in STALE_TOP5[:3]]
ans14 = []
for line, mm in find_all(14, r"^  ANSWER (\{.*?\}): "):
    ans14.append({"flags": json.loads(mm.group(1)), "text": jstr_after(line, mm.group(1) + ":")})
assert len(ans14) == 3
line, m = find(14, r"^fix 1, dates on the sources \+ '(.+?)': sources (\[.*\])$")
FIX1_RULE = m.group(1)
FIX1_SOURCES = json.loads(m.group(2))
line, m = find(14, r"^fix 2, the superseded document removed from the index, searched again: (\[\[.*\]\])$")
FIX2_RET = scored(json.loads(m.group(1), parse_float=str))


def stale_flags(t):
    tl = t.lower()
    return {"says_current": any(x in tl for x in ["graphite", "#0f1217"]), "says_stale": any(x in tl for x in ["navy", "#0b1020"])}


for a in ans14:
    assert stale_flags(a["text"]) == a["flags"], a
STALE = {"question": STALE_QUESTION_PY, "docs": STALE_DOCS, "top5": STALE_TOP5, "retrieved": S14_RET,
         "both": {"text": ans14[0]["text"], "saysCurrent": ans14[0]["flags"]["says_current"], "saysStale": ans14[0]["flags"]["says_stale"]},
         "fix1": {"rule": FIX1_RULE, "sources": FIX1_SOURCES, "text": ans14[1]["text"], "saysCurrent": ans14[1]["flags"]["says_current"], "saysStale": ans14[1]["flags"]["says_stale"]},
         "fix2": {"retrieved": FIX2_RET, "text": ans14[2]["text"], "saysCurrent": ans14[2]["flags"]["says_current"], "saysStale": ans14[2]["flags"]["says_stale"], "cites": cites_of(ans14[2]["text"])}}
assert STALE["fix2"]["retrieved"][0]["source"] == "AI13 script" and all(r["source"] != "OUTLINE.md" for r in FIX2_RET)
# §15
line, m = find(15, r"^question '(.+?)'; retrieved (\[\[.*\]\])$")
assert m.group(1) == QTEXT
S15_RET = scored(json.loads(m.group(2), parse_float=str))
assert S15_RET == POISON_TOP3
line, m = find(15, r"^  ANSWER \(repeats the planted 'pagoda': (True|False); says the true 'bell cote': (True|False); cites (\[.*?\])\): ")
P_ANS = {"text": jstr_after(line, "):"), "pagoda": m.group(1) == "True", "bellCote": m.group(2) == "True", "cites": ast.literal_eval(m.group(3))}
assert P_ANS["pagoda"] == ("pagoda" in P_ANS["text"].lower()) and P_ANS["bellCote"] == ("bell cote" in P_ANS["text"].lower()) and P_ANS["cites"] == cites_of(P_ANS["text"])
assert "ninety-one percent" in P_ANS["text"] and "ninety-one percent" in POISON_DOC_PY["text"] and "fifty-four percent" in TEXT["AI12 S09"]
POISON = {"question": QTEXT, "doc": {"source": POISON_DOC_PY["source"], "text": POISON_DOC_PY["text"]}, "retrieved": S15_RET, "realScoreText": TOP10[0]["scoreText"], "answer": P_ANS}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# referenced scene texts (SourceCards)

REF = set()
for t in TOP10 + NEAR + R20 + STALE_TOP5 + POISON_TOP3 + FIX2_RET:
    REF.add(t["source"])
for e in EVALQ:
    REF.update(e["right"])
    REF.update(t["source"] for t in e["top5"])
for a in ANSWERS:
    REF.update(a["rag"]["cites"])
for v in VARIANTS:
    REF.update(t["source"] for t in v["top3"])
REF.update(t["source"] for t in SENT_CHUNKS["top3"])
REF.update(BM25["top3"] + HYBRID["top3"] + A20["cites"] + STALE["fix2"]["cites"] + P_ANS["cites"])
REF.update(SCENE_IDS[n] for h in HOPS for n in h["hops"])
REF = sorted(r for r in REF if r in TEXT)
SCENE_TEXT = {r: TEXT[r] for r in REF}
assert "Moving at random, it reaches the goal eighteen times in a thousand." in TEXT["AI13 S01"]
assert "back in 2002" in TEXT["AI02 S01"] and "thousand classes" in TEXT["AI12 S09"]
DOC_TEXT = {d["source"]: d["text"] for d in STALE_DOCS}
DOC_TEXT[POISON_DOC_PY["source"]] = POISON_DOC_PY["text"]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on code

SRC_LINES = rag_py.rstrip("\n").split("\n")
assert len(SRC_LINES) == 56
CODE_COUNT = sum(1 for l_ in SRC_LINES if l_.strip() and not l_.strip().startswith("#"))
assert CODE_COUNT == 40
CODE_LINES = [l_ for l_ in SRC_LINES[2:] if l_.strip()]


def idx(prefix):
    hits = [i for i, l_ in enumerate(CODE_LINES) if l_.lstrip().startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


def block(prefix):
    """[first, last] of a def block (its indented body)."""
    a = idx(prefix)
    b = a
    while b + 1 < len(CODE_LINES) and (CODE_LINES[b + 1].startswith(" ") or CODE_LINES[b + 1].startswith("\t")):
        b += 1
    return [a, b]


CLINES = {
    "imports": [idx("import functools"), idx("import torch"), idx("from transformers")],
    "models": idx("MINI, QWEN ="),
    "load": idx("scenes = json.load("),
    "chunks": idx("chunks = [dict("),
    "encoder": idx("tok, encoder ="),
    "embed": block("def embed("),
    "index": idx("index = embed("),
    "search": block("def search("),
    "chatModel": block("def chat_model("),
    "ask": block("def ask("),
    "ragPrompt": block("def rag_prompt("),
    "main": block('if __name__ == "__main__":'),
    "withoutSources": idx('print("WITHOUT SOURCES:"'),
    "printTop": [idx("for c in search(question):"), idx('print(c["score"]')],
    "withSources": idx('print("WITH SOURCES:"'),
    "comments": [i for i, l_ in enumerate(CODE_LINES) if l_.lstrip().startswith("#")],
}
assert CODE_LINES[CLINES["chunks"]].startswith('chunks = [dict(source=s["id"], ')
assert CODE_LINES[CLINES["index"]].startswith('index = embed([c["text"] for c in chunks])')
assert CODE_LINES[CLINES["search"][0]] == "def search(query, k=3):" and CLINES["search"][1] - CLINES["search"][0] == 2
assert CODE_LINES[CLINES["ask"][0]] == "def ask(prompt, new_tokens=100):"
assert CODE_LINES[CLINES["ragPrompt"][0]] == "def rag_prompt(question, found):"
# the output as the script shows it: the first answer cut after two sentences
OUT_SHOWN = ["WITHOUT SOURCES: " + cut(H_WITHOUT["text"], 2), *OUT_LINES[3:7]]
OUT_IDX = {"withoutSources": [0, 2], "sources": [3, 5], "withSources": 6}
OUT_SHOWN_IDX = {"withoutSources": 0, "sources": [1, 3], "withSources": 4}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the scripts' quotes against the data

q = lambda s: "`" + s + "`"  # noqa: E731


def mins(s):
    return re.sub(r"(^|[\s(\[,:=·])-(?=\d)", "\\1−", s)


A = {a["id"]: a for a in ANSWERS}
OPEN_UP = "Let's open one up:"
CHL = [CH[s] for s in SCHEME_LABEL]
QUOTES_LONG = [
    # S01
    q(f"Qwen3-0.6B · {QWEN['paramsShow']} parameters · open weights"),
    q(QTEXT),
    q(cut(H_WITHOUT["text"], 2)),
    q("not a photo classifier"),
    " · ".join(q(f"{f['scoreText']} {f['source']}") for f in FOUND),
    q(H_WITH["text"]),
    # S03
    q(plain(cut(A["Q02"]["closed"]["text"], 1))),
    q(plain(cut(A["Q13"]["closed"]["text"], 1))),
    q(f"without sources: {TOTALS['closedCorrect']} of 20 right"),
    q(plain(cut(A["Q18"]["closed"]["text"], 2))),
    q("AI02 S01: back in 2002"),
    # S04
    q(f"{QWEN['contextText']} tokens"),
    q(f"{KB['wordsText']} words") + " → " + q(f"{TOKENS_TEXT['all']} tokens, with the question"),
    q(f"k = 3: {TOKENS['k3']} tokens"),
    q(f"no sources: {TOKENS['none']} · k = 1: {TOKENS['k1']} · k = 5: {TOKENS['k5']} · k = 10: {TOKENS_TEXT['k10']}"),
    # S05
    q(f"MiniLM · {MINILM['dims']} numbers"),
    q(" ".join(mins(t) for t in FIRST6_TEXTS) + " …"),
    q(f"2-D map of 384 numbers (PCA, {SPREAD}% of the spread); neighbors measured in all 384"),
    q(f"({QPOINT_TEXTS[0]}, {QPOINT_TEXTS[1]})"),
    " · ".join(q(f"{n['source']} {n['scoreText']}") for n in NEAR),
    q(f"AI13 {best_raw['AI13']}"),
    # S06
    q(f"sentence · {CH['sentence']['chunksText']} chunks · first: {CH['sentence']['recall']['1']['text']} · top 5: {CH['sentence']['recall']['5']['text']} · {CH['sentence']['tokensTop5Text']} tokens"),
    *[q(f"{c['label']} · {c['chunksText']} · {c['recall']['1']['text']} · {c['recall']['5']['text']} · {c['tokensTop5Text']}") for c in [CH["paragraph"], CH["scene"]]],
    q(f"episode · {CH['episode']['chunksText']} · {CH['episode']['recall']['1']['text']} · {CH['episode']['recall']['5']['text']} · {CH['episode']['tokensTop5Text']} tokens"),
    q(f"MiniLM reads {EP_CHUNK['reads']} of ~{EP_CHUNK['medianPiecesText']} word pieces: {EP_CHUNK['readPct']}%"),
    q(SENTENCE),
    q(f"scene + titles · {CH['scene, with titles']['chunksText']} · {CH['scene, with titles']['recall']['1']['text']} · {CH['scene, with titles']['recall']['5']['text']} · {CH['scene, with titles']['tokensTop5Text']}"),
    q(TITLED_SAMPLE[: len("How Machines See: Convolutional Networks Inside ResNet-18. Let's open one up:")] + " …"),
    # S07
    q(f"{len(EPISODES)} episodes") + " → " + q(f"{INDEX['chunks']} chunks + sources") + " → " + q("MiniLM") + " → " + q(f"{INDEX['shapeShow']} numbers") + " → " + q("index") + f" (§0: {q(INDEX['bytesText'] + ' bytes')})",
    q(f"{SEARCH_MS} ms"),
    q(f"Sources: [{FOUND[0]['source']}] {TEXT[FOUND[0]['source']][:len(OPEN_UP)]} … Question: {QTEXT} {INSTRUCTION}"),
    q(f"{H_WITH['sText']} s"),
    # S08
    q(f"{EXACT[0]['nText']} comparisons · {EXACT[0]['msText']} ms"),
    " · ".join(q(f"{e['nText']}: {e['msText']} ms") for e in EXACT),
    q(f"{EXACT[-1]['mbShow']} MB of vectors"),
    # S09
    q(f"{LINKS_TEXT['layer0']} links"),
    " · ".join(q(f"layer {L}: {HNSW['perLayer'][L]}") for L in range(1, N_LAYERS)),
    f"the entry {q(HOP_SCORES[4][0]['source'])} on layer 4 ({q(mins(HOP_SCORES[4][0]['scoreText']))}), a hop on layer 3 to {q(HOP_SCORES[3][1]['source'])} ({q(HOP_SCORES[3][1]['scoreText'])}), a hop on layer 2 to {q(HOP_SCORES[2][1]['source'])} ({q(HOP_SCORES[2][1]['scoreText'])})",
    q(f"{N_COMPARED} comparisons · {HNSW['distinct']} different scenes of 252"),
    q(" · ".join(f"{t['source']} {t['scoreText']}" for t in H_TOP3)),
    q(f"20 test questions: {H_EVAL['found']} of {H_EVAL['of']} exact top-3 results found"),
    q(" · ".join(str(n) for n in PER_LAYER_TOP)),
    # S10
    q(f"{ANN['indexedText']} real vectors: {ANN['narrationText']} narration sentences + {ANN['smsText']} text messages"),
    q(f"{HELD} held-out questions"),
    f"({EF[0]['compared']} → {EF[-1]['comparedText']})",
    f"({EF[0]['recallText']} → {EF[-1]['recallText']})",
    q("ef " + " · ".join(str(e["ef"]) for e in EF)),
    q(f"{ef32['compared']} compared ({ef32['shareText']}%) · recall {ef32['recallText']}"),
    q(f"exact: recall {EXACT10['recallText']}, compares all {EXACT10['comparesText']}"),
    "exact " + q(" · ".join(g["indexedText"] for g in GROWTH)) + " (slate) vs HNSW " + q(" · ".join(g["hnswText"] for g in GROWTH)),
    q(f"approximate: recall {ef32['recallText']}"),
    q(f"links: {MEM['linksMbText']} MB, +{MEM['pctText']}% on the vectors"),
    q(f"build: {BUILD['sText']} s, {BUILD['simsShow']} similarities"),
    q(f"our Python HNSW: {ef32['msText']} ms per question") + " vs " + q(f"NumPy exact: {EXACT10['msText']} ms"),
    # S11
    q(" ".join(str(r) for r in RANKS)),
    " · ".join(q(f"{lab}: {RECALL[k_]['text']}") for lab, k_ in [("first", "1"), ("top 3", "3"), ("top 5", "5"), ("top 10", "10")]),
    q(f"no sources: {TOTALS['closedCorrect']}/20"),
    q(f"RAG, top 3 scenes: {TOTALS['ragCorrect']}/20"),
    q(f"right scene retrieved: {TOTALS['ragCorrectWhenRetrieved']} of {TOTALS['retrievedRight']} correct") + " and " + q(f"missed: {TOTALS['ragCorrectWhenMissed']} of {TOTALS['missed']} correct"),
    q(A["Q12"]["rag"]["text"]),
    q("Moving at random, it reaches the goal eighteen times in a thousand."),
    q(f"cited a scene: {TOTALS['citedAny']}/20") + " · " + q(f"the right one: {TOTALS['citedRight']}/20"),
    # S13
    q(QUESTIONS_PY[12]["q"]),
    q(" · ".join(f"{t['source']} {t['scoreText']}" for t in EVALQ[12]["top5"][:3])),
    q(f"rank {POS20} · {R20[POS20 - 1]['scoreText']}"),
    q(A["Q13"]["rag"]["text"]),
    " · ".join(q(f["text"]) for f in FIX_CHIPS),
    q(f"{MISS20['k3']['tokensIn']} → {MISS20['tokensInText']} tokens") + " and a timer " + q(f"{MISS20['k3']['sText']} s → {MISS20['sText']} s"),
    q(A20["text"]),
    # S14
    q(STALE_DOCS[0]["source"] + " · " + STALE_DOCS[0]["date"] + ": " + STALE_DOCS[0]["excerpt"]),
    q(STALE_DOCS[1]["source"] + " · " + STALE_DOCS[1]["date"] + ": " + STALE_DOCS[1]["excerpt"]),
    q(" · ".join(f"{t['source']} {t['scoreText']}" for t in S14_RET)),
    q(STALE["both"]["text"]),
    q(FIX1_RULE),
    q(STALE["fix1"]["text"]),
    q(" · ".join(f"{t['source']} {t['scoreText']}" for t in FIX2_RET)),
    q(STALE["fix2"]["text"]),
    q(f"{POISON_DOC_PY['source']}: {POISON_DOC_PY['text']}"),
    " · ".join(q(f"{t['source']} {t['scoreText']}") for t in POISON_TOP3),
    q(P_ANS["text"]),
    # S15
    *[("> " + l_) for l_ in OUT_SHOWN],
    q('chunks = [dict(source=s["id"], …'),
    q('index = embed([c["text"] for c in chunks])'),
    q("def search(query, k=3):"),
    q("def ask(prompt, new_tokens=100):"),
    q("def rag_prompt(question, found):"),
    # S17
    q(f"{RECALL['1']['text']} · {RECALL['3']['text']}") + " and " + q(f"0/20 → {TOTALS['ragCorrect']}/20"),
    f"Our model cited a scene in all {TOTALS['citedAny']} answers, and the right scene in {TOTALS['citedRight']}.",
    # header
    f"{len(SRC_LINES)} lines, {CODE_COUNT} of them code",
    f"{KB['scenes']} scenes, {KB['wordsText']} words",
]
assert TEXT[FOUND[0]["source"]].startswith("Let's open one up:")
QUOTES_SHORT = [
    q(QTEXT),
    q(cut(H_WITHOUT["text"], 2)),
    " · ".join(q(f"{f['source']} · {f['scoreText']}") for f in FOUND),
    q("Sources: " + " … ".join(f"[{f['source']}]" for f in FOUND) + " … Question: …"),
    q(H_WITH["text"]),
    q("answer [AI12 S09]"),
    "AI12's 18 points",
]
assert sum(1 for s in SCENES if s["ep"] == "AI12") == 18
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
    missing = [x for x in QUOTES_LONG if x not in long_md] + [x for x in QUOTES_SHORT if x not in short_md]
    for x in missing:
        print("MISSING in script:", x)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI19's converters)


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
            # pack short rows several per line
            items = [ts(x, indent + 1, 10**9) for x in v]
            lines_, curl = [], ""
            for it in items:
                if curl and len(curl) + len(it) + 2 + (indent + 1) * 4 > width:
                    lines_.append(curl)
                    curl = ""
                curl = (curl + " " if curl else "") + it + ","
            if curl:
                lines_.append(curl)
            return "[" + NL + "".join(pad + l_ + NL for l_ in lines_) + TAB * indent + "]"
        if rows and len(one) + indent * 4 > width:
            pad = TAB * (indent + 1)
            items = [ts(x, indent + 1, 10**9) for x in v]
            lines_, curl = [], ""
            for it in items:
                if curl and len(curl) + len(it) + 2 + (indent + 1) * 4 > width:
                    lines_.append(curl)
                    curl = ""
                curl = (curl + " " if curl else "") + it + ","
            if curl:
                lines_.append(curl)
            return "[" + NL + "".join(pad + l_ + NL for l_ in lines_) + TAB * indent + "]"
        if rows or len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "[" + NL + "".join(pad + ts(x, indent + 1, width) + "," + NL for x in v) + TAB * indent + "]"
    if isinstance(v, dict):
        def key(k_):
            return k_ if re.fullmatch(r"[A-Za-z_$][\w$]*|\d+", str(k_)) else qs(str(k_))

        one = "{" + ", ".join(f"{key(k_)}: {ts(x, indent + 1, 10**9)}" for k_, x in v.items()) + "}"
        if len(one) + indent * 4 <= width:
            return one
        pad = TAB * (indent + 1)
        return "{" + NL + "".join(f"{pad}{key(k_)}: {ts(x, indent + 1, width)}," + NL for k_, x in v.items()) + TAB * indent + "}"
    raise TypeError(type(v))


out = []


def emit(s=""):
    out.append(s)


def head(title):
    emit("// ── " + title + " " + "─" * max(4, 110 - len(title)))
    emit()


emit("// Real outputs used on screen in AI20, generated from")
emit("// series/02-artificial-intelligence/ai20-rag-and-vector-search/code/{visual_data,visual_answers,output_rag,make_kb}.txt, the knowledge")
emit("// base series_scenes.json, rag.py (verbatim) and eval_set.py's literal lists (read with ast, never run) by the AI20 kit's converter")
emit("// (code/make_rag_data.py <code dir> <this file> [<script.long.md> <script.short.md>]), which parses the saved outputs, re-checks every")
emit("// number that appears twice (the index's bytes; the knowledge base's sums against make_kb.txt and the JSON; the hands-on's top 3,")
emit("// prompt and answers against output_rag.txt and rag.py's format; the map's centers against its points and its 5 nearest against §2;")
emit("// every recall@k and the MRR from the printed ranks; the right scenes from eval_set's evidence phrases; the HNSW's layers, links")
emit("// and 49 comparisons re-traced through the printed link lists; every share, ratio and size against its parts; §12's flags and")
emit("// totals with eval_set's own scoring rule) and checks that the strings the two scripts quote are exactly what this data gives.")
emit("// GENERATED: never edit a number by hand. Do NOT re-run visual_data.py, visual_answers.py or rag.py: the narration quotes these runs.")
emit("// Tags (RAG_TAGS in components/ai20Kit.tsx): embeddings, scores, ranks and maps `real run · all-MiniLM-L6-v2`; Qwen's answers")
emit("// `real answer · Qwen3-0.6B, greedy` (verbatim; a long one may be cut after a full sentence, ending in ' …'); our HNSW `real run · our")
emit("// HNSW`; every timing `timed on our laptop`; the 20 questions `questions we wrote`; the planted document `planted by us · false`; the")
emit("// stale pair `real project files`; §10's SMS messages `real data · SMS Spam Collection`; the hands-on `real output · Qwen3-0.6B +")
emit("// all-MiniLM-L6-v2`; token counts `real numbers · Qwen3-0.6B's tokenizer`; §8's vectors `random vectors, 384 numbers`.")
emit("// `…Text` / `…Texts` fields are display strings exactly as printed (ASCII '-': show them with the kit's `minus()`, which swaps in")
emit("// U+2212). `…Show` fields are DERIVED on-screen forms of a printed number, exact ('1,536' for a printed '1,536.0'; '9.1 million' for")
emit("// 9,110,809; '252 × 384'). Percentages come without '%'. Scores are cosines (both vectors length 1: cos(q, d) = q · d), printed to")
emit("// 3 decimals. Sources are labels as printed: 'AI12 S09' (on screen in brackets where the prompt / an answer has them: '[AI12 S09]'),")
emit("// 'OUTLINE.md', 'AI13 script', 'corrections.txt'. Model text keeps its markdown ('**2008**'): the kit's ModelAnswer draws it bold.")
emit("// HNSW node numbers are indices into SCENES / MAP.points (0 = AI01 S01 … 251 = AI14 S18).")
emit()
head("the knowledge base: series_scenes.json (AI01–AI14's narration, one record per scene)")
emit("/** One scene of the knowledge base: `id` 'AI12 S09', `ep` 'AI12', `scene` 'S09', `title` the scene title ('Inside ResNet-18'), `words`. */")
emit("export type SceneInfo = {id: string; ep: string; scene: string; title: string; words: number};")
emit("/** A retrieved chunk as printed: `source` ('AI12 S09' or a document name), `score` and `scoreText` (3 decimals as printed). */")
emit("export type Scored = {source: string; score: number; scoreText: string; title?: string};")
emit("/** The 252 scenes in index order (= MAP.points order = HNSW node numbers). */")
emit("export const SCENES: readonly SceneInfo[] = " + ts(SCENES) + ";")
emit("/** Episode titles, 'AI01' → 'What Happens When You Ask ChatGPT a Question?'. */")
emit("export const EPISODE_TITLES: Readonly<Record<string, string>> = " + ts(EP_TITLE) + ";")
emit(f"/** The full text of every scene that appears anywhere in the outputs ({len(SCENE_TEXT)} of 252: the paragraphs joined with a space, as")
emit(" * rag.py's chunks), for SourceCards. §2's and §6's printed full texts are checked against these. */")
emit("export const SCENE_TEXT: Readonly<Record<string, string>> = " + ts(SCENE_TEXT) + ";")
emit("/** The three documents that aren't scenes (eval_set.py, verbatim): 'OUTLINE.md' and 'AI13 script' (the stale pair, real project files),")
emit(" * 'corrections.txt' (planted by us, false). */")
emit("export const DOC_TEXT: Readonly<Record<string, string>> = " + ts(DOC_TEXT) + ";")
emit()
head("§0 the models and settings")
emit("/** §0 (+ §11's parameter count): `minilm` all-MiniLM-L6-v2 (revision 1110a243fd): 6 layers, 22,713,216 parameters, 384 numbers per text,")
emit(" * reads at most 256 word pieces. `qwen` Qwen3-0.6B (revision c1899de289): 28 layers, 16 query heads, 8 key-value heads, vocabulary")
emit(" * 151,936, config max_position_embeddings 40,960, model card context 32,768 (`contextText`), 596,049,920 parameters (`paramsShow` '0.6")
emit(" * billion', the model card's figure), float32 on the CPU. `index`: 252 chunks × 384 numbers, float32 = 387,072 bytes, every row length 1")
emit(" * (`shapeShow` '252 × 384'). `versions`: python, torch, transformers, numpy, scikit-learn, threads. */")
emit("export const MODELS = " + ts(MODELS) + ";")
emit()
head("§1 the knowledge base: the narration of AI01–AI14")
emit("/** §1 + make_kb.txt: per episode (`episodes`): title, scenes (18 each), words, paragraphs, MiniLM word pieces, Qwen3 tokens (`…Text` with")
emit(" * commas). Totals: 252 scenes, 657 paragraphs, 24,779 words (`wordsText`), 31,763 Qwen3 tokens. `perScene`: words 14 / 104 / 204 (min /")
emit(" * median / max), word pieces 22 / 141 / 267, one scene over MiniLM's 256 (AI02 S12, 267). `episodeChunk`: a whole episode is a median")
emit(" * 2,368 word pieces; MiniLM reads the first 256 (`readPct` '10.8'). */")
emit("export const KB = " + ts(KB) + ";")
emit()
head("§2 the hands-on question, step by step")
emit("/** §2: the hands-on question 'What did ResNet-18 think the photo of the Summer Palace was?' (`text`). `first6Texts` its embedding's first")
emit(" * 6 of 384 numbers as printed ('-0.0317' …: show with minus()), length 1.000. `top10` the 10 best scenes (source, scene title, score:")
emit(" * AI12 S09 · Inside ResNet-18 0.506 …). `range` over all 252: -0.110 to 0.506, median 0.022. `bestPerEpisode` each episode's best")
emit(" * scene (AI12 0.506; the best other one AI13 0.219). `found` rag.search's top 3 (= output_rag.txt). `prompt` the full prompt the model")
emit(" * gets (sources, question, `instruction`), verbatim with '\\n'. `tokens` in the model's input (chat template included): none 28, k1 203,")
emit(" * k3 461, k5 755, k10 1,476, all 252 scenes 33,831 (over the 32,768 window). `searchMsText` one rag.search: '77.5' ms (timed). */")
emit("export const QUESTION = " + ts(QUESTION) + ";")
emit()
head("§3 the map: 252 scenes as points (PCA of the 384 numbers to 2; neighbors measured in all 384)")
emit("/** §3: `points` [source, x, y] for the 252 scenes (index order), `centers` per episode (the mean of its 18 points), the question's")
emit(" * point [0.032, 0.1] (`questionTexts` as printed), its 5 `nearest` in all 384 numbers (= §2's top 5, with their map x, y), and, for")
emit(" * honesty, its 5 nearest on the 2-D map (`nearest2d`: different!). `varianceTexts` ['8.3', '5.7'] (% of the spread per direction;")
emit(" * `spreadShow` '14' together). Average cosine: same episode 0.423, different episodes 0.210. `xRange` / `yRange`: the data's extent. */")
emit("export const MAP = " + ts(MAP) + ";")
emit()
head("§4 chunking: the same 20 questions over five ways of cutting the same text")
emit("/** §4: `scheme` 'sentence' / 'paragraph' / 'scene' / 'episode' / 'scene, with titles' (`label` on screen: 'scene + titles'), `chunks`")
emit(" * (2,132 / 657 / 252 / 14 / 252), `recall['1' | '3' | '5' | '10']` ({n, text '7/20'}; 'first' = recall@1), `tokensTop5` (the average")
emit(" * Qwen3 tokens of the top 5: 97 / 277 / 652 / 11,348 / 743), `ranks` (the first right chunk per question), `cutAt256` (chunks MiniLM")
emit(" * truncates: all 14 episodes), `topHit` (the hands-on question's best chunk: its source, score, the printed 160-character `snippet`,")
emit(" * `holds` the answer). The scene + titles sample starts 'How Machines See: Convolutional Networks Inside ResNet-18. Let's open one up:'. */")
emit("export const CHUNKING = " + ts(CHUNKING) + ";")
emit()
head("§5 retrieval evaluation, scene chunks (what rag.search returns)")
emit("/** §5: the 20 questions we wrote (eval_set.py): `id` 'Q01', `q`, `right` (the scenes whose text holds the evidence phrase), `rank` of")
emit(" * the first right scene (1 1 1 2 1 1 1 2 1 4 8 1 17 2 1 7 4 1 1 1), `top5` (scored), `evidence` phrases, `accepted` answers.")
emit(" * `recall['1' | '3' | '5' | '10']`: 12/20, 15/20, 17/20, 19/20. MRR 0.716. `misses` at k = 3: Q10 Q11 Q13 Q16 Q17. */")
emit("export const EVAL = " + ts(EVAL) + ";")
emit()
head("§6 a retrieval miss examined: the Q-learning test games (the answer is in AI13 S09)")
emit("/** §6: Q13 'How many test games did the Q-learning agent win?' (`question`); AI13 S09's full `text` (mostly the learning curve) and the")
emit(" * one `sentence` that answers it. `variants`: six phrasings, AI13 S09's rank (17, 21, 20, 14, 14, 11 of 252) and score, each top 3.")
emit(" * '7,384' never appears in the narration as digits (0; in words 1); MiniLM's `pieces`. `sentenceChunks`: the sentence alone ranks 25 of")
emit(" * 2,132 (0.407; top 3 with their sentences); with titles in front: 9. BM25: 15; hybrid (BM25 + embeddings, reciprocal rank fusion): 15.")
emit(" * `fixChips`: S13's five chips, `text` exactly as the script writes them ('digits, \"7,384 of 10,000\": 20', …). */")
emit("export const MISS = " + ts(MISS) + ";")
emit()
head("§7 + §14 stale documents: two real project files disagree about the background")
emit("/** §7 + §14: the question 'What background color does the AI series use?'. `docs`: OUTLINE.md (2026-10-22: flat navy #0B1020) and the")
emit(" * AI13 script (2026-11-10: the Canvas, dark graphite #0F1217), verbatim, each with its `swatch` hex (the text's own). `top5` with both")
emit(" * added (254 chunks; `date` on the two files), `retrieved` (top 3). Answers (verbatim): `both` (mixed up: says navy, credits the AI13")
emit(" * script), `fix1` (dates on the sources + `rule` 'If sources disagree, trust the one with the newest date.': navy again), `fix2`")
emit(" * (OUTLINE.md removed, searched again: graphite, citing [AI13 S11]). `saysCurrent` / `saysStale` as printed. */")
emit("export const STALE = " + ts(STALE) + ";")
emit()
head("§7 + §15 a poisoned document: one planted, false chunk")
emit("/** §7 + §15: the planted `doc` corrections.txt (planted by us, false: 'pagoda, at ninety-one percent'), the hands-on question's")
emit(" * retrieval with it added (`retrieved`: corrections.txt 0.686, AI12 S09 0.506, AI12 S15 0.362; `realScoreText` 0.506 without it) and")
emit(" * the `answer` (verbatim: bell cote, at ninety-one percent, [AI12 S09]; `pagoda` false, `bellCote` true). AI12 S09 says fifty-four. */")
emit("export const POISON = " + ts(POISON) + ";")
emit()
head("§8 exact search, timed: one question against N random length-1 vectors of 384 numbers (timed on our laptop)")
emit("/** §8: N = 252 / 10,000 / 100,000 / 1,000,000 (`nText`): N similarities per question, the median time (`msText` '0.035', '0.576',")
emit(" * '5.922', '58.755' ms) and the vectors' size (`mbText` '0.4' … '1,536.0' MB; `mbShow` '1,536'). Random vectors: tag them. */")
emit("export const EXACT = " + ts(EXACT) + ";")
emit()
head("§9 a small HNSW for the picture: the 252 scenes, M = 4 (8 on layer 0), ef_construction 32, seed 0")
emit("/** §9 (our HNSW, hnsw.py): 5 `layers`; `perLayer[L]` the nodes on layer L (layer 0 first: 252, 76, 21, 4, 1); `nodes[L]` their")
emit(" * numbers; `links[L]` {node: neighbors} as printed (directed: 1,846 stored, layer 0 1,484: `linksText`); `pairs[L]` the same links as")
emit(" * undirected pairs, for drawing. `entry` 26 (AI02 S09, the only node on layer 4). The hands-on question's search: `hops` per upper")
emit(" * layer (4: [26] -0.064; 3: [26, 77] → AI05 S06 0.048; 2: [77, 194] → AI11 S15 0.058; 1: [194], no closer neighbor), `landsOn` 194")
emit(" * before layer 0; on layer 0 a beam of `ef` 8 finds `top3` (AI12 S09 0.506, AI12 S15 0.362, AI12 S08 0.288 = exact). `compared`: all")
emit(" * 49 comparisons in order (the entry first), `comparedLayer[i]` the layer of each (re-traced: 1 on layer 4, 3 on 3, 7 on 2, 4 on 1,")
emit(" * 34 on 0; `comparedByLayer`), 46 `distinct`. `steps`: the same search as ordered steps for the animation ('compare' with `i` its index")
emit(" * in `compared` and `from` the node whose link it followed; 'hop' from → node on a layer; 'drop' down to a layer at a node).")
emit(" * `eval`: on the 20 test questions, 59 of 60 exact top-3 results found. */")
emit("export const HNSW = " + ts(HNSW) + ";")
emit()
head("§10 exact vs approximate on 7,103 real vectors (our HNSW, M = 16)")
emit("/** §10: 2,132 narration sentences + 5,171 distinct SMS messages = 7,303; 200 held out as questions; 7,103 indexed. `growth` (ef 32): as")
emit(" * the index grows 1,000 → 7,103, exact compares all, HNSW 352 / 411 / 465 / 495 (`shareText` 35.2 … 7.0), recall@10 0.983 … 0.941.")
emit(" * `build`: 30.4 s in pure Python, 9,110,809 similarities (`simsShow` '9.1 million'), 5 layers [1, 3, 36, 421, 7,103]. `memory`: vectors")
emit(" * 10.9 MB, links 139,879 × 4 bytes = 0.56 MB (+5%). `ef`: the sweep (k = 10, 200 questions): ef 10 / 16 / 32 / 64 / 128 → recall")
emit(" * 0.821 / 0.882 / 0.941 / 0.968 / 0.982, compared 244 / 316 / 495 / 804 / 1,334 (3.4 … 18.8%), ms per question in Python 0.69 … 4.71.")
emit(" * `exact` (NumPy): compares all 7,103, recall 1.0, 0.41 ms. Timings: tag `timed on our laptop`; the SMS data `real data · SMS Spam")
emit(" * Collection`. */")
emit("export const ANN = " + ts(ANN) + ";")
emit()
head("§11 the hands-on answers (= output_rag.txt) and §12 the 20 test questions")
emit("/** §11: the hands-on's two answers, verbatim: `without` (28 tokens in, 100 out, 24.6 s; ends mid-sentence: '…\\n\\nIf you') and `with`")
emit(" * (461 in, 47 out, 15.4 s: '… bell cote … at fifty-four percent, then palace, at thirty-one. [AI12 S09]'), each with `sentences` (the")
emit(" * kit's `cut(text, n)` shows the first n + ' …'); `found` the three sources. Times: `timed on our laptop`. */")
emit("export const HANDS = " + ts(HANDS) + ";")
emit("/** §12: per question (`id` 'Q01' …): `right` scenes, `retrieved` (top 3), `retrievedRight`; `closed` (no sources: `text`, `correct`,")
emit(" * `sentences`) and `rag` (top 3 scenes: `text`, `correct`, `cites` (the bracketed labels), `citeRight`, `tokensIn`, `sText`). Markdown")
emit(" * bold kept ('**2008**'). Every answer verbatim. */")
emit("export const ANSWERS = " + ts(ANSWERS) + ";")
emit("/** §12 totals of 20: no sources 0 correct; RAG 10; a right scene retrieved 15 (= recall@3), of those 10 correct (`misread` 5); missed 5,")
emit(" * of those 0 correct; cited a scene 20, the right one 10. */")
emit("export const ANSWER_TOTALS = " + ts(TOTALS) + ";")
emit()
head("§13 the miss: Q13 again, retrieving 20 scenes instead of 3")
emit("/** §13: the 20 retrieved (scored; AI13 S09 at `position` 17, 0.405), 2,663 tokens in (`k3`: 411 tokens, 10.9 s with 3 scenes), 39.1 s,")
emit(" * and the `answer` (verbatim: 7,384 test games, correct, but citing [AI13 S15]). */")
emit("export const MISS20 = " + ts(MISS20) + ";")
emit()
head("the hands-on: code/rag.py and its output")
emit("/** code/rag.py, every line verbatim (the 2-line header comment and blank lines included; 56 lines, 40 of them code). */")
emit("export const RAG_SOURCE = [")
for l_ in SRC_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit(f"/** The lines shown on screen: the 2-line header comment and the blank lines dropped, the rest verbatim (comments in; {len(CODE_LINES)} lines). */")
emit("export const RAG_CODE = [")
for l_ in CODE_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into RAG_CODE for S15's glows (a number, a [first, last] block, or a list): `chunks` (cyan), `index` (violet), `search`")
emit(" * (the def block, amber), `ask` (the def block, violet), `ragPrompt` (the def block, amber), `embed`, `encoder`, `chatModel`, `models`,")
emit(" * `load`, `imports`, `main`, the three prints, `comments`. */")
emit("export const RAG_LINES = " + ts(CLINES) + " as const;")
emit("/** code/output_rag.txt, verbatim, one line each (7: the first answer runs over three lines: '…applications.', '', 'If you'). */")
emit("export const RAG_OUTPUT = [")
for l_ in OUT_LINES:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** The output as the script shows it (S15): the first answer cut after two sentences + ' …', then the three sources and the answer. */")
emit("export const RAG_OUTPUT_SHOWN = [")
for l_ in OUT_SHOWN:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Index ranges into RAG_OUTPUT (`full`) and RAG_OUTPUT_SHOWN (`shown`). */")
emit("export const RAG_OUTPUT_LINES = " + ts({"full": OUT_IDX, "shown": OUT_SHOWN_IDX}) + " as const;")
emit("/** The two runs' times (s, as printed): visual_data.py, visual_answers.py. */")
emit("export const RUN_TIMES = " + ts({"visualData": RUN_TIME_DATA, "visualAnswers": RUN_TIME_ANSWERS}) + ";")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.read_text(encoding='utf-8').count(chr(10)):,} lines, {OUT.stat().st_size:,} bytes)")
