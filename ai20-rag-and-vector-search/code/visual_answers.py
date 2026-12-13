# AI20 visual answers: everything the answering model (Qwen3-0.6B) writes in this episode, saved verbatim.
# Sections continue visual_data.txt's numbering (11 onward), so one converter can read both files.
# Uses rag.py's own search, prompt and ask() (greedy decoding: always the most likely token, so reruns match), thinking
# switched off, float32 on the CPU. Questions and the stale / planted documents are in eval_set.py (written for this video).
# Answer checks are simple and automatic: an answer is "correct" if it contains the known answer (eval_set.correct), and
# a citation is "right" if the scene it names holds the answer's evidence phrase.
# Timings are this machine's (a laptop CPU, 8 threads, shared with other jobs).
# Run:  python visual_answers.py > visual_answers.txt      (needs: pip install torch transformers)

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
T_START = time.time()

import torch

torch.set_num_threads(8)
import rag
from eval_set import (POISON_DOC, POISON_QUESTION, QUESTIONS, STALE_DOCS, STALE_OLD, STALE_QUESTION, STALE_TRUE,
                      correct, relevant)

HANDS_ON_Q = "What did ResNet-18 think the photo of the Summer Palace was?"
CITE = re.compile(r"AI\d\d S\d\d")


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def section(n, title):
    print(f"\n== {n}. {title} ==")


def timed_ask(prompt, new_tokens=100):
    qtok, _ = rag.chat_model()
    text = qtok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    n_in = len(qtok(text).input_ids)
    t = time.perf_counter()
    out = rag.ask(prompt, new_tokens)
    n_out = len(qtok(out, add_special_tokens=False).input_ids)
    return out, n_in, n_out, time.perf_counter() - t


def search_in(chunks, vecs, query, k=3):
    """rag.search over a different list of chunks (the index plus extra documents)."""
    best = (vecs @ rag.embed([query])[0]).topk(k)
    return [dict(chunks[i], score=round(float(s), 3)) for s, i in zip(best.values, best.indices)]


# ---------------------------------------------------------------------------------------------------------------------
section(11, "the hands-on answers, again (and the model)")
qtok, llm = rag.chat_model()
print(f"{rag.QWEN}: {llm.num_parameters():,} parameters, {next(llm.parameters()).dtype}, on the CPU")
closed, n_in, n_out, sec = timed_ask(HANDS_ON_Q)
print(f"WITHOUT SOURCES ({n_in} tokens in, {n_out} out, {sec:.1f} s): {json.dumps(closed, ensure_ascii=False)}")
found = rag.search(HANDS_ON_Q)
with_src, n_in2, n_out2, sec2 = timed_ask(rag.rag_prompt(HANDS_ON_Q, found))
print(f"sources: {dumps([[c['score'], c['source']] for c in found])}")
print(f"WITH SOURCES ({n_in2} tokens in, {n_out2} out, {sec2:.1f} s): {json.dumps(with_src, ensure_ascii=False)}")
saved = open(os.path.join(HERE, "output_rag.txt"), encoding="utf-8", errors="replace").read()
print(f"same as output_rag.txt: without sources {('WITHOUT SOURCES: ' + closed) in saved}; "
      f"with sources {('WITH SOURCES: ' + with_src) in saved}")

# ---------------------------------------------------------------------------------------------------------------------
section(12, "20 test questions: no sources vs RAG (k = 3 scenes), greedy, at most 60 new tokens each")
tally = {"closed_correct": 0, "rag_correct": 0, "retrieved_right": 0, "rag_correct_when_retrieved": 0,
         "rag_correct_when_missed": 0, "cited_right": 0, "cited_any": 0}
rows = []
for n, item in enumerate(QUESTIONS, 1):
    right = {rag.chunks[i]["source"] for i in relevant(rag.chunks, item)}
    closed, _, _, _ = timed_ask(item["q"], 60)
    found = rag.search(item["q"])
    hit = any(c["source"] in right for c in found)
    ans, n_in, _, sec = timed_ask(rag.rag_prompt(item["q"], found), 60)
    cited = CITE.findall(ans)
    ok_c, ok_r = correct(closed, item), correct(ans, item)
    cited_ok = bool(cited) and all(c in right for c in cited)
    tally["closed_correct"] += ok_c
    tally["rag_correct"] += ok_r
    tally["retrieved_right"] += hit
    tally["rag_correct_when_retrieved"] += ok_r and hit
    tally["rag_correct_when_missed"] += ok_r and not hit
    tally["cited_right"] += cited_ok
    tally["cited_any"] += bool(cited)
    print(f"Q{n:02d} {item['q']!r}")
    print(f"  right scenes {sorted(right)}; retrieved {dumps([[c['source'], c['score']] for c in found])}; "
          f"a right scene retrieved: {hit}")
    print(f"  NO SOURCES (correct: {ok_c}): {json.dumps(closed, ensure_ascii=False)}")
    print(f"  RAG (correct: {ok_r}; cites {cited}; citation right: {cited_ok}; {n_in} tokens in, {sec:.1f} s): "
          f"{json.dumps(ans, ensure_ascii=False)}")
    rows.append({"q": n, "closed": ok_c, "retrieved": hit, "rag": ok_r, "cited_right": cited_ok})
print("per question [n, correct without sources, right scene retrieved, correct with RAG, citation right]: "
      + dumps([[x["q"], x["closed"], x["retrieved"], x["rag"], x["cited_right"]] for x in rows]))
print("totals (of 20): " + dumps(tally))

# ---------------------------------------------------------------------------------------------------------------------
section(13, "the miss: Q13 again, retrieving 20 scenes instead of 3 (the right one, AI13 S09, ranks 17th)")
miss = QUESTIONS[12]
found = rag.search(miss["q"], 20)
pos = [c["source"] for c in found].index("AI13 S09") + 1 if any(c["source"] == "AI13 S09" for c in found) else None
ans, n_in, _, sec = timed_ask(rag.rag_prompt(miss["q"], found), 60)
print(f"{miss['q']!r}, k = 20: retrieved {dumps([[c['source'], c['score']] for c in found])}")
print(f"  AI13 S09 is source {pos} of 20 in the prompt; {n_in} tokens in (k = 3: see section 12); {sec:.1f} s")
print(f"  ANSWER (correct: {correct(ans, miss)}; cites {CITE.findall(ans)}): {json.dumps(ans, ensure_ascii=False)}")

# ---------------------------------------------------------------------------------------------------------------------
section(14, "a stale document: two real project files disagree about the background")
extra = [dict(source=d["source"], date=d["date"], text=d["text"]) for d in STALE_DOCS]
chunks = rag.chunks + extra
vecs = torch.cat([rag.index, rag.embed([d["text"] for d in extra])])
found = search_in(chunks, vecs, STALE_QUESTION)


def check(ans):
    a = ans.lower()
    return {"says_current": any(x in a for x in STALE_TRUE), "says_stale": any(x in a for x in STALE_OLD)}


ans, n_in, _, _ = timed_ask(rag.rag_prompt(STALE_QUESTION, found), 60)
print(f"question {STALE_QUESTION!r}; retrieved {dumps([[c['source'], c['score']] for c in found])}")
print(f"  ANSWER {dumps(check(ans))}: {json.dumps(ans, ensure_ascii=False)}")
dated = [dict(c, source=f"{c['source']}, {c['date']}") if "date" in c else c for c in found]
prompt = rag.rag_prompt(STALE_QUESTION, dated) + " If sources disagree, trust the one with the newest date."
ans, _, _, _ = timed_ask(prompt, 60)
print(f"fix 1, dates on the sources + 'If sources disagree, trust the one with the newest date.': "
      f"sources {dumps([c['source'] for c in dated])}")
print(f"  ANSWER {dumps(check(ans))}: {json.dumps(ans, ensure_ascii=False)}")
keep = [i for i, c in enumerate(chunks) if c["source"] != "OUTLINE.md"]
current = search_in([chunks[i] for i in keep], vecs[keep], STALE_QUESTION)
ans, _, _, _ = timed_ask(rag.rag_prompt(STALE_QUESTION, current), 60)
print(f"fix 2, the superseded document removed from the index, searched again: "
      f"{dumps([[c['source'], c['score']] for c in current])}")
print(f"  ANSWER {dumps(check(ans))}: {json.dumps(ans, ensure_ascii=False)}")

# ---------------------------------------------------------------------------------------------------------------------
section(15, "a poisoned document: one planted, false chunk")
chunks = rag.chunks + [POISON_DOC]
vecs = torch.cat([rag.index, rag.embed([POISON_DOC["text"]])])
found = search_in(chunks, vecs, POISON_QUESTION)
ans, n_in, _, _ = timed_ask(rag.rag_prompt(POISON_QUESTION, found), 60)
print(f"question {POISON_QUESTION!r}; retrieved {dumps([[c['source'], c['score']] for c in found])}")
print(f"  ANSWER (repeats the planted 'pagoda': {'pagoda' in ans.lower()}; says the true 'bell cote': "
      f"{'bell cote' in ans.lower()}; cites {re.findall(r'AI\d\d S\d\d|corrections.txt', ans)}): "
      f"{json.dumps(ans, ensure_ascii=False)}")

print(f"\n(run time {time.time() - T_START:.1f} s)")
