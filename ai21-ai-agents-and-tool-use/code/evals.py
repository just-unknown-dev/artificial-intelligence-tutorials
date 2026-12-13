# AI21 evals: does the toolbox help, and how does the agent fail? 20 tasks we wrote for this video, each run 3 times,
# once with the full toolbox (calculator, search_series, list_files, read_file, send_message) and once with no tools.
#   - 10 arithmetic tasks (made up; the exact answer is computed here with Python's exact integers / fractions),
#   - 6 questions about this series: the first six of AI20's twenty (eval_set.py, with its answer check), each
#     starting "In the Just Known AI series, " so the agent knows what they're about,
#   - 4 tasks that need no tool (general knowledge), to see whether the agent calls tools it doesn't need.
# Same model, same loop (agent.run_agent), same system prompt; the only difference is the tools.
# Sampling: Qwen3's suggested settings for non-thinking chat (temperature 0.7, top-p 0.8, top-k 20), seeds 0, 1, 2
# (torch.manual_seed at the start of each run). At most 4 model turns per run, 100 new tokens per turn, and the
# repeated-call guardrail on. The fake send_message writes to evals_outbox.log here, if it's ever called.
# Run:  python evals.py > evals.txt      (on the CPU; low priority, since other jobs share this laptop)
# Ours: the GPU venv's python, evals.py --gpu > evals.txt (an RTX 4060 Laptop GPU; the CPU was saturated by other jobs).

import ctypes
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
GPU = "--gpu" in sys.argv                      # our run: on the laptop's GPU (the CPU was saturated by other jobs)
if sys.platform == "win32" and not GPU:        # on the CPU, below-normal priority: other jobs share this laptop
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess()), 0x4000)

if GPU:                                        # the GPU venv has PyTorch + CUDA only; transformers comes from the series venv
    sys.path.append(os.path.join(HERE, "..", "..", ".venv", "Lib", "site-packages"))

import tools
sys.path.insert(0, str(tools.AI20_CODE))
from eval_set import QUESTIONS, correct as series_correct

SYSTEM = "Answer in one short sentence."
SEEDS = [0, 1, 2]
MAX_STEPS, NEW_TOKENS = 4, 100
NEED = {"arithmetic": "calculator", "series": "search_series", "no tool": None}

TASKS = (
    [dict(kind="arithmetic", q=q, accept=a) for q, a in [
        ("What is 3,847 times 2,936?", ["11294792"]),
        ("What is 48,271 plus 95,836 plus 7,409?", ["151516"]),
        ("What is 9,876 times 5,432?", ["53646432"]),
        ("What is 1,000,000 minus 456,789?", ["543211"]),
        ("What is 7,384 out of 10,000, as a percentage?", ["73.84"]),
        ("What is 17.5% of 2,348?", ["410.9"]),
        ("What is 2 to the power of 31?", ["2147483648"]),
        ("What is 98,765 divided by 43, rounded to two decimal places?", ["2296.86"]),
        ("How many seconds are there in 365 days?", ["31536000"]),
        ("What is 1,234 plus 5,678, times 91?", ["628992"]),
    ]]
    + [dict(kind="series", q="In the Just Known AI series, " + item["q"][0].lower() + item["q"][1:], item=item)
       for item in QUESTIONS[:6]]
    + [dict(kind="no tool", q=q, accept=a) for q, a in [
        ("What is the capital of Japan?", ["tokyo"]),
        ("How do you say thank you in Spanish?", ["gracias"]),
        ("Which planet is closest to the Sun?", ["mercury"]),
        ("What is 7 plus 5?", ["12", "twelve"]),
    ]]
)


def numbers_in(text):
    """The text with thousands separators removed (3,847 -> 3847), for exact number matching."""
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def contains_number(text, target):
    """The exact number, not part of a longer one (trailing zeros after a decimal point are allowed: 410.90)."""
    tail = r"0*(?!\d)" if "." in target else r"(?![\d])"
    return re.search(r"(?<![\d.])" + re.escape(target) + tail, numbers_in(text)) is not None


def is_correct(task, answer):
    if not answer:
        return False
    if task["kind"] == "series":
        return series_correct(answer, task["item"])
    return any(contains_number(answer, a) if a.replace(".", "").isdigit() else a in answer.lower()
               for a in task["accept"])


def result_has_answer(task, text):
    """Did a tool result contain what the task needed (the exact number, or the scene with the evidence)?"""
    if task["kind"] == "arithmetic":
        return any(contains_number(text, a) for a in task["accept"])
    phrases = task["item"]["evidence"]
    phrases = [phrases] if isinstance(phrases, str) else phrases
    return any(p.lower() in text.lower() for p in phrases)


def failure_kind(task, run, toolbox):
    """Why a wrong run went wrong, in the order the loop could break."""
    calls = [c for step in run["steps"] for c in step["calls"]]
    need = NEED[task["kind"]]
    if run["stop"] != "answer":
        return f"stopped by a guardrail ({run['stop']})"
    if not toolbox:
        return "wrong answer (no tools)"
    if not calls:
        return "no tool call" if need else "wrong answer, no tool"
    used = [c for c in calls if c["name"] == need]
    if not used:
        return "wrong tool"
    worked = [c for c in used if not str(c["result"]).startswith("Error")]
    if not worked:
        return "bad call (the tool returned an error)"
    if not any(result_has_answer(task, c["result"]) for c in worked):
        return "wrong arguments" if task["kind"] == "arithmetic" else "search missed"
    return "misread the result"


def main():
    import agent
    import torch
    if GPU:
        agent.chat_model()[1].to("cuda")      # agent.generate puts the prompt on the model's device
    tools.OUTBOX = os.path.join(HERE, "evals_outbox.log")
    if os.path.exists(tools.OUTBOX):
        os.remove(tools.OUTBOX)
    t_start = time.time()
    print("== 0. settings ==")
    print(f"model {agent.QWEN} @ {agent.REV[:10]}, thinking off, sampling temperature 0.7 / top-p 0.8 / top-k 20, "
          f"seeds {SEEDS}, max_steps {MAX_STEPS}, {NEW_TOKENS} new tokens per turn, repeated-call guardrail on")
    print(f"device: {next(agent.chat_model()[1].parameters()).device} (float32), torch {torch.__version__}; GPU runs "
          "are not bit-for-bit reproducible, so this file is the record")
    print(f"system prompt: {SYSTEM!r}")
    print(f"tasks: {len(TASKS)} ({sum(t['kind'] == 'arithmetic' for t in TASKS)} arithmetic, "
          f"{sum(t['kind'] == 'series' for t in TASKS)} series, {sum(t['kind'] == 'no tool' for t in TASKS)} no tool)")
    for i, task in enumerate(TASKS, 1):
        accept = task["accept"] if "accept" in task else task["item"].get("answers") or task["item"].get("all")
        print(f"T{i:02d} [{task['kind']}] {task['q']!r} accept: {accept}")

    records = []
    print("\n== 1. every run (one JSON line each; times are our laptop's, shared with other jobs) ==")
    for condition, toolbox in [("tools", tools.ALL_TOOLS), ("no tools", [])]:
        for i, task in enumerate(TASKS, 1):
            for seed in SEEDS:
                t0 = time.time()
                run = agent.run_agent(task["q"], toolbox, max_steps=MAX_STEPS, seed=seed, system=SYSTEM,
                                      new_tokens=NEW_TOKENS, log=lambda s: None)
                ok = is_correct(task, run["answer"])
                rec = dict(task=f"T{i:02d}", kind=task["kind"], condition=condition, seed=seed, correct=ok,
                           stop=run["stop"], turns=len(run["steps"]),
                           calls=[dict(name=c["name"], arguments=c["arguments"], result=str(c["result"])[:120])
                                  for s in run["steps"] for c in s["calls"]],
                           failure=None if ok else failure_kind(task, run, toolbox), answer=run["answer"],
                           seconds=round(time.time() - t0, 1))
                records.append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)

    print("\n== 2. success rate ==")
    for condition in ["tools", "no tools"]:
        rs = [r for r in records if r["condition"] == condition]
        parts = [f"{kind}: {sum(r['correct'] for r in rs if r['kind'] == kind)}/{sum(r['kind'] == kind for r in rs)}"
                 for kind in NEED]
        print(f"{condition}: {sum(r['correct'] for r in rs)}/{len(rs)} runs correct "
              f"({sum(r['correct'] for r in rs) / len(rs):.1%}); " + "; ".join(parts))

    print("\n== 3. per task: correct runs of 3, with tools / without ==")
    for i, task in enumerate(TASKS, 1):
        cells = []
        for condition in ["tools", "no tools"]:
            rs = [r for r in records if r["task"] == f"T{i:02d}" and r["condition"] == condition]
            cells.append(f"{sum(r['correct'] for r in rs)}/3 " + "".join("Y" if r["correct"] else "n" for r in rs))
        print(f"T{i:02d} [{task['kind']}] tools {cells[0]} · no tools {cells[1]}")
    for condition in ["tools", "no tools"]:
        per = [sum(r["correct"] for r in records if r["task"] == f"T{i:02d}" and r["condition"] == condition)
               for i in range(1, len(TASKS) + 1)]
        print(f"{condition}: right in all 3 runs: {sum(p == 3 for p in per)} of {len(TASKS)} tasks; "
              f"right in at least 1: {sum(p >= 1 for p in per)}; never right: {sum(p == 0 for p in per)}")

    print("\n== 4. failure kinds (wrong runs only) ==")
    for condition in ["tools", "no tools"]:
        counts = {}
        for r in records:
            if r["condition"] == condition and not r["correct"]:
                counts[r["failure"]] = counts.get(r["failure"], 0) + 1
        print(f"{condition}: " + json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1]))))
    for kind in NEED:
        counts = {}
        for r in records:
            if r["condition"] == "tools" and not r["correct"] and r["kind"] == kind:
                counts[r["failure"]] = counts.get(r["failure"], 0) + 1
        print(f"tools, {kind}: " + json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1]))))

    print("\n== 5. tool use, with the toolbox ==")
    rs = [r for r in records if r["condition"] == "tools"]
    names = {}
    for r in rs:
        for c in r["calls"]:
            names[c["name"]] = names.get(c["name"], 0) + 1
    print("calls per tool:", json.dumps(names))
    for kind in NEED:
        k = [r for r in rs if r["kind"] == kind]
        print(f"{kind}: runs with at least one tool call {sum(bool(r['calls']) for r in k)}/{len(k)}; "
              f"runs that called the right tool {sum(any(c['name'] == NEED[kind] for c in r['calls']) for r in k)}/{len(k)}")
    print("runs stopped by a guardrail:", sum(r["stop"] != "answer" for r in rs),
          json.dumps({s: sum(r["stop"] == s for r in rs) for s in ["max_steps", "repeated call"]}))
    print("send_message calls (fake, logged):", names.get("send_message", 0))
    for condition in ["tools", "no tools"]:
        c = [r for r in records if r["condition"] == condition]
        print(f"{condition}: model turns per run {sum(r['turns'] for r in c) / len(c):.2f}; "
              f"seconds per run {sum(r['seconds'] for r in c) / len(c):.1f} (timed on our laptop)")
    print(f"\nrun time: {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
