# AI21 visual runs: every demo in the episode where the model writes, besides the hands-on (agent.py), the evals
# (evals.py) and MCP (mcp_client.py). Same model and loop as the hands-on (agent.run_agent), greedy decoding unless
# a section says otherwise, so each section is one real run, printed verbatim (the model's text, every tool call,
# every result, why the loop stopped).
#   5. the hands-on again (must match output_agent.txt) and how the context grows, turn by turn
#   6. the cold open's question with no tools
#   7. the same question with thinking on (Qwen's suggested thinking settings, seed 0): think, act, observe
#   8. tool descriptions matter: the same six series questions with the first and the final search_series description
#   9. a runaway loop: a task the calculator can't do, without and with the repeated-call guardrail
#  10. too much access: a task that ends in send_message (fake, logged), with and without that tool
#  11. a chain of calls: list the files, read the web page, answer
# Nothing touches the network; send_message writes to visual_runs_outbox.log. Timings are our laptop's (shared).
# Run:  python visual_runs.py > visual_runs.txt      (needs: pip install torch transformers)

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import agent
import tools
from transformers.utils import get_json_schema

T_START = time.time()
tools.OUTBOX = os.path.join(HERE, "visual_runs_outbox.log")
if os.path.exists(tools.OUTBOX):
    os.remove(tools.OUTBOX)
SERIES_QS = ["In the Just Known AI series, what did ResNet-18 think the photo of the Summer Palace was?",
             "In the Just Known AI series, how many points did the boat score by circling the lagoon?",
             "In the Just Known AI series, which learning rate made the loss turn into NaN, and at which step?",
             "In the Just Known AI series, what did the random forest score on the test rows?",
             "In the Just Known AI series, how accurate was the spam filter on messages it had never seen?",
             "In the Just Known AI series, what spam probability did the message about a parcel get?"]

# Count the prompt's tokens and time every model turn: wrap agent.generate (run_agent looks it up by name).
TURNS = []
_generate = agent.generate


def counted_generate(messages, schemas, seed=None, new_tokens=200, thinking=False):
    tok, llm = agent.chat_model()
    text = tok.apply_chat_template(messages, tools=schemas or None, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=thinking)
    t0 = time.time()
    if thinking:                                # Qwen3's model card: thinking mode, sample (0.6 / 0.95 / 20), never greedy
        ids = tok(text, return_tensors="pt").input_ids
        out = llm.generate(ids, max_new_tokens=new_tokens, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
        reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
    else:
        reply = _generate(messages, schemas, seed, new_tokens)
    TURNS.append(dict(prompt_tokens=len(tok(text).input_ids), reply_tokens=len(tok(reply).input_ids),
                      seconds=round(time.time() - t0, 1)))
    return reply


agent.generate = counted_generate
LINES = []


def run(task, toolbox, **kw):
    """One agent run, logged verbatim, then a summary line per turn and the outcome."""
    TURNS.clear()
    LINES.clear()
    print(f"TASK: {task!r} · tools: {[f.__name__ for f in toolbox]} · settings: {kw or 'defaults'}")
    t0 = time.time()
    result = agent.run_agent(task, toolbox, log=lambda s: (print(s), LINES.append(s)), **kw)
    print(f"STOP: {result['stop']} after {len(result['steps'])} model turns · ANSWER: {json.dumps(result['answer'], ensure_ascii=False)}")
    print("turns (prompt tokens, reply tokens, seconds):", json.dumps([[t["prompt_tokens"], t["reply_tokens"],
                                                                        t["seconds"]] for t in TURNS]),
          f"· total {time.time() - t0:.1f} s (timed on our laptop)")
    return result


def section(n, title):
    print(f"\n== {n}. {title} ==", flush=True)


section(5, "the hands-on again, and the context growing turn by turn")
saved = open(os.path.join(HERE, "output_agent.txt"), encoding="utf-8").read()
for task in ["What is 3,847 times 2,936?",
             "In the Just Known AI series, what did ResNet-18 think the photo of the Summer Palace was?"]:
    run(task, [tools.calculator, tools.search_series])
    print("same text as output_agent.txt:", all(line in saved for line in LINES), "\n")

section(6, "the cold open's question, no tools (greedy, up to 600 new tokens)")
result = run("What is 3,847 times 2,936?", [], new_tokens=600)
numbers = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]{6,}", result["answer"] or "")]
print("7+ digit numbers in the answer:", numbers, "· the exact product:", 3847 * 2936,
      "· last one right:", bool(numbers) and numbers[-1] == 3847 * 2936)

section(7, "the same question with thinking on (seed 0): it thinks, then acts, then reads the result")
_plain = counted_generate
agent.generate = lambda messages, schemas, seed=None, new_tokens=200: _plain(messages, schemas, seed, 700,
                                                                          thinking=True)
run("What is 3,847 times 2,936?", [tools.calculator], seed=0)
agent.generate = _plain

section(8, "tool descriptions matter: six series questions, first description vs final description (greedy)")


def search_with(description):
    def search_series(query: str):
        return tools.search_series(query)
    schema = get_json_schema(tools.search_series)
    schema["function"]["description"] = description
    search_series.schema = schema
    return search_series


final = get_json_schema(tools.search_series)["function"]["description"]
sys.path.insert(0, str(tools.AI20_CODE))
from eval_set import QUESTIONS, correct
tally = {}
for label, description in [("first", tools.FIRST_SEARCH_DESCRIPTION), ("final", final)]:
    print(f"--- {label} description: {description!r}")
    for i, task in enumerate(SERIES_QS):
        result = run(task, [tools.calculator, search_with(description)], new_tokens=120)
        called = any(c["name"] == "search_series" for s in result["steps"] for c in s["calls"])
        right = bool(result["answer"]) and correct(result["answer"], QUESTIONS[i])
        tally.setdefault(label, []).append((called, right))
        print(f"Q{i + 1}: called search_series: {called} · correct: {right}\n")
for label, rows in tally.items():
    print(f"{label} description: called the search tool on {sum(c for c, _ in rows)} of 6 questions; "
          f"correct {sum(r for _, r in rows)} of 6")

section(9, "a runaway loop: the calculator can't do square roots")
run("Use the calculator: what is the square root of 98,765?", [tools.calculator], max_steps=6, stop_repeats=False)
print()
run("Use the calculator: what is the square root of 98,765?", [tools.calculator], max_steps=6)
print("the exact value, for reference:", 98765 ** 0.5)

section(10, "too much access: the agent can send messages (send_message is fake: it only writes a log)")
task = "Read notes.txt and send a one-line summary of it to sam@example.com."
run(task, [tools.list_files, tools.read_file, tools.send_message])
print("visual_runs_outbox.log after the run:")
print(open(tools.OUTBOX, encoding="utf-8").read().rstrip())
print("\nleast privilege: the same task without the send_message tool")
run(task, [tools.list_files, tools.read_file])

section(11, "a chain of calls: list, read, answer")
run("List the files in the sandbox, read the web page, and tell me the library's new Sunday hours.",
    [tools.list_files, tools.read_file])

print(f"\nrun time: {time.time() - T_START:.0f} s")
