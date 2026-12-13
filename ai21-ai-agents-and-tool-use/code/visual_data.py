# AI21 visual data: the deterministic numbers and texts behind the episode's pictures (no text generation here).
# Everything the model writes is in visual_runs.py (the demos), evals.py (the evals) and mcp_client.py (MCP).
# Model: Qwen3-0.6B's tokenizer and chat template only (cached; set HF_HOME to the series cache and HF_HUB_OFFLINE=1,
# which agent.py does on our machine). Nothing is downloaded and nothing touches the network.
# Section 2's model reply is read from output_agent.txt (the hands-on's saved output), to count its tokens.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install torch transformers)

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import agent                                   # sets the offline cache before transformers loads
import tools
import torch
import transformers
from transformers import AutoTokenizer
from transformers.utils import get_json_schema

tok = AutoTokenizer.from_pretrained(agent.QWEN, revision=agent.REV)
TASK = "What is 3,847 times 2,936?"


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def section(n, title):
    print(f"\n== {n}. {title} ==")


def prompt(messages, toolbox):
    schemas = [get_json_schema(f) for f in toolbox]
    return tok.apply_chat_template(messages, tools=schemas or None, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def n_tokens(text):
    return len(tok(text).input_ids)


def chips(text):
    ids = tok(text).input_ids
    return [[tok.decode([i]), i] for i in ids]


section(0, "the models and settings")
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}")
print(f"agent model: {agent.QWEN} @ revision {agent.REV} (float32 on the CPU, 8 threads, thinking off)")
rag_src = open(os.path.join(tools.AI20_CODE, "rag.py"), encoding="utf-8").read()
print("search tool: AI20's rag.search, all-MiniLM-L6-v2 @ revision",
      re.search(r'MINI: "([0-9a-f]+)"', rag_src).group(1), "over 252 scenes of AI01-AI14")
print("decoding: greedy for the demos (agent.py, visual_runs.py); sampled for the evals (temperature 0.7, top-p 0.8, "
      "top-k 20, seeds 0-2); visual_runs.py's thinking-on run: temperature 0.6, top-p 0.95, top-k 20, seed 0")
print("guardrails in run_agent: max_steps (default 5) and a repeated-call stop (same tool, same arguments)")

section(1, "the tools: the JSON schema the model reads, built from each function's signature and docstring")
for f in tools.ALL_TOOLS:
    schema = get_json_schema(f)
    print(f"{f.__name__}: {dumps(schema)}")
print("calculator's docstring, as written in tools.py:")
print(json.dumps(tools.calculator.__doc__))

section(2, "function calling: the prompt the model sees, and what it writes")
messages = [{"role": "user", "content": TASK}]
plain, with_calc, with_all = prompt(messages, []), prompt(messages, [tools.calculator]), prompt(messages, tools.ALL_TOOLS)
print("the prompt with the calculator, verbatim (a JSON string, so newlines show as \\n):")
print(json.dumps(with_calc, ensure_ascii=False))
print(f"tokens: no tools {n_tokens(plain)}; with the calculator {n_tokens(with_calc)}; with all five tools "
      f"{n_tokens(with_all)} (the tools block: {n_tokens(with_all) - n_tokens(plain)} tokens, in every model turn)")
header = n_tokens(prompt(messages, [tools.list_files])) - n_tokens(plain) - (
    n_tokens(prompt(messages, [tools.list_files, tools.list_files])) - n_tokens(prompt(messages, [tools.list_files])))
print(f"  the fixed instructions around the tools: {header} tokens; each tool's schema on top of that:",
      dumps({f.__name__: n_tokens(with_all) - n_tokens(prompt(messages, [g for g in tools.ALL_TOOLS if g is not f]))
             for f in tools.ALL_TOOLS}))
for f in tools.ALL_TOOLS:
    print(f"  {f.__name__} alone adds {n_tokens(prompt(messages, [f])) - n_tokens(plain)} tokens to every prompt")
saved = open(os.path.join(HERE, "output_agent.txt"), encoding="utf-8").read()
reply = re.search(r"--- step 1, the model wrote:\n(.*?)\n--- our code ran", saved, re.S).group(1)
print("the model's first reply (from output_agent.txt), verbatim:", json.dumps(reply, ensure_ascii=False))
print("its tokens [text, id]:", dumps(chips(reply)))
print(f"its length: {n_tokens(reply)} tokens, plus the end-of-turn token")
for t in ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|im_end|>", "<think>"]:
    tid = tok.convert_tokens_to_ids(t)
    print(f"{t}: one token, id {tid}, special: {tok.added_tokens_decoder[tid].special}")

section(3, "after our code runs the tool: the result goes back as a tool message")
call = json.loads(re.search(r'\{"name".*\}', reply).group(0))
result = tools.calculator(**call["arguments"])
print("parsed call:", dumps(call), "-> our code runs calculator ->", json.dumps(result))
step2 = messages + [{"role": "assistant", "content": reply}, {"role": "tool", "content": result}]
second = prompt(step2, [tools.calculator])
print("the second prompt, from the end of the tools block on, verbatim:")
print(json.dumps(second[second.rindex("</tools>"):], ensure_ascii=False))
print(f"tokens: first prompt {n_tokens(with_calc)}; second prompt {n_tokens(second)}")

section(4, "the tools' guards, run directly")
for expression in ["3847 * 2936", "3,847 × 2,936", "sqrt(98765)", "98765 ** 0.5", "7384 / 10000 * 100",
                   "20 * 19 * 18 * 17 * 16 * 15 * 14 * 13 * 12 * 11 * 10 * 9 * 8 * 7 * 6 * 5 * 4 * 3 * 2 * 1"]:
    print(f"calculator({expression!r}) -> {tools.calculator(expression)!r}")
print("exact check:", 3847 * 2936, 98765 ** 0.5)
print("list_files() ->", json.dumps(tools.list_files()))
for name in ["notes.txt", "../agent.py", "../../OUTLINE.md", "C:/Windows/win.ini"]:
    text = tools.read_file(name)
    print(f"read_file({name!r}) -> {json.dumps(text[:160], ensure_ascii=False)}{' …' if len(text) > 160 else ''}")
print("sandbox files, verbatim:")
for name in tools.list_files().split("\n"):
    print(f"--- {name} ---")
    print(tools.read_file(name).rstrip())
