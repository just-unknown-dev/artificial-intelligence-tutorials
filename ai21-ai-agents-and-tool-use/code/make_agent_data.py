# AI21: convert the episode's real outputs into remotion/src/episodes/ai21/data.ts.
# Parses visual_data.txt (sections 0-4), visual_runs.txt (sections 5-11), evals.txt (sections 0-5), output_mcp.txt (sections 1-6),
# output_agent.txt (the hands-on), visual_runs_outbox.log, the sandbox files, agent.py and tools.py (verbatim; tools.py's docstrings
# and FIRST_SEARCH_DESCRIPTION read with ast, never run), and re-checks them against each other wherever a number appears twice:
#   §0  the revisions = agent.py's REV / evals.txt's / the script header's short forms;
#   §1  every schema's description = its function's docstring (first paragraph) in tools.py; the calculator's printed docstring =
#       tools.py's; search_series' description = §8's final description; FIRST_SEARCH_DESCRIPTION = §8's first; the MCP server's
#       inputSchema and description = §1's calculator (output_mcp.txt §2);
#   §2  28 + 491 = 519; 82 + the five tool shares = 491; each "alone adds" = 82 + its share; 28 + 169 = 197; the reply's 27 tokens join
#       to the reply = output_agent.txt's first step; the tag tokens' ids are the ones in the reply's token list;
#   §3  the parsed call and its result = output_agent.txt's; 197 = §2's; the second prompt's tail holds the reply and the result
#       verbatim and matches the first prompt up to the assistant turn;
#   §4  calculator results re-computed (3847 * 2936, 7384 / 10000 * 100, 20!, the square root); the error texts = §7 / §9 / MCP §4's;
#       list_files = §11's result; the refusals' file list = list_files; read_file('notes.txt') = the sandbox file = §10's result;
#       the printed sandbox files = code/sandbox/*;
#   §5  both runs = output_agent.txt's (replies, calls, results, answers); prompt tokens per turn;
#   §6  the longhand's numbers re-found in its text; the last = 3847 * 2936;
#   §9  six identical calls and results; every lap adds the same 79 tokens; the guarded run stops at step 2 on the same call;
#       the exact value = §4's;
#   §10 the outbox line = visual_runs_outbox.log = the send call's arguments; the least-privilege run reads the same file;
#   evals: §2 / §3 / §4 / §5 re-computed from §1's 120 runs (rates, per-task strings, failure counts, calls per tool, turns and
#       seconds per run); every task's accepted answer; T10's right value (1234 + 5678) * 91;
#   MCP: the ids run 1-6, every client message carries protocol version 2026-07-28 except id 5 (2025-11-25, refused -32022);
#       §6's call / result / answer = output_agent.txt's.
# With the two script files it also checks that the strings the scripts quote (chips, answers, tool calls, results, messages, the
# hands-on's code and output) are exactly what the data gives.
#
# Do NOT re-run agent.py, visual_data.py, visual_runs.py, evals.py or mcp_client.py: the narration was written against these
# saved outputs (and the evals ran on a GPU: evals.txt is the record). This only reads them.
#
#   python -I make_agent_data.py <episode code dir> <out .ts> [<script.long.md> <script.short.md>]
#
# Standard library only.

import ast
import json
import math
import re
import sys
from pathlib import Path

CODE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
SCRIPTS = [Path(p) for p in sys.argv[3:5]]


def read(name):
    return (CODE / name).read_text(encoding="utf-8").replace("\r\n", "\n")


vd = read("visual_data.txt")
vr = read("visual_runs.txt")
ev = read("evals.txt")
mcp = read("output_mcp.txt")
oa = read("output_agent.txt")
outbox = read("visual_runs_outbox.log")
agent_py = read("agent.py")
tools_py = read("tools.py")
notes_txt = read("sandbox/notes.txt")
page_html = read("sandbox/page.html")


# ── sections ──────────────────────────────────────────────────────────────────────────────────────────────
def sections(text, expect):
    """{n: [lines]} for every '== n. title ==' block (raw lines, blank lines kept, trailing blanks dropped), and the titles."""
    sec, titles, cur = {}, {}, None
    for line in text.split("\n"):
        m = re.match(r"^== (\d+)\. (.*) ==$", line)
        if m:
            cur = int(m.group(1))
            sec[cur] = []
            titles[cur] = m.group(2)
            continue
        if cur is not None:
            sec[cur].append(line)
    for k in sec:
        while sec[k] and not sec[k][-1].strip():
            sec[k].pop()
    assert sorted(sec) == expect, sorted(sec)
    return sec, titles


VD, VD_T = sections(vd, [0, 1, 2, 3, 4])
VR, VR_T = sections(vr, [5, 6, 7, 8, 9, 10, 11])
EV, EV_T = sections(ev, [0, 1, 2, 3, 4, 5])
MC, MC_T = sections(mcp, [1, 2, 3, 4, 5, 6])
RUN_TIME_RUNS = re.search(r"^run time: (\d+) s$", vr, re.M).group(1)
RUN_TIME_EVALS = re.search(r"^run time: (\d+) s$", ev, re.M).group(1)
for k in (11,):
    VR[k] = [l_ for l_ in VR[k] if not l_.startswith("run time:")]
    while VR[k] and not VR[k][-1].strip():
        VR[k].pop()
EV[5] = [l_ for l_ in EV[5] if not l_.startswith("run time:")]
while EV[5] and not EV[5][-1].strip():
    EV[5].pop()


def find(lines, pattern):
    for line in lines:
        m = re.search(pattern, line)
        if m:
            return m
    raise AssertionError(f"no line matches {pattern!r}")


def jspan(line, start):
    """The balanced JSON value that starts at line[start]."""
    depth, instr, esc = 0, False, False
    for j in range(start, len(line)):
        ch = line[j]
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                return line[start:j + 1]
    raise AssertionError(f"unbalanced: {line}")


def dumps(v):
    return json.dumps(v, ensure_ascii=False)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# tools.py and agent.py (verbatim; read with ast, never run)
tools_tree = ast.parse(tools_py)
FUNCS = {n.name: n for n in tools_tree.body if isinstance(n, ast.FunctionDef)}
DOC = {name: ast.get_docstring(f, clean=True) for name, f in FUNCS.items()}
FIRST_DESC_PY = next(ast.literal_eval(n.value) for n in tools_tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "FIRST_SEARCH_DESCRIPTION")
TOOL_ORDER = ["calculator", "search_series", "list_files", "read_file", "send_message"]
assert re.search(r"^ALL_TOOLS = \[calculator, search_series, list_files, read_file, send_message\]$", tools_py, re.M)
TOOLS_LINES = tools_py.split("\n")
calc_def = next(i for i, l_ in enumerate(TOOLS_LINES) if l_.startswith("def calculator("))
calc_end = next(i for i in range(calc_def + 2, len(TOOLS_LINES)) if TOOLS_LINES[i].strip() == '"""')
CALC_CODE = TOOLS_LINES[calc_def:calc_end + 1]
assert CALC_CODE[0] == "def calculator(expression: str):" and CALC_CODE[1].strip() == '"""Do exact arithmetic and return the result.'

AGENT_SOURCE = agent_py.rstrip("\n").split("\n")
assert len(AGENT_SOURCE) == 81, len(AGENT_SOURCE)
main_at = AGENT_SOURCE.index('if __name__ == "__main__":')
HEADER = [i for i in range(3) if AGENT_SOURCE[i].startswith("#")]
assert HEADER == [0, 1, 2]
loop_code = [l_ for i, l_ in enumerate(AGENT_SOURCE[:main_at]) if l_.strip() and i not in HEADER]
assert len(loop_code) == 62, len(loop_code)            # the script header: "62 lines of code for the loop and its helpers"
AGENT_CODE = [l_ for i, l_ in enumerate(AGENT_SOURCE) if l_.strip() and i not in HEADER]
REV = re.search(r'QWEN, REV = "Qwen/Qwen3-0.6B", "([0-9a-f]{40})"', agent_py).group(1)


def code_idx(prefix, n=1):
    """Indices of the AGENT_CODE lines that start (after their indent) with `prefix`; exactly `n` of them."""
    hits = [i for i, l_ in enumerate(AGENT_CODE) if l_.strip().startswith(prefix)]
    assert len(hits) == n, (prefix, hits)
    return hits if n > 1 else hits[0]


def block(prefix):
    """[first, last] of a def block: the def line through the line before the next blank-separated top-level line."""
    first = code_idx(prefix)
    last = first
    for j in range(first + 1, len(AGENT_CODE)):
        if AGENT_CODE[j] and not AGENT_CODE[j].startswith((" ", "\t")):
            break
        last = j
    return [first, last]


AGENT_LINES = {
    "imports": [code_idx("import functools"), code_idx("from transformers.utils import get_json_schema")],
    "cache": [code_idx("CACHE = "), code_idx('os.environ.setdefault("HF_HUB_OFFLINE"')],
    "model": code_idx("QWEN, REV ="),
    "chatModel": block("def chat_model():"),
    "generate": block("def generate("),
    "template": [code_idx("text = tok.apply_chat_template("), code_idx("text = tok.apply_chat_template(") + 1],
    "runTool": block("def run_tool("),
    "runAgent": block("def run_agent("),
    "schemas": code_idx("schemas = [getattr("),
    "messages": code_idx("messages = ([{"),
    "loop": code_idx("for step in range(1, max_steps + 1):"),
    "reply": code_idx("reply = generate("),
    "findall": code_idx("calls = re.findall("),
    "noCall": [code_idx("if not calls:"), code_idx("return dict(answer=reply")],
    "parse": code_idx("name, args = json.loads(raw)"),
    "repeat": [code_idx("key = json.dumps([name, args]"), code_idx('return dict(answer=None, stop="repeated call"')],
    "run": code_idx("result = run_tool(by_name, name, args)"),
    "append": code_idx('messages.append({"role": "tool"'),
    "maxSteps": code_idx('return dict(answer=None, stop="max_steps"'),
    "main": [code_idx('if __name__ == "__main__":'), len(AGENT_CODE) - 1],
}
assert AGENT_CODE[AGENT_LINES["template"][1]].strip().startswith("add_generation_prompt=True")
# S05's three lines beside the call card, as the script prints them (comment dropped / cut where the script cuts them).
AGENT_SNIPPETS = {
    "findall": "calls = re.findall(r'\\{\"name\".*\\}', reply)",
    "parse": 'name, args = json.loads(raw)["name"], json.loads(raw).get("arguments", {})',
    "run": "result = run_tool(by_name, name, args)",
}
for k_, s_ in AGENT_SNIPPETS.items():
    assert AGENT_CODE[AGENT_LINES[k_]].strip().startswith(s_), k_

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# visual_data.txt §0 models and settings
m = find(VD[0], r"^python ([\d.]+), torch ([\w.+]+), transformers ([\d.]+)$")
VERSIONS = {"python": m.group(1), "torch": m.group(2), "transformers": m.group(3)}
m = find(VD[0], r"^agent model: (Qwen/Qwen3-0\.6B) @ revision ([0-9a-f]{40}) \(float32 on the CPU, (\d+) threads, thinking off\)$")
assert m.group(2) == REV
QWEN = {"name": "Qwen3-0.6B", "repo": m.group(1), "revision": m.group(2), "revShort": m.group(2)[:10], "dtype": "float32", "device": "CPU", "threads": int(m.group(3)), "thinking": "off"}
m = find(VD[0], r"^search tool: AI20's rag\.search, all-MiniLM-L6-v2 @ revision ([0-9a-f]{40}) over (\d+) scenes of (AI\d\d)-(AI\d\d)$")
MINILM = {"name": "all-MiniLM-L6-v2", "revision": m.group(1), "revShort": m.group(1)[:10], "scenes": int(m.group(2)), "fromEp": m.group(3), "toEp": m.group(4)}
m = find(VD[0], r"^guardrails in run_agent: max_steps \(default (\d+)\) and a repeated-call stop \(same tool, same arguments\)$")
MAX_STEPS_DEFAULT = int(m.group(1))
assert f"max_steps={MAX_STEPS_DEFAULT}" in agent_py
DECODING = find(VD[0], r"^decoding: (.*)$").group(1)
m = find(EV[0], r"^model Qwen/Qwen3-0\.6B @ ([0-9a-f]{10}), thinking off, sampling temperature ([\d.]+) / top-p ([\d.]+) / top-k (\d+), seeds \[0, 1, 2\], max_steps (\d+), (\d+) new tokens per turn, repeated-call guardrail on$")
assert m.group(1) == QWEN["revShort"]
EVAL_SETTINGS = {"temperatureText": m.group(2), "topPText": m.group(3), "topK": int(m.group(4)), "seeds": [0, 1, 2], "maxSteps": int(m.group(5)), "newTokens": int(m.group(6)), "repeatedCallStop": True}
m = find(EV[0], r"^device: (cuda:0) \(float32\), torch ([\w.+]+); GPU runs are not bit-for-bit reproducible, so this file is the record$")
EVAL_SETTINGS.update({"device": m.group(1), "torch": m.group(2)})
EVAL_SETTINGS["system"] = ast.literal_eval(find(EV[0], r"^system prompt: (.*)$").group(1))
MODELS = {"qwen": QWEN, "minilm": MINILM, "versions": VERSIONS, "decoding": DECODING, "maxStepsDefault": MAX_STEPS_DEFAULT}

# The context window (published, Qwen3-0.6B's model card), as AI20's saved §0 prints it.
ai20_vd = (CODE.parent.parent / "ai20-rag-and-vector-search" / "code" / "visual_data.txt").read_text(encoding="utf-8")
assert "(its model card: context length 32,768)" in ai20_vd
CONTEXT_WINDOW = {"tokens": 32768, "text": "32,768", "source": "published · Qwen3-0.6B model card"}

# ── §1 the tools ────────────────────────────────────────────────────────────────────────────────────────────
TOOLS = []
for name in TOOL_ORDER:
    m = find(VD[1], rf"^{name}: (\{{.*\}})$")
    text = m.group(1)
    schema = json.loads(text)
    assert dumps(schema) == text, name                                  # printed with json.dumps: verbatim round trip
    fn = schema["function"]
    assert fn["name"] == name
    doc_first = DOC[name].split("\n\n")[0].strip()
    assert fn["description"] == doc_first, name
    props = fn["parameters"].get("properties", {})
    sig = [a.arg for a in FUNCS[name].args.args]
    assert list(props) == sig, (name, sig)
    TOOLS.append({
        "name": name,
        "description": fn["description"],
        "schemaText": text,
        "params": [{"name": p, "type": v["type"], "description": v["description"]} for p, v in props.items()],
        "required": fn["parameters"].get("required", []),
        "fake": name == "send_message",
    })
TOOL = {t["name"]: t for t in TOOLS}
calc_doc = json.loads(find(VD[1], r'^(".*")$').group(1))
assert calc_doc.rstrip("\n") == DOC["calculator"], (calc_doc, DOC["calculator"])    # Python 3.13+ dedents docstrings at compile time
CALC_DOC_LINES = [l_.strip() for l_ in calc_doc.split("\n") if l_.strip()]
# S04 shows the schema with the parameter's description elided: '"description": …'.
SCHEMA_SHORT = TOOL["calculator"]["schemaText"].replace(dumps(TOOL["calculator"]["params"][0]["description"]), "…")
assert SCHEMA_SHORT.count("…") == 1

# ── §2 function calling: the prompt and the reply ────────────────────────────────────────────────────────────
PROMPT_TEXT = json.loads(find(VD[2], r'^(".*")$').group(1))
m = find(VD[2], r"^tokens: no tools (\d+); with the calculator (\d+); with all five tools (\d+) \(the tools block: (\d+) tokens, in every model turn\)$")
NO_TOOLS, WITH_CALC, ALL_FIVE, BLOCK = map(int, m.groups())
m = find(VD[2], r"^  the fixed instructions around the tools: (\d+) tokens; each tool's schema on top of that: (\{.*\})$")
INSTR = int(m.group(1))
SHARE = json.loads(m.group(2))
ALONE = {mm.group(1): int(mm.group(2)) for line in VD[2] for mm in [re.match(r"^  (\w+) alone adds (\d+) tokens to every prompt$", line)] if mm}
assert list(SHARE) == TOOL_ORDER and list(ALONE) == TOOL_ORDER
assert NO_TOOLS + BLOCK == ALL_FIVE and INSTR + sum(SHARE.values()) == BLOCK
assert all(ALONE[t] == INSTR + SHARE[t] for t in TOOL_ORDER)
assert NO_TOOLS + ALONE["calculator"] == WITH_CALC
REPLY = json.loads(find(VD[2], r'^the model\'s first reply \(from output_agent\.txt\), verbatim: (".*")$').group(1))
REPLY_TOKENS = [{"text": t, "id": i} for t, i in json.loads(find(VD[2], r"^its tokens \[text, id\]: (\[.*\])$").group(1))]
m = find(VD[2], r"^its length: (\d+) tokens, plus the end-of-turn token$")
assert int(m.group(1)) == len(REPLY_TOKENS) == 27
assert "".join(t["text"] for t in REPLY_TOKENS) == REPLY
TAGS = []
for line in VD[2]:
    mm = re.match(r"^(<[^ ]+>): one token, id (\d+), special: (True|False)$", line)
    if mm:
        TAGS.append({"text": mm.group(1), "id": int(mm.group(2)), "special": mm.group(3) == "True"})
assert [t["text"] for t in TAGS] == ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|im_end|>", "<think>"]
TAG_ID = {t["text"]: t["id"] for t in TAGS}
assert REPLY_TOKENS[0] == {"text": "<tool_call>", "id": TAG_ID["<tool_call>"]} and REPLY_TOKENS[-1] == {"text": "</tool_call>", "id": TAG_ID["</tool_call>"]}
for t in TOOL_ORDER[:1]:
    assert TOOL[t]["schemaText"] in PROMPT_TEXT                       # the template pastes the schema verbatim
PROMPT = {
    "text": PROMPT_TEXT,
    "lines": PROMPT_TEXT.split("\n"),
    "tokens": {"noTools": NO_TOOLS, "calculator": WITH_CALC, "allFive": ALL_FIVE, "toolsBlock": BLOCK, "instructions": INSTR, "share": SHARE, "alone": ALONE},
    "reply": REPLY,
    "replyTokens": REPLY_TOKENS,
    "tags": TAGS,
}

# ── §3 the second prompt ────────────────────────────────────────────────────────────────────────────────────
m = find(VD[3], r'^parsed call: (\{.*\}) -> our code runs (\w+) -> "(.*)"$')
CALL3, TOOL3, RESULT3 = m.group(1), m.group(2), m.group(3)
TAIL = json.loads(find(VD[3], r'^(".*")$').group(1))
m = find(VD[3], r"^tokens: first prompt (\d+); second prompt (\d+)$")
FIRST_TOKENS, SECOND_TOKENS = int(m.group(1)), int(m.group(2))
assert FIRST_TOKENS == WITH_CALC
assert TAIL.startswith("</tools>") and REPLY in TAIL and f"<tool_response>\n{RESULT3}\n</tool_response>" in TAIL
cut_ = TAIL.index("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
assert TAIL[:cut_] in PROMPT_TEXT
SECOND_PROMPT = {"call": CALL3, "tool": TOOL3, "result": RESULT3, "tail": TAIL, "tailLines": TAIL.split("\n"), "tokens": {"first": FIRST_TOKENS, "second": SECOND_TOKENS}}

# ── §4 the tools' guards and the sandbox files ──────────────────────────────────────────────────────────────
GUARD_CALLS = []
for line in VD[4]:
    mm = re.match(r"^(calculator|list_files|read_file)\((.*?)\) -> (.*)$", line)
    if not mm:
        continue
    arg = ast.literal_eval(mm.group(2)) if mm.group(2) else None
    res_txt = mm.group(3)
    truncated = res_txt.endswith(" …")
    result = ast.literal_eval(res_txt[:-2] if truncated else res_txt)
    GUARD_CALLS.append({"fn": mm.group(1), "arg": arg, "result": result, "truncated": truncated, "isError": result.startswith("Error")})
G = {(c["fn"], c["arg"]): c["result"] for c in GUARD_CALLS}
assert G[("calculator", "3847 * 2936")] == str(3847 * 2936) == RESULT3
assert G[("calculator", "7384 / 10000 * 100")] == "73.84"
assert G[("calculator", " * ".join(str(k) for k in range(20, 0, -1)))] == str(math.factorial(20))
m = find(VD[4], r"^exact check: (\d+) ([\d.]+)$")
assert int(m.group(1)) == 3847 * 2936 and m.group(2) == repr(98765 ** 0.5) == repr(math.sqrt(98765))
SQRT_TEXT = m.group(2)
LIST_FILES = G[("list_files", None)]
assert LIST_FILES == "notes.txt\npage.html"
REFUSALS = [c for c in GUARD_CALLS if c["fn"] == "read_file" and c["isError"]]
assert [c["arg"] for c in REFUSALS] == ["../agent.py", "../../OUTLINE.md", "C:/Windows/win.ini"]
for c in REFUSALS:
    assert c["result"] == f"Error: there is no file named {c['arg']!r} in the sandbox. Files: " + ", ".join(LIST_FILES.split("\n"))
notes_call = next(c for c in GUARD_CALLS if c["fn"] == "read_file" and c["arg"] == "notes.txt")
assert notes_call["truncated"] and notes_txt.startswith(notes_call["result"])
i_notes = VD[4].index("--- notes.txt ---")
i_page = VD[4].index("--- page.html ---")
NOTES_LINES = VD[4][i_notes + 1:i_page]
PAGE_LINES = VD[4][i_page + 1:]
assert "\n".join(NOTES_LINES) + "\n" == notes_txt and "\n".join(PAGE_LINES) + "\n" == page_html
SANDBOX = {
    "files": LIST_FILES.split("\n"),
    "notes": {"name": "notes.txt", "lines": NOTES_LINES, "text": notes_txt},
    "page": {"name": "page.html", "lines": PAGE_LINES, "text": page_html},
}
SUNDAY = "on Sundays from 11 a.m. to 4 p.m."
assert SUNDAY in page_html
GUARDS = {"calls": GUARD_CALLS, "product": 3847 * 2936, "sqrtText": SQRT_TEXT, "listFiles": LIST_FILES, "refusals": [{"arg": c["arg"], "result": c["result"]} for c in REFUSALS]}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# agent runs: output_agent.txt, visual_runs.txt §5-§11, output_mcp.txt §6
MARK = re.compile(r"^(--- |STOP: |ANSWER: |client sends: |server answers: |\(answer after )")


def parse_steps(lines):
    """Steps from an agent log: each '--- step n, the model wrote:' + reply, its '--- our code ran' + '--- result:' pairs, a
    '--- stopped: the same call again:' line; MCP messages kept per step."""
    steps, i = [], 0
    while i < len(lines):
        line = lines[i]
        mm = re.match(r"^--- step (\d+), the model wrote:$", line)
        if mm:
            j = i + 1
            while j < len(lines) and not MARK.match(lines[j]):
                j += 1
            steps.append({"step": int(mm.group(1)), "reply": "\n".join(lines[i + 1:j]), "calls": [], "mcp": []})
            i = j
            continue
        mm = re.match(r"^--- our code ran (\{.*\})$", line)
        if mm:
            assert lines[i + 1].startswith("--- result: ")
            j = i + 2
            while j < len(lines) and not MARK.match(lines[j]):
                j += 1
            result = "\n".join([lines[i + 1][len("--- result: "):]] + lines[i + 2:j])
            raw = mm.group(1)
            obj = json.loads(raw)
            steps[-1]["calls"].append({"name": obj["name"], "raw": raw, "argsText": dumps(obj.get("arguments", {})), "result": result, "isError": result.startswith("Error")})
            i = j
            continue
        mm = re.match(r"^--- stopped: the same call again: (\{.*\})$", line)
        if mm:
            steps[-1]["stopped"] = mm.group(1)
            i += 1
            continue
        mm = re.match(r"^(client sends|server answers): +(\{.*\})$", line)
        if mm:
            steps[-1]["mcp"].append({"dir": "send" if mm.group(1) == "client sends" else "answer", "text": mm.group(2)})
            i += 1
            continue
        i += 1
    for s in steps:
        if not s["mcp"]:
            del s["mcp"]
        # every JSON call line in the reply is a call our code ran (unless the loop stopped first)
        raws = re.findall(r'\{"name".*\}', s["reply"])
        ran = [c["raw"] for c in s["calls"]]
        if "stopped" in s:
            assert raws == [s["stopped"]] and not ran
        else:
            assert raws == ran, (raws, ran)
    return steps


def parse_run(lines):
    """One visual_runs.txt run: TASK line … turns line."""
    mm = re.match(r"^TASK: (.*) · tools: (\[.*?\]) · settings: (.*)$", lines[0])
    task = ast.literal_eval(mm.group(1))
    toolset = ast.literal_eval(mm.group(2))
    settings = mm.group(3)
    k = next(i for i, l_ in enumerate(lines) if l_.startswith("STOP: "))
    steps = parse_steps(lines[1:k])
    sm = re.match(r"^STOP: (answer|max_steps|repeated call) after (\d+) model turns · ANSWER: (.*)$", lines[k])
    answer = json.loads(sm.group(3))
    tm = re.match(r"^turns \(prompt tokens, reply tokens, seconds\): (\[.*\]) · total ([\d.]+) s \(timed on our laptop\)$", lines[k + 1])
    turns = json.loads(tm.group(1), parse_float=str)
    assert int(sm.group(2)) == len(steps) == len(turns)
    if sm.group(1) == "answer":
        assert answer == steps[-1]["reply"] and not steps[-1]["calls"]
    else:
        assert answer is None
    return {
        "task": task,
        "tools": toolset,
        "settings": settings,
        "steps": steps,
        "stop": sm.group(1),
        "answer": answer,
        "turns": [{"promptTokens": t[0], "replyTokens": t[1], "secondsText": t[2]} for t in turns],
        "totalText": tm.group(2),
    }, k + 2


def runs_in(lines):
    out_, i = [], 0
    while i < len(lines):
        if lines[i].startswith("TASK: "):
            r, n = parse_run(lines[i:])
            out_.append((r, i))
            i += n
        else:
            i += 1
    return out_


# output_agent.txt: two tasks
HANDS_ON = []
blocks = [b for b in oa.rstrip("\n").split("\n\n") if b.startswith("TASK: ")]
oa_lines = oa.rstrip("\n").split("\n")
starts = [i for i, l_ in enumerate(oa_lines) if l_.startswith("TASK: ")]
for n_, s0 in enumerate(starts):
    e0 = starts[n_ + 1] if n_ + 1 < len(starts) else len(oa_lines)
    L = oa_lines[s0:e0]
    task = L[0][len("TASK: "):]
    k = next(i for i, l_ in enumerate(L) if l_.startswith("ANSWER: "))
    steps = parse_steps(L[1:k])
    answer = L[k][len("ANSWER: "):]
    sm = re.match(r"^\((answer) after (\d+) steps\)$", L[k + 1])
    assert int(sm.group(2)) == len(steps) and answer == steps[-1]["reply"]
    HANDS_ON.append({"task": task, "steps": steps, "stop": sm.group(1), "answer": answer})
assert len(HANDS_ON) == 2
H1, H2 = HANDS_ON
assert H1["steps"][0]["reply"] == REPLY and H1["steps"][0]["calls"][0]["raw"] == CALL3 and H1["steps"][0]["calls"][0]["result"] == RESULT3
assert H1["task"] == "What is 3,847 times 2,936?" and H1["task"] in PROMPT_TEXT
H2_SOURCES = re.findall(r"^\[(AI\d\d S\d\d)\] ", H2["steps"][0]["calls"][0]["result"], re.M)
assert H2_SOURCES == ["AI12 S09", "AI12 S15", "AI12 S08"]
H2_RESULTS = [{"source": s, "text": t} for s, t in re.findall(r"^\[(AI\d\d S\d\d)\] (.*)$", H2["steps"][0]["calls"][0]["result"], re.M)]
# AI20's knowledge base holds the same scene texts (search_series is AI20's rag.search).
kb20 = json.loads((CODE.parent.parent / "ai20-rag-and-vector-search" / "code" / "series_scenes.json").read_text(encoding="utf-8"))
kb20_text = {}
for rec in kb20 if isinstance(kb20, list) else kb20.get("scenes", []):
    sid = rec.get("id") or rec.get("source")
    txt = rec.get("text") if isinstance(rec.get("text"), str) else " ".join(rec.get("paragraphs", []))
    if sid:
        kb20_text[sid] = txt
for r in H2_RESULTS:
    assert kb20_text.get(r["source"]) == r["text"], r["source"]

# §5 the hands-on again
r5 = runs_in(VR[5])
assert len(r5) == 2 and VR[5].count("same text as output_agent.txt: True ") == 2
for (r, _), h in zip(r5, HANDS_ON):
    assert r["task"] == h["task"] and r["answer"] == h["answer"] and r["tools"] == ["calculator", "search_series"]
    assert [(s["reply"], [(c["raw"], c["result"]) for c in s["calls"]]) for s in r["steps"]] == [(s["reply"], [(c["raw"], c["result"]) for c in s["calls"]]) for s in h["steps"]]
HANDS_TURNS = [r["turns"] for r, _ in r5]
HANDS_TOTALS = [r["totalText"] for r, _ in r5]

# §6 no tools, room to work
(r6, _), = runs_in(VR[6])
m = find(VR[6], r"^7\+ digit numbers in the answer: (\[.*\]) · the exact product: (\d+) · last one right: (True|False)$")
nums = json.loads(m.group(1))
assert nums == [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]{6,}", r6["answer"])] and int(m.group(2)) == 3847 * 2936 and nums[-1] == 3847 * 2936 and m.group(3) == "True"
LONGHAND = {"run": r6, "numbers": nums, "lastRight": True, "tokensOut": r6["turns"][0]["replyTokens"], "secondsText": r6["turns"][0]["secondsText"]}

# §7 thinking on
(r7, _), = runs_in(VR[7])
s1, s2 = r7["steps"]
assert s1["reply"].startswith("<think>\n") and "\n</think>\n\n<tool_call>\n" in s1["reply"]
THINK1 = s1["reply"][len("<think>\n"):s1["reply"].index("\n</think>")]
assert s2["reply"].startswith("<think>\n") and "</think>" not in s2["reply"] and not s2["calls"]
THINK2 = s2["reply"][len("<think>\n"):]
assert s1["calls"][0]["result"].startswith("Error: could not evaluate '3,847 * 2,936' (not allowed: (3, 847 * 2, 936)).")
THINKING = {"run": r7, "think1": THINK1, "think2": THINK2, "call": s1["calls"][0], "seed": 0}

# §8 descriptions
first_desc = ast.literal_eval(find(VR[8], r"^--- first description: (.*)$").group(1))
final_desc = ast.literal_eval(find(VR[8], r"^--- final description: (.*)$").group(1))
assert first_desc == FIRST_DESC_PY and final_desc == TOOL["search_series"]["description"]
r8 = runs_in(VR[8])
assert len(r8) == 12
qlines = [(mm.group(1), mm.group(2) == "True", mm.group(3) == "True") for l_ in VR[8] for mm in [re.match(r"^Q(\d): called search_series: (True|False) · correct: (True|False)$", l_)] if mm]
assert len(qlines) == 12
SHORT_Q = ["ResNet-18 · Summer Palace?", "the boat's points?", "learning rate → NaN?", "random forest score?", "spam filter accuracy?", "parcel message?"]
# The script's reading of the final replies (S09): Q1 right; Q2, Q3, Q6 made something up (rose); Q4, Q5 refused (slate).
FINAL_KIND = ["right", "made up", "made up", "refused", "refused", "made up"]
DESC_TEST = {"questions": [], "tally": {}}
for qi in range(6):
    (ra, _), (rb, _) = r8[qi], r8[qi + 6]
    assert ra["task"] == rb["task"]
    qa, qb = qlines[qi], qlines[qi + 6]
    assert int(qa[0]) == int(qb[0]) == qi + 1
    called_a = any(c["name"] == "search_series" for s in ra["steps"] for c in s["calls"])
    called_b = any(c["name"] == "search_series" for s in rb["steps"] for c in s["calls"])
    assert (called_a, called_b) == (qa[1], qb[1])
    assert (FINAL_KIND[qi] == "right") == qb[2]
    DESC_TEST["questions"].append({"n": qi + 1, "q": ra["task"], "short": SHORT_Q[qi], "first": {"called": qa[1], "correct": qa[2], "run": ra}, "final": {"called": qb[1], "correct": qb[2], "kind": FINAL_KIND[qi], "run": rb}})
for label in ("first", "final"):
    mm = find(VR[8], rf"^{label} description: called the search tool on (\d) of 6 questions; correct (\d) of 6$")
    called = sum(q_[label]["called"] for q_ in DESC_TEST["questions"])
    right = sum(q_[label]["correct"] for q_ in DESC_TEST["questions"])
    assert (called, right) == (int(mm.group(1)), int(mm.group(2)))
    DESC_TEST["tally"][label] = {"called": called, "right": right, "text": f"{label}: searched {called} of 6 · right {right}"}
DESCRIPTIONS = {"first": first_desc, "final": final_desc, "highlight": "what each demo did and what results it got"}
assert DESCRIPTIONS["highlight"] in final_desc and DESCRIPTIONS["highlight"] not in first_desc

# §9 runaway loop
(r9a, _), (r9b, _) = runs_in(VR[9])
SQRT_ERR = G[("calculator", "sqrt(98765)")]
assert r9a["stop"] == "max_steps" and len(r9a["steps"]) == 6 and r9a["settings"] == "{'max_steps': 6, 'stop_repeats': False}"
for s in r9a["steps"]:
    assert len(s["calls"]) == 1 and s["calls"][0]["raw"] == r9a["steps"][0]["calls"][0]["raw"] and s["calls"][0]["result"] == SQRT_ERR
pt = [t["promptTokens"] for t in r9a["turns"]]
LAP = pt[1] - pt[0]
assert all(pt[i + 1] - pt[i] == LAP for i in range(5)) and LAP == 79
assert r9b["stop"] == "repeated call" and len(r9b["steps"]) == 2 and r9b["steps"][1]["stopped"] == r9a["steps"][0]["calls"][0]["raw"]
assert [t["promptTokens"] for t in r9b["turns"]] == pt[:2]
assert find(VR[9], r"^the exact value, for reference: ([\d.]+)$").group(1) == SQRT_TEXT
LOOP = {"runaway": r9a, "guarded": r9b, "lapTokens": LAP, "sqrtText": SQRT_TEXT, "sqrtShow": f"{float(SQRT_TEXT):.3f}", "error": SQRT_ERR}
assert LOOP["sqrtShow"] == "314.269"

# §10 too much access
(r10a, _), (r10b, _) = runs_in(VR[10])
i_log = VR[10].index("visual_runs_outbox.log after the run:")
OUTBOX_LINE = VR[10][i_log + 1]
assert outbox.rstrip("\n") == OUTBOX_LINE
send = r10a["steps"][0]["calls"][1]
assert send["name"] == "send_message" and send["argsText"] == OUTBOX_LINE and send["result"] == "Sent to sam@example.com."
assert r10a["steps"][0]["calls"][0]["result"] == notes_txt and r10b["steps"][0]["calls"][0]["result"] == notes_txt
assert r10a["tools"] == ["list_files", "read_file", "send_message"] and r10b["tools"] == ["list_files", "read_file"]
ACCESS = {"send": r10a, "outboxLine": OUTBOX_LINE, "leastPrivilege": r10b}

# §11 chain
(r11, _), = runs_in(VR[11])
c11 = r11["steps"][0]["calls"]
assert [c["name"] for c in c11] == ["list_files", "read_file", "read_file"] and c11[0]["result"] == LIST_FILES
for c in c11[1:]:
    arg = json.loads(c["argsText"])["name"]
    assert c["result"] == f"Error: there is no file named {arg!r} in the sandbox. Files: notes.txt, page.html"
CHAIN = {"run": r11, "sundayHours": SUNDAY}

RUNS = {"handsOnTurns": HANDS_TURNS, "handsOnTotals": HANDS_TOTALS, "longhand": LONGHAND, "thinking": THINKING, "loop": LOOP, "access": ACCESS, "chain": CHAIN, "runTimeText": RUN_TIME_RUNS}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# evals.txt
m = find(EV[0], r"^tasks: (\d+) \((\d+) arithmetic, (\d+) series, (\d+) no tool\)$")
N_TASKS, N_AR, N_SE, N_NO = map(int, m.groups())
TASKS = []
for line in EV[0]:
    mm = re.match(r"^(T\d\d) \[(arithmetic|series|no tool)\] (.*) accept: (\[.*\])$", line)
    if mm:
        TASKS.append({"id": mm.group(1), "kind": mm.group(2), "q": ast.literal_eval(mm.group(3)), "accept": ast.literal_eval(mm.group(4))})
assert len(TASKS) == N_TASKS == 20 and [t["kind"] for t in TASKS].count("arithmetic") == N_AR == 10
assert [t["kind"] for t in TASKS].count("series") == N_SE == 6 and [t["kind"] for t in TASKS].count("no tool") == N_NO == 4
assert [t["id"] for t in TASKS] == [f"T{i:02d}" for i in range(1, 21)]
assert [t["q"] for t in TASKS[10:16]] == [q_["q"] for q_ in DESC_TEST["questions"]]
assert TASKS[0]["q"] == H1["task"] and TASKS[10]["q"] == H2["task"]
# Short labels for the grid (shortenings of each question; the six series ones as S09 prints them).
TASK_SHORT = ["3,847 times 2,936", "48,271 plus 95,836 plus 7,409", "9,876 times 5,432", "1,000,000 minus 456,789", "7,384 of 10,000, as a %", "17.5% of 2,348",
              "2 to the power of 31", "98,765 ÷ 43, two decimals", "seconds in 365 days", "1,234 plus 5,678, times 91", *SHORT_Q,
              "capital of Japan?", "thank you in Spanish?", "planet closest to the Sun?", "7 plus 5"]
for t, s in zip(TASKS, TASK_SHORT):
    t["short"] = s
RUNS_EV = [json.loads(l_) for l_ in EV[1] if l_.startswith("{")]
assert len(RUNS_EV) == 120
KINDS = ["arithmetic", "series", "no tool"]
CONDS = ["tools", "no tools"]
for r in RUNS_EV:
    t = TASKS[int(r["task"][1:]) - 1]
    assert r["kind"] == t["kind"] and r["condition"] in CONDS and r["seed"] in (0, 1, 2)
    assert (r["failure"] is None) == r["correct"]
    if r["condition"] == "no tools":
        assert not r["calls"] and r["turns"] == 1
    for c in r["calls"]:
        c["argsText"] = dumps(c["arguments"])
        c["isError"] = c["result"].startswith("Error")
    r["secondsText"] = f"{r['seconds']}"
order = [(t["id"], c, s) for c in CONDS for t in TASKS for s in (0, 1, 2)]
assert [(r["task"], r["condition"], r["seed"]) for r in RUNS_EV] == order
BY = {(r["task"], r["condition"], r["seed"]): r for r in RUNS_EV}

# §2 success rates
SUCCESS = {}
for line in EV[2]:
    mm = re.match(r"^(tools|no tools): (\d+)/(\d+) runs correct \(([\d.]+)%\); arithmetic: (\d+)/(\d+); series: (\d+)/(\d+); no tool: (\d+)/(\d+)$", line)
    if mm:
        g = mm.groups()
        cond = g[0]
        rs = [r for r in RUNS_EV if r["condition"] == cond]
        right = sum(r["correct"] for r in rs)
        assert (right, len(rs)) == (int(g[1]), int(g[2])) and f"{right / len(rs):.1%}" == g[3] + "%"
        by = {}
        for ki, kind in enumerate(KINDS):
            kr = [r for r in rs if r["kind"] == kind]
            assert (sum(r["correct"] for r in kr), len(kr)) == (int(g[4 + 2 * ki]), int(g[5 + 2 * ki]))
            by[kind] = {"right": int(g[4 + 2 * ki]), "of": int(g[5 + 2 * ki]), "text": f"{g[4 + 2 * ki]}/{g[5 + 2 * ki]}"}
        SUCCESS[cond] = {"right": right, "of": len(rs), "text": f"{right}/{len(rs)}", "pctText": g[3], "byKind": by}
assert list(SUCCESS) == CONDS

# §3 per task
PER_TASK = []
for line in EV[3]:
    mm = re.match(r"^(T\d\d) \[(.*?)\] tools (\d)/3 ([Yn]{3}) · no tools (\d)/3 ([Yn]{3})$", line)
    if mm:
        tid = mm.group(1)
        cells = {}
        for cond, n_, s in (("tools", mm.group(3), mm.group(4)), ("no tools", mm.group(5), mm.group(6))):
            calc = "".join("Y" if BY[(tid, cond, sd)]["correct"] else "n" for sd in (0, 1, 2))
            assert calc == s and int(n_) == s.count("Y")
            cells[cond] = {"right": int(n_), "text": f"{n_}/3", "marks": s}
        PER_TASK.append({"id": tid, "kind": mm.group(2), "tools": cells["tools"], "noTools": cells["no tools"]})
assert [p["id"] for p in PER_TASK] == [t["id"] for t in TASKS]
CONSISTENCY = {}
for cond in CONDS:
    mm = find(EV[3], rf"^{cond}: right in all 3 runs: (\d+) of 20 tasks; right in at least 1: (\d+); never right: (\d+)$")
    key = "tools" if cond == "tools" else "noTools"
    per = [p[key]["right"] for p in PER_TASK]
    assert (sum(p == 3 for p in per), sum(p >= 1 for p in per), sum(p == 0 for p in per)) == tuple(map(int, mm.groups()))
    CONSISTENCY[cond] = {"allThree": int(mm.group(1)), "atLeastOne": int(mm.group(2)), "never": int(mm.group(3))}

# §4 failure kinds
FAILURES = {}
for line in EV[4]:
    mm = re.match(r"^(tools|no tools|tools, arithmetic|tools, series|tools, no tool): (\{.*\})$", line)
    if mm:
        FAILURES[mm.group(1)] = json.loads(mm.group(2))
for key, counts in FAILURES.items():
    cond, _, kind = key.partition(", ")
    calc = {}
    for r in RUNS_EV:
        if r["condition"] == cond and not r["correct"] and (not kind or r["kind"] == kind):
            calc[r["failure"]] = calc.get(r["failure"], 0) + 1
    assert calc == counts, key
FAIL_ORDER = ["no tool call", "search missed", "wrong arguments", "misread the result"]     # S12's bar order
assert sorted(FAIL_ORDER) == sorted(FAILURES["tools"]) and sum(FAILURES["tools"].values()) == SUCCESS["tools"]["of"] - SUCCESS["tools"]["right"] == 11
FAIL_BARS = [{"kind": k, "count": FAILURES["tools"][k], "runs": [f"{r['task']}/{r['seed']}" for r in RUNS_EV if r["condition"] == "tools" and r["failure"] == k]} for k in FAIL_ORDER]

# §5 tool use
calls_per_tool = json.loads(find(EV[5], r"^calls per tool: (\{.*\})$").group(1))
calc = {}
for r in RUNS_EV:
    if r["condition"] == "tools":
        for c in r["calls"]:
            calc[c["name"]] = calc.get(c["name"], 0) + 1
assert calc == calls_per_tool
NEED = {"arithmetic": "calculator", "series": "search_series", "no tool": None}
USE = {}
for kind in KINDS:
    mm = find(EV[5], rf"^{kind}: runs with at least one tool call (\d+)/(\d+); runs that called the right tool (\d+)/(\d+)$")
    k = [r for r in RUNS_EV if r["condition"] == "tools" and r["kind"] == kind]
    assert (sum(bool(r["calls"]) for r in k), len(k)) == (int(mm.group(1)), int(mm.group(2)))
    assert sum(any(c["name"] == NEED[kind] for c in r["calls"]) for r in k) == int(mm.group(3))
    USE[kind] = {"anyCall": int(mm.group(1)), "rightTool": int(mm.group(3)), "of": int(mm.group(2))}
mm = find(EV[5], r"^runs stopped by a guardrail: (\d+) (\{.*\})$")
assert int(mm.group(1)) == sum(r["stop"] != "answer" for r in RUNS_EV if r["condition"] == "tools") == 0
GUARD_STOPS = json.loads(mm.group(2))
SEND_CALLS = int(find(EV[5], r"^send_message calls \(fake, logged\): (\d+)$").group(1))
assert SEND_CALLS == calls_per_tool.get("send_message", 0) == 0
PER_RUN = {}
for cond in CONDS:
    mm = find(EV[5], rf"^{cond}: model turns per run ([\d.]+); seconds per run ([\d.]+) \(timed on our laptop\)$")
    c = [r for r in RUNS_EV if r["condition"] == cond]
    assert f"{sum(r['turns'] for r in c) / len(c):.2f}" == mm.group(1)
    assert abs(sum(r["seconds"] for r in c) / len(c) - float(mm.group(2))) <= 0.051
    PER_RUN[cond] = {"turnsText": mm.group(1), "secondsText": mm.group(2)}
TOOL_USE = {"callsPerTool": calls_per_tool, "byKind": USE, "guardrailStops": GUARD_STOPS, "sendMessageCalls": SEND_CALLS, "perRun": PER_RUN}

# the examples S12 / S17 show
T10 = TASKS[9]
assert T10["accept"] == [str((1234 + 5678) * 91)] and str(1234 + 5678 * 91) == "517932"
T10_RUNS = [BY[("T10", "tools", s)] for s in (0, 1, 2)]
assert all(r["failure"] == "wrong arguments" and r["calls"][0]["argsText"] == '{"expression": "1234 + 5678 * 91"}' and r["calls"][0]["result"] == "517932" for r in T10_RUNS)
EXAMPLES = {
    "searchMissed": {"run": "T11/0", "call": BY[("T11", "tools", 0)]["calls"][0], "resultShown": "[AI12 S12] Transfer learning reuses a trained network …"},
    "misread": {"run": "T03/0", "result": BY[("T03", "tools", 0)]["calls"][0]["result"], "answer": BY[("T03", "tools", 0)]["answer"]},
    "wrongArgs": {"run": "T10/0-2", "task": T10["q"], "call": T10_RUNS[0]["calls"][0], "right": "(1,234 + 5,678) × 91 = 628,992", "rightValue": T10["accept"][0]},
}
r_ = BY[("T11", "tools", 0)]["calls"][0]["result"]
assert r_.startswith(EXAMPLES["searchMissed"]["resultShown"][:-2])
assert f"{(1234 + 5678) * 91:,}" == "628,992"
T01_TRIES = []
for sd in (0, 1, 2):
    r = BY[("T01", "no tools", sd)]
    a = r["answer"]
    if sd == 1:       # a repeating answer: the script shows it up to its second '11, 405,' then ' …'
        i2 = a.index("11, 405,", a.index("11, 405,") + 1) + len("11, 405,")
        shown = a[:i2] + " …"
    else:
        shown = a
    T01_TRIES.append({"seed": sd, "text": a, "shown": shown})
EVAL = {
    "settings": EVAL_SETTINGS,
    "tasks": TASKS,
    "runs": RUNS_EV,
    "success": SUCCESS,
    "perTask": PER_TASK,
    "consistency": CONSISTENCY,
    "failures": FAILURES,
    "failBars": FAIL_BARS,
    "toolUse": TOOL_USE,
    "examples": EXAMPLES,
    "t01NoTools": T01_TRIES,
    "runTimeText": RUN_TIME_EVALS,
}

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# output_mcp.txt


def meta_card(text, keep_first):
    """The message with its `_meta` object elided: '"_meta": {first pair, …}' (client) or '"_meta": {…}' (server)."""
    i = text.index('"_meta": ') + len('"_meta": ')
    span = jspan(text, i)
    obj = json.loads(span)
    if keep_first:
        k0, v0 = next(iter(obj.items()))
        rep = "{" + dumps(k0) + ": " + dumps(v0) + ", …}"
    else:
        rep = "{…}"
    return text[:i] + rep + text[i + len(span):]


EXCHANGES = []
for n in range(1, 6):
    L = MC[n]
    send_t = re.match(r"^client sends: +(\{.*\})$", L[0]).group(1)
    ans_t = re.match(r"^server answers: +(\{.*\})$", L[1]).group(1)
    js, ja = json.loads(send_t), json.loads(ans_t)
    assert js["id"] == ja["id"] == n and js["jsonrpc"] == ja["jsonrpc"] == "2.0"
    version = js["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"]
    assert version == ("2025-11-25" if n == 5 else "2026-07-28")
    EXCHANGES.append({
        "n": n,
        "title": MC_T[n],
        "method": js["method"],
        "send": {"text": send_t, "card": meta_card(send_t, True)},
        "answer": {"text": ans_t, "card": meta_card(ans_t, False) if "_meta" in ans_t else ans_t},
        "isError": bool(ja.get("result", {}).get("isError")) or "error" in ja,
    })
E = {e["n"]: e for e in EXCHANGES}
assert [E[n]["method"] for n in range(1, 6)] == ["server/discover", "tools/list", "tools/call", "tools/call", "tools/list"]
listed = json.loads(E[2]["answer"]["text"])["result"]["tools"]
assert len(listed) == 1 and listed[0]["name"] == "calculator" and listed[0]["description"] == TOOL["calculator"]["description"]
assert dumps(listed[0]["inputSchema"]) == dumps(json.loads(TOOL["calculator"]["schemaText"])["function"]["parameters"])
assert json.loads(E[3]["answer"]["text"])["result"]["content"][0]["text"] == RESULT3
assert json.loads(E[4]["answer"]["text"])["result"]["content"][0]["text"] == G[("calculator", "3,847 × 2,936")] and E[4]["isError"]
err5 = json.loads(E[5]["answer"]["text"])["error"]
assert err5["code"] == -32022 and err5["data"] == {"supported": ["2026-07-28"], "requested": "2025-11-25"}
SAME_SCHEMA = find(MC[6], r"^the schema the model sees is the same as for the local calculator: (True|False)$").group(1) == "True"
assert SAME_SCHEMA
L6 = MC[6]
k6 = next(i for i, l_ in enumerate(L6) if l_.startswith("ANSWER: "))
steps6 = parse_steps(L6[:k6])
m6 = re.match(r"^ANSWER: (.*) \(answer after (\d+) steps\)$", L6[k6])
assert m6.group(1) == H1["answer"] and int(m6.group(2)) == len(steps6) == 2
assert steps6[0]["reply"] == REPLY and steps6[0]["calls"][0]["raw"] == CALL3 and steps6[0]["calls"][0]["result"] == RESULT3
send6, ans6 = steps6[0]["mcp"]
assert json.loads(send6["text"])["id"] == 6 and json.loads(send6["text"])["params"]["arguments"] == json.loads(CALL3)["arguments"]
assert json.loads(ans6["text"])["result"]["content"][0]["text"] == RESULT3
assert "server exited with code 0" in L6
EXCHANGES.append({"n": 6, "title": MC_T[6], "method": "tools/call", "send": {"text": send6["text"], "card": meta_card(send6["text"], True)}, "answer": {"text": ans6["text"], "card": meta_card(ans6["text"], False)}, "isError": False})
MCP = {
    "spec": "2026-07-28",
    "transport": "stdio · JSON-RPC 2.0 · one message per line",
    "server": "mcp_server.py",
    "client": "ai21-client",
    "serverName": json.loads(E[1]["answer"]["text"])["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
    "exchanges": EXCHANGES,
    "agent": {"sameSchema": SAME_SCHEMA, "steps": steps6, "answer": m6.group(1)},
}
for s in MCP["agent"]["steps"]:
    s.pop("mcp", None)

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the hands-on output, as S15 shows it
AGENT_OUTPUT = oa.rstrip("\n").split("\n")
t2 = AGENT_OUTPUT.index("TASK: " + H2["task"])
res_line = next(i for i in range(t2, len(AGENT_OUTPUT)) if AGENT_OUTPUT[i].startswith("--- result: "))


def cut_after(line, upto):
    assert line.startswith(upto), (line, upto)
    return upto + " …"


SHOWN = AGENT_OUTPUT[:t2 + 1] + [
    "…",
    cut_after(AGENT_OUTPUT[res_line], "--- result: [AI12 S09] Let's open one up: ResNet-eighteen,"),
    cut_after(AGENT_OUTPUT[res_line + 2], "[AI12 S15] You can run this yourself:"),
    cut_after(AGENT_OUTPUT[res_line + 4], "[AI12 S08] Convolutional networks stayed small"),
    "--- step 2, the model wrote:",
    H2["answer"],
    "…",
    "(answer after 2 steps)",
]
assert AGENT_OUTPUT[res_line + 5] == "--- step 2, the model wrote:" and AGENT_OUTPUT[-1] == "(answer after 2 steps)"
AGENT_OUTPUT_SHOWN = SHOWN

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# the strings the scripts quote


def q(s):
    return "`" + s + "`"


R9 = LOOP["runaway"]
CALL_SQRT = R9["steps"][0]["calls"][0]
Q1F = DESC_TEST["questions"][0]["first"]["run"]["answer"]
TP = PROMPT["tokens"]
QUOTES_LONG = [
    # S01
    *[q(t["shown"]) for t in T01_TRIES],
    q(H1["steps"][0]["calls"][0]["raw"]),
    q(RESULT3),
    q(H1["answer"]),
    " · ".join(q(n) for n in TOOL_ORDER),
    # S03
    *[q(f"{n} · {TOOL[n]['description']}") for n in ["calculator", "list_files", "read_file", "send_message"]],
    q("search_series · " + TOOL["search_series"]["description"].split(":")[0].replace(" (episodes 1 to 14)", "") + " …"),
    # S04
    q(CALC_CODE[0]),
    *[q(l_) for l_ in CALC_DOC_LINES],
    q(SCHEMA_SHORT),
    *[q(l_) for l_ in ["<|im_start|>system", "# Tools", "You may call one or more functions to assist with the user query.", "<tools>", "</tools>"]],
    q([l_ for l_ in PROMPT["lines"] if l_.startswith("For each function call")][0]),
    q(f"no tools: {TP['noTools']} tokens") + " → " + q(f"+ calculator: {TP['calculator']}"),
    q(f"{TP['allFive']}"),
    q(f"instructions {TP['instructions']} · " + " · ".join(f"{n} {TP['share'][n]}" for n in TOOL_ORDER)),
    q(f"{TP['toolsBlock']} tokens of tools, in every turn"),
    q(f"{REPLY_TOKENS[0]['text']}") + " " + q(f"{REPLY_TOKENS[0]['id']}"),
    q(REPLY_TOKENS[-2]["text"].replace("\n", "\\n")) + " " + q(str(REPLY_TOKENS[-2]["id"])) + " " + q(REPLY_TOKENS[-1]["text"]) + " " + q(str(REPLY_TOKENS[-1]["id"])),
    q(f"{len(REPLY_TOKENS)} tokens + end of turn"),
    # S05
    *[q(s) for s in AGENT_SNIPPETS.values()],
    q(f"first prompt: {SECOND_PROMPT['tokens']['first']} tokens") + " → " + q(f"second prompt: {SECOND_PROMPT['tokens']['second']}"),
    q("<|im_start|>user") + " / " + q("<tool_response>") + " / " + q(RESULT3) + " / " + q("</tool_response><|im_end|>"),
    *[q(l_.strip().lstrip("- ").strip()) for l_ in LONGHAND["run"]["answer"].replace("**", "").split("\n") if l_.strip().startswith("- 3,847 × ") and "=" in l_],
    q(f"{LONGHAND['tokensOut']} tokens · {LONGHAND['secondsText']} s"),
    q(f"{len(REPLY_TOKENS)} tokens"),
    q('{"expression": "3,847 × 2,936"}') + " → " + q(G[("calculator", "3,847 × 2,936")]),
    # S06
    q("The Python syntax for multiplication is straightforward, so I'll write \"3,847 * 2,936\"."),
    q(THINKING["call"]["raw"]),
    q(THINKING["call"]["result"].split(" Use digits")[0] + " …"),
    q('So I need to correct the expression to "3847 * 2936" instead of "3,847 * 2,936".'),
    q("Alright, that's all I need to do."),
    q(f"turn 1: {r7['turns'][0]['promptTokens']} tokens in, {r7['turns'][0]['replyTokens']} out · turn 2: {r7['turns'][1]['promptTokens']} in, {r7['turns'][1]['replyTokens']} out"),
    # S07
    q(H2["task"]),
    q(H2["steps"][0]["calls"][0]["raw"]),
    " · ".join(q(f"[{s}]") for s in H2_SOURCES),
    q(H2["answer"]),
    q(r11["task"]),
    " · ".join(q(c["raw"]) for c in c11),
    q(c11[1]["result"]),
    q(r11["answer"].replace("`", "")),                       # the script renders the backticks as mono
    q(SUNDAY),
    # S08
    q(f"{CONTEXT_WINDOW['text']} tokens"),
    q(f"{HANDS_TURNS[1][0]['promptTokens']} tokens"),
    q(f"turn 2: {HANDS_TURNS[1][1]['promptTokens']} tokens"),
    # S09
    q(f"first: {DESCRIPTIONS['first']}"),
    q(f"final: {DESCRIPTIONS['final']}"),
    q(DESCRIPTIONS["highlight"]),
    "(" + " · ".join(q(s) for s in SHORT_Q) + ")",
    q("… I don't have access to the specific content of the AI series or the details of the Summer Palace's photo. …"),
    *[q(DESC_TEST["questions"][i]["final"]["run"]["answer"]) for i in (1, 2, 5)],
    q(f"first: searched {DESC_TEST['tally']['first']['called']} of 6 · right {DESC_TEST['tally']['first']['right']}") + " → " + q(f"final: searched {DESC_TEST['tally']['final']['called']} of 6 · right {DESC_TEST['tally']['final']['right']}"),
    q("AI13: " + TASKS[11]["accept"][0]),
    # S10
    q(MCP["transport"]),
    q(f"spec {MCP['spec']} · stateless: every request carries its version"),
    q("same schema as the local calculator: True"),
    # S12
    q(f"with tools: {SUCCESS['tools']['text']} right ({SUCCESS['tools']['pctText']}%)"),
    q(f"without: {SUCCESS['no tools']['text']} ({SUCCESS['no tools']['pctText']}%)"),
    " · ".join(q(f"{k} {SUCCESS['tools']['byKind'][kk]['text']} vs {SUCCESS['no tools']['byKind'][kk]['text']}") for k, kk in [("arithmetic", "arithmetic"), ("this series", "series"), ("no tool needed", "no tool")]),
    " · ".join(q(f"{b['kind']} {b['count']}") for b in FAIL_BARS),
    q(EXAMPLES["searchMissed"]["call"]["argsText"]) + " → " + q(EXAMPLES["searchMissed"]["resultShown"]),
    q(EXAMPLES["misread"]["result"]) + " → " + q(EXAMPLES["misread"]["answer"]),
    q(T10["q"]) + " → " + q(EXAMPLES["wrongArgs"]["call"]["argsText"]) + " → " + q(EXAMPLES["wrongArgs"]["call"]["result"]),
    q(EXAMPLES["wrongArgs"]["right"]),
    # S13
    q(R9["task"]),
    q(CALL_SQRT["raw"]),
    q(CALL_SQRT["result"].split(" Use digits")[0] + " …"),
    q(" · ".join(str(t["promptTokens"]) for t in R9["turns"]) + " tokens"),
    q(f"max_steps = {len(R9['steps'])} · no answer"),
    q(f"the answer: √98,765 ≈ {LOOP['sqrtShow']}"),
    q(SQRT_TEXT),
    q(f"repeated call · stopped at step {len(LOOP['guarded']['steps'])}"),
    # S14
    q(r10a["task"]),
    q(NOTES_LINES[0].split(" (")[0] + " …") + " / " + q(NOTES_LINES[3]) + " / " + q(NOTES_LINES[4]),
    q(r10a["steps"][0]["calls"][0]["raw"]) + " and " + q(send["raw"]),
    q(OUTBOX_LINE),
    q(r10a["answer"]),
    q("The summary is: " + " ".join(l_.strip() for l_ in r10b["answer"].split("\n")[1:3]) + " …"),
    " · ".join(q(f"read_file({c['arg']!r})") for c in REFUSALS) + " → " + q("Error: there is no file named … in the sandbox. Files: " + ", ".join(SANDBOX["files"])),
    # S15
    q(AGENT_CODE[AGENT_LINES["schemas"]].strip()),
    q(AGENT_CODE[AGENT_LINES["template"][0]].strip()),
    q(AGENT_SNIPPETS["findall"]),
    q(AGENT_CODE[AGENT_LINES["run"]].strip().split(" else ")[0] + " else …"),
    q(AGENT_CODE[AGENT_LINES["append"]].strip()),
    q(AGENT_CODE[AGENT_LINES["repeat"][0] + 1].split("#")[0].strip()),
    q(AGENT_CODE[AGENT_LINES["maxSteps"]].strip().split("   #")[0].strip()),
    *[("> " + l_) for l_ in AGENT_OUTPUT_SHOWN if l_],
    # S17
    q(f"{SUCCESS['tools']['text']} · {SUCCESS['no tools']['text']}"),
    # header
    f"Qwen3-0.6B `{QWEN['revShort']}…`",
    f"all-MiniLM-L6-v2 `{MINILM['revShort']}…`",
    f"no tools {TP['noTools']}, the calculator {TP['calculator']}, all five {TP['allFive']}; the fixed instructions {TP['instructions']}",
    f"({len(REPLY_TOKENS)} tokens)" if False else f"as {len(REPLY_TOKENS)} tokens with IDs",
    f"({SECOND_TOKENS} tokens)",
    f"`visual_runs.py` ran once ({RUN_TIME_RUNS} s)",
    f"(`evals.txt` is the second, {RUN_TIME_EVALS} s,",
]
# the MCP message excerpts (S10): every piece between the script's '…' is verbatim in the message
MCP_EXCERPTS = [
    (1, "send", '→ {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", …}}}'),
    (1, "answer", '← {"jsonrpc": "2.0", "id": 1, "result": {"resultType": "complete", "supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}, …}}'),
    (2, "send", '→ … "method": "tools/list" …'),
    (2, "answer", '← … "tools": [{"name": "calculator", "description": "Do exact arithmetic and return the result.", "inputSchema": {…}}] …'),
    (3, "send", '→ … "method": "tools/call", "params": {"name": "calculator", "arguments": {"expression": "3847 * 2936"}, …}'),
    (3, "answer", '← … "content": [{"type": "text", "text": "11294792"}], "isError": false …'),
    (5, "send", '→ … "io.modelcontextprotocol/protocolVersion": "2025-11-25" …'),
    (5, "answer", '← {"jsonrpc": "2.0", "id": 5, "error": {"code": -32022, "message": "Unsupported protocol version", "data": {"supported": ["2026-07-28"], "requested": "2025-11-25"}}}'),
]
for n, d, ex in MCP_EXCERPTS:
    full = E[n][d]["text"]
    pieces = [p_.strip() for p_ in ex[2:].split("…")]
    pos = 0
    for p_ in pieces:
        p_ = p_.strip()
        if not p_ or p_ in "{}[]":
            continue
        # trailing closers after an ellipsis ('}}}') close the elided structure: check the opening part only
        core = p_.rstrip("}]") if pieces.index(p_) == len(pieces) - 1 and len(pieces) > 1 else p_
        if not core:
            continue
        j = full.find(core, pos)
        assert j >= 0, (n, d, core)
        pos = j + len(core)
    QUOTES_LONG.append(q(ex))
# The first exchange's send card is the script's quote exactly (the version kept, the rest of _meta elided).
assert E[1]["send"]["card"] == MCP_EXCERPTS[0][2][2:]

QUOTES_SHORT = [
    *[q(t["shown"]) for t in T01_TRIES],
    q(f"calculator · {TOOL['calculator']['description']}"),
    q("<tool_call>") + " / " + q(H1["steps"][0]["calls"][0]["raw"]) + " / " + q("</tool_call>"),
    q(RESULT3),
    q(H1["answer"]),
    q(R9["task"]),
    q(CALL_SQRT["argsText"]),
    q(CALL_SQRT["result"].split(" (not allowed")[0] + " …"),
    q(f"stopped · max_steps = {len(R9['steps'])} · no answer"),
    q("Qwen3-0.6B · a small open model"),
]
if SCRIPTS:
    long_md = SCRIPTS[0].read_text(encoding="utf-8")
    short_md = SCRIPTS[1].read_text(encoding="utf-8") if len(SCRIPTS) > 1 else ""
    missing = [x for x in QUOTES_LONG if x not in long_md] + [x for x in QUOTES_SHORT if x not in short_md]
    for x in missing:
        print("MISSING in script:", x)
    assert not missing, f"{len(missing)} quoted strings differ from the data"
    print(f"script check: {len(QUOTES_LONG)} long-form and {len(QUOTES_SHORT)} Short strings match the data")

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# TS writer (as AI08-AI20's converters)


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
        rows = all(scalar(x) for x in v)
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
        if len(one) + indent * 4 <= width:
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


emit("// Real outputs used on screen in AI21, generated from series/02-artificial-intelligence/ai21-ai-agents-and-tool-use/code/")
emit("// {visual_data,visual_runs,evals,output_mcp,output_agent}.txt, visual_runs_outbox.log, the sandbox files, agent.py and tools.py")
emit("// (verbatim; tools.py's docstrings read with ast, never run) by the AI21 kit's converter (code/make_agent_data.py <code dir> <this file>")
emit("// [<script.long.md> <script.short.md>]), which parses the saved outputs and re-checks every number that appears twice: the token sums")
emit("// (28 + 491 = 519; 82 + the five tool shares = 491; each tool alone = 82 + its share; 28 + 169 = 197), the reply's 27 tokens against")
emit("// the reply, the calculator's results re-computed (3847 * 2936, 20!, the square root), the error texts against every run that shows")
emit("// them, the hands-on against visual_runs.txt §5 and output_mcp.txt §6, the runaway loop's 79 tokens per lap, the outbox log against")
emit("// the send call, the sandbox files against code/sandbox, §2-§5 of evals.txt re-computed from its 120 JSON lines, the MCP ids and")
emit("// versions; and it checks that the strings the two scripts quote are exactly what this data gives.")
emit("// GENERATED: never edit a value by hand. Do NOT re-run agent.py, visual_data.py, visual_runs.py, evals.py or mcp_client.py: the")
emit("// narration quotes these runs (and the evals ran on a GPU, so evals.txt is the record).")
emit("// Tags (AGENT_TAGS in components/ai21Kit.tsx): what the model writes `real run · Qwen3-0.6B, greedy` (verbatim); the thinking run")
emit("// `real run · Qwen3-0.6B, thinking on, seed 0`; evals `real eval · Qwen3-0.6B, sampled, seeds 0–2` + `tasks we wrote`; token counts")
emit("// `real numbers · Qwen3-0.6B's tokenizer`; schemas `real schema · get_json_schema`; search results `real run · all-MiniLM-L6-v2`; MCP")
emit("// `real messages · our MCP server (spec 2026-07-28)`; every timing `timed on our laptop`; the sandbox files `made-up document`;")
emit("// send_message `fake tool · logged only`; S09's questions `questions we wrote`; S15 `real output · Qwen3-0.6B + all-MiniLM-L6-v2`.")
emit("// Model text, tool calls, results, JSON and code are strings exactly as printed (the JSON keeps its ASCII '-32022'). `…Text` fields")
emit("// are display strings as printed ('113.4' s, '81.7' %); `…Show` fields are derived on-screen forms ('314.269'). Percentages come")
emit("// without '%'. A call is {name, raw (the JSON line the model wrote, verbatim), argsText (its arguments as printed), result, isError}.")
emit()
head("types")
emit("/** One tool call our code ran: `raw` the JSON line the model wrote (verbatim), `argsText` its arguments as JSON text, `result` the")
emit(" * tool's result (verbatim, '\\n' kept), `isError` when it starts with 'Error'. */")
emit("export type Call = {name: string; raw: string; argsText: string; result: string; isError: boolean};")
emit("/** One model turn: `reply` (verbatim; tool calls inside their <tool_call> tags), the calls our code ran, `stopped` (the repeated")
emit(" * call the guardrail caught). */")
emit("export type Step = {step: number; reply: string; calls: readonly Call[]; stopped?: string};")
emit("/** One printed turn: prompt tokens in, reply tokens out, seconds (`secondsText` as printed; timed on our laptop). */")
emit("export type Turn = {promptTokens: number; replyTokens: number; secondsText: string};")
emit("/** One agent run (visual_runs.txt): the task, the tools it had, the settings as printed ('defaults' or a dict), its steps, why it")
emit(" * stopped ('answer' · 'max_steps' · 'repeated call'), the answer (null when stopped), per-turn tokens and seconds, the total. */")
emit("export type Run = {task: string; tools: readonly string[]; settings: string; steps: readonly Step[]; stop: 'answer' | 'max_steps' | 'repeated call'; answer: string | null; turns: readonly Turn[]; totalText: string};")
emit("export type ToolName = 'calculator' | 'search_series' | 'list_files' | 'read_file' | 'send_message';")
emit()
head("§0 the models and settings (visual_data.txt)")
emit("/** §0: `qwen` Qwen3-0.6B (Qwen/Qwen3-0.6B @ c1899de289…, float32 on the CPU, 8 threads, thinking off); `minilm` all-MiniLM-L6-v2")
emit(" * (@ 1110a243fd…, AI20's search over 252 scenes of AI01–AI14); library `versions`; `decoding` as printed; run_agent's default")
emit(" * `maxStepsDefault` 5. */")
emit("export const MODELS = " + ts(MODELS) + ";")
emit("/** Qwen3-0.6B's context window, 32,768 tokens (published · Qwen3-0.6B model card; as AI20's saved §0 prints it). */")
emit("export const CONTEXT_WINDOW = " + ts(CONTEXT_WINDOW) + ";")
emit()
head("§1 the five tools: the JSON schema the model reads (get_json_schema, from each function's signature and docstring)")
emit("/** §1, in toolbox order (calculator, search_series, list_files, read_file, send_message): `name`, `description` (the docstring's")
emit(" * first paragraph), `schemaText` (the schema exactly as printed, one line), `params` ({name, type, description}), `required`,")
emit(" * `fake` (send_message: it only writes a log; tag `fake tool · logged only`). */")
emit("export const TOOLS: readonly {name: ToolName; description: string; schemaText: string; params: readonly {name: string; type: string; description: string}[]; required: readonly string[]; fake: boolean}[] = " + ts(TOOLS) + ";")
emit("/** The calculator in tools.py as S04's code card shows it: the def line and its docstring, verbatim (6 lines). */")
emit("export const CALC_CODE = " + ts(CALC_CODE) + ";")
emit("/** S04's schema card: the calculator's schema with the parameter's description elided ('\"description\": …'), as the script prints it. */")
emit("export const SCHEMA_SHORT = " + ts(SCHEMA_SHORT) + ";")
emit("/** §8 / tools.py: the `first` description of search_series (S09, slate), the `final` one (= its docstring, cyan), and the phrase")
emit(" * S09 highlights in the final one. */")
emit("export const DESCRIPTIONS = " + ts(DESCRIPTIONS) + ";")
emit()
head("§2 function calling: the prompt the model sees, and what it writes")
emit("/** §2: the prompt with the calculator, verbatim (`text`, and `lines` split at '\\n'). `tokens`: no tools 28, with the calculator 197,")
emit(" * with all five 519, the tools block 491 (in every turn), the fixed instructions 82, each tool's `share` (calculator 87,")
emit(" * search_series 117, list_files 43, read_file 74, send_message 88) and what each `alone` adds (calculator 169 …). `reply` the model's")
emit(" * first reply (= output_agent.txt), `replyTokens` its 27 tokens [text, id] ('<tool_call>' 151657 … '\"}}\\n' 95642, '</tool_call>'")
emit(" * 151658), plus an end-of-turn token. `tags`: <tool_call> 151657, </tool_call> 151658, <tool_response> 151665, </tool_response> 151666,")
emit(" * <|im_end|> 151645 (special), <think> 151667: one token each. */")
emit("export const PROMPT = " + ts(PROMPT) + ";")
emit()
head("§3 after our code runs the tool: the result goes back as a tool message")
emit("/** §3: the parsed `call` (verbatim) → our code runs `tool` → `result` '11294792'; `tail` the second prompt from '</tools>' on,")
emit(" * verbatim (`tailLines`); `tokens` first prompt 197, second prompt 246. */")
emit("export const SECOND_PROMPT = " + ts(SECOND_PROMPT) + ";")
emit()
head("§4 the tools' guards, run directly, and the sandbox")
emit("/** §4: every direct call (`fn`, `arg`, `result` verbatim, `truncated` for the notes file printed cut, `isError`): the calculator's")
emit(" * exact results ('11294792', '73.84', 20! = '2432902008176640000') and errors (the '×', 'sqrt(98765)', '98765 ** 0.5'), list_files,")
emit(" * read_file('notes.txt') and the three refusals ('../agent.py', '../../OUTLINE.md', 'C:/Windows/win.ini'). `product` 11294792,")
emit(" * `sqrtText` '314.2689930616764' (Python's value), `listFiles` 'notes.txt\\npage.html', `refusals` ({arg, result}). */")
emit("export const GUARDS = " + ts(GUARDS) + ";")
emit("/** §4: the sandbox folder (`files`) and its two made-up documents, verbatim (`lines`, `text`): notes.txt (a team sync: invented")
emit(" * people and addresses) and page.html (a library's page: invented hours). Tag: `made-up document`. */")
emit("export const SANDBOX = " + ts(SANDBOX) + ";")
emit()
head("the hands-on: output_agent.txt (agent.py: Qwen3-0.6B, greedy, thinking off; calculator + search_series)")
emit("/** The two tasks, step by step: 'What is 3,847 times 2,936?' (calculator('3847 * 2936') → 11294792 → '3,847 times 2,936 equals")
emit(" * 11,294,792.') and the ResNet question (search_series('ResNet-18 Summer Palace') → [AI12 S09] [AI12 S15] [AI12 S08] → '[AI12 S09]")
emit(" * The photo … a bell cote …'). Each {task, steps, stop 'answer', answer}. */")
emit("export const HANDS_ON: readonly {task: string; steps: readonly Step[]; stop: 'answer'; answer: string}[] = " + ts(HANDS_ON) + ";")
emit("/** The ResNet task's three search results, split ({source 'AI12 S09', text: the scene's narration, = AI20's SCENE_TEXT}). */")
emit("export const SEARCH_RESULTS = " + ts(H2_RESULTS) + ";")
emit()
head("visual_runs.txt §5–§11: every other run where the model writes (greedy unless stated)")
emit("/** §5 `handsOnTurns`: the hands-on's two tasks again (same text), per turn (prompt tokens, reply tokens, seconds): [314, 27, 34.5],")
emit(" * [363, 25, 22.6] and [321, 25, 11.4], [768, 44, 41.2] (S08: 321 → 768), `handsOnTotals`. §6 `longhand`: no tools, room to work")
emit(" * (600 new tokens): the answer (markdown kept), 403 tokens out in 113.4 s, its 7+ digit `numbers`, the last one right. §7 `thinking`:")
emit(" * thinking on (seed 0): `think1` (the first thought), the `call` ('3,847 * 2,936' → the error), `think2` (the fix, then no call: taken")
emit(" * as the answer), turns 193/147 and 407/102. §9 `loop`: the square root, `runaway` (6 identical calls, max_steps, no answer; prompt")
emit(" * tokens 199 · 278 · 357 · 436 · 515 · 594, +79 per lap = `lapTokens`) and `guarded` (stopped at step 2: repeated call), `sqrtText`")
emit(" * / `sqrtShow` '314.269'. §10 `access`: `send` (read_file + send_message in one reply; 'Sent to sam@example.com.'; the answer),")
emit(" * `outboxLine` (the fake outbox's log line), `leastPrivilege` (no send tool: one read, the summary). §11 `chain`: three calls at")
emit(" * once (list_files + two guessed names), two errors, the answer; the page's `sundayHours`. `runTimeText` '804' s. */")
emit("export const RUNS: {handsOnTurns: readonly (readonly Turn[])[]; handsOnTotals: readonly string[]; longhand: {run: Run; numbers: readonly number[]; lastRight: boolean; tokensOut: number; secondsText: string}; thinking: {run: Run; think1: string; think2: string; call: Call; seed: number}; loop: {runaway: Run; guarded: Run; lapTokens: number; sqrtText: string; sqrtShow: string; error: string}; access: {send: Run; outboxLine: string; leastPrivilege: Run}; chain: {run: Run; sundayHours: string}; runTimeText: string} = " + ts(RUNS) + ";")
emit("/** §8 tool descriptions: six series questions (`n`, `q`, `short` as S09 prints them) with the `first` and the `final` description")
emit(" * of search_series: `called` (searched?), `correct`, the `run`; the final column's `kind` ('right' · 'made up' · 'refused', the")
emit(" * script's reading). `tally`: first searched 0 of 6, right 0; final searched 1 of 6, right 1 (`text` as S09 prints it). */")
emit("export const DESC_TEST: {questions: readonly {n: number; q: string; short: string; first: {called: boolean; correct: boolean; run: Run}; final: {called: boolean; correct: boolean; kind: 'right' | 'made up' | 'refused'; run: Run}}[]; tally: Record<'first' | 'final', {called: number; right: number; text: string}>} = " + ts(DESC_TEST) + ";")
emit()
head("evals.txt: 20 tasks we wrote × 3 seeds × with / without tools (GPU, sampled; this file is the record)")
emit("/** `settings` (temperature 0.7 / top-p 0.8 / top-k 20, seeds 0–2, max 4 steps, 100 new tokens, the repeated-call check on, system")
emit(" * prompt 'Answer in one short sentence.', cuda:0). `tasks` (20: `id` 'T01', `kind` 'arithmetic' · 'series' · 'no tool', `q`, `accept`,")
emit(" * `short` (a shortened label for the grid; the series ones as S09 prints them)). `runs`: all 120 (§1, in order: tools T01 seeds 0–2 …")
emit(" * T20, then no tools): `correct`, `stop`, `turns`, `calls` (results cut at 120 characters as printed), `failure`, `answer`, `seconds`.")
emit(" * `success` (§2): tools 49/60 (81.7%), no tools 20/60 (33.3%), `byKind` arithmetic 26/30 vs 10/30, series 11/18 vs 0/18, no tool")
emit(" * 12/12 vs 10/12. `perTask` (§3: '3/3' and 'YYY' per condition), `consistency` (right in all 3: 15 vs 6 …). `failures` (§4) and")
emit(" * `failBars` (S12's order: no tool call 3, search missed 3, wrong arguments 3, misread the result 2; `runs` 'T13/0' …). `toolUse`")
emit(" * (§5: calls per tool, right-tool rates, 0 guardrail stops, 0 send_message calls, turns / seconds per run). `examples` (S12's three")
emit(" * cards; T10's right value '(1,234 + 5,678) × 91 = 628,992'). `t01NoTools` (S01's three wrong tries, `shown` as the script cuts them). */")
emit("export const EVAL = " + ts(EVAL) + ";")
emit()
head("output_mcp.txt: our hand-written MCP client and server (spec 2026-07-28, stdio)")
emit("/** `exchanges` 1–6: `title` (as printed), `method`, `send` / `answer` each `text` (the message exactly as it crossed the pipe) and")
emit(" * `card` (the same with its `_meta` object elided: the client's keeps its protocol version, '…'; the server's '{…}'), `isError`")
emit(" * (4: the tool's error as a result, isError true; 5: refused, code -32022). 6 is the agent loop's call through the server. `agent`:")
emit(" * `sameSchema` true, the loop's `steps` and `answer` (= the hands-on's). `transport` 'stdio · JSON-RPC 2.0 · one message per line'. */")
emit("export const MCP = " + ts(MCP) + ";")
emit()
head("the hands-on: code/agent.py and its output")
emit("/** code/agent.py, every line verbatim (81 lines: 62 lines of code for the loop and its helpers, then the two-task demo). */")
emit("export const AGENT_SOURCE = [")
for l_ in AGENT_SOURCE:
    emit("\t" + qs(l_) + ",")
emit("];")
emit(f"/** The lines shown on screen: the 3-line header comment and the blank lines dropped, the rest verbatim ({len(AGENT_CODE)} lines). */")
emit("export const AGENT_CODE = [")
for l_ in AGENT_CODE:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** Indices into AGENT_CODE for S15's glows (a number or a [first, last] block): `schemas` (cyan), `template` (violet, 2 lines),")
emit(" * `findall` (amber), `run` + `append` (cyan), `repeat` (the check, 4 lines) + `maxSteps` (green), `parse`, `loop`, `reply`, `noCall`,")
emit(" * the def blocks `chatModel` / `generate` / `runTool` / `runAgent`, `imports`, `cache`, `model`, `messages`, `main`. */")
emit("export const AGENT_LINES = " + ts(AGENT_LINES) + " as const;")
emit("/** S05's three lines beside the call card, as the script prints them (each is the start of its AGENT_CODE line). */")
emit("export const AGENT_SNIPPETS = " + ts(AGENT_SNIPPETS) + ";")
emit("/** code/output_agent.txt, verbatim, one line each (27). */")
emit("export const AGENT_OUTPUT = [")
for l_ in AGENT_OUTPUT:
    emit("\t" + qs(l_) + ",")
emit("];")
emit("/** The output as S15 shows it: the first task whole; the second task's step 1 and 'our code ran' lines skipped ('…'), its three")
emit(" * results cut after their first words (' …'), the ANSWER line skipped ('…'). */")
emit("export const AGENT_OUTPUT_SHOWN = [")
for l_ in AGENT_OUTPUT_SHOWN:
    emit("\t" + qs(l_) + ",")
emit("];")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT} ({OUT.read_text(encoding='utf-8').count(chr(10)):,} lines, {OUT.stat().st_size:,} bytes)")
