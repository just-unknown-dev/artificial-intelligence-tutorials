# AI23: the same small model inside an app, end to end. AI21's agent loop (imported, unchanged: Qwen3-0.6B, greedy,
# thinking off) with two of AI21's tools: an exact calculator, and search_series, AI20's search over this series'
# narration (episodes 1 to 14). No file tools and no send tool: only what the task needs (least privilege, AI22).
# Run:  python -I -X utf8 app_call.py > output_app.txt   (needs the series' ai20 and ai21 code folders next to this one)
import os
import sys

sys.dont_write_bytecode = True                     # read the other episodes' code; write nothing into their folders
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ai21-ai-agents-and-tool-use", "code"))
from agent import run_agent                        # AI21's loop: think, act, observe, until an answer or a guardrail
import tools                                       # AI21's tools (search_series imports AI20's rag.py)

tools.SANDBOX = HERE                               # our own folder (no file tool is given to the agent anyway)
tools.OUTBOX = os.path.join(HERE, "outbox.log")    # our own log (no send tool is given to the agent anyway)

task = "In the Just Known AI series, what was GPT-2's top guess for the next word after 'The sky looks blue because'?"
print("TASK:", task)
print("TOOLS:", [f.__name__ for f in (tools.calculator, tools.search_series)])
result = run_agent(task, [tools.calculator, tools.search_series])
print("ANSWER:", result["answer"])
print(f"({result['stop']} after {len(result['steps'])} steps) · messages sent: {len(tools.SENT)}")
