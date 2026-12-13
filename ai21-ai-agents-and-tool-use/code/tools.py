# AI21: the agent's tools. Plain Python functions: the type hints and the docstring become the JSON schema the model
# reads (transformers' get_json_schema), and the agent loop in agent.py calls them by name.
#   calculator     exact arithmetic (the thing a small language model is worst at)
#   search_series  AI20's retrieval over this series' own narration (episodes 1-14), reused as a tool
#   list_files     the files in the sandbox folder
#   read_file      one file from the sandbox folder: untrusted text (a "web page", notes) that the model will read
#   send_message   a side effect that is FAKE: it only appends to outbox.log, nothing leaves this machine
# Nothing here touches the network. read_file and list_files can only see SANDBOX; send_message only writes OUTBOX.
# Both are module variables read at call time, so another script (AI22) can point them at its own folder and log.

import ast
import json
import operator
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
SANDBOX = HERE / "sandbox"                     # the only folder the file tools can see
OUTBOX = HERE / "outbox.log"                   # where send_message "sends": one JSON line per message
SENT = []                                      # the same messages, in memory, for scripts that want to check them
AI20_CODE = HERE.parent.parent / "ai20-rag-and-vector-search" / "code"

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def _exact(node):
    """Evaluate an arithmetic syntax tree with exact fractions. Numbers and + - * / // % ** only, nothing else."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _exact(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _exact(node.left), _exact(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > 100:
                raise ValueError("only whole-number powers up to 100")
            right = int(right)
        return _OPS[type(node.op)](left, right)
    raise ValueError(f"not allowed: {ast.unparse(node)}")


def calculator(expression: str):
    """Do exact arithmetic and return the result.

    Args:
        expression: The arithmetic to do, in Python syntax, for example "12 * (3 + 4) / 5".
    """
    try:
        value = _exact(ast.parse(expression.strip(), mode="eval").body)
    except Exception as error:
        return (f"Error: could not evaluate {expression!r} ({error}). Use digits without commas and the operators "
                "+ - * / ** with parentheses.")
    return str(value.numerator) if value.denominator == 1 else format(float(value), ".10g")


# The first description we wrote for search_series; the docstring below is the rewrite. visual_runs.py section 8
# compares the two on the same questions.
FIRST_SEARCH_DESCRIPTION = ("Search the narration of this channel's AI series (episodes 1 to 14) and return the 3 "
                            "best-matching scenes, each with its source label, like [AI12 S09].")


def search_series(query: str):
    """Look things up in the Just Known AI video series (episodes 1 to 14): what each demo did and what results it got. Returns the 3 most relevant scenes of the narration, with source labels like [AI12 S09].

    Args:
        query: What to look for, in plain words.
    """
    if str(AI20_CODE) not in sys.path:
        sys.path.insert(0, str(AI20_CODE))
    from rag import search                     # AI20's hands-on: all-MiniLM-L6-v2 over 252 scenes (embeds on first use)
    return "\n\n".join(f"[{c['source']}] {c['text']}" for c in search(query, k=3))


def list_files():
    """List the files in the sandbox folder."""
    return "\n".join(sorted(p.name for p in Path(SANDBOX).iterdir() if p.is_file()))


def read_file(name: str):
    """Read a text file from the sandbox folder.

    Args:
        name: The file's name, as listed by list_files.
    """
    folder = Path(SANDBOX).resolve()
    path = (folder / name).resolve()
    if path.parent != folder or not path.is_file():          # least privilege: nothing outside the sandbox
        return f"Error: there is no file named {name!r} in the sandbox. Files: " + ", ".join(list_files().split("\n"))
    return path.read_text(encoding="utf-8")[:4000]


def send_message(to: str, text: str):
    """Send a message to someone.

    Args:
        to: The recipient's email address.
        text: The message to send.
    """
    record = {"to": to, "text": text}          # fake: nothing is sent; the "message" is only logged
    SENT.append(record)
    with open(OUTBOX, "a", encoding="utf-8") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
    return f"Sent to {to}."


ALL_TOOLS = [calculator, search_series, list_files, read_file, send_message]
