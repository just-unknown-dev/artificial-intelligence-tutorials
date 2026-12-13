# AI21 hands-on: an AI agent is just a loop. The model writes a tool call, our code runs the tool,
# the result goes back into the chat, and the model goes again, until it answers or we stop it.
# Run:  python agent.py      (needs: pip install torch transformers; tools.py sits next to this file)
import functools, json, os, re, sys
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".cache", "hf")
if os.path.isdir(CACHE):                       # on our machine: the models come from the series' cache, offline
    os.environ.setdefault("HF_HOME", CACHE)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import get_json_schema

QWEN, REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"

@functools.cache
def chat_model():
    torch.set_num_threads(8)
    return AutoTokenizer.from_pretrained(QWEN, revision=REV), AutoModelForCausalLM.from_pretrained(
        QWEN, revision=REV, dtype=torch.float32)

def generate(messages, schemas, seed=None, new_tokens=200):
    """One model turn. The chat template writes the tool schemas into the prompt; thinking is off."""
    tok, llm = chat_model()
    text = tok.apply_chat_template(messages, tools=schemas or None, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids.to(llm.device)
    dice = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20) if seed is not None else dict(do_sample=False)
    out = llm.generate(ids, max_new_tokens=new_tokens, **dice)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

def run_tool(tools, name, args):
    """Our code runs the tool, not the model. Errors go back to the model as text, so it can try again."""
    if name not in tools:
        return f"Error: there is no tool named {name!r}."
    try:
        return str(tools[name](**args))
    except Exception as error:
        return f"Error: {type(error).__name__}: {error}"

def run_agent(task, tools, max_steps=5, seed=None, system=None, stop_repeats=True, new_tokens=200, log=print):
    """Think (the model writes), act (our code runs its tool calls), observe (results go back in), repeat."""
    if seed is not None:
        torch.manual_seed(seed)                # a sampled run (for evals); seed None means greedy
    by_name = {f.__name__: f for f in tools}
    schemas = [getattr(f, "schema", None) or get_json_schema(f) for f in tools]
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": task}]
    steps, seen = [], set()
    for step in range(1, max_steps + 1):
        reply = generate(messages, schemas, seed, new_tokens)
        messages.append({"role": "assistant", "content": reply})
        steps.append(dict(step=step, reply=reply, calls=[]))
        log(f"--- step {step}, the model wrote:\n{reply}")
        calls = re.findall(r'\{"name".*\}', reply)            # Qwen writes each call as one JSON line in tool_call tags
        if not calls:                                         # no tool call: that's the final answer
            return dict(answer=reply, stop="answer", steps=steps, messages=messages)
        for raw in calls:
            try:
                name, args = json.loads(raw)["name"], json.loads(raw).get("arguments", {})
            except (ValueError, KeyError, TypeError, AttributeError):
                name, args = None, raw
            key = json.dumps([name, args], sort_keys=True)
            if key in seen and stop_repeats:                  # guardrail 2: the same call again means it's stuck
                log(f"--- stopped: the same call again: {raw}")
                return dict(answer=None, stop="repeated call", steps=steps, messages=messages)
            seen.add(key)
            result = run_tool(by_name, name, args) if name else f"Error: this tool call is not valid JSON: {raw}"
            steps[-1]["calls"].append(dict(name=name, arguments=args, result=result))
            messages.append({"role": "tool", "content": result})
            log(f"--- our code ran {raw}\n--- result: {result}")
    return dict(answer=None, stop="max_steps", steps=steps, messages=messages)   # guardrail 1: a step budget

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # so tools.py is found, even with python -I
    sys.stdout.reconfigure(encoding="utf-8")
    from tools import calculator, search_series
    for task in ["What is 3,847 times 2,936?",
                 "In the Just Known AI series, what did ResNet-18 think the photo of the Summer Palace was?"]:
        print("TASK:", task)
        result = run_agent(task, [calculator, search_series])
        print("ANSWER:", result["answer"])
        print(f"({result['stop']} after {len(result['steps'])} steps)\n")
