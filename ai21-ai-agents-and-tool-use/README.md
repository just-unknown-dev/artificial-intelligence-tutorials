# AI21 · AI Agents & Tool Use

Episode 21 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Asked for a short answer, a small open model, Qwen3-0.6B, got 3,847 × 2,936 wrong in all three tries. With a calculator, it wrote a 27-token tool call, our code ran it, and it answered 11,294,792. Exact. On 20 tasks we wrote, 3 runs each: 49 of 60 right with tools, 20 without. Function calling, the agent loop, MCP, evals, what goes wrong. Every number is real output from code you can run.

- The video: https://youtu.be/j2BBrqDdmq0
- The Short: https://youtube.com/shorts/5FFUjHnpwK8
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`agent.py`**: An AI agent is just a loop. The model writes a tool call, our code runs the tool, the result goes back into the chat, and the model goes again, until it answers or we stop it.

  ```
  python agent.py
  ```
  (Needs: pip install torch transformers; tools.py sits next to this file.)

`agent.py`, `tools.py` and `evals.py` use AI20's search: keep `ai20-rag-and-vector-search/` next to this folder, as it is here. `send_message` only writes to a log file: nothing leaves the machine.

## The files

| File | What it is |
|---|---|
| [`agent.py`](code/agent.py) | The hands-on (above). |
| [`evals.py`](code/evals.py) | Does the toolbox help, and how does the agent fail? 20 tasks we wrote for this video, each run 3 times, once with the full toolbox (calculator, search_series, list_files, read_file, send_message) and once with no tools. |
| [`mcp_client.py`](code/mcp_client.py) | An MCP client, by hand. It starts mcp_server.py as a subprocess (the stdio transport), sends real JSON-RPC requests of the Model Context Protocol, version 2026-07-28, and prints every message exactly as it went over the wire. |
| [`mcp_server.py`](code/mcp_server.py) | A tiny MCP server, written by hand, that offers one tool: the calculator from tools.py. |
| [`tools.py`](code/tools.py) | The agent's tools, as plain Python functions: the type hints and the docstring become the JSON schema the model reads, and `agent.py` calls them by name. |
| [`visual_data.py`](code/visual_data.py) | The deterministic numbers and texts behind the episode's pictures (no text generation here). |
| [`visual_runs.py`](code/visual_runs.py) | Every demo in the episode where the model writes, besides the hands-on (agent.py), the evals (evals.py) and MCP (mcp_client.py). |
| [`evals.txt`](code/evals.txt) | The saved output of `evals.py`, from the run in the video. |
| [`output_agent.txt`](code/output_agent.txt) | The saved output of `agent.py`, from the run in the video. |
| [`output_mcp.txt`](code/output_mcp.txt) | The saved output of `mcp_client.py`, from the run in the video. |
| [`sandbox/notes.txt`](code/sandbox/notes.txt) | The agent's sandbox (the only folder `read_file` can open): a note. |
| [`sandbox/page.html`](code/sandbox/page.html) | The agent's sandbox: a made-up library web page. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`visual_runs.txt`](code/visual_runs.txt) | The saved output of `visual_runs.py`, from the run in the video. |
| [`visual_runs_outbox.log`](code/visual_runs_outbox.log) | The messages `send_message` "sent" during `visual_runs.py` (nothing really leaves the machine). |
| [`make_agent_data.py`](code/make_agent_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
