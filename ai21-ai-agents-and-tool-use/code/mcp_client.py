# AI21: an MCP client, by hand. It starts mcp_server.py as a subprocess (the stdio transport), sends real JSON-RPC
# requests of the Model Context Protocol, version 2026-07-28, and prints every message exactly as it went over the wire.
# Then it hands the server's tool to the agent loop from agent.py, so the model calls a tool that lives in another
# process, through MCP. Every request carries the required _meta fields (protocol version, client capabilities)
# and the recommended client name; there is no initialize handshake in this version of the spec.
# Run:  python mcp_client.py > output_mcp.txt      (needs: pip install torch transformers, for the agent part only)

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
VERSION = "2026-07-28"
CLIENT_INFO = {"name": "ai21-client", "version": "1.0.0"}

server = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "mcp_server.py")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
next_id = 0


def request(method, params=None, version=VERSION, show=True):
    """Send one JSON-RPC request (one line on the server's stdin) and read its response (one line on its stdout)."""
    global next_id
    next_id += 1
    meta = {"io.modelcontextprotocol/protocolVersion": version, "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            "io.modelcontextprotocol/clientCapabilities": {}}
    line = json.dumps({"jsonrpc": "2.0", "id": next_id, "method": method, "params": {**(params or {}), "_meta": meta}})
    server.stdin.write((line + "\n").encode("utf-8"))
    server.stdin.flush()
    answer = server.stdout.readline().decode("utf-8").rstrip("\n")
    if show:
        print("client sends:   ", line)
        print("server answers: ", answer)
    return json.loads(answer)


print("== 1. server/discover: which versions and features does the server support? ==")
request("server/discover")
print("\n== 2. tools/list: what tools does it offer? ==")
tools_list = request("tools/list")["result"]["tools"]
print("\n== 3. tools/call: run the calculator ==")
request("tools/call", {"name": "calculator", "arguments": {"expression": "3847 * 2936"}})
print("\n== 4. tools/call that fails: the tool runs, and reports the error as a result (isError true) ==")
request("tools/call", {"name": "calculator", "arguments": {"expression": "3,847 × 2,936"}})
print("\n== 5. a request in the older protocol version 2025-11-25: refused, with the versions it supports ==")
request("tools/list", version="2025-11-25")

# The same tool, through MCP, inside the agent loop. The model sees a normal tool schema; the client turns
# each call into tools/call. agent.run_agent takes Python functions, so we wrap each MCP tool in one.
print("\n== 6. the agent loop, with its tool on the MCP server ==")
from transformers.utils import get_json_schema
import agent
from tools import calculator


def mcp_tool(spec):
    def call(**arguments):
        result = request("tools/call", {"name": spec["name"], "arguments": arguments})["result"]
        return "\n".join(part["text"] for part in result["content"] if part["type"] == "text")
    call.__name__ = spec["name"]
    call.schema = {"type": "function", "function": {"name": spec["name"], "description": spec["description"],
                                                    "parameters": spec["inputSchema"]}}
    return call


proxies = [mcp_tool(spec) for spec in tools_list]
print("the schema the model sees is the same as for the local calculator:",
      proxies[0].schema == get_json_schema(calculator))
result = agent.run_agent("What is 3,847 times 2,936?", proxies)
print("ANSWER:", result["answer"], f"({result['stop']} after {len(result['steps'])} steps)")

server.stdin.close()                                     # the spec's shutdown: close stdin, wait for the server
print("\nserver exited with code", server.wait(timeout=10))
