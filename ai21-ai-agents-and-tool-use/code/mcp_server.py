# AI21: a tiny MCP server, written by hand, that offers one tool: the calculator from tools.py.
# It follows the Model Context Protocol specification, version 2026-07-28 (modelcontextprotocol.io/specification/2026-07-28):
#   - transport: stdio. The client starts this script; one JSON-RPC 2.0 message per line on stdin and stdout, UTF-8,
#     no embedded newlines; nothing else is ever written to stdout (logs would go to stderr).
#   - stateless: there is no initialize handshake in this version. Every request carries, in params._meta,
#     "io.modelcontextprotocol/protocolVersion" and "io.modelcontextprotocol/clientCapabilities" (both required).
#   - methods: server/discover (every server must offer it), tools/list, tools/call. Every result has
#     "resultType": "complete" and names the server in _meta["io.modelcontextprotocol/serverInfo"].
#   - errors: missing _meta fields -32602 (invalid params); an unsupported version -32022 with data.supported and
#     data.requested; an unknown method -32601; an unknown tool -32602; a tool that runs but fails returns a normal
#     result with "isError": true, so the model can read the message and try again.
# Only the parts of the spec this demo needs are here (no pagination, caching, subscriptions, resources or prompts).
# Run by mcp_client.py; nothing here touches the network.

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import calculator                          # the same function the agent calls directly

VERSION = "2026-07-28"
SERVER_INFO = {"name": "just-known-calculator", "version": "1.0.0"}
TOOL = {
    "name": "calculator",
    "description": "Do exact arithmetic and return the result.",
    "inputSchema": {"type": "object",
                    "properties": {"expression": {"type": "string", "description":
                                   "The arithmetic to do, in Python syntax, for example \"12 * (3 + 4) / 5\"."}},
                    "required": ["expression"]},
}


def reply(message_id, result=None, error=None):
    message = {"jsonrpc": "2.0"}
    if message_id is not None:
        message["id"] = message_id
    if error is not None:
        message["error"] = error
    else:
        message["result"] = {"resultType": "complete", **result,
                             "_meta": {"io.modelcontextprotocol/serverInfo": SERVER_INFO}}
    sys.stdout.buffer.write((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def handle(message):
    if "id" not in message:                              # a notification: never answered
        return
    message_id, params = message["id"], message.get("params") or {}
    meta = params.get("_meta") or {}
    missing = [key for key in ("io.modelcontextprotocol/protocolVersion", "io.modelcontextprotocol/clientCapabilities")
               if key not in meta]
    if missing:
        return reply(message_id, error={"code": -32602, "message": f"Invalid params: missing _meta {missing}"})
    requested = meta["io.modelcontextprotocol/protocolVersion"]
    if requested != VERSION:
        return reply(message_id, error={"code": -32022, "message": "Unsupported protocol version",
                                        "data": {"supported": [VERSION], "requested": requested}})
    method = message.get("method")
    if method == "server/discover":
        return reply(message_id, {"supportedVersions": [VERSION], "capabilities": {"tools": {}},
                                  "instructions": "One tool: a calculator for exact arithmetic."})
    if method == "tools/list":
        return reply(message_id, {"tools": [TOOL]})
    if method == "tools/call":
        if params.get("name") != TOOL["name"]:
            return reply(message_id, error={"code": -32602, "message": f"Unknown tool: {params.get('name')}"})
        expression = (params.get("arguments") or {}).get("expression")
        if not isinstance(expression, str):
            return reply(message_id, error={"code": -32602, "message": "Invalid params: expression must be a string"})
        text = calculator(expression)
        return reply(message_id, {"content": [{"type": "text", "text": text}], "isError": text.startswith("Error:")})
    return reply(message_id, error={"code": -32601, "message": f"Method not found: {method}"})


for line in sys.stdin.buffer:                            # until the client closes stdin
    if not line.strip():
        continue
    try:
        incoming = json.loads(line.decode("utf-8"))
    except ValueError:
        reply(None, error={"code": -32700, "message": "Parse error"})
        continue
    handle(incoming)
