---
title: "MCP server walkthrough"
summary: "Trace a minimal JSON-RPC tool server in Python through handshake, discovery, schema checks, and structured error handling."
---

A tool server does not call a language model itself. It sits behind a thin line-based message loop, advertises what tools exist, validates incoming JSON arguments, executes handlers, and returns structured replies. Walking through a tiny server built with Python's standard library makes every message in the protocol concrete.

## Picture the message lifecycle

Read the sequence diagram from top to bottom. First the client and server complete a handshake (`initialize` followed by a silent notification). Next the client discovers available tools with `tools/list`, then invokes tools and handles both tool-level and protocol-level errors.

```mermaid
sequenceDiagram
    participant C as "Client"
    participant S as "Tool server"
    C->>S: "initialize (id 1)"
    S-->>C: "result: capabilities (id 1)"
    C->>S: "notifications/initialized (no id)"
    Note right of S: "No reply for notifications"
    C->>S: "tools/list (id 2)"
    S-->>C: "result: tool schemas (id 2)"
    C->>S: "tools/call search_notes (id 3)"
    S-->>C: "result: matches (id 3)"
    C->>S: "tools/call get_note N99 (id 4)"
    S-->>C: "result: isError true (id 4)"
    C->>S: "bad args / unknown method / bad JSON"
    S-->>C: "JSON-RPC error (-32602, -32601, -32700)"
```

## Two kinds of errors

In a JSON-RPC 2.0 tool server, a failure belongs in one of two places depending on who should fix it:

- **Protocol errors** return a JSON-RPC `error` object (with no `result`). Standard JSON-RPC 2.0 codes include `-32700` for invalid JSON, `-32600` for an invalid request envelope, `-32601` for an unknown method, and `-32602` for invalid parameters such as an unknown tool name, a missing required field, or a wrong argument type.
- **Tool execution errors** return a normal `result` object with `"isError": true` and explanatory text inside `content`. The request itself was well formed, so the model should read the message (for example, `"Note not found: N99"`) and pick a different ID or ask the user.

One subtle Python pitfall shows up in `check_type`. In Python, `bool` is a subclass of `int`, so `isinstance(True, int)` returns `True`. Checking `isinstance(val, int) and not isinstance(val, bool)` keeps booleans from passing as integer parameters.

Notifications are another common edge case. A message without an `"id"` field tells the server something happened (like `notifications/initialized`) and must not produce a response line. Replying to a notification breaks clients that expect responses only for tracked request IDs.

## Measuring envelope overhead

Every tool response wraps the useful payload text inside a JSON-RPC envelope (`jsonrpc`, `id`, `result`, `content`, `type`, `text`, and `isError`). For short replies, most bytes on the wire belong to that framing:

$$
h = \frac{b_{\text{total}} - b_{\text{payload}}}{b_{\text{total}}}
$$

Here $h$ is the envelope overhead ratio, $b_{\text{total}}$ is the UTF-8 byte length of the full serialised JSON-RPC response line, and $b_{\text{payload}}$ is the UTF-8 byte length of the tool's own text payload. When a reply is tiny, $h$ sits close to $1$; when a tool returns a long document, $h$ shrinks toward $0$.

## The worked example

The script below feeds an illustrative 8-line session through `handle_line`, using `"protocolVersion": "1.0"` purely as a self-contained walkthrough label rather than a dated spec string. It exposes two read-only in-memory tools over three short notes: `search_notes` and `get_note`.

| Line | Request | Outcome | Details |
|---|---|---|---|
| L1 | `initialize` (id 1) | OK | Returns `protocolVersion`, `capabilities`, `serverInfo` |
| L2 | `notifications/initialized` | No reply | Notification has no `id` |
| L3 | `tools/list` (id 2) | OK | Returns schemas for `search_notes` and `get_note` |
| L4 | `tools/call` `search_notes` (id 3) | OK | `{"matches": ["N1", "N3"]}` (25 payload bytes, 131 total bytes) |
| L5 | `tools/call` `get_note` `N99` (id 4) | Tool error | `isError: true`, text `Note not found: N99` |
| L6 | `tools/call` `search_notes` (id 5) | Error `-32602` | Stops at first failure: `missing required field: query` |
| L7 | `resources/list` (id 6) | Error `-32601` | `Method not found: resources/list` |
| L8 | `{bad json` | Error `-32700` | `Parse error` with `id: null` |

Count the session totals: 8 requests in, 7 responses out (because L2 is a notification), 3 successful results, 1 tool-level error, and 3 protocol-level errors. Note line L6 sends `{"limit": "two"}`, which has two problems; schema validation checks required fields first and immediately returns `-32602` for the missing `query` without reaching the type check on `limit`.

For L4, the payload text `{"matches": ["N1", "N3"]}` takes $25$ UTF-8 bytes inside a $131$-byte JSON-RPC response, giving an envelope overhead ratio of $(131 - 25) / 131 = 0.809$. That is negligible in latency for a single call, though it reminds you why small chatty lookups are worth batching when a task needs dozens of items.

## Code

This script uses only Python's built-in `json` module. It implements the handshake, tool discovery, argument validation, structured error codes, and byte-overhead accounting.

```python
# Minimal JSON-RPC 2.0 tool server over a simulated newline-delimited stream
import json

NOTES = [
    {"id": "N1", "title": "Retry policy", "body": "Retry transient errors up to 3 times with backoff."},
    {"id": "N2", "title": "Timeout budget", "body": "Cap each tool call at 5 seconds."},
    {"id": "N3", "title": "Retry keys", "body": "Attach an idempotency key to write retries."},
]

TOOL_DEFS = [
    {
        "name": "search_notes",
        "description": "Find notes whose title or body contains a query word.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_note",
        "description": "Fetch one note by its ID.",
        "inputSchema": {
            "type": "object",
            "properties": {"note_id": {"type": "string"}},
            "required": ["note_id"],
        },
    },
]

def search_notes(args):
    q = args["query"].lower()
    limit = args.get("limit", 2)
    hits = [n["id"] for n in NOTES if q in n["title"].lower() or q in n["body"].lower()]
    return json.dumps({"matches": hits[:limit]}), False

def get_note(args):
    nid = args["note_id"]
    for n in NOTES:
        if n["id"] == nid:
            return json.dumps(n), False
    return f"Note not found: {nid}", True

HANDLERS = {"search_notes": search_notes, "get_note": get_note}
SCHEMAS = {t["name"]: t["inputSchema"] for t in TOOL_DEFS}

def rpc_error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

def check_type(val, expected):
    if expected == "string":
        return isinstance(val, str)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    return False

def validate_args(name, args):
    if not isinstance(args, dict):
        return "arguments must be an object"
    schema = SCHEMAS[name]
    for field in schema["required"]:
        if field not in args:
            return f"missing required field: {field}"
    for key, val in args.items():
        if key in schema["properties"]:
            want = schema["properties"][key]["type"]
            if not check_type(val, want):
                return f"field {key} must be {want}"
    return None

def handle_line(raw):
    try:
        req = json.loads(raw)
    except json.JSONDecodeError:
        return rpc_error(None, -32700, "Parse error")
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or "method" not in req:
        return rpc_error(req.get("id") if isinstance(req, dict) else None, -32600, "Invalid request")
    method = req["method"]
    if "id" not in req:
        return None  # notification: no response line
    req_id = req["id"]
    params = req.get("params", {})
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "1.0",  # illustrative version string
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "notes-demo", "version": "0.1"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFS}}
    if method == "tools/call":
        name = params.get("name")
        if name not in HANDLERS:
            return rpc_error(req_id, -32602, f"Unknown tool: {name}")
        problem = validate_args(name, params.get("arguments", {}))
        if problem:
            return rpc_error(req_id, -32602, problem)
        text, is_error = HANDLERS[name](params.get("arguments", {}))
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
        }
    return rpc_error(req_id, -32601, f"Method not found: {method}")

session = [
    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1.0"}}),
    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_notes", "arguments": {"query": "retry", "limit": 2}}}),
    json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_note", "arguments": {"note_id": "N99"}}}),
    json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "search_notes", "arguments": {"limit": "two"}}}),
    json.dumps({"jsonrpc": "2.0", "id": 6, "method": "resources/list"}),
    "{bad json",
]

responses = []
proto_errors = 0
tool_errors = 0
ok_results = 0
call_payload_bytes = 0
call_total_bytes = 0

for i, line in enumerate(session, start=1):
    resp = handle_line(line)
    if resp is None:
        print(f"L{i}: notification -> (no response)")
        continue
    out = json.dumps(resp)
    responses.append(out)
    if "error" in resp:
        proto_errors += 1
        print(f"L{i}: id={resp['id']} ERROR code={resp['error']['code']} msg={resp['error']['message']}")
    elif resp["result"].get("isError"):
        tool_errors += 1
        print(f"L{i}: id={resp['id']} TOOL_ERROR text={resp['result']['content'][0]['text']}")
    else:
        ok_results += 1
        if i == 4:
            call_payload_bytes = len(resp["result"]["content"][0]["text"].encode("utf-8"))
            call_total_bytes = len(out.encode("utf-8"))
            print(f"L{i}: id={resp['id']} OK text={resp['result']['content'][0]['text']}")
        else:
            print(f"L{i}: id={resp['id']} OK keys={list(resp['result'].keys())}")

print("requests in:", len(session))
print("responses out:", len(responses))
print("ok results:", ok_results, "tool errors:", tool_errors, "protocol errors:", proto_errors)
print("L4 payload bytes:", call_payload_bytes, "total bytes:", call_total_bytes)
print("L4 envelope overhead ratio:", round((call_total_bytes - call_payload_bytes) / call_total_bytes, 3))
```

In a real stdio server, replace the `session` list with a loop reading `sys.stdin` and writing each JSON line followed by a newline and flush to `sys.stdout`, sending all debug logs to `sys.stderr` so they never corrupt the protocol stream.

## Where this shows up in LLMs

AI assistants, code editors, and terminal agents connect to local file systems, issue trackers, and databases through protocol tool servers structured just like this one. Keeping capability discovery, schema validation, and domain errors cleanly separated lets the host reject malformed calls immediately while feeding recoverable tool messages straight back to the model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 8-line worked example session, why are only 7 responses sent back?",
      "options": [
        "Line L8 fails to parse and is dropped silently",
        "Line L2 is a notification without an id, so the server sends no reply",
        "tools/list combines two responses into one",
        "The server closes after 7 messages"
      ],
      "answer": 1,
      "explain": "JSON-RPC notifications omit the id field and must not receive a response. Line L8 still sends back an error response with code -32700 and id null."
    },
    {
      "q": "Which response shape does the server return when get_note is asked for valid string ID 'N99' that does not exist?",
      "options": [
        "A JSON-RPC result with isError set to true and a text message",
        "A JSON-RPC error with code -32700",
        "A JSON-RPC error with code -32601",
        "An empty string over stdout"
      ],
      "answer": 0,
      "explain": "The request and argument types were valid, so the failure happened inside the tool itself. Returning isError: true inside result lets the model read the message and recover."
    },
    {
      "q": "Why does check_type verify 'not isinstance(val, bool)' when checking for an integer?",
      "options": [
        "JSON has no boolean type",
        "Booleans crash json.dumps",
        "In Python, bool is a subclass of int, so isinstance(True, int) is True",
        "Strings are subclasses of bool in Python"
      ],
      "answer": 2,
      "explain": "Without excluding bool, passing true or false for an integer parameter would slip past schema validation in Python."
    },
    {
      "q": "On line L4 of the worked example, payload text is 25 bytes inside a 131-byte JSON-RPC response. What is the envelope overhead ratio?",
      "options": ["0.191", "0.250", "0.500", "0.809"],
      "answer": 3,
      "explain": "The ratio is (131 - 25) / 131 = 106 / 131 = 0.809. The value 0.191 is the payload share (25 / 131), not the envelope overhead."
    }
  ]
}
```
