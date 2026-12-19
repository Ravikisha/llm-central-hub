---
title: "The Model Context Protocol"
summary: "MCP is an open protocol that lets any AI application talk to any tool or data source through one message format, instead of one custom integration per pair."
---

Suppose you build an AI assistant and want it to read files, query a database and open tickets. Each of those tools needs code that tells the model what the tool does, how to call it and how to read the answer. Now suppose three assistants each need the same five tools. You write fifteen integrations, and every one of them breaks when a tool changes its API. The Model Context Protocol (MCP) is an open standard that removes most of that repetition.

## The N times M problem

Without a shared protocol, every model application (N of them) needs its own connector to every tool or data source (M of them). The number of integrations grows as $N \times M$. Each new tool adds one connector per application, and each new application adds one connector per tool.

MCP changes the shape of the work. Each application implements the protocol once, and each tool implements the protocol once. The number of pieces grows as $N + M$.

```mermaid
flowchart LR
    subgraph Hosts
        H1["Chat app"]
        H2["IDE assistant"]
    end
    subgraph Servers
        S1["Files server"]
        S2["Database server"]
        S3["Ticket server"]
    end
    H1 --> S1
    H1 --> S2
    H1 --> S3
    H2 --> S1
    H2 --> S2
```

Read the diagram as a grid of connections. Each host talks to each server over the same protocol, so the Ticket server does not need to know which host is calling it.

## Hosts, clients and servers

MCP names three roles:

- **Host.** The application the user sees, such as a chat app or an IDE assistant. The host runs the model and decides what the user is allowed to approve.
- **Client.** A connector inside the host that holds one session with one server. A host usually runs one client per server.
- **Server.** A program that exposes capabilities to clients. A server might wrap a file system, a database or a web API.

A server can offer three kinds of capability. **Resources** are data the client can read, such as a file or a record, identified by a URI. **Prompts** are reusable message templates the user can choose. **Tools** are actions the model can request, such as "create a ticket", with a name, a description and a JSON Schema for the arguments.

## Messages: JSON-RPC 2.0

MCP messages use JSON-RPC 2.0, a small format for remote calls. A request has an `id`, a `method` and `params`. The response repeats the `id` so the client can match it to the request. The two examples below are illustrative, not captured from a real session. They ask a word-count tool to count the words in a sentence.

Request (client to server):

```text
{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
 "params": {"name": "word_count", "arguments": {"text": "the quick brown fox jumps"}}}
```

Response (server to client):

```text
{"jsonrpc": "2.0", "id": 1,
 "result": {"content": [{"type": "text", "text": "5"}]}}
```

The `method` names the operation. `tools/call` runs a tool, and the other standard methods include `tools/list`, `resources/read` and `prompts/get`. The `id` of 1 ties the response to its request. If the server cannot run the call, it returns an `error` object with a numeric code and a message instead of a `result`.

## Transports

A transport carries those JSON messages between client and server. The message format stays the same whichever transport is used:

- **stdio.** The host starts the server as a local subprocess and exchanges messages over its standard input and output. This suits tools on the user's own machine.
- **HTTP-based.** The server runs remotely and the client sends messages over HTTP, with streaming for longer replies. This suits hosted services that many users share.

## Permission and consent

A tool can read private files or change data, so MCP puts the user in control. The principle is that the host must get the user's consent before it runs a tool, and that the user can see what will happen. A tool's description comes from the server, so a host should treat it as untrusted text, not as instructions it must obey. Servers that can change data should be kept separate from servers that only read. The protocol defines how consent is requested, but the host decides how to show it.

## Worked example: one server, one tool

Take a server with one tool, `word_count`, which takes a `text` argument and returns the number of words. The model decides it needs the count, and the host asks the user to approve the call. When the user agrees, the client sends the request shown above. The server splits the text on spaces, finds five words, and replies with `"5"` inside a `content` list. The model reads that result and writes its answer.

If the model asks for a tool the server does not have, such as `delete_all`, the server returns error code -32602 (invalid parameters) with a message naming the tool. The model sees the error and can recover without the host crashing.

The Python block below builds the request and response as JSON text with the standard `json` module. It then dispatches the request to a dictionary of tools, which is the same routing a real server does.

```python
import json

def word_count(args):
    return len(args["text"].split())

TOOLS = {"word_count": word_count}

def handle(raw):
    req = json.loads(raw)
    if req["method"] != "tools/call":
        return {"jsonrpc": "2.0", "id": req["id"],
                "error": {"code": -32601, "message": "Method not found"}}
    name = req["params"]["name"]
    if name not in TOOLS:
        return {"jsonrpc": "2.0", "id": req["id"],
                "error": {"code": -32602, "message": f"Unknown tool: {name}"}}
    value = TOOLS[name](req["params"]["arguments"])
    return {"jsonrpc": "2.0", "id": req["id"],
            "result": {"content": [{"type": "text", "text": str(value)}]}}

request = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "word_count",
               "arguments": {"text": "the quick brown fox jumps"}},
}
raw = json.dumps(request)
print("request:", raw)
print("response:", json.dumps(handle(raw)))

bad = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": {"name": "delete_all", "arguments": {}}})
print("unknown tool:", json.dumps(handle(bad)))
```

Running the block prints the request, the response and the error for the unknown tool. The dictionary `TOOLS` plays the role of the server's tool table. A production server adds a `tools/list` method so the host can discover the tools, and a schema check on the arguments.

## Where this shows up in LLMs

Agent products that connect a model to files, calendars, code repositories or databases increasingly use MCP so that one server can serve many hosts. The model itself does not change. What changes is the plumbing around it: the model asks for a named tool with JSON arguments, and the host carries that request to a server and returns the result.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Three applications need to reach four tools. How many integrations does MCP need compared with one custom connector per pair?",
      "options": [
        "12 with and 12 without MCP",
        "4 with MCP and 3 without",
        "7 with MCP and 12 without",
        "12 with MCP and 7 without"
      ],
      "answer": 2,
      "explain": "With MCP each side implements the protocol once, giving N + M = 7. Without it, each pair needs its own connector, giving N x M = 12. The other options swap the two totals or count the wrong thing."
    },
    {
      "q": "In the worked example, what does the server send back when the client asks for a tool it does not have?",
      "options": [
        "A response with the same id and an error object",
        "A result with the text \"0\"",
        "Nothing, because the client retries until a tool answers",
        "A new tool named delete_all, created on the fly"
      ],
      "answer": 0,
      "explain": "A JSON-RPC response carries either a result or an error, and it repeats the request id so the client can match them. The server does not invent tools or stay silent, and a result of 0 would hide the failure."
    },
    {
      "q": "A server's tool description says it can send email. Why should the host still ask the user before running it?",
      "options": [
        "Because MCP forbids tools from sending email",
        "Because JSON-RPC cannot carry arguments",
        "Because stdio servers never run tools",
        "Because descriptions come from the server and a tool can have real effects, so the user must consent"
      ],
      "answer": 3,
      "explain": "The description is text supplied by the server, and the action has real effects. Consent keeps the user in control. MCP does not ban email tools, and JSON-RPC carries arguments as params."
    },
    {
      "q": "Which transport would you choose for a server that runs as a local program on the user's laptop?",
      "options": [
        "HTTP-based transport, because local programs need a public URL",
        "stdio, because the host can start the server as a subprocess",
        "No transport, because local servers call the model directly",
        "A database table shared between the host and the server"
      ],
      "answer": 1,
      "explain": "stdio lets the host launch a local server and exchange messages over its standard input and output. A public URL is not needed locally, and the server does not call the model."
    }
  ]
}
```
