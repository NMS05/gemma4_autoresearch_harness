"""A scripted stand-in for an OpenAI-compatible LLM server, to test the harness without a model.

  python fake_llm.py [--port 8099]
  python run.py --task <name> --name smoke --budget-min 3 --base-url http://127.0.0.1:8099/v1

It plays a fixed list of replies, then runs `sleep` until the budget ends. Together they exercise every path of
the agent loop: tool calls, a reply without a tool call (nudge), raw tool-call text and bad JSON (malformed), a
file outside the workspace, a long output, a network attempt, a submission of the starting deliverable, an
identical second submission (not graded) and, because the context it reports is small, a compaction. It knows
nothing about any task, so its reward is the starting deliverable's. The script plays once per server process:
start a new server for each run, or later runs only get `sleep`.
"""
import argparse, json, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONTEXT = 12_000  # tokens: small, so that a short run compacts


def call(name, **args):
    return dict(name=name, arguments=json.dumps(args))


SCRIPT = [
    [call("bash", command="ls -la; head -3 instruction.md; ls output; nproc; python3 --version")],
    "I will now think about the problem.",                                        # no tool call -> nudge
    "<|tool_call>call:bash{command:<|\"|>ls<|\"|>}<tool_call|>",                   # raw tool-call text -> malformed
    [dict(name="bash", arguments="{not json")],                                   # bad JSON -> malformed
    [call("write_file", path="NOTES.md", content="# Notes\nfake run: nothing learned.\n")],
    [call("read_file", path="instruction.md", limit=3), call("read_file", path="/etc/passwd")],  # 2nd: outside
    [call("bash", command="seq 1 200000")],                                       # long output -> cut and saved
    [call("bash", command="python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"")],  # no network
    [call("submit", note="starting deliverable")],
    [call("submit", note="the same again")],                                      # identical -> not graded
]
step = [0]


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # /v1/models
        self.reply({"data": [{"id": "fake", "max_model_len": CONTEXT}]})

    def do_POST(self):  # /v1/chat/completions
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msg, finish = {"role": "assistant", "content": "", "reasoning_content": "(fake thinking)"}, "stop"
        if body.get("tool_choice") == "none":  # the harness asks for a summary: compaction
            msg["content"] = "Summary (fake): see results.tsv and NOTES.md."
        else:
            s = SCRIPT[step[0]] if step[0] < len(SCRIPT) else [call("bash", command="sleep 15; echo slept")]
            step[0] += 1
            if isinstance(s, str):
                msg["content"] = s
            else:
                msg["tool_calls"] = [{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function", "function": c} for c in s]
                finish = "tool_calls"
        prompt = len(json.dumps(body["messages"])) // 4
        self.reply({"id": "fake", "model": "fake", "choices": [{"message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": 50}})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    port = ap.parse_args().port
    print(f"fake LLM at http://127.0.0.1:{port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
