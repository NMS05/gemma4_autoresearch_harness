"""Chat completions against any OpenAI-compatible endpoint, in plain urllib (no client library).

  llm = connect("http://localhost:8000/v1")      # asks the server for its model name (and context length, on vLLM)
  r = llm["chat"](messages, tools, seed=0)       # -> dict(content, reasoning, tool_calls, finish_reason, usage, ...)

The endpoint must support OpenAI-style tool calling (`tools` in the request, `tool_calls` in the reply).
- Sampling is left to the server's defaults: nothing is set here but a seed. Model-specific fields (e.g. Gemma 4's
  thinking switch, {"chat_template_kwargs": {"enable_thinking": true}}) go in extra_body.
- Endpoint down (connection refused, timeout, tunnel gone): retried with backoff for up to MAX_OUTAGE_S. That time
  is returned as outage_s, so the agent's budget clock can pause while the model is away.
- HTTP errors from a live server: 429 and 5xx are retried MAX_HTTP_RETRIES times, the rest raise LLMError.
  A prompt longer than the context raises ContextFull, so the agent can shorten its conversation.

  python llm.py [base_url] [model] [extra_body]  a tool-call round trip against your endpoint
  e.g. python llm.py http://localhost:8000/v1 "" '{"chat_template_kwargs": {"enable_thinking": true}}'
"""
import http.client, json, os, re, sys, time, urllib.error, urllib.request

BASE_URL = "http://localhost:8000/v1"  # default; override with --base-url or $OPENAI_BASE_URL
MAX_TOKENS = 16384         # per reply, thinking included (capped at a quarter of the context)
DEFAULT_CONTEXT = 32768    # assumed context length when the server does not report one (pass --context)
REQUEST_TIMEOUT = 1800     # seconds; a long thinking reply on a slow server takes many minutes
MAX_OUTAGE_S = 3600        # give up after an hour without an endpoint
MAX_HTTP_RETRIES = 3
# Tool-call text left in a reply's content means the server's parser missed a call: Gemma 4's `<|tool_call>call:NAME{`,
# Qwen's `<tool_call>` / `<function=`. The agent then gets a format reminder instead of a plain nudge.
RAW_TOOL_CALL = re.compile(r"<\|?tool_call>|<function=|\bcall:\w+\{")


class LLMError(Exception):
    def __init__(self, msg, outage=0.0):
        super().__init__(msg)
        self.outage = outage  # seconds of the failed call spent without an endpoint


class ContextFull(LLMError):
    pass


def http_json(url, key, body=None):
    """GET url, or POST body as JSON; returns the parsed JSON reply."""
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
        return json.loads(r.read())


def connect(base_url=None, model=None, context=None, extra_body=None):
    """extra_body: fields merged into every request, for what your model or server needs beyond the standard ones,
    e.g. {"reasoning_effort": "medium"} or {"chat_template_kwargs": {"enable_thinking": true}}."""
    base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or BASE_URL).rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "none")  # never logged
    models = http_json(f"{base_url}/models", key)["data"]
    model = model or models[0]["id"]  # a local server usually serves exactly one model
    listed = next((m for m in models if m["id"] == model), {})
    context = int(context or listed.get("max_model_len") or DEFAULT_CONTEXT)  # vLLM reports max_model_len
    max_tokens = min(MAX_TOKENS, context // 4)
    extra_body = extra_body or {}

    def chat(messages, tools=None, seed=0, extra=None):
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "seed": seed, **extra_body, **(extra or {})}
        if tools:
            body["tools"] = tools
        t_start, outage, errors, wait = time.time(), 0.0, [], 5
        while True:
            t0 = time.time()
            try:
                r = http_json(f"{base_url}/chat/completions", key, body)
                break
            except urllib.error.HTTPError as e:  # the server is up and said no
                text = e.read().decode("utf-8", "replace")[:500]
                msg = f"HTTP {e.code}: {text}"
                if e.code == 400 and any(w in text.lower() for w in ("context", "too long", "max_model_len")):
                    raise ContextFull(msg, outage)
                errors.append(msg)
                if e.code not in (429, 500, 502, 503, 504) or len(errors) > MAX_HTTP_RETRIES:
                    raise LLMError(msg, outage)
                time.sleep(10)
            except (OSError, http.client.HTTPException, ValueError) as e:  # no endpoint, or half an answer
                outage += time.time() - t0
                errors.append(f"{type(e).__name__}: {e}")
                if outage > MAX_OUTAGE_S:
                    raise LLMError(f"endpoint down for {outage:.0f} s: {errors[-1]}", outage)
                time.sleep(wait)
                outage += wait
                wait = min(2 * wait, 120)
        m, u = r["choices"][0]["message"], r.get("usage") or {}
        calls = [dict(id=c["id"], name=c["function"]["name"], arguments=c["function"]["arguments"])
                 for c in m.get("tool_calls") or []]
        return dict(content=m.get("content") or "",
                    reasoning=m.get("reasoning_content") or m.get("reasoning") or "",  # the model's thinking, if any
                    tool_calls=calls, finish_reason=r["choices"][0].get("finish_reason"),
                    usage=dict(prompt=u.get("prompt_tokens", 0), completion=u.get("completion_tokens", 0),
                               cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens")),  # prefix-cache hits
                    latency_s=round(time.time() - t_start - outage, 2), outage_s=round(outage, 1), errors=errors, seed=seed)

    return dict(chat=chat, context=context, max_tokens=max_tokens, name=f"{model} @ {base_url}",
                settings=dict(model=model, base_url=base_url, context=context, max_tokens=max_tokens,
                              extra_body=extra_body, sampling="server defaults"))  # logged in every run's config.json


if __name__ == "__main__":  # the smallest possible agent: one tool call, one tool result, one answer
    a = sys.argv[1:] + [None] * 3
    llm = connect(a[0], a[1] or None, extra_body=json.loads(a[2]) if a[2] else None)
    print("connected:", llm["name"], "| context", llm["context"], "tokens")
    tools = [{"type": "function", "function": {"name": "add", "description": "Add two integers.", "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
    msgs = [{"role": "user", "content": "What is 1234 + 5678? Use the add tool."}]
    r = llm["chat"](msgs, tools)
    print("tool calls:", r["tool_calls"], "| usage", r["usage"], "|", r["latency_s"], "s")
    assert r["tool_calls"], "the model did not call the tool: does the server have tool calling switched on?"
    c = r["tool_calls"][0]
    msgs += [{"role": "assistant", "content": r["content"], "tool_calls": [
                 {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]},
             {"role": "tool", "tool_call_id": c["id"], "content": str(sum(json.loads(c["arguments"]).values()))}]
    print("answer:", llm["chat"](msgs, tools)["content"].strip()[:200])
