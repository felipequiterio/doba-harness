"""Model clients. The harness talks to one interface:

    model.chat(messages, *, format=None, tools=None, think=None,
               max_tokens=None, temperature=None) -> Reply

- `format`: a JSON schema. Ollama turns it into a grammar and the reply
  *cannot* be anything but matching JSON (constrained decoding). This is what
  replaces the eval-era text protocols (`CALC:` / `FINAL_ANSWER:` lines) and
  the parsing bugs that came with them.
- `tools`: native tool specs (`ToolRegistry.specs()`); calls come back as
  structured `Reply.tool_calls`, never as text to parse.
- `think`: per call. The reasoning comes back in `Reply.thinking`, separate
  from `Reply.content`; the harness acts only on `content`.

`Reply.done_reason == "length"` means the output hit `max_tokens`: the caller
must treat the content as cut off, never as complete.

`OllamaModel` uses Ollama's native /api/chat (the OpenAI-compatible shim drops
`think`, `format` schemas and `options`). `OpenAIModel` talks to any
OpenAI-compatible /chat/completions endpoint (OpenRouter, OpenAI, vLLM), for
reference runs against a big hosted model. `ScriptedModel` replays canned
replies for tests and stub runs.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Union


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    done_reason: str = "stop"

    @property
    def truncated(self) -> bool:
        """Output stopped at the token cap, not because the model finished."""
        return self.done_reason == "length"


class Model(Protocol):
    name: str
    num_ctx: Optional[int]

    def chat(self, messages: list[dict[str, Any]], *, format: Optional[dict] = None,
             tools: Optional[list[dict]] = None, think: Optional[bool] = None,
             max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> Reply: ...


Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]


def _http_post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class OllamaModel:
    """Ollama /api/chat, non-streaming.

    `options` go to Ollama as-is (num_ctx, num_gpu, ...). Per-call
    `max_tokens` / `temperature` override `num_predict` / `temperature` there.
    `seed`, when set, goes in as options["seed"]: with the same seed and the
    same prompt, sampling on one machine normally draws the same tokens, so two
    conditions run with one seed differ mostly where their prompts or tool
    results differ.
    `num_ctx` is read from `options` so callers can compare each call's
    context against it: Ollama does not fail when a prompt exceeds num_ctx,
    it silently drops the start of the prompt.
    """

    def __init__(self, name: str, *, base_url: str = "http://localhost:11434",
                 options: Optional[dict[str, Any]] = None, keep_alive: Optional[str] = "30m",
                 timeout_s: float = 600.0, default_max_tokens: int = 4096,
                 transport: Optional[Transport] = None):
        self.name = name
        base = base_url.rstrip("/")
        self.base_url = base[:-3] if base.endswith("/v1") else base
        self.options = dict(options or {})
        self.seed: Optional[int] = None
        self.keep_alive = keep_alive
        self.timeout_s = timeout_s
        self.default_max_tokens = default_max_tokens
        self._post = transport or _http_post

    @property
    def num_ctx(self) -> Optional[int]:
        v = self.options.get("num_ctx")
        return int(v) if v else None

    def request_body(self, messages: list[dict[str, Any]], *, format: Optional[dict] = None,
                     tools: Optional[list[dict]] = None, think: Optional[bool] = None,
                     max_tokens: Optional[int] = None,
                     temperature: Optional[float] = None) -> dict[str, Any]:
        options = dict(self.options)
        options["num_predict"] = max_tokens or options.get("num_predict") or self.default_max_tokens
        if temperature is not None:
            options["temperature"] = temperature
        if self.seed is not None:
            options["seed"] = int(self.seed)
        body: dict[str, Any] = {"model": self.name, "messages": messages, "stream": False,
                                "options": options}
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        if think is not None:
            body["think"] = bool(think)
        if format is not None:
            body["format"] = format
        if tools:
            body["tools"] = tools
        return body

    def chat(self, messages: list[dict[str, Any]], *, format: Optional[dict] = None,
             tools: Optional[list[dict]] = None, think: Optional[bool] = None,
             max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> Reply:
        body = self.request_body(messages, format=format, tools=tools, think=think,
                                 max_tokens=max_tokens, temperature=temperature)
        t0 = time.monotonic()
        payload = self._post(self.base_url + "/api/chat", body, self.timeout_s)
        latency = time.monotonic() - t0
        msg = payload.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):           # some servers send a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(name=str(fn.get("name") or ""), arguments=args))
        return Reply(content=(msg.get("content") or "").strip(),
                     thinking=(msg.get("thinking") or "").strip(),
                     tool_calls=calls,
                     prompt_tokens=int(payload.get("prompt_eval_count") or 0),
                     completion_tokens=int(payload.get("eval_count") or 0),
                     latency_s=latency,
                     done_reason=str(payload.get("done_reason") or "stop"))

    def warmup(self) -> bool:
        """Load the model (an empty-messages request) so the first timed call
        doesn't pay for it. Best-effort: returns False if Ollama is down."""
        body = {"model": self.name, "messages": [], "stream": False, "options": self.options}
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        try:
            self._post(self.base_url + "/api/chat", body, self.timeout_s)
            return True
        except Exception:
            return False


class OpenAIModel:
    """An OpenAI-compatible /chat/completions endpoint, non-streaming.

    The harness's messages use Ollama's shape (tool calls with dict arguments,
    `tool` messages matched by order); they are converted here: every tool
    call gets an id, arguments become JSON strings, and each `tool` message
    answers the next pending id. `format` becomes a `json_schema`
    response_format. `extra_body` is merged into every request (e.g.
    OpenRouter's `reasoning` settings). The API key is read from the
    environment variable `api_key_env`, or else from the file `api_key_file`
    (one line), at construction; it is never logged. `seed`, when set, is sent
    as the request's `seed` (providers honour it on a best-effort basis).
    Rate limits and 5xx errors are retried with backoff.
    """

    num_ctx: Optional[int] = None

    def __init__(self, name: str, *, base_url: str, api_key_env: Optional[str] = None,
                 api_key_file: Optional[str] = None, extra_body: Optional[dict[str, Any]] = None, timeout_s: float = 300.0,
                 default_max_tokens: int = 2048, retries: int = 4,
                 transport: Optional[Transport] = None):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.extra_body = dict(extra_body or {})
        self.seed: Optional[int] = None
        self.timeout_s = timeout_s
        self.default_max_tokens = default_max_tokens
        self.retries = retries
        key = os.environ.get(api_key_env) if api_key_env else None
        if not key and api_key_file and os.path.isfile(os.path.expanduser(api_key_file)):
            with open(os.path.expanduser(api_key_file)) as fh:
                key = fh.read().strip() or None
        if (api_key_env or api_key_file) and not key and transport is None:
            raise RuntimeError(f"no API key: set {api_key_env or '(env)'} or write it to {api_key_file or '(file)'}")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        def post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        self._post = transport or post

    @staticmethod
    def convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pending: list[str] = []
        n = 0
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                calls = []
                for c in m.get("tool_calls") or []:
                    fn = c.get("function") or {}
                    n += 1
                    cid = f"call_{n}"
                    args = fn.get("arguments")
                    calls.append({"id": cid, "type": "function",
                                  "function": {"name": fn.get("name"),
                                               "arguments": args if isinstance(args, str)
                                               else json.dumps(args or {}, ensure_ascii=False)}})
                if calls:
                    msg["tool_calls"] = calls
                    pending = [c["id"] for c in calls]
                out.append(msg)
            elif role == "tool":
                cid = pending.pop(0) if pending else f"call_orphan_{len(out)}"
                out.append({"role": "tool", "tool_call_id": cid, "content": str(m.get("content") or "")})
            else:
                out.append({"role": role, "content": m.get("content") or ""})
        return out

    def request_body(self, messages: list[dict[str, Any]], *, format: Optional[dict] = None,
                     tools: Optional[list[dict]] = None, think: Optional[bool] = None,
                     max_tokens: Optional[int] = None,
                     temperature: Optional[float] = None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.name, "messages": self.convert_messages(messages),
                                "max_tokens": max_tokens or self.default_max_tokens, **self.extra_body}
        if temperature is not None:
            body["temperature"] = temperature
        if self.seed is not None:
            body["seed"] = int(self.seed)
        if tools:
            body["tools"] = tools
        if format is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": format}}
        return body

    def chat(self, messages: list[dict[str, Any]], *, format: Optional[dict] = None,
             tools: Optional[list[dict]] = None, think: Optional[bool] = None,
             max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> Reply:
        body = self.request_body(messages, format=format, tools=tools, think=think,
                                 max_tokens=max_tokens, temperature=temperature)
        t0 = time.monotonic()
        for attempt in range(self.retries + 1):
            try:
                payload = self._post(self.base_url + "/chat/completions", body, self.timeout_s)
                if not payload.get("choices"):          # e.g. an upstream error object
                    raise RuntimeError(f"no choices: {str(payload.get('error'))[:200]}")
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError) as e:
                code = getattr(e, "code", None)
                if attempt >= self.retries or (code is not None and code < 500 and code != 429):
                    raise
                time.sleep(2 * 2 ** attempt)
        latency = time.monotonic() - t0
        choice = (payload.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(name=str(fn.get("name") or ""), arguments=args))
        usage = payload.get("usage") or {}
        return Reply(content=(msg.get("content") or "").strip(),
                     thinking=(msg.get("reasoning") or "").strip(),
                     tool_calls=calls,
                     prompt_tokens=int(usage.get("prompt_tokens") or 0),
                     completion_tokens=int(usage.get("completion_tokens") or 0),
                     latency_s=latency,
                     done_reason={"length": "length"}.get(choice.get("finish_reason"), "stop"))

    def warmup(self) -> bool:
        return True


Script = Union[str, Reply, Callable[[list[dict[str, Any]], dict[str, Any]], Union[str, Reply]]]


class ScriptedModel:
    """Replays `script` in order; a callable entry is called with
    (messages, call_kwargs) and returns a str or a Reply. When the script runs
    out, the last entry repeats. Every call is recorded in `.calls`.

    Token counts for str entries are estimated at ~4 chars per token so traces
    and budgets have non-zero numbers to work with."""

    def __init__(self, script: list[Script], *, name: str = "scripted",
                 num_ctx: Optional[int] = None):
        if not script:
            raise ValueError("script must not be empty")
        self.script = list(script)
        self.name = name
        self.num_ctx = num_ctx
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Reply:
        self.calls.append({"messages": [dict(m) for m in messages], **kw})
        entry = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        out = entry(messages, kw) if callable(entry) else entry
        if isinstance(out, Reply):
            return out
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        return Reply(content=out, prompt_tokens=max(1, prompt_chars // 4),
                     completion_tokens=max(1, len(out) // 4), latency_s=1e-4)
