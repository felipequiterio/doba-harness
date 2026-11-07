"""OllamaModel: the request it builds and how it reads the reply (no network)."""

from __future__ import annotations

from harness.model import OllamaModel, Reply, ScriptedModel


class FakeTransport:
    def __init__(self, payload):
        self.payload, self.sent = payload, []

    def __call__(self, url, body, timeout):
        self.sent.append((url, body))
        return self.payload


def test_request_carries_format_tools_think_and_options():
    t = FakeTransport({"message": {"content": "{}"}, "done_reason": "stop"})
    m = OllamaModel("qwen3.5:4b", base_url="http://h:11434/v1",
                    options={"num_ctx": 8192, "num_gpu": 99}, transport=t)
    schema = {"type": "object"}
    m.chat([{"role": "user", "content": "hi"}], format=schema, tools=[{"type": "function"}],
           think=False, max_tokens=123, temperature=0.0)
    url, body = t.sent[0]
    assert url == "http://h:11434/api/chat"          # /v1 stripped: native endpoint
    assert body["format"] == schema and body["tools"] == [{"type": "function"}]
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {"num_ctx": 8192, "num_gpu": 99, "num_predict": 123, "temperature": 0.0}
    assert m.num_ctx == 8192


def test_think_none_leaves_the_server_default():
    body = OllamaModel("m").request_body([], think=None)
    assert "think" not in body and "format" not in body and "tools" not in body


def test_reply_separates_thinking_reads_tool_calls_and_truncation():
    t = FakeTransport({"message": {"content": " answer ", "thinking": "hmm",
                                   "tool_calls": [{"function": {"name": "calc", "arguments": {"expr": "1+1"}}},
                                                  {"function": {"name": "calc", "arguments": "{\"expr\": \"2\"}"}}]},
                       "prompt_eval_count": 50, "eval_count": 7, "done_reason": "length"})
    r = OllamaModel("m", transport=t).chat([])
    assert r.content == "answer" and r.thinking == "hmm"
    assert [c.arguments for c in r.tool_calls] == [{"expr": "1+1"}, {"expr": "2"}]
    assert (r.prompt_tokens, r.completion_tokens) == (50, 7)
    assert r.truncated


def test_scripted_model_replays_and_records():
    m = ScriptedModel(["a", Reply(content="b", completion_tokens=3), lambda msgs, kw: f"n={len(msgs)}"])
    assert m.chat([{"role": "user", "content": "x"}]).content == "a"
    assert m.chat([], think=True).completion_tokens == 3
    assert m.chat([{}, {}]).content == "n=2"
    assert m.chat([{}]).content == "n=1"              # last entry repeats
    assert m.calls[1]["think"] is True


def test_seed_goes_into_options_and_overrides_a_configured_one():
    m = OllamaModel("m", options={"num_ctx": 8192, "seed": 5})
    assert m.request_body([])["options"]["seed"] == 5          # unset: options as given
    m.seed = 1001
    assert m.request_body([])["options"]["seed"] == 1001
    assert m.options["seed"] == 5                              # the stored options are not mutated
