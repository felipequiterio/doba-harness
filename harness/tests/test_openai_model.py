"""OpenAIModel: message conversion, request body and reply parsing (no network)."""

from __future__ import annotations

import json
import urllib.error

import pytest

from harness import OpenAIModel, ToolRegistry, run_agent
from harness.tools import calculator_tool


def fake(replies):
    sent = []

    def transport(url, body, timeout):
        sent.append((url, json.loads(json.dumps(body))))
        r = replies[min(len(sent) - 1, len(replies) - 1)]
        if isinstance(r, Exception):
            raise r
        return r
    return transport, sent


def tool_reply(name, args):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": None, "tool_calls": [{"id": "x", "type": "function",
                                          "function": {"name": name, "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}}


def text_reply(text, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": text}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4}}


def test_tool_loop_through_openai_shape():
    transport, sent = fake([tool_reply("calc", {"expr": "2+3"}), text_reply("It is 5.")])
    m = OpenAIModel("big", base_url="https://example/api/v1/", extra_body={"reasoning": {"enabled": False}},
                    transport=transport)
    reg = ToolRegistry()
    reg.register(calculator_tool())
    res = run_agent(m, reg, [{"role": "user", "content": "2+3?"}], temperature=0.2)
    assert res.content == "It is 5." and res.tool_results[0].value == 5.0
    url, body = sent[1]
    assert url == "https://example/api/v1/chat/completions"
    assert body["reasoning"] == {"enabled": False} and body["temperature"] == 0.2 and body["tools"]
    asst, tool = body["messages"][1], body["messages"][2]
    assert asst["tool_calls"][0]["function"] == {"name": "calc", "arguments": '{"expr": "2+3"}'}
    assert tool == {"role": "tool", "tool_call_id": asst["tool_calls"][0]["id"], "content": "5"}


def test_several_calls_get_matching_ids():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {"k": 1}}}]},
            {"role": "tool", "tool_name": "a", "content": "1"}, {"role": "tool", "tool_name": "b", "content": "2"}]
    out = OpenAIModel.convert_messages(msgs)
    ids = [c["id"] for c in out[1]["tool_calls"]]
    assert [m["tool_call_id"] for m in out[2:]] == ids and len(set(ids)) == 2
    assert "tool_name" not in out[2]


def test_truncation_usage_and_bad_arguments():
    transport, _ = fake([text_reply("cut", finish="length")])
    r = OpenAIModel("big", base_url="u", transport=transport).chat([{"role": "user", "content": "x"}])
    assert r.truncated and r.prompt_tokens == 12 and r.completion_tokens == 4
    bad = {"choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}}]}
    transport, _ = fake([bad])
    r = OpenAIModel("big", base_url="u", transport=transport).chat([{"role": "user", "content": "x"}])
    assert r.tool_calls[0].arguments == {"_raw": "{oops"}


def test_retries_rate_limits_but_not_client_errors(monkeypatch):
    import harness.model as hm
    monkeypatch.setattr(hm.time, "sleep", lambda s: None)
    e429 = urllib.error.HTTPError("u", 429, "rate", {}, None)
    transport, sent = fake([e429, {"error": {"message": "upstream"}}, text_reply("ok")])
    assert OpenAIModel("big", base_url="u", transport=transport).chat([{"role": "user", "content": "x"}]).content == "ok"
    assert len(sent) == 3
    e400 = urllib.error.HTTPError("u", 400, "bad", {}, None)
    transport, sent = fake([e400])
    with pytest.raises(urllib.error.HTTPError):
        OpenAIModel("big", base_url="u", transport=transport).chat([{"role": "user", "content": "x"}])
    assert len(sent) == 1


def test_key_from_env_or_file(tmp_path, monkeypatch):
    monkeypatch.delenv("DOBA_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no API key"):
        OpenAIModel("big", base_url="u", api_key_env="DOBA_TEST_KEY", api_key_file=str(tmp_path / "none"))
    f = tmp_path / "key"
    f.write_text("sk-test\n")
    OpenAIModel("big", base_url="u", api_key_env="DOBA_TEST_KEY", api_key_file=str(f))   # no error


def test_seed_is_sent_only_when_set():
    t, sent = fake([text_reply("ok")])
    m = OpenAIModel("g", base_url="http://x/v1", transport=t)
    assert "seed" not in m.request_body([{"role": "user", "content": "hi"}])
    m.seed = 1002
    m.chat([{"role": "user", "content": "hi"}])
    assert sent[0][1]["seed"] == 1002
