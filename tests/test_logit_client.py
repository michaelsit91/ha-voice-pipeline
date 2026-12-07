import math
import pytest
from pipeline.decide import decisions
from pipeline.decide.logit_client import LogitClient


def test_decision_options_are_single_normalised_tokens():
    """Borrowed from SemIf's _slot_ids: a slot that is not one normalised token
    reads 0% and silently turns its decision into a Defer.

    Checked against the alphabets decisions.py actually sends, per question --
    a declared list nothing reads drifts out of date, and letters collide
    across questions without meaning.
    """
    for name, options in (
        ("intent", ["yes", "no"]),
        ("service", list(decisions.SVC_MAP)),
        ("entity", [l.lower() for l in decisions._LETTERS]),
        ("area", [l.lower() for l in decisions._LETTERS]),
    ):
        for opt in options:
            assert opt == opt.strip() != "", f"{name}: {opt!r} carries whitespace"
            assert opt == opt.lower(), f"{name}: {opt!r} is not normalised"
        assert len(set(options)) == len(options), f"{name}: option tokens collide"


@pytest.mark.asyncio
async def test_choose_declares_the_voice_consumer(monkeypatch):
    """vram-manager reads X-Consumer to attribute traffic and to resolve
    priority_class. Without it the gate relies on an unidentified-caller default
    and never appears on the dashboard mesh."""
    seen = {}

    class _Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "yes"}, "logprobs": {
                "content": [{"top_logprobs": [
                    {"token": "yes", "logprob": math.log(0.9)},
                    {"token": "no",  "logprob": math.log(0.1)}]}]}}]}

    class _Client:
        async def post(self, url, headers=None, json=None):
            seen["headers"] = headers
            seen["json"] = json
            return _Resp()

    c = LogitClient("http://x", "qwen3.5-4b")
    monkeypatch.setattr(c, "_get_client", lambda: _Client())
    await c.choose("sys", "user", ["yes", "no"])
    assert seen["headers"]["X-Consumer"] == "ha-voice-pipeline"


@pytest.mark.asyncio
async def test_choose_returns_probabilities_for_the_requested_options(monkeypatch):
    class _Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "Yes"}, "logprobs": {
                "content": [{"top_logprobs": [
                    {"token": "Yes",  "logprob": math.log(0.5)},
                    {"token": " yes", "logprob": math.log(0.4)},
                    {"token": "no",   "logprob": math.log(0.1)}]}]}}]}

    class _Client:
        async def post(self, url, headers=None, json=None): return _Resp()

    c = LogitClient("http://x", "m")
    monkeypatch.setattr(c, "_get_client", lambda: _Client())
    choice = await c.choose("sys", "user", ["yes", "no"])
    # Case and leading-space variants accumulate onto the same option.
    assert choice.top == "yes"
    assert choice.probs["yes"] == pytest.approx(90.0, abs=0.1)
    assert choice.probs["no"] == pytest.approx(10.0, abs=0.1)


@pytest.mark.asyncio
async def test_choose_requests_exactly_one_token_and_no_thinking(monkeypatch):
    seen = {}

    class _Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "a"}, "logprobs":
                                 {"content": [{"top_logprobs": []}]}}]}

    class _Client:
        async def post(self, url, headers=None, json=None):
            seen.update(json); return _Resp()

    c = LogitClient("http://x", "m")
    monkeypatch.setattr(c, "_get_client", lambda: _Client())
    await c.choose("sys", "user", ["a"])
    assert seen["max_tokens"] == 1 and seen["temperature"] == 0
    assert seen["logprobs"] is True and seen["top_logprobs"] == 10
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
