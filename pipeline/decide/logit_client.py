"""One forward pass, one token, option probabilities out.

The technique is SemIf's (https://github.com/TheoLeeCJ/SemIf, MIT): read the
option logits for a decision rather than generating text and parsing it back.
This is an independent implementation over HTTP -- nothing is vendored, and no
model is loaded in-process.

Measured on this stack, the top-10 truncation is not a limitation: probability
mass inside the top 10 was 99.8-100% on every decision, so restricting the
softmax to declared options would change readings by rounding error.
"""
import math
import os
from dataclasses import dataclass

import httpx

from pipeline._http import PooledClient

# Identity for the vram-manager proxy. It attributes traffic on the dashboard
# mesh and resolves priority_class (voice, per consumers.json). Without it the
# gate is an unidentified caller -- which does keep voice semantics today by
# default, but by accident rather than declaration, and never shows up in
# monitor.note_consumer().
_CONSUMER_NAME = os.getenv("OLLAMA_CONSUMER", "ha-voice-pipeline")

# Every answer token any decision reads a probability for. Asserted at import
# via the test suite; see SemIf's _slot_ids contract.
# Letters, not digits. Measured on the live 4B, max_tokens:1 returns only the
# first token, so a two-digit option is unreachable AND aliases onto the
# single-digit one: "set volume to 40 percent" read '1'=99.3% for option 10.
ANSWER_SLOTS: tuple[str, ...] = ("yes", "no", *tuple("abcdefghijk"))


@dataclass(frozen=True)
class Choice:
    top: str                    # highest-probability token, normalised
    probs: dict[str, float]     # percentage per requested option


class LogitClient(PooledClient):
    def __init__(self, base_url: str, model: str, api_token: str = ""):
        self.url = base_url.rstrip("/")
        self.model = model
        self._hdrs = {"Content-Type": "application/json",
                      "X-Consumer": _CONSUMER_NAME}
        if api_token:
            self._hdrs["Authorization"] = f"Bearer {api_token}"
        self._client: httpx.AsyncClient | None = None
        self._loop: object | None = None
        self._client_timeout = 20.0

    async def choose(self, system: str, user: str, options: list[str]) -> Choice:
        r = await self._get_client().post(
            f"{self.url}/v1/chat/completions",
            headers=self._hdrs,
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 10,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        r.raise_for_status()
        c = r.json()["choices"][0]
        entries = c.get("logprobs", {}).get("content", [])

        # Accumulate mass per option: "Yes", " yes" and "yes" are one answer.
        raw: dict[str, float] = {}
        if entries:
            for t in entries[0].get("top_logprobs", []):
                tok = t["token"].strip().lower()
                raw[tok] = raw.get(tok, 0.0) + math.exp(t["logprob"]) * 100

        probs = {opt: round(raw.get(opt, 0.0), 1) for opt in options}
        top = max(probs, key=probs.get) if any(probs.values()) else \
            c["message"]["content"].strip().lower()
        return Choice(top=top, probs=probs)
