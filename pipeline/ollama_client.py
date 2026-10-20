import os, httpx
from pipeline._http import PooledClient

# Identity for the vram-manager proxy: attributes traffic on the dashboard mesh.
# ha-voice-pipeline keeps voice priority (priority_class=voice in consumers.json).
_CONSUMER_NAME = os.getenv("OLLAMA_CONSUMER", "ha-voice-pipeline")

class OllamaClient(PooledClient):
    # A planned response is a small JSON object — a few hundred tokens at most.
    # Without a cap the model occasionally runs away and blows past the client
    # timeout, which surfaces as a failed voice command rather than a slow one.
    # Capping turns that worst case into a bounded, recoverable response.
    _DEFAULT_NUM_PREDICT = 1024

    def __init__(self, ollama_url: str, model: str):
        self.url   = ollama_url.rstrip("/")
        self.model = model
        self._num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        self._num_predict = int(os.getenv("OLLAMA_NUM_PREDICT",
                                          str(self._DEFAULT_NUM_PREDICT)))
        self._client: httpx.AsyncClient | None = None
        self._loop: object | None = None
        self._client_timeout = 60

    async def chat(self, system: str, user: str, format: dict | str | None = None) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        # Thinking stays off: on a voice request it ran 17-65 s.
        body: dict = {"model": self.model, "messages": messages,
                      "stream": False, "think": False,
                      "keep_alive": -1,
                      "options": {"num_ctx": self._num_ctx,
                                  "num_predict": self._num_predict}}
        if format is not None:
            body["format"] = format
        r = await self._get_client().post(f"{self.url}/api/chat", json=body,
                                          headers={"X-Consumer": _CONSUMER_NAME})
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
