import asyncio, json, logging, os, time, uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pipeline.ha_client import HAClient
from pipeline.llm_client import LLMClient
from pipeline.music_assistant_client import MusicAssistantClient
from pipeline import music_watchdog
from pipeline.runner import run_pipeline
from pipeline.spotify_search import SpotifySearch
from pipeline.decide.logit_client import LogitClient

# ── Logging with local timezone ──────────────────────────────────────────────
_TZ = timezone(timedelta(hours=int(os.getenv("TZ_OFFSET_HOURS", "0"))))

class _LocalFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created, tz=_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

_handler = logging.StreamHandler()
_handler.setFormatter(_LocalFormatter("%(asctime)s | %(levelname)s | %(message)s"))
log = logging.getLogger("pipeline")
log.setLevel(logging.INFO)
log.addHandler(_handler)
log.propagate = False


# vram-manager mounts its inference proxy here; it serves the LLM-shaped API
# (/api/chat, /api/version, /api/ps) backed by llama.cpp.
_VRAM_PROXY_PATH = "/llm"


def _resolve_llm_url(vram_manager_url: str, llm_url: str) -> str:
    """Return the effective inference URL: proxy path when VRAM_MANAGER_URL is set."""
    if vram_manager_url:
        return f"{vram_manager_url.rstrip('/')}{_VRAM_PROXY_PATH}"
    return llm_url


_ha = HAClient(
    os.getenv("HA_URL", ""),
    os.getenv("HA_TOKEN", ""),
)
_VRAM_MANAGER_URL = os.environ.get("VRAM_MANAGER_URL", "").rstrip("/")
_EFFECTIVE_LLM_URL = _resolve_llm_url(
    _VRAM_MANAGER_URL, os.environ.get("LLM_URL", "")
)
_llm = LLMClient(
    _EFFECTIVE_LLM_URL,
    os.getenv("MODEL", "default"),
)
_ma = MusicAssistantClient(
    os.getenv("HA_URL",             ""),
    os.getenv("HA_TOKEN",           ""),
    os.getenv("MA_CONFIG_ENTRY_ID", ""),
)

# Fuzzy music search rides on MA's search service (MA owns the Spotify auth;
# the pipeline never refreshes Spotify tokens itself — that revokes the chain).
_spotify_search = SpotifySearch(_ma)

# OpenJev gate: logprob calls via VRAM manager proxy (OpenAI /v1/ format)
_JEV_LLM_URL = os.getenv("JEV_LLM_URL",
    f"{_VRAM_MANAGER_URL}{_VRAM_PROXY_PATH}" if _VRAM_MANAGER_URL else os.environ.get("LLM_URL", ""))
_JEV_MODEL   = os.getenv("JEV_MODEL", "qwen3.5-4b")
_JEV_TOKEN   = os.getenv("VRAM_MANAGER_TOKEN", "")
_jev = LogitClient(_JEV_LLM_URL, _JEV_MODEL, _JEV_TOKEN)

_MAX_TRANSCRIPT_CHARS = 500


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """One-time warmup on startup. GPU clock is locked by systemd nvidia-clocks.service,
    so no periodic keepalive needed — wyoming-voice fires AudioStart warmup per command."""
    if not os.getenv("HA_URL"):
        raise RuntimeError("HA_URL environment variable is required")
    if not _EFFECTIVE_LLM_URL:
        # _resolve_llm_url ignores LLM_URL entirely when VRAM_MANAGER_URL is set,
        # so requiring LLM_URL demands a variable nothing reads.
        raise RuntimeError("LLM_URL (or VRAM_MANAGER_URL) is required")
    import httpx
    try:
        async with httpx.AsyncClient(timeout=30) as c:
            await c.post(f"{_llm.url}/api/chat",
                         json={"model": _llm.model, "messages": [], "keep_alive": -1,
                               # LLM keys a resident model on its context size, so warming
                               # at any other num_ctx loads a second instance and the first
                               # real command pays the load cost anyway.
                               "options": {"num_ctx": _llm._num_ctx}})
    except Exception:
        pass
    # Discover satellite → MA player map
    try:
        await _ma.discover()
        log.info("MUSIC | satellite_map: %s", _ma._satellite_map)
    except Exception as e:
        log.warning("MUSIC | discovery failed at startup: %s", e)
    watchdog = asyncio.create_task(music_watchdog.watchdog(_ma, _ha))
    yield
    # Graceful shutdown: close pooled HTTP clients
    watchdog.cancel()
    await _ha.close()
    await _llm.close()
    await _ma.close()
    await _jev.close()


app = FastAPI(lifespan=_lifespan)


def _require_api_key(request: Request) -> None:
    """FastAPI dependency: enforce the API key when the API_KEY env var is set."""
    api_key = os.getenv("API_KEY", "").strip()
    if not api_key:
        return
    # Home Assistant reaches us through an OpenAI-compatible client, which sends
    # the key as "Authorization: Bearer <key>" and never as X-API-Key. Accepting
    # only the latter would reject every real voice command.
    authorization = request.headers.get("Authorization", "")
    bearer = authorization[7:].strip() if authorization[:7].lower() == "bearer " else ""
    if api_key not in (request.headers.get("X-API-Key", ""), bearer):
        raise HTTPException(status_code=401,
                            detail="invalid or missing API key "
                                   "(X-API-Key or Authorization: Bearer)")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/deep")
async def health_deep():
    """Probe HA and LLM reachability.

    Returns 503 on degraded/down so `curl -sf` — and therefore the container
    healthcheck — fails on it. A body-only verdict let a 20-day dependency
    outage report healthy the whole time."""
    import httpx as _httpx
    results: dict = {}

    async def _probe(name: str, url: str, headers: dict | None = None) -> None:
        try:
            async with _httpx.AsyncClient(timeout=4) as c:
                r = await c.get(url, headers=headers or {})
                r.raise_for_status()
            results[name] = {"status": "ok"}
        except Exception as exc:
            results[name] = {"status": "error", "detail": str(exc)[:120]}

    await asyncio.gather(
        _probe("ha",     f"{_ha._url}/api/",  _ha._hdrs),
        _probe("llm", f"{_llm.url}/api/version"),
    )

    all_ok   = all(v["status"] == "ok"    for v in results.values())
    all_down = all(v["status"] == "error" for v in results.values())
    overall  = "ok" if all_ok else ("down" if all_down else "degraded")
    return JSONResponse({"status": overall, "components": results},
                        status_code=200 if all_ok else 503)


@app.get("/v1/models")
async def list_models():
    model_id = os.getenv("MODEL", "default")
    return {
        "object": "list",
        "data": [{"id": model_id, "object": "model", "owned_by": "local"}],
    }


@app.get("/status")
async def status():
    """Internal runtime state: model, satellite map, feature flags."""
    return {
        "model":                os.getenv("MODEL", "default"),
        "satellite_map":          _ma._satellite_map,
        "spotify_search_enabled": bool(_ma._config_entry_id),
        "music_search_healthy":   music_watchdog.health["healthy"],
        "vram_manager_url":       _VRAM_MANAGER_URL or None,
    }


@app.post("/reload", dependencies=[Depends(_require_api_key)])
async def reload():
    """Re-run Music Assistant satellite discovery without container restart."""
    _ha.clear_cache()
    await _ma.discover()
    log.info("RELOAD | satellite_map refreshed: %s", _ma._satellite_map)
    return {"satellite_map": _ma._satellite_map}


@app.post("/v1/chat/completions", dependencies=[Depends(_require_api_key)])
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)
    messages = body.get("messages", [])
    stream   = body.get("stream", False)

    def _extract_text(content):
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
            return " ".join(parts).strip()
        return str(content).strip()

    transcript = next(
        (_extract_text(m["content"]) for m in reversed(messages) if m.get("role") == "user"),
        "",
    )
    if not transcript:
        return JSONResponse({"error": "no user message"}, status_code=400)

    if len(transcript) > _MAX_TRANSCRIPT_CHARS:
        return JSONResponse({"error": "transcript too long"}, status_code=400)

    t0 = time.perf_counter()
    log.info("IN  | %r", transcript)
    satellite = request.query_params.get("satellite")
    try:
        text = await run_pipeline(
            transcript, _ha, _llm, _jev,
            ma=_ma, satellite=satellite,
            spotify_search=_spotify_search,
        )
    except Exception:
        log.exception("PIPELINE | unhandled error for %r", transcript)
        text = "Sorry, something went wrong."
    log.info("OUT | %.2fs | %r", time.perf_counter() - t0, text)
    cid      = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    model_id = os.getenv("MODEL", "default")
    ts       = int(time.time())

    if stream:
        async def event_stream():
            chunk = {
                "id": cid, "object": "chat.completion.chunk", "created": ts,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                             "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            done_chunk = {
                "id": cid, "object": "chat.completion.chunk", "created": ts,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return {
        "id":      cid,
        "object":  "chat.completion",
        "created": ts,
        "model":   model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage":   {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
