"""OpenJev-style intent gate for ha-voice-pipeline.

Replaces fast_intent.py with a 1-4 sequential logprob calls to the same
qwen3.5-4b model already loaded in llama-router. No separate model or VRAM cost.

Decision tree:
  Call A: directed vs background
    → background ≥ JEV_BG_THRESHOLD%   : IGNORE
    → directed   < JEV_DIR_THRESHOLD%  : PLANNER (uncertain)
  Call B: single device vs multiple/area
    → multiple   ≥ JEV_MULTI_THRESHOLD%: PLANNER (multi-device → planner handles)
  Calls C+D: entity + service
    → entity     < JEV_ENT_THRESHOLD%  : PLANNER (uncertain)
    → service    == play_media          : PLANNER (needs URI from music search)
    → entity domain == climate          : PLANNER (set_temperature not in service list)
    → otherwise                         : EXECUTE

All exceptions fall through to PLANNER — gate failure is never user-visible.
"""
import logging, math, os
import httpx
from dataclasses import dataclass, field
from pipeline._http import PooledClient

log = logging.getLogger("pipeline")

# ── Thresholds (tunable without rebuild) ────────────────────────────────────
_BG_THRESHOLD    = int(os.getenv("JEV_BG_THRESHOLD",   "80"))  # no% → IGNORE
_CMD_THRESHOLD   = int(os.getenv("JEV_CMD_THRESHOLD",  "70"))  # yes% → continue (else PLANNER)
_MULTI_THRESHOLD = int(os.getenv("JEV_MULTI_THRESHOLD","35"))  # group% → PLANNER
_ENT_THRESHOLD   = int(os.getenv("JEV_ENT_THRESHOLD",  "80"))  # entity confidence → EXECUTE

# ── Domains the gate never handles directly ──────────────────────────────────
# climate: set_temperature needs a parameter not in the gate's service list.
# music_assistant: handled by the existing _run_music_step executor path.
_PLANNER_DOMAINS = frozenset({"climate", "music_assistant"})

# ── Service list ─────────────────────────────────────────────────────────────
# play_media is listed so the model can identify music intent, but it always
# routes to PLANNER (needs SpotifySearch + URI — cannot direct-execute).
_SERVICES = [
    ("1", "turn_on",    "Explicitly turn ON (user said: on, start, open, enable, activate)"),
    ("2", "turn_off",   "Explicitly turn OFF (user said: off, stop, close, kill, dim, disable, shut)"),
    ("3", "toggle",     "Toggle without direction (user said: toggle, switch — NOT turn on/off)"),
    ("4", "get_state",  "Query current state (user said: is it on, what is, check, status)"),
    ("5", "volume_up",  "Volume up (user said: louder, increase volume, volume up, turn up)"),
    ("6", "volume_down","Volume down (user said: quieter, lower volume, volume down, turn down)"),
    ("7", "media_stop", "Stop media (user said: stop music, stop playing, stop that)"),
    ("8", "media_pause","Pause media (user said: pause, pause that, pause the music)"),
    ("9", "play_media", "Play music (user said: play, put on, queue up)"),
]
_SVC_LIST_STR = "\n".join(f"{k}) {label}" for k, _, label in _SERVICES)
_SVC_MAP = {k: svc for k, svc, _ in _SERVICES}

# ── System prompts ────────────────────────────────────────────────────────────
_INTENT_SYS = (
    "Smart home command detector. Known devices: {device_names}. "
    "Reply yes if the transcript is a command or question addressed to a smart home assistant "
    "about one of these devices. "
    "Reply no if it is background speech: past-tense narrative, third-party conversation, "
    "TV or movie dialogue, song lyrics, or speech not addressed to the assistant. "
    "Reply with ONLY one word: yes or no."
)

# Deliberately NOT a yes/no question. Measured on this model, a yes/no scope
# prompt is pure acquiescence bias: "yes if single" and "yes if multiple" both
# answered yes ~100% of the time, so the call carried no signal and every
# room-wide command executed on one arbitrary device. The single/group token
# pair separates cleanly (group >=56%, single <=10% across the test set).
_SCOPE_SYS = "Answer with ONLY one word: single or group."

_ENTITY_SYS = (
    "Match a smart home voice command to exactly ONE specific device. "
    "Reply with ONLY the letter of the best matching device. "
    "If STT has garbled the name, pick the closest sounding device."
)

_SERVICE_SYS = (
    "Identify the action in a smart home voice command. "
    "Reply with ONLY the number of the best matching action."
)


# Services that target the satellite's media player — no entity selection needed.
_MEDIA_PLAYER_SERVICES = frozenset({"volume_up", "volume_down", "media_stop", "media_pause"})


@dataclass
class GateResult:
    decision: str            # "IGNORE" | "EXECUTE" | "PLANNER"
    entity_id: str = ""
    domain: str = ""
    service: str = ""
    needs_ma_player: bool = False  # True → runner injects ma.resolve_player(satellite)
    reason: str = ""         # for logging


class JevClient(PooledClient):
    """Thin OpenAI-format client for logprob calls to llama-router."""

    def __init__(self, base_url: str, model: str, api_token: str = ""):
        self.url   = base_url.rstrip("/")
        self.model = model
        self._hdrs = {"Content-Type": "application/json"}
        if api_token:
            self._hdrs["Authorization"] = f"Bearer {api_token}"
        self._client: httpx.AsyncClient | None = None
        self._loop: object | None = None
        self._client_timeout = 20.0

    async def logprob1(
        self,
        system: str,
        user: str,
        targets: list[str],
    ) -> tuple[str, dict[str, float]]:
        """One logprob call. Returns (top_token_lower, {target: probability_%})."""
        r = await self._get_client().post(
            f"{self.url}/v1/chat/completions",
            headers=self._hdrs,
            json={
                "model":   self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                "max_tokens":  1,
                "logprobs":    True,
                "top_logprobs": 10,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        r.raise_for_status()
        c = r.json()["choices"][0]
        top = c["message"]["content"].strip().lower()
        lp  = c.get("logprobs", {}).get("content", [])

        # Accumulate probability mass for each target (case-insensitive, with/without space)
        raw: dict[str, float] = {}
        if lp:
            for t in lp[0].get("top_logprobs", []):
                tok = t["token"].strip().lower()
                raw[tok] = raw.get(tok, 0.0) + math.exp(t["logprob"]) * 100

        return top, {tgt: round(raw.get(tgt, 0.0), 1) for tgt in targets}


def _sanitise_name(name: str) -> str:
    """Strip characters that could break prompt structure."""
    # Remove newlines, carriage returns, and the pattern 'X)' at start of a segment
    import re
    name = name.replace("\n", " ").replace("\r", " ")
    name = re.sub(r"\b[A-Z]\)", "", name)
    return name.strip()[:40]


def _build_entity_list(entities: list[dict]) -> tuple[list[tuple[str, str, str]], str]:
    """
    Map up to 10 entities to letters A-J.
    Excludes planner-only domains (climate, music_assistant).
    Returns ([(letter, entity_id, name), ...], prompt_string).
    """
    letters = "ABCDEFGHIJ"
    allowed = [e for e in entities if e["entity_id"].split(".")[0] not in _PLANNER_DOMAINS]
    capped  = allowed[:len(letters)]
    mapping = [(letters[i], e["entity_id"], _sanitise_name(e["name"]))
               for i, e in enumerate(capped)]
    prompt  = "\n".join(f"{ltr}) {name}" for ltr, _, name in mapping)
    return mapping, prompt


async def jev_gate(
    transcript: str,
    entities: list[dict],
    client: JevClient,
) -> GateResult:
    """
    Run the OpenJev intent gate.
    Always returns a GateResult — never raises. Exceptions → PLANNER.
    """
    try:
        return await _gate(transcript, entities, client)
    except Exception as exc:
        log.warning("JEV | gate error, fallthrough to planner: %s", exc)
        return GateResult(decision="PLANNER", reason="gate_error")


async def _gate(transcript: str, entities: list[dict], client: JevClient) -> GateResult:
    entity_map, entity_list_str = _build_entity_list(entities)
    if not entity_map:
        return GateResult(decision="PLANNER", reason="no_gateable_entities")

    device_names = ", ".join(name for _, _, name in entity_map)

    # Asked one at a time, on purpose. Measured on this stack, llama-router
    # serialises concurrent requests onto a single upstream instance whatever
    # --parallel says: asyncio.gather finished in 429 ms against 432 ms for a
    # plain loop, and firing 2 calls at once was slower than running them back
    # to back. Since concurrency buys nothing, asking in order is strictly
    # better -- a settled answer stops the remaining calls from running at all,
    # so background speech costs one call instead of three.

    # ── Call A: is this addressed to the assistant at all? ──────────────────
    _, a_probs = await client.logprob1(
        _INTENT_SYS.format(device_names=device_names),
        f"Transcript: {transcript}",
        ["yes", "no"],
    )
    cmd_conf = a_probs.get("yes", 0.0)
    bg_conf  = a_probs.get("no",  0.0)

    if bg_conf >= _BG_THRESHOLD:
        log.info("JEV | A:background(%.0f%%) → IGNORE", bg_conf)
        return GateResult(decision="IGNORE", reason=f"background_{bg_conf:.0f}pct")

    if cmd_conf < _CMD_THRESHOLD:
        log.info("JEV | A:command(%.0f%%) < threshold → PLANNER", cmd_conf)
        return GateResult(decision="PLANNER", reason=f"low_cmd_{cmd_conf:.0f}pct")

    # ── Call B: one device, or a group the planner should handle? ──────────
    _, b_probs = await client.logprob1(
        _SCOPE_SYS,
        f"Devices in the home:\n{entity_list_str}\n\n"
        f'Voice command: "{transcript}"\n\n'
        f"Is the target a single named device, or a group "
        f"(room, all of a type, several)?",
        ["single", "group"],
    )
    multi_conf = b_probs.get("group", 0.0)

    if multi_conf >= _MULTI_THRESHOLD:
        log.info("JEV | B:multiple(%.0f%%) → PLANNER", multi_conf)
        return GateResult(decision="PLANNER", reason=f"multi_{multi_conf:.0f}pct")

    # ── Call D: which service? (decides whether an entity is needed at all) ─
    svc_top, _ = await client.logprob1(
        _SERVICE_SYS,
        f"Transcript: {transcript}\n\nActions:\n{_SVC_LIST_STR}\n\nBest match number:",
        list(_SVC_MAP.keys()),
    )
    service = _SVC_MAP.get(svc_top, "")

    if not service:
        log.info("JEV | D:unknown service token %r → PLANNER", svc_top)
        return GateResult(decision="PLANNER", reason=f"unknown_service_{svc_top!r}")

    # play_media needs SpotifySearch+URI — always use planner
    if service == "play_media":
        log.info("JEV | D:play_media → PLANNER (needs music search)")
        return GateResult(decision="PLANNER", reason="play_media")

    # Media-player services: skip entity selection, inject satellite's MA player at runtime
    if service in _MEDIA_PLAYER_SERVICES:
        log.info(
            "JEV | A:cmd(%.0f%%) B:single(%.0f%%) D:%s → EXECUTE (MA player)",
            cmd_conf, 100 - multi_conf, service,
        )
        return GateResult(
            decision="EXECUTE",
            entity_id="",          # runner resolves via ma.resolve_player(satellite)
            domain="media_player",
            service=service,
            needs_ma_player=True,
        )

    # ── Call C: entity selection (only for device-targeted services) ──────────
    ent_top, ent_probs = await client.logprob1(
        _ENTITY_SYS,
        f"Transcript: {transcript}\n\nDevices:\n{entity_list_str}\n\nBest match letter:",
        [ltr.lower() for ltr, _, _ in entity_map],
    )
    ent_conf = max(ent_probs.values()) if ent_probs else 0.0

    if ent_conf < _ENT_THRESHOLD:
        log.info("JEV | C:entity(%.0f%%) < threshold → PLANNER", ent_conf)
        return GateResult(decision="PLANNER", reason=f"low_entity_{ent_conf:.0f}pct")

    # Resolve entity_id from letter
    ltr_map = {ltr.lower(): (eid, name) for ltr, eid, name in entity_map}
    matched = ltr_map.get(ent_top.lower())
    if matched is None:
        log.info("JEV | C:unknown entity letter %r → PLANNER", ent_top)
        return GateResult(decision="PLANNER", reason=f"unknown_letter_{ent_top!r}")

    entity_id, entity_name = matched
    domain = entity_id.split(".")[0]

    # Climate domain: set_temperature not in service list → planner
    if domain in _PLANNER_DOMAINS:
        log.info("JEV | entity domain %r needs planner → PLANNER", domain)
        return GateResult(decision="PLANNER", reason=f"domain_{domain}")

    log.info(
        "JEV | A:cmd(%.0f%%) B:single(%.0f%%) D:%s C:%s(%.0f%%) → EXECUTE",
        cmd_conf, 100 - multi_conf, service, entity_name, ent_conf,
    )
    return GateResult(
        decision="EXECUTE",
        entity_id=entity_id,
        domain=domain,
        service=service,
    )
