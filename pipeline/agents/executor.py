import asyncio, logging, os, random
from pipeline.ha_client import HAClient
from pipeline.llm_client import LLMClient
from pipeline.music_assistant_client import MusicAssistantClient
from pipeline.plan import Plan

log = logging.getLogger("pipeline")

_ZIGBEE_SETTLE_S = float(os.getenv("ZIGBEE_PROPAGATION_MS", "400")) / 1000

# Above this many same-state devices, naming them all stops being an answer.
_MAX_NAMED_DEVICES = 3

_PARTIAL_SYSTEM = (
    "You are a smart home voice assistant. "
    "Compose ONE sentence of plain spoken English reporting what happened. "
    "No markdown, no emojis, no lists."
)

# Natural-sounding acknowledgment prefixes added randomly to successful action
# responses so Piper doesn't repeat the exact same phrase every time.
# Empty string entries increase the chance of no prefix (keeps original phrasing).
_REPLY_PREFIXES = [
    "",          # no prefix — keeps original
    "",          # no prefix — keeps original (double-weighted for ~30% no-change rate)
    "Sure, ",
    "Done! ",
    "Got it, ",
    "OK, ",
    "Alright, ",
]


def _vary(text: str) -> str:
    """Randomly prepend one of several natural acknowledgment phrases.

    Applied only to action confirmations before Piper speaks them.
    Empty-prefix entries in _REPLY_PREFIXES mean ~30% of responses keep
    their original phrasing unchanged.
    """
    if not text:
        return text
    prefix = random.choice(_REPLY_PREFIXES)
    if not prefix:
        return text
    # Lowercase the first character of the original sentence so "Sure, The light
    # is on." doesn't happen — it becomes "Sure, the light is on."
    return prefix + text[0].lower() + text[1:]


# Step keys that are routing metadata, not HA service data.
_STEP_META_KEYS = frozenset({"domain", "service", "entity_id", "area_id",
                              "query", "artist", "media_type"})

# Volume step size for "louder" / "quieter" commands.
_VOLUME_STEP = 0.10

# Service data the planner is permitted to send, per service. _ALLOWED_SERVICES
# gates which service runs; this gates what it runs with, so a plan that reaches
# an allowed service cannot smuggle arbitrary parameters into HA alongside it.
# Services absent from this map accept no data at all.
_ALLOWED_SERVICE_DATA: dict[str, frozenset[str]] = {
    "volume_set":      frozenset({"volume_level"}),
    "set_temperature": frozenset({"temperature", "target_temp_high", "target_temp_low"}),
    "set_hvac_mode":   frozenset({"hvac_mode"}),
}

# Services the planner is permitted to emit. The LLM chooses domain+service, so
# this is the safety boundary preventing a prompt-injected transcript from
# reaching a destructive service. music_assistant is handled before _run_step.
_ALLOWED_SERVICES: dict[str, frozenset[str]] = {
    "light":         frozenset({"turn_on", "turn_off", "toggle", "get_state"}),
    "switch":        frozenset({"turn_on", "turn_off", "toggle", "get_state"}),
    "fan":           frozenset({"turn_on", "turn_off", "toggle", "get_state"}),
    "input_boolean": frozenset({"turn_on", "turn_off", "toggle", "get_state"}),
    "cover":         frozenset({"open_cover", "close_cover", "stop_cover", "toggle", "get_state"}),
    "climate":       frozenset({"set_temperature", "set_hvac_mode", "turn_on", "turn_off", "get_state"}),
    "media_player":  frozenset({"media_play", "media_pause", "media_stop",
                                "volume_up", "volume_down", "volume_set", "get_state"}),
}


def _speak_state(name: str, state: str) -> str:
    """Spoken form of a device state — never read raw HA states aloud."""
    if state in ("unavailable", "unknown"):
        return f"The {name} isn't responding."
    return f"The {name} is {state}."


ALREADY_REPLY = "That's already done."
FAIL_REPLY = "Sorry, I couldn't complete that."


def _speak_already(results: list[dict], names: dict[str, str]) -> str:
    """A single device with a read-back state is named; anything else (areas,
    entity lists) has no per-device state to name."""
    if len(results) == 1 and results[0].get("state_after"):
        r = results[0]
        name = names.get(r["entity_id"], str(r["entity_id"]))
        return f"The {name} is already {r['state_after']}."
    return ALREADY_REPLY


def _speak_states(named_states: list[tuple[str, str]]) -> str:
    """Spoken form for one or many device states."""
    if len(named_states) == 1:
        return _speak_state(*named_states[0])
    on  = [n for n, st in named_states if st == "on"]
    off = [n for n, st in named_states if st != "on"]
    # A handful of devices in the same state get named: "the Kitchen Light 1 and
    # Kitchen Light 2 are off" answers the question, "all of those are off" only
    # answers it if the listener already knows which devices were checked.
    if len(named_states) <= _MAX_NAMED_DEVICES and (not on or not off):
        names = [n for n, _ in named_states]
        joined = " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 2
                              else names)
        return f"The {joined} are {'on' if on else 'off'}."
    if not on:
        return "All of those are off."
    if not off:
        return "All of those are on."
    return f"{len(on)} on and {len(off)} off."


async def _run_volume_step(
    ha: HAClient,
    entity_id: str,
    direction: str,  # "volume_up" | "volume_down"
) -> dict:
    """Implement volume_up/down as a precise ±10% volume_set call.

    Reading the current volume from HA and computing the new level ourselves
    gives deterministic 10% steps regardless of the integration's own default.
    """
    try:
        state = await ha.get_state(entity_id)
        current: float = state["attributes"].get("volume_level", 0.5)
        delta = _VOLUME_STEP if direction == "volume_up" else -_VOLUME_STEP
        new_level = round(max(0.0, min(1.0, current + delta)), 2)
        await ha.call_service("media_player", "volume_set",
                              entity_id=entity_id, volume_level=new_level)
        log.info("EXEC | volume %s: %.0f%% → %.0f%%",
                 direction, current * 100, new_level * 100)
        return {"entity_id": entity_id, "outcome": "success",
                "state_before": str(current), "state_after": str(new_level)}
    except Exception as e:
        log.warning("EXEC | FAILED volume step: %s", e)
        return {"entity_id": entity_id, "outcome": "failed", "error": str(e)}


def _volume_level(value) -> float | None:
    """HA's volume_set takes 0.0-1.0. A model echoing the spoken percent ("40")
    means 40%, not full volume. None means drop the parameter rather than guess."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f > 1.0:
        f /= 100.0
    return round(max(0.0, min(1.0, f)), 2)


async def _run_step(step: dict, ha: HAClient) -> dict:
    """Execute one step and return a result dict with outcome."""
    domain    = step["domain"]
    service   = step["service"]
    entity_id = step.get("entity_id")
    area_id   = step.get("area_id")

    if service not in _ALLOWED_SERVICES.get(domain, frozenset()):
        log.warning("EXEC | refused disallowed service %s.%s", domain, service)
        return {"entity_id": entity_id or area_id, "outcome": "failed",
                "error": f"service {domain}.{service} not allowed"}

    permitted = _ALLOWED_SERVICE_DATA.get(service, frozenset())
    extra     = {k: v for k, v in step.items()
                 if k not in _STEP_META_KEYS and k in permitted}
    dropped   = [k for k in step
                 if k not in _STEP_META_KEYS and k not in permitted]
    if dropped:
        log.warning("EXEC | dropped service data not permitted for %s.%s: %s",
                    domain, service, dropped)

    # volume_set arrives from the gate and the planner alike, and the planner is
    # asked for 0.0-1.0 but often answers with the spoken percent.
    if "volume_level" in extra:
        lvl = _volume_level(extra["volume_level"])
        if lvl is None:
            log.warning("EXEC | dropped unreadable volume_level %r",
                        extra["volume_level"])
            extra.pop("volume_level")
        else:
            extra["volume_level"] = lvl

    # volume_up/down → precise 10% steps via volume_set
    if service in ("volume_up", "volume_down") and isinstance(entity_id, str):
        return await _run_volume_step(ha, entity_id, service)

    # For get_state queries, just read and return
    if service == "get_state" and isinstance(entity_id, str):
        try:
            state = await ha.get_state(entity_id)
            return {"entity_id": entity_id, "outcome": "queried", "state": state["state"]}
        except Exception as e:
            return {"entity_id": entity_id, "outcome": "failed", "error": str(e)}

    # Readback (state diff for "already" detection) is gated on the settle delay.
    # ZIGBEE_PROPAGATION_MS=0 → skip both the pre-read and the post-read entirely
    # for lowest action latency; the optimistic ok_response is spoken instead.
    readback = _ZIGBEE_SETTLE_S > 0

    # Capture state before execution (string or list entity_id; area_id excluded —
    # HA exposes no per-area state endpoint).
    states_before: dict[str, str] = {}
    if readback and isinstance(entity_id, str) and entity_id:
        try:
            states_before[entity_id] = (await ha.get_state(entity_id))["state"]
        except Exception:
            pass
    elif readback and isinstance(entity_id, list) and entity_id:
        try:
            pre = await asyncio.gather(
                *[ha.get_state(eid) for eid in entity_id], return_exceptions=True
            )
            for eid, r in zip(entity_id, pre):
                if not isinstance(r, Exception):
                    states_before[eid] = r["state"]
        except Exception:
            pass

    # Execute
    log.info("EXEC | %s.%s entity=%s area=%s extra=%s", domain, service, entity_id, area_id, extra)
    try:
        await ha.call_service(domain, service, entity_id=entity_id, area_id=area_id, **extra)
    except Exception as e:
        log.warning("EXEC | FAILED %s.%s: %s", domain, service, e)
        return {"entity_id": entity_id or area_id, "outcome": "failed", "error": str(e)}

    # Area calls: HA has no per-area state endpoint, nothing to diff
    if area_id:
        return {"entity_id": area_id, "outcome": "success"}

    # Fast mode: readback disabled — return optimistic success without re-reading
    if not readback:
        return {"entity_id": entity_id, "outcome": "success"}

    # Determine which entity IDs to read back
    target_ids: list[str] = (
        [entity_id] if isinstance(entity_id, str) and entity_id
        else entity_id if isinstance(entity_id, list) and entity_id
        else []
    )
    if not target_ids:
        return {"entity_id": entity_id, "outcome": "success"}

    # Wait for Zigbee/Z-Wave propagation, then read back state
    await asyncio.sleep(_ZIGBEE_SETTLE_S)
    try:
        post = await asyncio.gather(
            *[ha.get_state(eid) for eid in target_ids], return_exceptions=True
        )
        states_after = {eid: r["state"] for eid, r in zip(target_ids, post)
                        if not isinstance(r, Exception)}
    except Exception:
        return {"entity_id": entity_id, "outcome": "success"}

    if not states_after:
        return {"entity_id": entity_id, "outcome": "success"}

    # "already" if every entity with a before/after reading was unchanged
    comparable = [eid for eid in target_ids
                  if eid in states_before and eid in states_after]
    all_unchanged = bool(comparable) and all(
        states_before[eid] == states_after[eid] for eid in comparable
    )
    outcome = "already" if all_unchanged else "success"

    if isinstance(entity_id, str):
        return {"entity_id": entity_id, "outcome": outcome,
                "state_before": states_before.get(entity_id),
                "state_after": states_after.get(entity_id)}
    return {"entity_id": entity_id, "outcome": outcome}


# Lowest fuzzy score a music match may have to be played. Measured on this
# catalog: real matches score 73.3-88.9 ('blainding lites' -> 'Blinding Lights'
# = 73.3), nonsense scores 30.8-38.9 ('blorble blurp', 'something'). Tune this
# first if CJK playback regresses -- token_set_ratio on a badly misheard title
# can land below it, and the reply becomes an honest "couldn't find that".
_MIN_MATCH_SCORE = 60.0


async def _resolve_media(
    query: str,
    artist: str | None,
    media_type: str,
    ma: MusicAssistantClient,
    spotify_search=None,
) -> dict | None:
    """Resolve a heard query to {uri, name, artist} for MA play_media.

    Chain: wide MA search re-ranked with rapidfuzz (best acoustic match wins
    even on misheard STT) → raw MA search (last resort).
    """
    if spotify_search is not None:
        try:
            sp = await spotify_search.search(query, media_type=media_type, artist=artist)
        except Exception as e:
            log.warning("MUSIC | fuzzy search unavailable (%s) — raw MA fallback", e)
            sp = []
        if sp:
            best = sp[0]
            # A below-floor match is a miss, not a song: the raw MA search below
            # is fuzzy too and would return something anyway, so the chain ends
            # here and the caller speaks "couldn't find" (or retries via planner).
            if best["score"] < _MIN_MATCH_SCORE:
                log.info("MUSIC | no confident match for %r (best %.0f)",
                         query, best["score"])
                return None
            log.info("MUSIC | fuzzy match %r by %r (score %.0f)",
                     best["name"], best["artist"], best["score"])
            return {"uri": best["uri"], "name": best["name"], "artist": best["artist"]}

    try:
        results = await ma.search(query, media_type=media_type, artist=artist)
    except Exception as e:
        log.warning("MUSIC | MA search error: %s", e)
        return None
    return results[0] if results else None


async def _run_music_step(
    step: dict,
    ha: HAClient,
    ma: MusicAssistantClient,
    spotify_search=None,
    defer_on_miss: bool = False,
) -> str:
    """Execute one music_assistant.play_media step: resolve then play."""
    query      = step.get("query", "")
    artist     = step.get("artist") or None
    media_type = step.get("media_type", "track")
    entity_id  = step.get("entity_id")

    if not query:
        return "Sorry, I didn't catch what you wanted to play."
    if not entity_id:
        return "Sorry, I can't find a speaker to play that on."

    best = await _resolve_media(query, artist, media_type, ma, spotify_search)
    if best is None:
        # A gate-sourced query is the raw transcript, so a miss may just be STT
        # damage the planner can correct. A planner-sourced query was already
        # corrected, so retrying would ask the same question twice.
        if defer_on_miss:
            return MUSIC_NOT_FOUND
        return f"Sorry, I couldn't find {query}."

    uri         = best["uri"]
    track_name  = best["name"]
    artist_name = best["artist"]

    try:
        await ha.call_service(
            "music_assistant", "play_media",
            entity_id=entity_id,
            media_id=uri,
            media_type=media_type,
        )
    except Exception as e:
        log.warning("MUSIC | play_media error for %r: %s — MA raw-query fallback", uri, e)
        # Direct spotify:// URI rejected (provider quirk) — resolve via MA search
        try:
            results = await ma.search(track_name or query, media_type=media_type,
                                      artist=artist_name or artist)
            if not results:
                return f"Sorry, I couldn't find {query}."
            uri, track_name, artist_name = (results[0]["uri"], results[0]["name"],
                                            results[0]["artist"])
            await ha.call_service(
                "music_assistant", "play_media",
                entity_id=entity_id,
                media_id=uri,
                media_type=media_type,
            )
        except Exception as e2:
            log.warning("MUSIC | play_media fallback error: %s", e2)
            return "Sorry, I couldn't play that right now."

    if artist_name:
        return f"Playing {track_name} by {artist_name}."
    return f"Playing {track_name}."


MUSIC_NOT_FOUND = "\x00music_not_found"  # sentinel, never spoken


# Languages Kokoro v1.0 can actually read; anything else is spoken in
# English so an English voice never has to mangle a foreign script.
_TTS_LANGUAGES = {"en", "zh", "ja", "hi", "es"}
# Kokoro has no Cantonese voice — a Chinese voice reads it (Mandarin
# accent), so Cantonese replies are written in Mandarin.
_TRANSLATE_TO = {"zh": "zh", "yue": "zh"}


async def _translate_reply(reply: str, language: str, llm: LLMClient) -> str:
    """Speak the reply in the user's language (one short LLM call)."""
    target = _TRANSLATE_TO.get(language, language)
    # The planner's ok_response is ALWAYS English, so en → en is a wasted call
    # on the one path that is already the slowest: the planner deferred here.
    if not reply or target == "en" or target not in _TTS_LANGUAGES:
        return reply
    try:
        out = await llm.chat(
            system=("You translate a smart-home assistant's short spoken reply "
                    "into " + target + ". Reply with the translation only — "
                    "no quotes, no explanation."),
            user=reply,
        )
        out = out.strip().strip('"').strip()
        if out:
            log.info("EXEC | reply translated to %s: %s", target, out[:60])
            return out
    except Exception as e:
        log.warning("EXEC | reply translation failed: %s", e)
    return reply


async def execute(
    plan: Plan,
    ha: HAClient,
    llm: LLMClient,
    ma: MusicAssistantClient | None = None,
    spotify_search=None,
    entity_names: dict[str, str] | None = None,
) -> str:
    """Run a plan, then speak the reply in the user's language if we can."""
    reply = await _execute(plan, ha, llm, ma=ma, spotify_search=spotify_search,
                           entity_names=entity_names)
    if reply and plan.language:
        reply = await _translate_reply(reply, plan.language, llm)
    return reply


async def _execute(
    plan: Plan,
    ha: HAClient,
    llm: LLMClient,
    ma: MusicAssistantClient | None = None,
    spotify_search=None,
    entity_names: dict[str, str] | None = None,
) -> str:
    # Adapter boundary: the body below reads flat dicts with .get(), and the
    # HA service allowlist lives in it. Converting here keeps that module -- the
    # security boundary -- unchanged.
    intent = plan.intent
    steps = [s.as_dict() for s in plan.steps]
    ok_response = plan.ok_response

    if intent in ("ignore", "hesitation"):
        return ""

    # Music steps are handled separately — branch before HA execution
    music_steps = [s for s in steps if s.get("domain") == "music_assistant"]
    if music_steps:
        if ma is None:
            return "Sorry, Music Assistant is not configured."
        if len(music_steps) > 1:
            # Playing two things at once is meaningless, so only the first runs —
            # but say so rather than discarding the rest silently.
            log.warning("EXEC | ignoring %d extra music step(s): %s",
                        len(music_steps) - 1,
                        [st.get("query") for st in music_steps[1:]])
        return await _run_music_step(music_steps[0], ha, ma, spotify_search,
                                     defer_on_miss=plan.source == "gate")

    # A question must never actuate. When the planner labels a transcript a query
    # but emits a write step, the write is dropped rather than executed — asking
    # "is the kitchen light on" cannot be allowed to toggle it.
    if intent == "query":
        reads = [s for s in steps if s.get("service") == "get_state"]
        if len(reads) != len(steps):
            log.warning("EXEC | dropped %d write step(s) from a query intent",
                        len(steps) - len(reads))
        if not reads:
            return "Sorry, I couldn't check that."
        steps = reads

    # Run all HA steps in parallel
    results = await asyncio.gather(*[_run_step(s, ha) for s in steps])

    outcomes  = [r["outcome"] for r in results]
    failed    = [r for r in results if r["outcome"] == "failed"]
    n_fail    = len(failed)
    n_total   = len(results)

    log.info("EXEC | outcomes=%s", outcomes)

    if n_fail == 0:
        # Queries answer with the state that was read. Falling through to the
        # action register below would answer a question with "Done."
        if intent == "query":
            names = entity_names or {}
            return _speak_states([(names.get(r["entity_id"], str(r["entity_id"])),
                                   r.get("state", "unknown"))
                                  for r in results])
        if all(r["outcome"] == "already" for r in results):
            return _speak_already(results, entity_names or {})
        # One confirmation register: simple single-step action successes get the
        # same terse ack as the fast path (pre-cached TTS). Multi-step successes
        # keep the informative sentence — the words carry information there.
        if intent == "action" and n_total == 1:
            return "Done."
        return _vary(ok_response) if ok_response else "Done."

    if n_fail == n_total:
        return FAIL_REPLY

    # Partial failure — one micro-LLM call for an accurate sentence.
    # Speak friendly names, never raw entity_ids ("living room 3 gang 1 left 3").
    names = entity_names or {}

    def _spoken(r: dict) -> str:
        eid = r.get("entity_id", "")
        if isinstance(eid, list):
            return ", ".join(names.get(e, str(e)) for e in eid)
        return names.get(eid, str(eid))

    succeeded_ids = [_spoken(r) for r in results if r["outcome"] != "failed"]
    failed_ids    = [_spoken(r) for r in failed]
    user = (
        f"Partial result:\n"
        f"Succeeded: {', '.join(succeeded_ids)}\n"
        f"Failed: {', '.join(failed_ids)}\n"
        f"Base response: {ok_response}"
    )
    try:
        return await llm.chat(system=_PARTIAL_SYSTEM, user=user)
    except Exception as e:
        log.warning("EXEC | partial-failure LLM call failed: %s", e)
        return f"Done, but {n_fail} device(s) didn't respond."
