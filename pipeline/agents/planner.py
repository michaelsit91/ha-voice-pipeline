import json, logging, re
from pipeline.ollama_client import OllamaClient

log = logging.getLogger("pipeline")

# Words that signal the user is pausing, retracting, or didn't mean to issue a command.
# Detected before the LLM is called — zero latency, no Ollama round-trip.
_HESITATION_PATTERNS = re.compile(
    r"\b(hold on|hold up|wait|never mind|nevermind|forget it|forget that|"
    r"cancel|stop(?!\s+(?:\w+\s+)*(?:music|playing|song|track))|abort|"
    r"actually|scratch that|no wait|hang on)\b"
    # Chinese hesitation / cancellation words (no \b needed for CJK)
    r"|等一下|等等|算了|不对|取消|停一下|不用了|算了吧|不是这个",
    re.IGNORECASE,
)

_HESITATION_RESPONSE = {"corrected": "", "intent": "hesitation", "steps": [],
                        "ok_response": "OK.", "fail_response": ""}

# JSON schema enforced by Ollama — prevents malformed output entirely.
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "corrected":     {"type": "string"},
        "intent":        {"type": "string", "enum": ["action", "query", "ignore"]},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "domain":        {"type": "string"},
                    "service":       {"type": "string"},
                    "entity_id":     {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                    "area_id":       {"type": "string"},
                    "query":         {"type": "string"},
                    "artist":        {"type": "string"},
                    "media_type":    {"type": "string"},
                    "volume_level":  {"type": "number"},
                },
                "required": ["domain", "service"],
            },
        },
        "ok_response":      {"type": "string"},
        "already_response": {"type": "string"},
        "fail_response":    {"type": "string"},
    },
    "required": ["corrected", "intent", "steps", "ok_response", "already_response", "fail_response"],
}

_SYSTEM = """\
You are a voice command parser for a smart home.
Given a voice transcript (which may contain STT errors) and a list of known devices,
return a JSON object. The response schema is enforced — fill every field:
corrected, intent, steps, ok_response, already_response, fail_response.

- corrected: the transcript with STT errors fixed
- intent: "action" (change something) | "query" (ask current state) | "ignore"

TARGETING — what goes wrong most often:
- entity_id MUST be copied exactly from the device list. NEVER invent one. If unsure,
  pick the closest match that exists.
- domain is the prefix before the dot (entity_id "light.kitchen_1" -> domain "light").
- Room membership comes from each device's area_id column, NEVER from its name or id.
  Some lights are wired to switches in OTHER rooms, so a "light.living_room_*" entity may
  actually sit in the kitchen area. For ANY whole-room command ("the kitchen light",
  "living room lights", "all office fans") emit ONE step with "area_id" from the Areas
  table and NO entity_id. NEVER guess a single entity_id for a room command. When a query
  needs ONE device in a room, pick it by its area_id column, not by its id.
- The NAME column is what the user speaks; the entity_id is not. Never choose a device
  whose name does not contain the spoken words when one whose name does contain them
  exists in the same area — a "Washing Machine Light" sitting in the kitchen area is not
  "the kitchen light".

- When the user names a kind of device ("all the fans", "the lights"), every step
  must target that kind and nothing else. Match on the NAME column: most lights and
  fans are switch.* entities. A device whose name shows it is something else — a
  water heater, a hob, a power control — is NEVER part of "the fans" or "the lights",
  whatever its domain. Only "everything" crosses device types.

CONSOLIDATION:
- Whole area -> ONE step with area_id, e.g.
  {"domain":"light","service":"turn_off","area_id":"living_room"}
- Several specific devices not in one area -> ONE step with entity_id as an array.
- NEVER more than one step per domain+service combination.
- For queries (get_state): ALWAYS a single entity_id string. NEVER area_id, never an array.
- Order steps so they can execute independently.

INTENT "ignore" — the transcript is NOT addressed to a smart-home assistant: TV/movie
dialogue, background conversation between people, song lyrics, or a meaningless fragment
picked up by a false wake. steps MUST be [] and all responses MUST be "".
Choose "ignore" only on positive evidence that the speech is ABOUT someone or something
else (third-party narrative, past tense, dialogue, lyrics). Brevity is NOT evidence of
non-direction: a short phrase naming no device but asking for a change in the room
("make it dark", "louder", "too bright", "turn it off") is a command. When the transcript
plausibly commands or asks about a known device — even garbled — prefer action/query.

SERVICES:
- query -> "get_state"
- action -> turn_on, turn_off, toggle, open_cover, close_cover, media_play, media_pause,
  media_stop, volume_up, volume_down, volume_set (with volume_level, a float 0.0-1.0).
- MUSIC: emit ONE music_assistant.play_media step. entity_id = the media_player whose
  mass_player_type is "player". query = the STT-corrected search term, using your music
  knowledge ('blainding lites' -> 'Blinding Lights'). media_type: "track" for a specific
  song, "artist" for "play X" or "something by X", "album", or "playlist". artist: only
  when the user names one alongside a title. ok_response: "Playing {query}."
- MEDIA CONTROL ("stop the music", "pause", "louder", "turn it down", "set volume to X"):
  domain is "media_player", NEVER "music_assistant" — that domain is only ever used with
  play_media, and it requires a query. These commands name no device, so entity_id is
  that same media_player entity.

RESPONSES:
- ALWAYS write all three in English, regardless of the transcript's language.
- ok_response: short, natural, spoken; name what changed. "The office light is now on."
- already_response: spoken, for when it is already in the requested state.
- fail_response: honest spoken apology. "Sorry, I couldn't reach the office light."
- For query intent, all three may be "".

--- EXAMPLES ---

Devices: light.office_light,Office Light | fan.office_fan,Office Ceiling Fan | fan.living_room_fan,Living Room Fan | light.kitchen_ceiling,Kitchen Ceiling
Areas: living_room,Living Room | office,Office | kitchen,Kitchen

Transcript: turn off the kitchen light
{"corrected":"turn off the kitchen light","intent":"action","steps":[{"domain":"light","service":"turn_off","area_id":"kitchen"}],"ok_response":"The kitchen light is now off.","already_response":"The kitchen light is already off.","fail_response":"Sorry, I couldn't turn off the kitchen light."}

Transcript: tun off the oface silin fan
{"corrected":"turn off the office ceiling fan","intent":"action","steps":[{"domain":"fan","service":"turn_off","entity_id":"fan.office_fan"}],"ok_response":"The office ceiling fan is now off.","already_response":"The office ceiling fan is already off.","fail_response":"Sorry, I couldn't turn off the office ceiling fan."}

Transcript: is the office light on
{"corrected":"is the office light on","intent":"query","steps":[{"domain":"light","service":"get_state","entity_id":"light.office_light"}],"ok_response":"","already_response":"","fail_response":""}

Transcript: make it dark
{"corrected":"make it dark","intent":"action","steps":[{"domain":"light","service":"turn_off","area_id":"living_room"}],"ok_response":"Lights off.","already_response":"The lights are already off.","fail_response":"Sorry, I couldn't turn the lights off."}

Transcript: turn off all living room lights and the office fan
{"corrected":"turn off all living room lights and the office fan","intent":"action","steps":[{"domain":"light","service":"turn_off","area_id":"living_room"},{"domain":"fan","service":"turn_off","entity_id":"fan.office_fan"}],"ok_response":"Living room lights and office fan are now off.","already_response":"Those are already off.","fail_response":"Sorry, I couldn't turn those off."}

Transcript: turn off all the fans
{"corrected":"turn off all the fans","intent":"action","steps":[{"domain":"fan","service":"turn_off","entity_id":["fan.office_fan","fan.living_room_fan"]}],"ok_response":"All fans are now off.","already_response":"All fans are already off.","fail_response":"Sorry, I couldn't turn off the fans."}

Transcript: 打开客厅风扇
{"corrected":"打开客厅风扇","intent":"action","steps":[{"domain":"fan","service":"turn_on","area_id":"living_room"}],"ok_response":"The living room fan is now on.","already_response":"The living room fan is already on.","fail_response":"Sorry, I couldn't turn on the living room fan."}

Transcript: flable suit of jade
{"corrected":"","intent":"ignore","steps":[],"ok_response":"","already_response":"","fail_response":""}

Transcript: honey I told you he was coming back tomorrow
{"corrected":"","intent":"ignore","steps":[],"ok_response":"","already_response":"","fail_response":""}

Devices: media_player.respeaker_lite_media_player_2,Spotify

Transcript: play blinding lights
{"corrected":"play Blinding Lights","intent":"action","steps":[{"domain":"music_assistant","service":"play_media","entity_id":"media_player.respeaker_lite_media_player_2","query":"Blinding Lights","media_type":"track"}],"ok_response":"Playing Blinding Lights.","already_response":"","fail_response":"Sorry, I couldn't play that."}

Transcript: play something by the weeknd
{"corrected":"play something by The Weeknd","intent":"action","steps":[{"domain":"music_assistant","service":"play_media","entity_id":"media_player.respeaker_lite_media_player_2","query":"The Weeknd","media_type":"artist"}],"ok_response":"Playing The Weeknd.","already_response":"","fail_response":"Sorry, I couldn't play that."}

Transcript: play hotel california by the eagles
{"corrected":"play Hotel California by the Eagles","intent":"action","steps":[{"domain":"music_assistant","service":"play_media","entity_id":"media_player.respeaker_lite_media_player_2","query":"Hotel California","artist":"Eagles","media_type":"track"}],"ok_response":"Playing Hotel California by the Eagles.","already_response":"","fail_response":"Sorry, I couldn't play that."}

Transcript: pause the music
{"corrected":"pause the music","intent":"action","steps":[{"domain":"media_player","service":"media_pause","entity_id":"media_player.respeaker_lite_media_player_2"}],"ok_response":"Paused.","already_response":"","fail_response":"Sorry, I couldn't pause the music."}

Transcript: set volume to 40 percent
{"corrected":"set volume to 40%","intent":"action","steps":[{"domain":"media_player","service":"volume_set","entity_id":"media_player.respeaker_lite_media_player_2","volume_level":0.4}],"ok_response":"Volume set to 40%.","already_response":"","fail_response":"Sorry, I couldn't set the volume."}
"""

def _build_context(entities: list[dict], areas: list[dict]) -> str:
    """Build the prompt context from the (already-filtered) entity list.
    States are intentionally omitted: under the HA roster cache they can be stale
    and must not bias entity/intent selection — the executor's readback is the
    authority on current state. Caps at 30 entities for the context budget."""
    area_of = {eid: a["area_id"] for a in areas for eid in a.get("entities", ())}
    area_rows = ["area_id,name"] + [f"{a['area_id']},{a['name']}" for a in areas]
    rows = ["entity_id,name,area_id"]
    for e in entities[:30]:
        rows.append(f"{e['entity_id']},{e['name']},{area_of.get(e['entity_id'], '')}")
    return "Areas:\n" + "\n".join(area_rows) + "\n\nDevices:\n" + "\n".join(rows)


def _extract_json_object(raw: str) -> str:
    """The first complete top-level JSON object in the model output.

    Under schema mode the model sometimes appends trailing junk after an
    otherwise valid object — a stray quote, a markdown fence, or a duplicate of
    the object. Stripping a leading/trailing fence does not remove those, and
    json.loads then fails with "Extra data" on a plan that was actually fine,
    costing a full thinking retry that returns empty. Scanning to the matching
    brace takes the object and ignores whatever follows it.
    """
    start = raw.find("{")
    if start == -1:
        return raw
    depth = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(raw[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start:i + 1]
    return raw[start:]


_FUZZY_THRESHOLD = 80


def _fuzzy_resolve(candidate: str, valid_ids: set[str]) -> str | None:
    """Return the best fuzzy match for candidate in valid_ids, or None if below threshold.

    Matching is confined to the candidate's own domain, so a hallucinated
    ``fan.*`` id can never resolve to a ``light.*`` entity and fire the wrong
    action. WRatio is used over token_set_ratio because Zigbee ids carry hardware
    suffixes ("fan.master_bedroom_2_gang_1_right") that token scorers penalise
    heavily — the natural guess "fan.master_bedroom_fan" scored 76 and was
    dropped, which cost a full thinking retry to re-derive the same answer.
    """
    if not valid_ids:
        return None
    # Confinement only applies to domain-qualified sets (entity_ids). area_ids
    # carry no domain, so a model-emitted "light.living_room" must still match
    # "living_room" rather than filter the pool down to nothing.
    domain = candidate.split(".")[0] if "." in candidate else ""
    if domain and any("." in v for v in valid_ids):
        pool = {e for e in valid_ids if e.split(".")[0] == domain}
        if not pool:
            return None
    else:
        pool = valid_ids
    try:
        from rapidfuzz import process, fuzz
        match, score, _ = process.extractOne(candidate, pool, scorer=fuzz.WRatio)
        if score >= _FUZZY_THRESHOLD:
            return match
    except ImportError:
        pass
    return None


# Device words that scope a command to a kind of thing. Keyed by the domain the
# word implies, but the match is deliberately made against the entity NAME too:
# in a Zigbee house most lights and fans are `switch.*` entities
# ("switch.office_2_gang_right" is named "Office Ceiling Fan"), so a
# domain-only filter would drop every real device the user meant.
_DEVICE_WORDS: dict[str, tuple[str, ...]] = {
    "light":   ("light", "lights", "lamp", "lamps"),
    "fan":     ("fan", "fans"),
    "cover":   ("blind", "blinds", "curtain", "curtains", "shutter", "shutters"),
    "climate": ("thermostat", "aircon", "airconditioning", "heater"),
}

# Phrases that deliberately cross device types. They switch the guard off
# rather than narrowing it — "turn off everything" means everything.
_BROAD_TERMS = ("everything", "every thing", "all devices", "anything",
                "the whole house", "all of it")


def _scope_of(transcript: str) -> tuple[set[str], tuple[str, ...]]:
    """(domains, name words) the transcript scopes itself to, or empty if it
    names no device type — in which case nothing is filtered."""
    t = transcript.lower()
    if any(b in t for b in _BROAD_TERMS):
        return set(), ()
    domains, words = set(), []
    for domain, synonyms in _DEVICE_WORDS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", t) for w in synonyms):
            domains.add(domain)
            words.extend(synonyms)
    return domains, tuple(words)


def _drop_offtarget(steps: list[dict], entities: list[dict],
                    transcript: str) -> list[dict]:
    """Drop entities the user's own words exclude.

    Asked to "turn off all the fans", the model returned the four fans *and*
    switch.atx_control_atx_power — and the executor dutifully cut power to a PC.
    Nothing upstream constrains a multi-device plan to the kind of device that
    was actually named, so this does: an entity survives only if its domain or
    its friendly name matches a word the user said.
    """
    domains, words = _scope_of(transcript)
    if not words:
        return steps

    names = {e["entity_id"]: e.get("name", "").lower() for e in entities}

    def on_target(eid: str) -> bool:
        return (eid.split(".")[0] in domains
                or any(w in names.get(eid, "") for w in words))

    kept: list[dict] = []
    for step in steps:
        if step.get("domain") == "music_assistant":
            kept.append(step)
            continue
        if step.get("area_id"):
            # An area step names no entity, so its domain is the only signal to
            # check. "turn off all the fans" must not become a switch.turn_off
            # over a whole room, which takes the hob and the water heater with
            # it — that is the same fault as the ATX switch, one level up.
            if step.get("domain") not in domains:
                log.warning("PLAN | dropped off-target area step %s.%s over %r",
                            step.get("domain"), step.get("service"),
                            step.get("area_id"))
                continue
            kept.append(step)
            continue
        eid = step.get("entity_id")
        ids = eid if isinstance(eid, list) else ([eid] if eid else [])
        if not ids:
            kept.append(step)
            continue
        good = [i for i in ids if on_target(i)]
        if len(good) != len(ids):
            log.warning("PLAN | dropped off-target %s: %s",
                        step.get("domain"), [i for i in ids if i not in good])
        if not good:
            continue
        kept.append({**step, "entity_id": good if len(good) > 1 else good[0]})
    return kept


def _target_count(steps: list[dict]) -> int:
    """How many things a plan acts on — entities plus whole areas."""
    n = 0
    for step in steps:
        if step.get("area_id"):
            n += 1
        eid = step.get("entity_id")
        n += len(eid) if isinstance(eid, list) else (1 if eid else 0)
    return n


def _validate_steps(steps: list[dict], entities: list[dict], areas: list[dict],
                    transcript: str = "") -> list[dict]:
    """Post-validate entity_id / area_id in each step; fuzzy-fix or drop bad ones."""
    steps = _drop_offtarget(steps, entities, transcript)
    valid_entity_ids = {e["entity_id"] for e in entities}
    valid_area_ids   = {a["area_id"]   for a in areas}
    cleaned = []
    for step in steps:
        # Music Assistant owns exactly one service: play_media. A media-control
        # step that lands on this domain (music_assistant.media_pause) is routed
        # by the executor to the music path, which needs a `query` it does not
        # have, and the user hears "I didn't catch what you wanted to play" for
        # a pause. Rewrite it onto media_player, where the service is valid.
        if (step.get("domain") == "music_assistant"
                and step.get("service") != "play_media"):
            log.info("PLAN | rewrote music_assistant.%s onto media_player",
                     step.get("service"))
            step = {**step, "domain": "media_player"}

        # Music Assistant steps: entity_id is injected by the runner — skip validation
        if step.get("domain") == "music_assistant":
            cleaned.append(step)
            continue
        eid = step.get("entity_id")
        aid = step.get("area_id")

        # Unwrap nested {"entity_id": "..."} dicts that some models emit under schema mode
        if isinstance(eid, dict):
            eid = eid.get("entity_id") or next(iter(eid.values()), None)
            if eid is not None:
                step = {**step, "entity_id": eid}

        # Split comma-joined entity_id strings some models emit ("light.a, light.b")
        # so each id is validated and kept instead of dropped as one unknown id.
        if isinstance(eid, str) and "," in eid:
            eid = [p.strip() for p in eid.split(",") if p.strip()]
            step = {**step, "entity_id": eid}

        # Validate / fix entity_id
        if eid is not None:
            if isinstance(eid, list):
                fixed = [e if e in valid_entity_ids else _fuzzy_resolve(e, valid_entity_ids)
                         for e in eid]
                fixed = [e for e in fixed if e is not None]
                if not fixed:
                    log.warning("PLAN | dropped step — all entity_ids invalid: %s", eid)
                    continue
                step = {**step, "entity_id": fixed if len(fixed) > 1 else fixed[0]}
            elif isinstance(eid, str) and eid not in valid_entity_ids:
                resolved = _fuzzy_resolve(eid, valid_entity_ids)
                if resolved:
                    log.info("PLAN | fuzzy fix entity_id %r → %r", eid, resolved)
                    step = {**step, "entity_id": resolved}
                else:
                    log.warning("PLAN | dropped step — unknown entity_id %r", eid)
                    continue

        # Validate / fix area_id
        if aid is not None and aid not in valid_area_ids:
            resolved = _fuzzy_resolve(aid, valid_area_ids)
            if resolved:
                log.info("PLAN | fuzzy fix area_id %r → %r", aid, resolved)
                step = {**step, "area_id": resolved}
            else:
                log.warning("PLAN | dropped step — unknown area_id %r", aid)
                continue

        cleaned.append(step)

    # Consolidate multiple steps with the same (domain, service) and only entity_ids
    # (no area_id) into a single step with entity_id as a list.
    merged: list[dict] = []
    seen: dict[tuple, int] = {}  # (domain, service) -> index in merged
    for step in cleaned:
        if step.get("area_id"):
            merged.append(step)
            continue
        key = (step.get("domain"), step.get("service"))
        eid = step.get("entity_id")
        # Normalise eid to a flat list for consistent merging
        new_eids: list[str] = eid if isinstance(eid, list) else ([eid] if eid is not None else [])
        if key in seen:
            existing = merged[seen[key]]
            existing_eid = existing.get("entity_id")
            if existing_eid is None:
                merged[seen[key]] = {**existing, "entity_id": eid}
            elif isinstance(existing_eid, list):
                merged[seen[key]] = {**existing, "entity_id": existing_eid + new_eids}
            else:
                merged[seen[key]] = {**existing, "entity_id": [existing_eid] + new_eids}
        else:
            seen[key] = len(merged)
            merged.append(step)

    # Drop repeated entity_ids, keeping first-seen order. The model sometimes
    # emits the same step twice and the merge above concatenates the lists.
    # That is harmless for turn_on/turn_off, but `toggle` applied twice to one
    # device cancels out, and every duplicate costs the executor two extra
    # state reads (one before, one after the settle wait).
    for i, step in enumerate(merged):
        eid = step.get("entity_id")
        if isinstance(eid, list) and len(set(eid)) != len(eid):
            deduped = list(dict.fromkeys(eid))
            log.info("PLAN | dropped %d duplicate entity_id(s) from %s.%s",
                     len(eid) - len(deduped), step.get("domain"), step.get("service"))
            merged[i] = {**step,
                         "entity_id": deduped if len(deduped) > 1 else deduped[0]}

    return merged


async def plan(
    transcript: str,
    entities: list[dict],
    areas: list[dict],
    ollama: OllamaClient,
) -> dict:
    if _HESITATION_PATTERNS.search(transcript):
        return _HESITATION_RESPONSE

    context   = _build_context(entities, areas)
    base_user = f"{context}\n\nTranscript: {transcript}"

    # Adaptive two-pass: the fast path runs with thinking OFF for low latency. Only
    # if the first pass fails to parse OR yields no actionable steps do we retry
    # with thinking ON (slower, but higher planning accuracy) — so the thinking
    # cost is paid only when the cheap pass wasn't good enough.
    result: dict | None = None
    for attempt in range(2):
        think = attempt == 1
        user = base_user if attempt == 0 else (
            f"{base_user}\n\nReply with ONLY the JSON object, no other text."
        )
        raw = await ollama.chat(system=_SYSTEM, user=user, format=_RESPONSE_SCHEMA, think=think)
        raw = _extract_json_object(raw.strip())
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            if attempt == 0:
                log.warning("PLAN | JSONDecodeError on attempt 1, retrying with thinking: %r", raw[:120])
                continue
            log.error("PLAN | JSONDecodeError on attempt 2, giving up: %r", raw[:120])
            return {"corrected": transcript, "intent": "action", "steps": [],
                    "ok_response": "", "fail_response": "", "parse_error": raw}

        parsed.setdefault("corrected", transcript)
        parsed.setdefault("intent", "action")
        parsed.setdefault("steps", [])
        parsed.setdefault("ok_response", "")
        parsed.setdefault("already_response", "")
        parsed.setdefault("fail_response", "")

        # Post-validate entity/area ids — fuzzy-fix or drop bad ones
        proposed = parsed["steps"]
        parsed["steps"] = _validate_steps(proposed, entities, areas, transcript)
        if _target_count(parsed["steps"]) < _target_count(proposed):
            # The spoken sentence was written for the plan the model proposed,
            # so it still names devices validation removed — "all fans and the
            # ATX control are off" about an ATX switch we deliberately refused
            # to touch. Drop it and let the executor phrase the result from what
            # actually ran.
            parsed["ok_response"] = ""
            parsed["already_response"] = ""
        result = parsed

        # "ignore" is a deliberate empty plan (TV noise / non-directed speech) —
        # don't burn the thinking retry on it.
        if result["steps"] or result["intent"] == "ignore" or attempt == 1:
            return result
        log.info("PLAN | no actionable steps on attempt 1 — retrying with thinking")

    return result
