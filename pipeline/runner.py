import asyncio, logging, re
from pipeline.ha_client import HAClient
from pipeline.ollama_client import OllamaClient
from pipeline.agents.planner import plan, _HESITATION_PATTERNS
from pipeline.agents.executor import (execute, _run_music_step, _speak_states)
from pipeline.agents.jev_gate import jev_gate, GateResult, JevClient

log = logging.getLogger("pipeline")

_MUSIC_CONTROL_SERVICES = frozenset({"media_stop", "media_pause",
                                      "volume_up", "volume_down", "volume_set"})

_CJK_RE = re.compile(r'[一-鿿㐀-䶿＀-￯]')
_FILTER_MAX = 25
_STOP_WORDS = {"is","the","a","an","all","on","off","of","and","or","to","in",
               "are","was","it","be","turn","what","how","does","do"}


def _is_cjk(text: str) -> bool:
    return len(_CJK_RE.findall(text)) >= 2


def _fuzzy_entity_candidates(
    transcript: str, entities: list[dict], exclude: set[str], threshold: int = 72, limit: int = 8
) -> list[dict]:
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return []
    t = transcript.lower()
    scored = [(fuzz.token_set_ratio(t, e["name"].lower()), e)
              for e in entities if e["entity_id"] not in exclude]
    scored = [(s, e) for s, e in scored if s >= threshold]
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:limit]]


def _filter_entities(entities: list[dict], transcript: str) -> list[dict]:
    if _is_cjk(transcript):
        return entities
    words = {w.lower() for w in re.split(r'\W+', transcript) if len(w) > 2} - _STOP_WORDS
    if not words:
        return entities
    scored = sorted(
        ((e, sum(1 for w in words if w in e["name"].lower())) for e in entities),
        key=lambda x: -x[1],
    )
    matched = [e for e, s in scored if s >= 1]
    matched_ids = {e["entity_id"] for e in matched}
    fuzzy = _fuzzy_entity_candidates(transcript, entities, exclude=matched_ids)
    if matched:
        return (matched + fuzzy)[:_FILTER_MAX]
    return fuzzy or entities


async def run_pipeline(
    transcript: str,
    ha: HAClient,
    ollama: OllamaClient,
    jev: JevClient | None = None,
    ma=None,
    satellite: str | None = None,
    spotify_search=None,
) -> str:
    # Hesitation/cancellation — zero latency, no model calls needed
    if _HESITATION_PATTERNS.search(transcript):
        log.info("PLAN | intent=hesitation  transcript=%r", transcript)
        return ""

    entities, areas = await asyncio.gather(ha.get_entities(), ha.get_areas())
    filtered = _filter_entities(entities, transcript)

    # OpenJev gate: classifies intent, routes to IGNORE/EXECUTE/PLANNER.
    # With no gate client every transcript goes to the planner — the same route
    # a gate error takes, and how the pipeline behaved before the gate existed.
    gate = (await jev_gate(transcript, filtered, jev) if jev is not None
            else GateResult(decision="PLANNER", reason="no_gate_client"))

    if gate.decision == "IGNORE":
        log.info("JEV | IGNORE  transcript=%r", transcript)
        return ""

    # A media-control decision names no device, so it needs the satellite's
    # Music Assistant player. Resolve it BEFORE the execute branch: with no
    # player there is nothing to act on, and the decision has to become a
    # planner fallthrough rather than an execute against an empty entity_id.
    if gate.decision == "EXECUTE" and gate.needs_ma_player:
        ma_player = ma.resolve_player(satellite) if ma is not None else None
        if ma_player:
            gate.entity_id = ma_player
        else:
            log.warning("JEV | no MA player for satellite %r → PLANNER", satellite)
            gate = GateResult(decision="PLANNER", reason="no_ma_player")

    if gate.decision == "EXECUTE":
        step = {"domain": gate.domain, "service": gate.service,
                "entity_id": gate.entity_id}
        log.info("JEV | EXECUTE %s.%s  entity=%s", gate.domain, gate.service, step.get("entity_id"))
        jev_intent = "query" if gate.service == "get_state" else "action"
        return await execute(
            intent=jev_intent,
            steps=[step],
            ha=ha,
            ollama=ollama,
            ok_response="",
            already_response="",
            fail_response="",
            ma=ma,
            spotify_search=spotify_search,
            entity_names={e["entity_id"]: e["name"] for e in entities},
        )

    # PLANNER path (gate uncertain, multi-device, music, climate, or gate error)
    planned = await plan(transcript, filtered, areas, ollama)
    log.info("PLAN | intent=%s corrected=%r steps=%s",
             planned.get("intent"), planned.get("corrected"), planned.get("steps"))

    if planned.get("intent") == "ignore":
        log.info("IGNORE | non-directed speech: %r", transcript)
        return ""
    if not planned.get("steps"):
        return "Sorry, I didn't understand that command."

    if ma is not None:
        ma_player = ma.resolve_player(satellite)
        if ma_player:
            for step in planned["steps"]:
                if step.get("domain") == "music_assistant":
                    step["entity_id"] = ma_player
                elif (step.get("domain") == "media_player"
                      and step.get("service") in _MUSIC_CONTROL_SERVICES):
                    step["entity_id"] = ma_player

    # State queries: read directly without executor LLM
    if planned.get("intent") == "query":
        steps = planned["steps"]
        if all(s.get("service") == "get_state" for s in steps):
            entity_map = {e["entity_id"]: e["name"] for e in entities}
            eids = [s["entity_id"] for s in steps
                    if isinstance(s.get("entity_id"), str)]
            if eids:
                try:
                    states = await asyncio.gather(
                        *[ha.get_state(eid) for eid in eids], return_exceptions=True
                    )
                    valid = [(entity_map.get(st["entity_id"], st["entity_id"]), st["state"])
                             for st in states if not isinstance(st, Exception)]
                    if valid:
                        return _speak_states(valid)
                except Exception:
                    pass

    return await execute(
        intent=planned["intent"],
        steps=planned["steps"],
        ha=ha,
        ollama=ollama,
        ok_response=planned.get("ok_response", ""),
        already_response=planned.get("already_response", ""),
        fail_response=planned.get("fail_response", ""),
        ma=ma,
        spotify_search=spotify_search,
        entity_names={e["entity_id"]: e["name"] for e in entities},
    )
