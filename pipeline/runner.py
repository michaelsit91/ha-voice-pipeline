import asyncio, json, logging, os, re, time
from dataclasses import asdict, dataclass, field, replace
from pipeline.ha_client import HAClient
from pipeline.llm_client import LLMClient
from pipeline.agents.executor import MUSIC_NOT_FOUND, execute, _speak_states
from pipeline.agents.planner import plan as plan_with_llm
from pipeline.decide import slots
from pipeline.decide.router import RouteContext, route
from pipeline.plan import Defer, Plan

log = logging.getLogger("pipeline")

_MUSIC_CONTROL_SERVICES = frozenset({"media_stop", "media_pause",
                                      "volume_up", "volume_down", "volume_set"})

_FILTER_MAX = 25
_STOP_WORDS = {"is","the","a","an","all","on","off","of","and","or","to","in",
               "are","was","it","be","turn","what","how","does","do"}


ACTION_AUTHORITIES = ("gate_then_planner", "gate")
BLOCKED_REPLY = "Sorry, I couldn't tell what to do."


def _parse_authority(value: str) -> str:
    # Raised at import so a typo stops the container instead of silently
    # meaning "permissive".
    if value not in ACTION_AUTHORITIES:
        raise ValueError(f"ACTION_AUTHORITY={value!r}; "
                         f"expected one of {ACTION_AUTHORITIES}")
    return value


ACTION_AUTHORITY = _parse_authority(
    os.getenv("ACTION_AUTHORITY", "gate_then_planner"))


def _authorised(plan: Plan, mode: str, music_retry: bool = False) -> bool:
    """Under "gate" the planner may decline, read, and correct the title of a
    music request the gate already routed. It may not choose an action."""
    if mode == "gate_then_planner" or plan.source != "planner":
        return True
    if plan.intent in ("ignore", "hesitation"):
        return True
    if plan.intent == "query" and all(s.service == "get_state"
                                      for s in plan.steps):
        return True
    return (music_retry and len(plan.steps) == 1
            and (plan.steps[0].domain, plan.steps[0].service)
            == ("music_assistant", "play_media"))


@dataclass
class _Outcome:
    """One line per utterance, for counting. Holds no transcript and no entity
    id: the transcript is already logged at INFO, and this line is meant for
    grep | jq, not for reading back what someone said."""
    source: str = ""
    intent: str = ""
    defer: str | None = None
    blocked: bool = False
    services: list[str] = field(default_factory=list)

    def record(self, plan: Plan) -> None:
        self.source, self.intent = plan.source, plan.intent
        self.services = [f"{s.domain}.{s.service}" for s in plan.steps]

    def line(self, ms: int) -> str:
        return "OUTCOME " + json.dumps({**asdict(self), "ms": ms},
                                       separators=(",", ":"))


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
    if slots.is_cjk(transcript):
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
    llm: LLMClient,
    jev=None,
    ma=None,
    satellite: str | None = None,
    spotify_search=None,
) -> str:
    outcome = _Outcome()
    started = time.monotonic()
    try:
        return await _run(transcript, ha, llm, jev, ma, satellite,
                          spotify_search, outcome)
    finally:
        log.info(outcome.line(round((time.monotonic() - started) * 1000)))


async def _run(transcript: str, ha: HAClient, llm: LLMClient, jev, ma,
               satellite: str | None, spotify_search, outcome: _Outcome) -> str:
    # Before the roster fetch: a hesitation makes no network call at all, and the
    # fetch used to run first. The OUTCOME line is still recorded — the parked
    # features count these lines. router.py keeps its own check for direct callers.
    if slots.is_hesitation(transcript):
        outcome.record(Plan(intent="hesitation", source="hesitation"))
        log.info("IGNORE | hesitation: %r", transcript)
        return ""

    entities, areas = await asyncio.gather(ha.get_entities(), ha.get_areas())
    # `filtered` is the shortlist the entity decision chooses from; the unfiltered
    # roster is needed to resolve a whole-room command, whose members do not all
    # carry the spoken words in their names. The planner always gets the whole
    # roster: an identical device table on every utterance stays in the prompt cache.
    ctx = RouteContext(entities=entities, areas=areas,
                       filtered=_filter_entities(entities, transcript))

    # With no gate client every transcript goes to the planner -- the same route
    # a gate error takes, and how the pipeline behaved before the gate existed.
    decided = (await route(transcript, ctx, jev) if jev is not None
               else Defer("no_gate_client"))

    if isinstance(decided, Plan):
        plan = _inject_ma_player(decided, ma, satellite)
        if plan is None:
            # A media command names no device, so with no satellite player there
            # is nothing to act on.
            log.warning("ROUTE | no MA player for satellite %r", satellite)
            decided = Defer("no_ma_player")
    if isinstance(decided, Defer):
        log.info("ROUTE | deferring to planner: %s", decided.reason)
        outcome.defer = decided.reason
        plan = _inject_ma_player(
            await plan_with_llm(transcript, entities, areas, llm),
            ma, satellite)
    outcome.record(plan)

    if plan.intent in ("ignore", "hesitation"):
        log.info("IGNORE | %s: %r", plan.intent, transcript)
        return ""
    if not plan.steps:
        return "Sorry, I didn't understand that command."

    if plan.intent == "query" and all(s.service == "get_state" for s in plan.steps):
        spoken = await _read_states(plan, ha, entities)
        if spoken:
            return spoken

    out = await _execute(plan, ha, llm, ma, spotify_search, entities, outcome)
    if out == MUSIC_NOT_FOUND:
        # The one retry loop in this pipeline. A gate-sourced music query is the
        # raw transcript; when Music Assistant resolves nothing, the planner gets
        # one chance to correct the title. Do not add a second loop here.
        log.info("ROUTE | music miss on a raw query -- retrying via planner")
        outcome.defer = "music_not_found"
        retry = _inject_ma_player(
            await plan_with_llm(transcript, entities, areas, llm),
            ma, satellite)
        if retry.intent in ("ignore", "hesitation") or not retry.steps:
            outcome.record(retry)
            return "Sorry, I couldn't find that."
        # A planner-sourced query never defers on a miss, so the executor speaks
        # its own "couldn't find" here; MUSIC_NOT_FOUND cannot come back.
        out = await _execute(retry, ha, llm, ma, spotify_search, entities,
                             outcome, music_retry=True)
    return out


def _inject_ma_player(plan: Plan, ma, satellite: str | None) -> Plan | None:
    """Point music and media-control steps at the satellite's own player.

    Returns None only for a plan that needs a player and cannot get one. A
    planner plan never needs one, so for it this never returns None.
    """
    player = ma.resolve_player(satellite) if ma is not None else None
    if plan.needs_ma_player:
        if not player:
            return None
        return replace(plan, steps=tuple(
            s if s.entity_id else replace(s, entity_id=player)
            for s in plan.steps))
    if not player:
        return plan
    return replace(plan, steps=tuple(
        replace(s, entity_id=player)
        if s.domain == "music_assistant"
        or (s.domain == "media_player" and s.service in _MUSIC_CONTROL_SERVICES)
        else s
        for s in plan.steps))


async def _read_states(plan: Plan, ha: HAClient, entities: list[dict]) -> str:
    """Answer an all-get_state query directly, without the executor."""
    names = {e["entity_id"]: e["name"] for e in entities}
    eids = [s.entity_id for s in plan.steps
            if isinstance(s.entity_id, str) and s.entity_id]
    if not eids:
        return ""
    try:
        states = await asyncio.gather(*[ha.get_state(e) for e in eids],
                                      return_exceptions=True)
        valid = [(names.get(st["entity_id"], st["entity_id"]), st["state"])
                 for st in states if not isinstance(st, Exception)]
    except Exception:
        return ""
    return _speak_states(valid) if valid else ""


async def _execute(plan: Plan, ha: HAClient, llm: LLMClient, ma,
                   spotify_search, entities: list[dict], outcome: _Outcome,
                   music_retry: bool = False) -> str:
    outcome.record(plan)
    if not _authorised(plan, ACTION_AUTHORITY, music_retry):
        outcome.blocked = True
        log.warning("AUTHORITY | planner action blocked: %s", outcome.services)
        return BLOCKED_REPLY
    return await execute(plan, ha, llm, ma=ma, spotify_search=spotify_search,
                         entity_names={e["entity_id"]: e["name"] for e in entities})
