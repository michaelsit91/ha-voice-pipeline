"""The decision tree. Returns a Plan, or a Defer naming why the planner is needed.

Decisions are asked in order, not concurrently. Measured on this stack,
llama-router serialises concurrent requests onto one upstream instance whatever
--parallel says (asyncio.gather 429 ms vs 432 ms for a plain loop), so
concurrency buys nothing and a settled answer stopping the remaining calls is a
real saving: background speech costs one call instead of three.
"""
import logging
import os
from dataclasses import dataclass

from pipeline import vocabulary as v
from pipeline.decide import decisions as dec
from pipeline.decide import slots
from pipeline.plan import Defer, Plan, Step

log = logging.getLogger("pipeline")

_BG_THRESHOLD   = int(os.getenv("JEV_BG_THRESHOLD",   "80"))
_CMD_THRESHOLD  = int(os.getenv("JEV_CMD_THRESHOLD",  "70"))
# The command bar when a rule has already read the action off the words: that is
# evidence of a command in its own right. Measured on the 35B, "louder" read 68%
# and "play blinding lights" 56%, so the full bar sent both to the planner.
_RULE_CMD_THRESHOLD = int(os.getenv("JEV_RULE_CMD_THRESHOLD", "50"))
_ENT_THRESHOLD  = int(os.getenv("JEV_ENT_THRESHOLD",  "80"))
_AREA_THRESHOLD = int(os.getenv("JEV_AREA_THRESHOLD", "70"))
_AREA_NAME_MIN  = int(os.getenv("JEV_AREA_NAME_MIN",  "80"))

# Domains the gate never actuates directly: climate needs a temperature the
# service list cannot carry for a non-set_temperature service, and
# music_assistant is handled by the executor's own music path.
_PLANNER_DOMAINS = frozenset({"climate", "music_assistant"})

# Services that act on the satellite's own player, so no entity is chosen.
# volume_set is NOT here: it needs a slot value, so it has its own branch above.
_MA_PLAYER_SERVICES = frozenset({"volume_up", "volume_down", "media_stop",
                                 "media_pause"})
# Services a whole-room command may use. A group get_state would hand the runner
# a list where its query path expects one entity.
_GROUP_SERVICES = frozenset({"turn_on", "turn_off", "toggle"})


@dataclass(frozen=True)
class RouteContext:
    entities: list[dict]   # full roster, for group resolution
    areas: list[dict]
    filtered: list[dict]   # transcript-filtered shortlist for the entity call


async def route(transcript: str, ctx: RouteContext, client) -> Plan | Defer:
    """Never raises. Any failure becomes a Defer, so the planner answers and a
    gate fault is never user-visible."""
    if slots.is_hesitation(transcript):
        log.info("ROUTE | hesitation %r", transcript)
        return Plan(intent="hesitation", source="hesitation")
    try:
        return await _route(transcript, ctx, client)
    except Exception as exc:
        log.warning("ROUTE | gate error, deferring to planner: %s", exc)
        return Defer("gate_error")


async def _route(transcript: str, ctx: RouteContext, client) -> Plan | Defer:
    # Measured 2026-10-18: the 35B read Chinese commands as background speech
    # and ignored them; the 4B picked the wrong device. The planner, given the
    # whole roster, gets them right.
    if slots.is_cjk(transcript):
        return Defer("cjk")
    entity_map, _ = dec.build_entity_list(ctx.filtered)
    if not entity_map:
        return Defer("no_gateable_entities")

    # The whole roster, not the shortlist: a per-utterance list made every new
    # transcript re-read ~85 tokens, 0.3-0.9 s on the 35B against 0.06 s cached.
    directed = await dec.is_directed(client, transcript, dec.roster_names(ctx.entities))
    if directed.value == "no" and directed.confidence >= _BG_THRESHOLD:
        log.info("ROUTE | background(%.0f%%) -> IGNORE", directed.confidence)
        return Plan(intent="ignore")
    cmd_conf = directed.confidence if directed.value == "yes" else 0.0
    ruled = slots.service(transcript)
    if cmd_conf < (_RULE_CMD_THRESHOLD if ruled else _CMD_THRESHOLD):
        log.info("ROUTE | command(%.0f%%) < threshold -> planner", cmd_conf)
        return Defer(f"low_cmd_{cmd_conf:.0f}pct")

    # A rule that reads the action off the words saves a model call; only an
    # action no rule can read is asked of the model.
    service = ruled or (await dec.which_service(client, transcript)).value
    if not service:
        return Defer("unknown_service")

    if service == "play_media":
        query = slots.music_query(transcript)
        if not query:
            return Defer("no_music_query")
        return Plan(intent="action", needs_ma_player=True, steps=(
            Step(domain="music_assistant", service="play_media",
                 data={"query": query, "media_type": "track"}),))

    if service == "volume_set":
        level = slots.percentage(transcript)
        if level is None:
            return Defer("no_percentage")
        return Plan(intent="action", needs_ma_player=True, steps=(
            Step(domain="media_player", service="volume_set",
                 data={"volume_level": level}),))

    if service in _MA_PLAYER_SERVICES:
        return Plan(intent="action", needs_ma_player=True, steps=(
            Step(domain="media_player", service=service),))

    # After the player services: they act on the satellite, never on a room, and
    # a song title can carry a plural device noun ("play blinding lights") or an
    # "and" ("play rock and roll").
    if slots.is_compound(transcript):
        return Defer("compound")
    if service in _GROUP_SERVICES and slots.is_level_request(transcript):
        # Measured live: "dim the kitchen lights to 30 percent" reads turn_off
        # at 99.5%. The service list has no brightness option to answer with.
        return Defer("level_not_on_off")

    if slots.is_group_scope(transcript):
        return await _group(transcript, service, ctx, client)

    # An exact spoken name resolves without the model. Saves the whole ~47ms
    # round-trip, which is a third of the gate's budget.
    resolved = v.resolve_entity(transcript, ctx.filtered)
    if resolved:
        domain = resolved.split(".")[0]
        if domain not in _PLANNER_DOMAINS and service != "set_temperature":
            intent = "query" if service == "get_state" else "action"
            log.info("ROUTE | %s resolved by name -> EXECUTE (no entity call)", resolved)
            return Plan(intent=intent, steps=(
                Step(domain=domain, service=service, entity_id=resolved),))

    entity = await dec.which_entity(client, transcript, entity_map)
    if entity.confidence < _ENT_THRESHOLD:
        return Defer(f"low_entity_{entity.confidence:.0f}pct")
    if not entity.value:
        return Defer("unknown_entity_letter")

    domain = entity.value.split(".")[0]

    if service == "set_temperature":
        degrees = slots.temperature(transcript)
        if degrees is None:
            return Defer("no_temperature")
        if domain != "climate":
            return Defer(f"set_temperature_on_{domain}")
        return Plan(intent="action", steps=(
            Step(domain="climate", service="set_temperature",
                 entity_id=entity.value, data={"temperature": degrees}),))

    if domain in _PLANNER_DOMAINS:
        return Defer(f"domain_{domain}")

    intent = "query" if service == "get_state" else "action"
    log.info("ROUTE | cmd(%.0f%%) %s %s(%.0f%%) -> EXECUTE",
             cmd_conf, service, entity.value, entity.confidence)
    return Plan(intent=intent, steps=(
        Step(domain=domain, service=service, entity_id=entity.value),))


async def _group(transcript: str, service: str, ctx: RouteContext,
                 client) -> Plan | Defer:
    if service not in _GROUP_SERVICES:
        return Defer(f"group_{service}")

    domain, kind_words = v.kind_of(transcript)
    if not domain:
        return Defer("group_no_kind")
    if domain in _PLANNER_DOMAINS:
        return Defer(f"group_domain_{domain}")
    if not v.names_an_area(transcript, ctx.areas, _AREA_NAME_MIN):
        return Defer("group_no_area")

    area_map, area_prompt = dec.build_area_list(ctx.areas)
    if not area_map:
        return Defer("no_areas")

    area_d = await dec.which_area(client, transcript, area_map, area_prompt)
    if area_d.confidence < _AREA_THRESHOLD:
        return Defer(f"low_area_{area_d.confidence:.0f}pct")
    if not area_d.value:
        return Defer("unknown_area_letter")

    area = next((a for a in ctx.areas if a["area_id"] == area_d.value), None)
    if area is None:
        return Defer("unknown_area")

    members = [m for m in v.resolve_group(area, kind_words, domain, ctx.entities)
               if m.split(".")[0] not in _PLANNER_DOMAINS]
    if not members:
        return Defer(f"group_empty_{area_d.value}")

    # One step per domain: HA's light service ignores a switch.* entity, so an
    # unmirrored smart-plug lamp needs switch.turn_off of its own.
    by_domain: dict[str, list[str]] = {}
    for m in members:
        by_domain.setdefault(m.split(".")[0], []).append(m)
    log.info("ROUTE | area %s(%.0f%%) %s -> EXECUTE on %d %s entities",
             area_d.value, area_d.confidence, service, len(members), domain)
    return Plan(intent="action", steps=tuple(
        Step(domain=d, service=service, entity_id=tuple(eids))
        for d, eids in sorted(by_domain.items())))
