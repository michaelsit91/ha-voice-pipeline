# tests/test_router.py
import pytest
from pipeline.decide import router as r
from pipeline.decide.logit_client import Choice
from pipeline.plan import Defer, Plan

LIVE_ENTITIES = [
    {"entity_id": "switch.living_room_3_gang_1_center", "name": "Kitchen Light 1"},
    {"entity_id": "light.living_room_3_gang_1_center",  "name": "Kitchen Light 1"},
    {"entity_id": "switch.kitchen_2_gang_right",        "name": "Kitchen Light 2"},
    {"entity_id": "light.kitchen_2_gang_right_2",       "name": "Kitchen Light 2"},
    {"entity_id": "switch.kitchen_hob",                 "name": "Kitchen Hob"},
    {"entity_id": "light.office_2_gang_left",           "name": "Office Light"},
    {"entity_id": "climate.living_room_aircon",         "name": "Living Room Aircon"},
    {"entity_id": "media_player.respeaker_lite_2",      "name": "Spotify"},
]
AREAS = [
    {"area_id": "kitchen", "name": "Kitchen", "entities": [
        "switch.living_room_3_gang_1_center", "light.living_room_3_gang_1_center",
        "switch.kitchen_2_gang_right", "light.kitchen_2_gang_right_2",
        "switch.kitchen_hob"]},
    {"area_id": "office", "name": "Office", "entities": ["light.office_2_gang_left"]},
]


class _Scripted:
    """Answers by which decision is being asked, so call order is not baked in."""

    def __init__(self, **answers):
        self.answers = answers
        self.asked = []

    async def choose(self, system, user, options):
        if "command detector" in system:   kind = "intent"
        elif "Identify the action" in system: kind = "service"
        elif "which room" in system:       kind = "area"
        else:                              kind = "entity"
        self.asked.append(kind)
        if kind not in self.answers:
            raise AssertionError(f"router asked an unscripted {kind!r} decision")
        top, probs = self.answers[kind]
        return Choice(top=top, probs={o: probs.get(o, 0.0) for o in options})


def _ctx():
    return r.RouteContext(entities=LIVE_ENTITIES, areas=AREAS, filtered=LIVE_ENTITIES)


@pytest.mark.asyncio
async def test_a_room_command_targets_every_light_in_that_area_only():
    """The defect this architecture exists to prevent: measured, the old scope
    question read group 19.4% here, so the gate executed on one arbitrary
    kitchen switch and left the other ceiling light on."""
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                  area=("a", {"a": 99.9}))
    plan = await r.route("turn off the kitchen lights", _ctx(), c)
    assert isinstance(plan, Plan) and len(plan.steps) == 1
    step = plan.steps[0]
    assert sorted(step.entity_id) == ["light.kitchen_2_gang_right_2",
                                      "light.living_room_3_gang_1_center"]
    assert step.service == "turn_off" and not step.area_id
    assert "entity" not in c.asked, "a group command needs no entity decision"


@pytest.mark.asyncio
async def test_a_roomless_group_command_defers():
    """"turn off the lights" names no room; measured, the area question answers
    Living Room 84.6% anyway, which is a prior and not a resolution."""
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}))
    got = await r.route("turn off the lights", _ctx(), c)
    assert isinstance(got, Defer) and got.reason == "group_no_area"
    assert "area" not in c.asked


@pytest.mark.asyncio
async def test_a_singular_command_executes_on_the_named_entity():
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                  entity=("f", {"f": 97.0}))
    plan = await r.route("turn off the office light", _ctx(), c)
    assert plan.steps[0].entity_id == "light.office_2_gang_left"
    assert plan.steps[0].domain == "light"


@pytest.mark.asyncio
async def test_confident_background_speech_becomes_an_ignore_plan():
    c = _Scripted(intent=("no", {"no": 97.0}))
    plan = await r.route("flable suit of jade", _ctx(), c)
    assert isinstance(plan, Plan) and plan.intent == "ignore" and plan.steps == ()
    assert c.asked == ["intent"], "one call settles background speech"


@pytest.mark.asyncio
async def test_unconfident_speech_defers():
    c = _Scripted(intent=("no", {"yes": 27.2, "no": 72.5}))
    got = await r.route("honey I told you he was coming back", _ctx(), c)
    assert isinstance(got, Defer)


@pytest.mark.asyncio
async def test_volume_set_reads_the_percentage_and_targets_the_player():
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("j", {"j": 99.9}))
    plan = await r.route("set volume to 40 percent", _ctx(), c)
    assert plan.needs_ma_player is True
    assert plan.steps[0].service == "volume_set"
    assert plan.steps[0].data == {"volume_level": 0.4}


@pytest.mark.asyncio
async def test_volume_set_without_a_percentage_defers():
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("j", {"j": 99.9}))
    got = await r.route("set the volume please", _ctx(), c)
    assert isinstance(got, Defer) and got.reason == "no_percentage"


@pytest.mark.asyncio
async def test_set_temperature_still_chooses_which_climate_entity():
    """A house has several aircons, so the slot supplies the value and the
    entity decision supplies the target."""
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("k", {"k": 99.9}),
                  entity=("g", {"g": 96.0}))
    plan = await r.route("set the aircon to 22", _ctx(), c)
    assert plan.steps[0].domain == "climate"
    assert plan.steps[0].entity_id == "climate.living_room_aircon"
    assert plan.steps[0].data == {"temperature": 22}


@pytest.mark.asyncio
async def test_play_media_carries_the_raw_query():
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("i", {"i": 99.7}))
    plan = await r.route("play blainding lites", _ctx(), c)
    assert plan.steps[0].domain == "music_assistant"
    assert plan.steps[0].data["query"] == "blainding lites"
    assert plan.needs_ma_player is True


@pytest.mark.asyncio
async def test_media_control_skips_entity_selection():
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("h", {"h": 99.7}))
    plan = await r.route("pause the music", _ctx(), c)
    assert plan.needs_ma_player is True and plan.steps[0].entity_id == ""
    assert "entity" not in c.asked


@pytest.mark.asyncio
async def test_a_climate_entity_chosen_for_a_non_climate_service_defers():
    """turn_on against climate.* has no temperature, so the planner owns it."""
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("a", {"a": 99.8}),
                  entity=("g", {"g": 95.0}))
    got = await r.route("turn the aircon to high", _ctx(), c)
    assert isinstance(got, Defer) and got.reason == "domain_climate"


@pytest.mark.asyncio
async def test_a_low_confidence_entity_defers():
    c = _Scripted(intent=("yes", {"yes": 99.0}), service=("b", {"b": 100.0}),
                  entity=("f", {"f": 41.0}))
    got = await r.route("turn off the thing", _ctx(), c)
    assert isinstance(got, Defer) and got.reason.startswith("low_entity")


@pytest.mark.asyncio
async def test_an_unreachable_model_defers_rather_than_raising():
    class _Broken:
        async def choose(self, *a, **k): raise RuntimeError("connection refused")

    got = await r.route("turn off the office light", _ctx(), _Broken())
    assert isinstance(got, Defer) and got.reason == "gate_error"


@pytest.mark.asyncio
async def test_hesitation_is_settled_before_any_model_call():
    c = _Scripted()
    plan = await r.route("hold on", _ctx(), c)
    assert plan.intent == "hesitation" and plan.steps == ()
    assert c.asked == []


@pytest.mark.asyncio
async def test_no_candidate_entities_defers():
    c = _Scripted()
    ctx = r.RouteContext(entities=[], areas=AREAS, filtered=[])
    got = await r.route("turn off the office light", ctx, c)
    assert isinstance(got, Defer) and got.reason == "no_gateable_entities"


@pytest.mark.asyncio
async def test_a_song_title_with_a_device_noun_is_still_music():
    """Measured live 2026-10-13: "play blinding lights" read as a whole-room
    command because "lights" is a plural device noun, so the gate deferred with
    group_play_media. A player service acts on the satellite, never on a room,
    so scope must not be consulted for it."""
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("i", {"i": 99.9}))
    plan = await r.route("play blinding lights", _ctx(), c)
    assert isinstance(plan, Plan), plan
    assert plan.needs_ma_player
    assert plan.steps[0].data["query"] == "blinding lights"


@pytest.mark.asyncio
async def test_router_skips_the_entity_call_when_the_name_resolves():
    """The saving is the round-trip: ~47ms, a third of the gate's ~141ms."""
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}))
    plan = await r.route("turn off the office light", _ctx(), c)
    assert isinstance(plan, Plan)
    assert plan.steps[0].entity_id == "light.office_2_gang_left"
    assert "entity" not in c.asked, "an unambiguous name needs no model call"


@pytest.mark.asyncio
async def test_router_still_asks_the_model_when_the_name_is_garbled():
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                  entity=("f", {"f": 97.0}))
    plan = await r.route("tun off the oface light", _ctx(), c)
    assert "entity" in c.asked


@pytest.mark.parametrize("transcript", [
    "turn off the office light and the fan",
    "turn off the office light and turn on the fan",
    "turn off the office light, then the aircon",
])
@pytest.mark.asyncio
async def test_a_compound_command_defers_to_the_planner(transcript):
    """Final review 2026-10-13: the name fast path ran half of these and said
    "Done." while the fan stayed on. Before it, the entity question deferred them
    only because its confidence happened to fall under the threshold."""
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                  entity=("f", {"f": 97.0}))
    got = await r.route(transcript, _ctx(), c)
    assert isinstance(got, Defer) and got.reason == "compound"
    assert "entity" not in c.asked


@pytest.mark.parametrize("transcript", [
    "dim the kitchen lights to 30 percent",
    "dim the office light",
    "brighten the office light",
])
@pytest.mark.asyncio
async def test_a_level_command_is_not_an_on_off_command(transcript):
    """Final review 2026-10-13, live: "dim the kitchen lights to 30 percent" read
    turn_off at 99.5%, so the gate switched the room off. The service list has no
    brightness option, so a level request defers instead of becoming on/off."""
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 99.5}),
                  area=("a", {"a": 99.9}), entity=("f", {"f": 97.0}))
    got = await r.route(transcript, _ctx(), c)
    assert isinstance(got, Defer) and got.reason == "level_not_on_off"


@pytest.mark.asyncio
async def test_a_room_command_sends_each_domain_its_own_service():
    """Final review 2026-10-13: the group step took members[0]'s domain, so an
    unmirrored smart-plug lamp got light.turn_off, which HA ignores."""
    entities = [{"entity_id": "light.bedroom_bulb", "name": "Bedroom Light"},
                {"entity_id": "switch.bedroom_lamp", "name": "Bedroom Lamp"}]
    areas = [{"area_id": "bedroom", "name": "Bedroom",
              "entities": ["light.bedroom_bulb", "switch.bedroom_lamp"]}]
    ctx = r.RouteContext(entities=entities, areas=areas, filtered=entities)
    c = _Scripted(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                  area=("a", {"a": 99.9}))
    plan = await r.route("turn off the bedroom lights", ctx, c)
    assert isinstance(plan, Plan)
    assert sorted((s.domain, s.entity_id) for s in plan.steps) == [
        ("light", ("light.bedroom_bulb",)), ("switch", ("switch.bedroom_lamp",))]
    assert all(s.service == "turn_off" for s in plan.steps)


@pytest.mark.asyncio
async def test_chinese_goes_to_the_planner_without_a_gate_call():
    """Measured 2026-10-18: the 35B gate read Chinese commands as background
    speech and IGNORED them; the 4B picked the wrong device. The planner, given
    the whole roster, gets them right."""
    class _NoCalls:
        async def choose(self, system, user, options):
            raise AssertionError("the gate must not be asked about a Chinese command")

    ctx = r.RouteContext(entities=LIVE_ENTITIES, areas=AREAS, filtered=LIVE_ENTITIES)
    got = await r.route("打开办公室灯", ctx, _NoCalls())
    assert isinstance(got, Defer) and got.reason == "cjk"


@pytest.mark.asyncio
async def test_a_rule_decided_action_skips_the_service_call():
    asked = []

    class _Client:
        async def choose(self, system, user, options):
            asked.append(system)
            return Choice(top="yes", probs={o: (99.0 if o == "yes" else 0.0) for o in options})

    ctx = r.RouteContext(entities=LIVE_ENTITIES, areas=AREAS, filtered=LIVE_ENTITIES)
    got = await r.route("turn off the office light", ctx, _Client())
    assert isinstance(got, Plan) and got.steps[0].service == "turn_off"
    assert len(asked) == 1  # is_directed only: service by rule, entity by name


@pytest.mark.asyncio
async def test_the_directed_prompt_names_the_whole_roster_so_it_stays_cached():
    """Measured live 2026-10-19: with the per-utterance shortlist in it, a new
    transcript cost 0.3-0.9 s on the 35B against 0.06 s once cached. Only the
    transcript may differ between two utterances."""
    asked = []

    class _Client:
        async def choose(self, system, user, options):
            asked.append(system)
            return Choice(top="no", probs={o: (99.0 if o == "no" else 0.0) for o in options})

    office = [e for e in LIVE_ENTITIES if e["name"] == "Office Light"]
    kitchen = [e for e in LIVE_ENTITIES if e["name"].startswith("Kitchen")]
    await r.route("turn off the office light", r.RouteContext(LIVE_ENTITIES, AREAS, office), _Client())
    await r.route("turn on the kitchen light", r.RouteContext(LIVE_ENTITIES, AREAS, kitchen), _Client())
    first, second = asked
    assert first == second
    assert all(e["name"] in first for e in LIVE_ENTITIES)


def _directed_client(yes_pct):
    class _Client:
        async def choose(self, system, user, options):
            probs = {o: 0.0 for o in options}
            if "yes" in options:
                probs.update(yes=yes_pct, no=100.0 - yes_pct)
            else:
                probs[options[0]] = 99.0
            top = max(probs, key=probs.get)
            return Choice(top=top, probs=probs)
    return _Client()


@pytest.mark.asyncio
async def test_a_rule_read_command_passes_on_a_lower_directed_confidence():
    """Measured live 2026-10-19 on the 35B: "louder" read directed 68% and
    "play blinding lights" 56%, under the 70% bar, so both took the planner
    (1.4-1.8 s). When a rule has already read the action off the words, that
    is evidence of a command in its own right."""
    ctx = r.RouteContext(entities=LIVE_ENTITIES, areas=AREAS, filtered=LIVE_ENTITIES)
    got = await r.route("play blinding lights", ctx, _directed_client(56.0))
    assert isinstance(got, Plan) and got.steps[0].service == "play_media"


@pytest.mark.asyncio
async def test_without_a_rule_the_directed_bar_is_unchanged():
    ctx = r.RouteContext(entities=LIVE_ENTITIES, areas=AREAS, filtered=LIVE_ENTITIES)
    got = await r.route("make the office dark", ctx, _directed_client(56.0))
    assert isinstance(got, Defer) and got.reason.startswith("low_cmd")


@pytest.mark.asyncio
async def test_confident_background_speech_is_still_ignored_when_a_rule_fires():
    ctx = r.RouteContext(entities=LIVE_ENTITIES, areas=AREAS, filtered=LIVE_ENTITIES)
    got = await r.route("play blinding lights", ctx, _directed_client(10.0))
    assert isinstance(got, Plan) and got.intent == "ignore"
