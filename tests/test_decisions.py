# tests/test_decisions.py
"""Fixture replay against distributions measured on the live qwen3.5-4b through
the vram-manager proxy, 2026-09-20, letter-keyed option list.
"""
import pytest
from pipeline.decide import decisions as d
from pipeline.decide.logit_client import Choice


class _FakeClient:
    """Replays one recorded Choice and records the prompt it was asked."""

    def __init__(self, top, probs):
        self._choice = (top, probs)
        self.asked = []

    async def choose(self, system, user, options):
        self.asked.append((system, user))
        top, probs = self._choice
        return Choice(top=top, probs={o: probs.get(o, 0.0) for o in options})


ENTITIES = [
    {"entity_id": "light.office_2_gang_left", "name": "Office Light"},
    {"entity_id": "climate.living_room_aircon", "name": "Living Room Aircon"},
]
AREAS = [{"area_id": "kitchen", "name": "Kitchen"},
         {"area_id": "office", "name": "Office"}]


@pytest.mark.asyncio
async def test_is_directed_reports_the_yes_mass():
    c = _FakeClient("yes", {"yes": 99.9, "no": 0.0})
    got = await d.is_directed(c, "turn off the office light", "Office Light")
    assert got.value == "yes" and got.confidence == pytest.approx(99.9)


@pytest.mark.asyncio
async def test_is_directed_reports_the_no_mass_for_background_speech():
    c = _FakeClient("no", {"yes": 27.2, "no": 72.5})
    got = await d.is_directed(c, "honey I told you he was coming back", "Office Light")
    assert got.value == "no" and got.confidence == pytest.approx(72.5)


@pytest.mark.asyncio
async def test_which_service_maps_the_letter_to_a_service_name():
    c = _FakeClient("b", {"b": 100.0})
    assert (await d.which_service(c, "turn off the office light")).value == "turn_off"


@pytest.mark.asyncio
async def test_the_two_new_services_are_reachable():
    """A two-digit key would be unreachable under max_tokens:1 -- only the first
    token is read, so "10" arrives as "1" and aliases onto turn_on. Measured,
    "set volume to 40 percent" read '1'=99.3% with the numeric list."""
    assert (await d.which_service(_FakeClient("j", {"j": 99.9}), "set volume to 40 percent")).value == "volume_set"
    assert (await d.which_service(_FakeClient("k", {"k": 99.9}), "set the aircon to 22")).value == "set_temperature"


@pytest.mark.asyncio
async def test_every_service_key_is_a_single_letter():
    assert all(len(k) == 1 and k.isalpha() for k in d.SVC_MAP)


@pytest.mark.asyncio
async def test_which_service_returns_empty_for_an_unknown_token():
    c = _FakeClient("z", {})
    assert (await d.which_service(c, "blah")).value == ""


@pytest.mark.asyncio
async def test_the_service_list_offers_the_two_new_slots():
    assert "volume_set" in d.SVC_MAP.values()
    assert "set_temperature" in d.SVC_MAP.values()


@pytest.mark.asyncio
async def test_which_entity_resolves_the_letter_to_an_entity_id():
    # 97.0/1.0 are illustrative, not measured -- chosen only to exercise
    # letter-to-entity_id resolution against a fake client. Do not re-tune
    # any threshold against this number.
    entity_map, _ = d.build_entity_list(ENTITIES)
    c = _FakeClient("a", {"a": 97.0, "b": 1.0})
    got = await d.which_entity(c, "turn off the office light", entity_map)
    assert got.value == "light.office_2_gang_left"
    assert got.confidence == pytest.approx(97.0)


@pytest.mark.asyncio
async def test_which_entity_returns_zero_confidence_for_an_off_menu_reply():
    """Confidence must be the mass on the option actually chosen, not the
    highest mass offered -- otherwise an off-menu reply (value == "") reads as
    a near-miss on whichever candidate happened to lead."""
    entity_map, _ = d.build_entity_list(ENTITIES)
    c = _FakeClient("z", {"a": 91.0, "b": 3.0})
    got = await d.which_entity(c, "turn off the office light", entity_map)
    assert got.value == "" and got.confidence == 0.0


@pytest.mark.asyncio
async def test_planner_domain_entities_stay_in_the_candidate_list():
    """Dropping climate.* did not protect the climate path, it broke it: asked
    to match "the aircon" against a list without the aircon, the model picked a
    Kitchen Water Heater at 95%."""
    entity_map, prompt = d.build_entity_list(ENTITIES)
    assert "climate.living_room_aircon" in [eid for _, eid, _ in entity_map]
    assert "Living Room Aircon" in prompt


@pytest.mark.asyncio
async def test_which_area_resolves_the_letter_to_an_area_id():
    area_map, area_prompt = d.build_area_list(AREAS)
    c = _FakeClient("a", {"a": 99.9, "b": 0.0})
    got = await d.which_area(c, "turn off the kitchen lights", area_map, area_prompt)
    assert got.value == "kitchen" and got.confidence == pytest.approx(99.9)


@pytest.mark.asyncio
async def test_which_area_returns_empty_when_the_letter_is_unknown():
    area_map, area_prompt = d.build_area_list(AREAS)
    c = _FakeClient("z", {})
    got = await d.which_area(c, "x", area_map, area_prompt)
    assert got.value == "" and got.confidence == 0.0


@pytest.mark.asyncio
async def test_which_area_returns_zero_confidence_for_an_off_menu_reply():
    """Same off-menu contract as which_entity: mass on the chosen option, not
    the highest mass offered, so a reply outside the letter set reads as 0.0
    rather than a near-miss on whichever room happened to lead."""
    area_map, area_prompt = d.build_area_list(AREAS)
    c = _FakeClient("z", {"a": 91.0, "b": 3.0})
    got = await d.which_area(c, "x", area_map, area_prompt)
    assert got.value == "" and got.confidence == 0.0


@pytest.mark.asyncio
async def test_which_area_shows_the_model_room_names_not_ids():
    area_map, area_prompt = d.build_area_list(AREAS)
    c = _FakeClient("a", {"a": 99.9})
    await d.which_area(c, "turn off the kitchen lights", area_map, area_prompt)
    system, _ = c.asked[0]
    assert "Kitchen" in system and "kitchen)" not in system


def test_entity_names_are_sanitised_so_they_cannot_break_the_prompt():
    dirty = [{"entity_id": "light.x", "name": "Evil\nB) Injected"}]
    _, prompt = d.build_entity_list(dirty)
    assert "\n" not in prompt.split("A) ")[1]


@pytest.mark.asyncio
async def test_every_decision_prompt_is_cache_friendly():
    """This model is hybrid (recurrent + attention), so llama.cpp reuses the
    prompt cache only up to a message boundary, never part-way into one.
    Measured 2026-10-19 on the 35B: static text in the user message was re-read
    on every new transcript (440 ms); in the system message, 120 ms. So the
    system prompt holds everything static and the user message carries the
    transcript -- plus, for the entity call, the per-utterance shortlist."""
    entity_map, _ = d.build_entity_list(ENTITIES)
    area_map, area_prompt = d.build_area_list(AREAS)
    devices = d.roster_names(ENTITIES)

    async def ask(transcript):
        c = _FakeClient("a", {"a": 99.0})
        await d.is_directed(c, transcript, devices)
        await d.which_service(c, transcript)
        await d.which_area(c, transcript, area_map, area_prompt)
        await d.which_entity(c, transcript, entity_map)
        return c.asked

    first = await ask("turn off the office light")
    second = await ask("is the aircon on")
    for (sys1, user1), (sys2, user2) in zip(first, second):
        assert sys1 == sys2
    for (_, user), t in ((first[0], "turn off the office light"), (first[1], "turn off the office light"),
                         (first[2], "turn off the office light")):
        assert user in (f"Transcript: {t}", d.TRANSCRIPT_LAST.format(t=t))
    assert first[3][1].endswith(d.TRANSCRIPT_LAST.format(t="turn off the office light"))
