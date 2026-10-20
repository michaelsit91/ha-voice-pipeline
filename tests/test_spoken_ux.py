from tests._plan_helpers import execute_legacy
"""Spoken-response UX: informative failures, friendly names, no raw HA states."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pipeline import runner
from pipeline.agents import executor
from pipeline.agents.executor import execute
from pipeline.plan import Plan, Step


def _ha(entities=None, state="on"):
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=entities or
        [{"entity_id": "light.kitchen", "name": "Kitchen Light", "state": "off"}])
    ha.get_areas = AsyncMock(return_value=[])
    ha.call_service = AsyncMock(return_value={})
    ha.get_state = AsyncMock(return_value={"entity_id": "light.kitchen", "state": state, "attributes": {}})
    return ha


def _gate(service, entity_id="light.kitchen", domain="light"):
    """Patch the gate into its EXECUTE decision, so these assert the spoken
    result of the gate's direct-execute path without calling a model."""
    intent = "query" if service == "get_state" else "action"
    return patch.object(
        runner, "route",
        AsyncMock(return_value=Plan(intent=intent, steps=(
            Step(domain=domain, service=service, entity_id=entity_id),))))


@pytest.mark.asyncio
async def test_gate_execute_failure_is_informative():
    """A failed device call is spoken plainly, and does not cost a planner
    round-trip — the gate already decided what to do."""
    ha = _ha()
    ha.call_service = AsyncMock(side_effect=Exception("boom"))
    ollama = MagicMock(); ollama.chat = AsyncMock()
    with _gate("turn_on"):
        resp = await runner.run_pipeline("turn on the kitchen light", ha, ollama,
                                         jev=MagicMock())
    assert "Sorry" in resp
    ollama.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_query_unavailable_speaks_not_responding():
    ha = _ha(state="unavailable")
    ollama = MagicMock(); ollama.chat = AsyncMock()
    with _gate("get_state"):
        resp = await runner.run_pipeline("is the kitchen light on", ha, ollama,
                                         jev=MagicMock())
    assert "isn't responding" in resp
    assert "unavailable" not in resp


@pytest.mark.asyncio
async def test_partial_failure_prompt_uses_friendly_names():
    steps = [
        {"domain": "light", "service": "turn_on", "entity_id": "light.living_room_3_gang_1_left_3"},
        {"domain": "light", "service": "turn_on", "entity_id": "light.kitchen"},
    ]
    ollama = MagicMock()
    ollama.chat = AsyncMock(return_value="Partial done.")
    results = [
        {"entity_id": "light.living_room_3_gang_1_left_3", "outcome": "success"},
        {"entity_id": "light.kitchen", "outcome": "failed", "error": "timeout"},
    ]
    names = {"light.living_room_3_gang_1_left_3": "Living Room Middle Ceiling Light",
             "light.kitchen": "Kitchen Light"}
    with patch.object(executor, "_run_step", new=AsyncMock(side_effect=results)):
        await execute_legacy(intent="action", steps=steps, ha=MagicMock(), ollama=ollama,
                      ok_response="ok", entity_names=names)
    prompt = ollama.chat.await_args.kwargs["user"]
    assert "Living Room Middle Ceiling Light" in prompt
    assert "light.living_room_3_gang_1_left_3" not in prompt


# ── F2: one confirmation register — terse ack for simple LLM-path successes ──

def _step_results(results):
    return patch.object(executor, "_run_step", new=AsyncMock(side_effect=results))


@pytest.mark.asyncio
async def test_single_step_action_success_is_terse():
    """Simple single-step LLM-path success speaks the same terse register as the
    fast path ("Done.") instead of a varied full sentence."""
    steps = [{"domain": "light", "service": "turn_on", "entity_id": "light.a"}]
    with _step_results([{"entity_id": "light.a", "outcome": "success"}]):
        text = await execute_legacy(intent="action", steps=steps, ha=MagicMock(),
                             ollama=MagicMock(), ok_response="The office light is now on.")
    assert text == "Done."


@pytest.mark.asyncio
async def test_multi_step_success_keeps_informative_sentence():
    steps = [{"domain": "light", "service": "turn_off", "entity_id": "light.a"},
             {"domain": "fan", "service": "turn_off", "entity_id": "fan.b"}]
    with _step_results([{"entity_id": "light.a", "outcome": "success"},
                        {"entity_id": "fan.b", "outcome": "success"}]):
        text = await execute_legacy(intent="action", steps=steps, ha=MagicMock(),
                             ollama=MagicMock(), ok_response="Lights and fan are off.")
    assert "lights and fan are off" in text.lower()


@pytest.mark.asyncio
async def test_already_case_stays_informative():
    steps = [{"domain": "light", "service": "turn_on", "entity_id": "light.a"}]
    with _step_results([{"entity_id": "light.a", "outcome": "already",
                         "state_before": "on", "state_after": "on"}]):
        text = await execute_legacy(intent="action", steps=steps, ha=MagicMock(), ollama=MagicMock(),
                             ok_response="The light is now on.",
                             entity_names={"light.a": "Office Light"})
    assert text == "The Office Light is already on."


@pytest.mark.asyncio
async def test_already_without_a_readable_state_still_says_already():
    """Area and multi-entity steps carry no per-device state to name."""
    steps = [{"domain": "light", "service": "turn_off", "area_id": "kitchen"},
             {"domain": "fan", "service": "turn_off", "entity_id": ["fan.a", "fan.b"]}]
    with _step_results([{"entity_id": "kitchen", "outcome": "already"},
                        {"entity_id": ["fan.a", "fan.b"], "outcome": "already"}]):
        text = await execute_legacy(intent="action", steps=steps, ha=MagicMock(),
                                    ollama=MagicMock(), ok_response="Kitchen and fans are off.")
    assert text == "That's already done."


@pytest.mark.asyncio
async def test_query_reaching_the_executor_speaks_state_not_done():
    """A question that falls past the query fast path must still be answered with
    the state. The action register's "Done." is not an answer to a question."""
    ha = _ha(state="on")
    resp = await execute_legacy(intent="query",
                         steps=[{"domain": "light", "service": "get_state",
                                 "entity_id": "light.kitchen"}],
                         ha=ha, ollama=MagicMock(),
                         entity_names={"light.kitchen": "Kitchen Light"})
    assert resp == "The Kitchen Light is on."


@pytest.mark.asyncio
async def test_query_intent_never_actuates():
    """A misclassified query carrying a write step must not toggle the device —
    asking whether a light is on cannot be allowed to turn it off."""
    ha = _ha()
    resp = await execute_legacy(intent="query",
                         steps=[{"domain": "light", "service": "toggle",
                                 "entity_id": "light.kitchen"}],
                         ha=ha, ollama=MagicMock())
    ha.call_service.assert_not_awaited()
    assert resp != "Done."


def test_a_few_devices_in_one_state_are_named():
    """"All of those are off" only answers the question if the listener already
    knows which devices were checked."""
    from pipeline.agents.executor import _speak_states
    assert _speak_states([("Kitchen Light 1", "off"), ("Kitchen Light 2", "off")]) == \
        "The Kitchen Light 1 and Kitchen Light 2 are off."
    assert _speak_states([("A", "on"), ("B", "off")]) == "1 on and 1 off."
