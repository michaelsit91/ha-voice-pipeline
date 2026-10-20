from tests._plan_helpers import plan_view
import json

import pytest
from unittest.mock import AsyncMock, MagicMock
from pipeline.agents import planner


_EMPTY = '{"intent":"action","steps":[],"ok_response":""}'
_GOOD = ('{"intent":"action","steps":'
         '[{"domain":"light","service":"turn_on","entity_id":"light.a"}],'
         '"ok_response":"ok"}')


@pytest.mark.asyncio
async def test_retries_without_thinking_when_first_attempt_has_no_steps():
    """A thinking retry ran 17-65 s and up to 6,420 tokens on a voice request,
    past the client's 60 s timeout. The retry repeats the fast path with a
    stricter instruction instead."""
    ollama = MagicMock()
    ollama.chat = AsyncMock(side_effect=[_EMPTY, _GOOD])
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    result = plan_view(await planner.plan("turn on the light", entities, [], ollama))
    assert result["steps"], "should recover steps on the retry"
    assert ollama.chat.await_count == 2
    assert all(c.kwargs.get("think") in (False, None) for c in ollama.chat.await_args_list)


@pytest.mark.asyncio
async def test_no_retry_when_first_attempt_succeeds():
    ollama = MagicMock()
    ollama.chat = AsyncMock(side_effect=[_GOOD])
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    result = plan_view(await planner.plan("turn on the light", entities, [], ollama))
    assert result["steps"]
    assert ollama.chat.await_count == 1  # fast path only, no thinking cost
    assert ollama.chat.await_args_list[0].kwargs.get("think") in (False, None)


@pytest.mark.asyncio
async def test_response_naming_a_dropped_device_is_not_spoken():
    """The model writes the spoken sentence for the plan it proposed. When the
    scope guard removes a device from that plan, the sentence still names it —
    announcing an ATX power switch we deliberately refused to touch."""
    plan_json = json.dumps({
        "corrected": "turn off all the fans",
        "intent": "action",
        "steps": [
            {"domain": "fan", "service": "turn_off", "entity_id": "fan.office"},
            {"domain": "switch", "service": "turn_off",
             "entity_id": "switch.atx_control_atx_power"},
        ],
        "ok_response": "All fans and the ATX control are now off.",
    })
    entities = [
        {"entity_id": "fan.office", "name": "Office Ceiling Fan", "state": "on"},
        {"entity_id": "switch.atx_control_atx_power",
         "name": "ATX Control ATX Power", "state": "on"},
    ]
    ollama = MagicMock()
    ollama.chat = AsyncMock(return_value=plan_json)

    out = plan_view(await planner.plan("turn off all the fans", entities, [], ollama))

    assert out["steps"] == [{"domain": "fan", "service": "turn_off",
                             "entity_id": "fan.office"}]
    assert "ATX" not in out["ok_response"]
    assert out["ok_response"] == ""


@pytest.mark.asyncio
async def test_an_untouched_plan_keeps_its_spoken_response():
    plan_json = json.dumps({
        "corrected": "turn off the office fan",
        "intent": "action",
        "steps": [{"domain": "fan", "service": "turn_off", "entity_id": "fan.office"}],
        "ok_response": "The office fan is now off.",
        "already_response": "The office fan is already off.",
        "fail_response": "Sorry.",
    })
    entities = [{"entity_id": "fan.office", "name": "Office Ceiling Fan", "state": "on"}]
    ollama = MagicMock()
    ollama.chat = AsyncMock(return_value=plan_json)

    out = plan_view(await planner.plan("turn off the office fan", entities, [], ollama))
    assert out["ok_response"] == "The office fan is now off."


def test_planner_writes_only_what_is_spoken():
    """Every output token is decode time on the voice path. The planner used to
    write corrected + three spoken sentences; only ok_response is ever read, and
    "already"/"failed" replies are built from the read-back state."""
    assert planner._RESPONSE_SCHEMA["required"] == ["intent", "steps", "ok_response"]
    assert set(planner._RESPONSE_SCHEMA["properties"]) == {"intent", "steps", "ok_response"}
