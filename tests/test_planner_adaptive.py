from tests._plan_helpers import plan_view
import json

import pytest
from unittest.mock import AsyncMock, MagicMock
from pipeline.agents import planner


_EMPTY = '{"corrected":"x","intent":"action","steps":[],"ok_response":"","already_response":"","fail_response":""}'
_GOOD = ('{"corrected":"x","intent":"action","steps":'
         '[{"domain":"light","service":"turn_on","entity_id":"light.a"}],'
         '"ok_response":"ok","already_response":"","fail_response":""}')


@pytest.mark.asyncio
async def test_retries_with_thinking_when_first_attempt_has_no_steps():
    ollama = MagicMock()
    ollama.chat = AsyncMock(side_effect=[_EMPTY, _GOOD])
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    result = plan_view(await planner.plan("turn on the light", entities, [], ollama))
    assert result["steps"], "should recover steps on the thinking retry"
    assert ollama.chat.await_count == 2
    # fast path first (no thinking), thinking only on retry
    assert ollama.chat.await_args_list[0].kwargs.get("think") in (False, None)
    assert ollama.chat.await_args_list[1].kwargs.get("think") is True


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
        "already_response": "All fans and the ATX control are already off.",
        "fail_response": "Sorry.",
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
    assert "ATX" not in out["already_response"]
    assert out["ok_response"] == ""
    assert out["already_response"] == ""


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
