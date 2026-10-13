# tests/test_authority.py
"""Under ACTION_AUTHORITY=gate the planner may say no, may read, and may
correct a music title the gate already chose. It may not actuate."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipeline import runner
from pipeline.plan import Plan, Step
from pipeline.runner import _authorised, _parse_authority, run_pipeline

OFFICE = {"entity_id": "light.office_2_gang_left", "name": "Office Light",
          "state": "on"}


def _ha():
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=[OFFICE])
    ha.get_areas = AsyncMock(return_value=[])
    ha.get_state = AsyncMock(return_value={"entity_id": OFFICE["entity_id"],
                                           "state": "on"})
    return ha


def _ollama(planned: dict):
    o = MagicMock()
    o.chat = AsyncMock(return_value=json.dumps(planned))
    return o


_TURN_OFF = Step(domain="light", service="turn_off",
                 entity_id="light.office_2_gang_left")
_READ = Step(domain="light", service="get_state",
             entity_id="light.office_2_gang_left")
_PLAY = Step(domain="music_assistant", service="play_media",
             data={"query": "Blinding Lights"})


@pytest.mark.parametrize("value", ["gate_then_planner", "gate"])
def test_the_two_authorities_parse(value):
    assert _parse_authority(value) == value


@pytest.mark.parametrize("value", ["gate_only", "", "GATE", "planner"])
def test_an_unknown_authority_is_refused(value):
    with pytest.raises(ValueError):
        _parse_authority(value)


@pytest.mark.parametrize("plan,music_retry,allowed", [
    # The gate always has authority.
    (Plan(intent="action", source="gate", steps=(_TURN_OFF,)), False, True),
    # The planner may decline, cancel and read.
    (Plan(intent="ignore", source="planner"), False, True),
    (Plan(intent="hesitation", source="hesitation"), False, True),
    (Plan(intent="query", source="planner", steps=(_READ,)), False, True),
    # The planner may not actuate.
    (Plan(intent="action", source="planner", steps=(_TURN_OFF,)), False, False),
    (Plan(intent="query", source="planner", steps=(_READ, _TURN_OFF)), False, False),
    # A music title correction is allowed only as the retry, only as one play_media step.
    (Plan(intent="action", source="planner", steps=(_PLAY,)), True, True),
    (Plan(intent="action", source="planner", steps=(_PLAY,)), False, False),
    (Plan(intent="action", source="planner", steps=(_PLAY, _TURN_OFF)), True, False),
    (Plan(intent="action", source="planner", steps=(_TURN_OFF,)), True, False),
])
def test_strict_authority_table(plan, music_retry, allowed):
    assert _authorised(plan, "gate", music_retry) is allowed


def test_the_default_authority_allows_any_plan():
    plan = Plan(intent="action", source="planner", steps=(_TURN_OFF, _PLAY))
    assert _authorised(plan, "gate_then_planner") is True


def test_strict_mode_blocks_a_query_that_also_actuates():
    plan = Plan(intent="query", source="planner", steps=(_READ, _TURN_OFF))
    assert _authorised(plan, "gate") is False


def test_music_retry_is_only_a_single_play_media_step():
    two = Plan(intent="action", source="planner", steps=(_PLAY, _PLAY))
    assert _authorised(two, "gate", music_retry=True) is False


_PLANNER_TURN_OFF = {
    "intent": "action",
    "steps": [{"domain": "light", "service": "turn_off",
               "entity_id": "light.office_2_gang_left"}],
    "ok_response": "", "already_response": "", "fail_response": "",
}


@pytest.mark.asyncio
async def test_strict_mode_does_not_execute_a_planner_action(monkeypatch):
    monkeypatch.setattr(runner, "ACTION_AUTHORITY", "gate")
    with patch("pipeline.runner.execute", AsyncMock(return_value="")) as ex:
        out = await run_pipeline("lights off and play jazz", _ha(),
                                 _ollama(_PLANNER_TURN_OFF), jev=None)
    ex.assert_not_awaited()
    assert out == runner.BLOCKED_REPLY


@pytest.mark.asyncio
async def test_default_mode_still_executes_a_planner_action():
    with patch("pipeline.runner.execute", AsyncMock(return_value="")) as ex:
        await run_pipeline("lights off and play jazz", _ha(),
                           _ollama(_PLANNER_TURN_OFF), jev=None)
    ex.assert_awaited_once()


@pytest.mark.asyncio
async def test_strict_mode_keeps_background_speech_silent(monkeypatch):
    monkeypatch.setattr(runner, "ACTION_AUTHORITY", "gate")
    out = await run_pipeline("hello", _ha(),
                             _ollama({"intent": "ignore", "steps": []}), jev=None)
    assert out == ""
