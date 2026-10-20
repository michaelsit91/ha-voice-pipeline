# tests/test_planner_roster.py
"""The planner sees the whole exposed roster, not the gate's transcript shortlist,
so its device table is the same on every utterance and stays in the prompt cache."""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from pipeline.runner import run_pipeline

OFFICE = {"entity_id": "light.office_2_gang_left", "name": "Office Light", "state": "on"}
FAN = {"entity_id": "fan.guest_room", "name": "Guest Room Ceiling Fan", "state": "off"}


@pytest.mark.asyncio
async def test_planner_prompt_carries_devices_the_shortlist_would_drop():
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=[OFFICE, FAN])
    ha.get_areas = AsyncMock(return_value=[])
    ollama = MagicMock()
    ollama.chat = AsyncMock(return_value=json.dumps(
        {"intent": "ignore", "steps": [], "ok_response": ""}))

    await run_pipeline("turn off the office light", ha, ollama, jev=None)

    system = ollama.chat.await_args.kwargs["system"]
    assert OFFICE["entity_id"] in system
    assert FAN["entity_id"] in system
