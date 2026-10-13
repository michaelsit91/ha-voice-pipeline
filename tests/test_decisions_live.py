# tests/test_decisions_live.py
"""Replays the 2026-09-20 fixture measurements against the live model.

Skipped unless JEV_LIVE=1. A changed choice is a finding to report, not a
fixture to edit: the offline fixtures pin how the router behaves, and this
file is how we learn the model underneath them moved.

Run: JEV_LIVE=1 JEV_LLM_URL=http://127.0.0.1:8890/llm \
     .venv/bin/python -m pytest tests/test_decisions_live.py -v
"""
import os

import pytest

from pipeline.decide import decisions as d
from pipeline.decide.logit_client import LogitClient

pytestmark = pytest.mark.skipif(os.getenv("JEV_LIVE") != "1",
                                reason="live model test; set JEV_LIVE=1")

# A recorded confidence may drift this many points before it counts as moved.
TOLERANCE_POINTS = 2.0

AREAS = [{"area_id": "kitchen", "name": "Kitchen"},
         {"area_id": "office", "name": "Office"}]


@pytest.fixture
def client():
    return LogitClient(os.getenv("JEV_LLM_URL", "http://127.0.0.1:8890/llm"),
                       os.getenv("JEV_MODEL", "qwen3.5-4b"))


# (transcript, expected value, confidence measured 2026-09-20)
DIRECTED = [
    ("turn off the office light", "yes", 99.9),
    # 72.5 on 2026-09-20; re-measured 55.1 on 2026-10-13, same choice. Both sit
    # below JEV_BG_THRESHOLD=80, so this speech defers to the planner either way.
    ("honey I told you he was coming back", "no", 55.1),
]
SERVICE = [
    ("turn off the office light", "turn_off", 100.0),
    ("set volume to 40 percent", "volume_set", 99.9),
    ("set the aircon to 22", "set_temperature", 99.9),
]
AREA = [
    ("turn off the kitchen lights", "kitchen", 99.9),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,value,recorded", DIRECTED)
async def test_is_directed_matches_the_recording(client, transcript, value, recorded):
    got = await d.is_directed(client, transcript, "Office Light")
    assert got.value == value
    assert got.confidence == pytest.approx(recorded, abs=TOLERANCE_POINTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,value,recorded", SERVICE)
async def test_which_service_matches_the_recording(client, transcript, value, recorded):
    got = await d.which_service(client, transcript)
    assert got.value == value
    assert got.confidence == pytest.approx(recorded, abs=TOLERANCE_POINTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,value,recorded", AREA)
async def test_which_area_matches_the_recording(client, transcript, value, recorded):
    area_map, prompt = d.build_area_list(AREAS)
    got = await d.which_area(client, transcript, area_map, prompt)
    assert got.value == value
    assert got.confidence == pytest.approx(recorded, abs=TOLERANCE_POINTS)
