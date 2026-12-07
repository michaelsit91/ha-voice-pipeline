# tests/test_outcome.py
"""One OUTCOME line per utterance: the evidence ACTION_AUTHORITY is flipped on."""
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipeline.runner import run_pipeline
from tests.test_router import _Scripted

OFFICE = {"entity_id": "light.office_2_gang_left", "name": "Office Light",
          "state": "on"}


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if msg.startswith("OUTCOME "):
            self.lines.append(msg)


@pytest.fixture
def outcomes():
    # server.py sets propagate=False on this logger, so caplog cannot be relied on.
    # Its INFO level is also set by server.py, so set it here for isolation.
    h = _Lines()
    logger = logging.getLogger("pipeline")
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(h)
    yield h.lines
    logger.removeHandler(h)
    logger.setLevel(level)


def _ha(entities=(OFFICE,)):
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=list(entities))
    ha.get_areas = AsyncMock(return_value=[])
    return ha


def _llm(planned: dict):
    o = MagicMock()
    o.chat = AsyncMock(return_value=json.dumps(planned))
    return o


def _parse(lines):
    assert len(lines) == 1, lines
    return json.loads(lines[0].removeprefix("OUTCOME "))


_GATE_TURN_OFF = dict(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                      entity=("a", {"a": 97.0}))


@pytest.mark.asyncio
async def test_a_gate_action_reports_its_service_and_no_defer(outcomes):
    with patch("pipeline.runner.execute", AsyncMock(return_value="")):
        await run_pipeline("turn off the office light", _ha(), MagicMock(),
                           jev=_Scripted(**_GATE_TURN_OFF))
    got = _parse(outcomes)
    assert got == {"source": "gate", "intent": "action", "defer": None,
                   "blocked": False, "services": ["light.turn_off"],
                   "ms": got["ms"]}
    assert isinstance(got["ms"], int)


@pytest.mark.asyncio
async def test_a_deferral_records_the_router_reason(outcomes):
    jev = _Scripted(intent=("yes", {"yes": 40.0, "no": 55.0}))
    planned = {"intent": "ignore", "steps": []}
    await run_pipeline("hello", _ha(), _llm(planned), jev=jev)
    got = _parse(outcomes)
    assert got["defer"] == "low_cmd_40pct"
    assert (got["source"], got["intent"]) == ("planner", "ignore")


@pytest.mark.asyncio
async def test_no_gate_client_is_a_named_deferral(outcomes):
    planned = {"intent": "ignore", "steps": []}
    await run_pipeline("hello", _ha(), _llm(planned), jev=None)
    assert _parse(outcomes)["defer"] == "no_gate_client"


@pytest.mark.asyncio
async def test_hesitation_is_counted(outcomes):
    await run_pipeline("never mind", _ha(), MagicMock(),
                       jev=_Scripted(**_GATE_TURN_OFF))
    got = _parse(outcomes)
    assert (got["source"], got["intent"]) == ("hesitation", "hesitation")


@pytest.mark.asyncio
async def test_the_line_names_no_entity_and_no_transcript(outcomes):
    with patch("pipeline.runner.execute", AsyncMock(return_value="")):
        await run_pipeline("turn off the office light", _ha(), MagicMock(),
                           jev=_Scripted(**_GATE_TURN_OFF))
    assert "office" not in outcomes[0].lower()


@pytest.mark.asyncio
async def test_an_exception_still_emits_one_outcome_line(outcomes):
    ha = _ha()
    ha.get_entities = AsyncMock(side_effect=RuntimeError("HA down"))
    with pytest.raises(RuntimeError):
        await run_pipeline("turn off the office light", ha, MagicMock(),
                           jev=_Scripted(**_GATE_TURN_OFF))
    assert _parse(outcomes)["source"] == ""


@pytest.mark.asyncio
async def test_a_hesitation_makes_no_ha_call(outcomes):
    """The README promises zero network calls for a hesitation. The roster fetch
    ran before the hesitation check, so two HA round trips happened first."""
    ha = _ha()
    ha.call_service = AsyncMock()
    out = await run_pipeline("um, never mind", ha, MagicMock(),
                             jev=_Scripted(**_GATE_TURN_OFF))
    assert out == ""
    ha.get_entities.assert_not_awaited()
    ha.get_areas.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_hesitation_still_emits_its_outcome_line(outcomes):
    """The parked features wait on OUTCOME lines. Skipping the line would skew
    the data they are meant to read."""
    await run_pipeline("never mind", _ha(), MagicMock(),
                       jev=_Scripted(**_GATE_TURN_OFF))
    got = _parse(outcomes)
    assert (got["source"], got["intent"]) == ("hesitation", "hesitation")
    assert got["services"] == []
