"""The one retry loop: a gate music query Music Assistant cannot find gets one
planner pass to correct the title."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipeline import runner
from pipeline.agents.executor import MUSIC_NOT_FOUND
from pipeline.plan import Plan, Step

PLAYER = "media_player.respeaker_lite_media_player_2"
_GATE_PLAY = Plan(intent="action", needs_ma_player=True, steps=(
    Step(domain="music_assistant", service="play_media",
         data={"query": "blinding lites", "media_type": "track"}),))


def _ha():
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=[
        {"entity_id": PLAYER, "name": "Spotify", "state": "idle"}])
    ha.get_areas = AsyncMock(return_value=[])
    return ha


def _ma():
    ma = MagicMock()
    ma.resolve_player = MagicMock(return_value=PLAYER)
    return ma


@pytest.mark.parametrize("planned", [
    {"intent": "action", "steps": []},
    {"intent": "ignore", "steps": []},
])
@pytest.mark.asyncio
async def test_a_retry_that_finds_nothing_to_play_says_so(planned):
    """Final review 2026-10-13: an empty or ignore retry was executed anyway,
    and execute() answers an empty plan with "Done." -- with nothing playing."""
    ollama = MagicMock()
    ollama.chat = AsyncMock(return_value=json.dumps(planned))
    with patch.object(runner, "route", AsyncMock(return_value=_GATE_PLAY)), \
         patch.object(runner, "execute",
                      AsyncMock(return_value=MUSIC_NOT_FOUND)) as ex:
        out = await runner.run_pipeline("play blinding lites", _ha(), ollama,
                                        jev=MagicMock(), ma=_ma())
    assert out == "Sorry, I couldn't find that."
    ex.assert_awaited_once()
