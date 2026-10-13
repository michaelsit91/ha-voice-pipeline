# tests/test_plan_contract.py
"""The test that could not exist before: the executor accepts a Plan from
either producer, so both paths are held to one contract."""
import pytest
from unittest.mock import AsyncMock, MagicMock
from pipeline.agents.executor import execute
from pipeline.plan import Plan, Step


def _ha():
    ha = MagicMock()
    ha.get_state = AsyncMock(return_value={"entity_id": "light.a", "state": "off"})
    ha.call_service = AsyncMock(return_value=None)
    return ha


@pytest.mark.parametrize("source", ["gate", "planner"])
@pytest.mark.asyncio
async def test_executor_accepts_a_plan_from_either_source(source):
    plan = Plan(intent="action", source=source,
                steps=(Step(domain="light", service="turn_off",
                            entity_id="light.a"),),
                ok_response="Done.")
    ha = _ha()
    out = await execute(plan, ha, MagicMock(),
                        entity_names={"light.a": "Light A"})
    assert isinstance(out, str)
    ha.call_service.assert_awaited()


@pytest.mark.asyncio
async def test_a_list_entity_id_reaches_ha_as_a_list():
    plan = Plan(intent="action", steps=(
        Step(domain="light", service="turn_off",
             entity_id=("light.a", "light.b")),))
    ha = _ha()
    await execute(plan, ha, MagicMock(), entity_names={})
    kwargs = ha.call_service.await_args.kwargs
    assert kwargs["entity_id"] == ["light.a", "light.b"]


@pytest.mark.asyncio
async def test_step_data_reaches_ha_as_service_data():
    plan = Plan(intent="action", steps=(
        Step(domain="climate", service="set_temperature",
             entity_id="climate.a", data={"temperature": 22}),))
    ha = _ha()
    await execute(plan, ha, MagicMock(), entity_names={})
    assert ha.call_service.await_args.kwargs["temperature"] == 22


@pytest.mark.asyncio
async def test_an_ignore_plan_speaks_nothing():
    out = await execute(Plan(intent="ignore"), _ha(), MagicMock(), entity_names={})
    assert out == ""
