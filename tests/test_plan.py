import pytest
from pipeline.plan import Step, Plan, Defer


def test_step_flattens_data_into_the_dict_the_executor_reads():
    step = Step(domain="media_player", service="volume_set",
                entity_id="media_player.spotify", data={"volume_level": 0.4})
    assert step.as_dict() == {
        "domain": "media_player", "service": "volume_set",
        "entity_id": "media_player.spotify", "volume_level": 0.4,
    }


def test_step_omits_empty_targets_so_ha_is_not_sent_blank_fields():
    assert Step(domain="light", service="turn_off", area_id="kitchen").as_dict() == {
        "domain": "light", "service": "turn_off", "area_id": "kitchen",
    }


def test_step_keeps_a_list_entity_id_as_a_list():
    step = Step(domain="light", service="turn_off",
                entity_id=("light.a", "light.b"))
    assert step.as_dict()["entity_id"] == ["light.a", "light.b"]


def test_plan_defaults_to_an_empty_gate_action():
    plan = Plan(intent="action")
    assert plan.steps == () and plan.source == "gate"
    assert plan.ok_response == plan.already_response == plan.fail_response == ""


def test_plan_is_immutable():
    with pytest.raises(Exception):
        Plan(intent="action").intent = "query"


def test_defer_carries_a_reason_for_the_log():
    assert Defer("low_cmd_42pct").reason == "low_cmd_42pct"
