from pipeline.agents.planner import _build_context


def test_context_omits_state_column():
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    areas = [{"area_id": "kitchen", "name": "Kitchen", "entities": ["light.a"]}]
    ctx = _build_context(entities, areas)
    assert "entity_id,name,area_id\n" in ctx
    assert "light.a,A" in ctx
    # the live state must NOT leak into the planner context
    assert "light.a,A,on" not in ctx
    assert ctx.count(",on") == 0


def test_context_binds_device_to_its_real_area():
    """Ids lie about rooms: the kitchen's light can carry a living_room_* id and a
    kitchen_* id can be the washing machine light. The area column is the truth."""
    entities = [
        {"entity_id": "light.living_room_3_gang_1_center", "name": "Kitchen Light 1", "state": "off"},
        {"entity_id": "light.kitchen_2_gang_left", "name": "Washing Machine Light", "state": "off"},
    ]
    areas = [
        {"area_id": "kitchen", "name": "Kitchen",
         "entities": ["light.living_room_3_gang_1_center", "light.kitchen_2_gang_left"]},
        {"area_id": "living_room", "name": "Living Room", "entities": []},
    ]
    ctx = _build_context(entities, areas)
    assert "light.living_room_3_gang_1_center,Kitchen Light 1,kitchen" in ctx
    assert "light.kitchen_2_gang_left,Washing Machine Light,kitchen" in ctx


def test_context_tolerates_areas_without_membership():
    """Older cached area payloads carry no entities key — the column stays empty
    rather than raising."""
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    areas = [{"area_id": "kitchen", "name": "Kitchen"}]
    ctx = _build_context(entities, areas)
    assert "light.a,A," in ctx


def test_context_lists_every_roster_device_in_a_stable_order():
    """The planner prompt is cached across utterances only if the device table is
    identical each time, and a silent cap hid every device past the 30th."""
    entities = [{"entity_id": f"light.device_{i:02d}", "name": f"Device {i}", "state": "off"}
                for i in range(40)]
    areas = [{"area_id": "kitchen", "name": "Kitchen"}]
    forward = _build_context(entities, areas)
    assert all(f"light.device_{i:02d}," in forward for i in range(40))
    assert _build_context(list(reversed(entities)), areas) == forward


def test_planner_user_message_is_only_the_transcript():
    """The device table goes in the system prompt: this model reuses the prompt
    cache only up to a message boundary, so a table in the user message was
    re-read on every new utterance."""
    import asyncio, json
    from unittest.mock import AsyncMock, MagicMock
    from pipeline.agents import planner
    ollama = MagicMock()
    ollama.chat = AsyncMock(return_value=json.dumps({"intent": "ignore", "steps": [], "ok_response": ""}))
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    asyncio.run(planner._plan_dict("turn on a", entities, [], ollama))
    kwargs = ollama.chat.await_args.kwargs
    assert kwargs["user"] == "Transcript: turn on a"
    assert "light.a,A," in kwargs["system"]
