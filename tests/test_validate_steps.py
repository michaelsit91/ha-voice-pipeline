from pipeline.agents.planner import _validate_steps


def test_comma_joined_entity_id_split_and_validated():
    """A model that emits entity_id as one comma-joined string must not be dropped —
    split into a list so each id is validated and kept."""
    entities = [
        {"entity_id": "light.a", "name": "A", "state": "on"},
        {"entity_id": "light.b", "name": "B", "state": "on"},
    ]
    steps = [{"domain": "light", "service": "turn_off", "entity_id": "light.a, light.b"}]
    out = _validate_steps(steps, entities, [])
    assert len(out) == 1
    assert sorted(out[0]["entity_id"]) == ["light.a", "light.b"]


def test_single_valid_entity_id_unchanged():
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    steps = [{"domain": "light", "service": "turn_on", "entity_id": "light.a"}]
    out = _validate_steps(steps, entities, [])
    assert out[0]["entity_id"] == "light.a"


def test_hallucinated_id_cannot_cross_domains():
    """A switch.* id the model invented scores 86 against the light.* entity of the
    same name — above threshold — so only domain confinement stops it from firing
    the wrong device. The step is dropped instead."""
    entities = [{"entity_id": "light.living_room_ceiling", "name": "Living Room Ceiling",
                 "state": "on"}]
    steps = [{"domain": "switch", "service": "turn_off",
              "entity_id": "switch.living_room_ceiling"}]
    assert _validate_steps(steps, entities, []) == []


def test_zigbee_suffixed_entity_resolves_from_natural_guess():
    """The natural guess must resolve onto the hardware-suffixed Zigbee id."""
    entities = [{"entity_id": "fan.master_bedroom_2_gang_1_right", "name": "Master Bedroom Fan",
                 "state": "on"}]
    steps = [{"domain": "fan", "service": "turn_off", "entity_id": "fan.master_bedroom_fan"}]
    out = _validate_steps(steps, entities, [])
    assert out[0]["entity_id"] == "fan.master_bedroom_2_gang_1_right"


def test_domain_prefixed_area_id_still_resolves():
    """area_ids carry no domain, so a model-emitted "light.living_room" must match
    the "living_room" area rather than filter the candidate pool down to nothing."""
    areas = [{"area_id": "living_room", "name": "Living Room"},
             {"area_id": "office", "name": "Office"}]
    steps = [{"domain": "light", "service": "turn_off", "area_id": "light.living_room"}]
    out = _validate_steps(steps, [], areas)
    assert len(out) == 1
    assert out[0]["area_id"] == "living_room"


def test_duplicate_steps_merge_without_repeating_entity_ids():
    """The model sometimes emits the same step twice. Merging concatenates the
    lists, and a repeated id under `toggle` cancels itself out."""
    entities = [
        {"entity_id": "fan.a", "name": "A", "state": "on"},
        {"entity_id": "fan.b", "name": "B", "state": "on"},
    ]
    steps = [
        {"domain": "fan", "service": "toggle", "entity_id": ["fan.a", "fan.b"]},
        {"domain": "fan", "service": "toggle", "entity_id": ["fan.a", "fan.b"]},
    ]
    out = _validate_steps(steps, entities, [])
    assert len(out) == 1
    assert out[0]["entity_id"] == ["fan.a", "fan.b"]


def test_duplicates_within_one_step_are_dropped_preserving_order():
    entities = [
        {"entity_id": "light.a", "name": "A", "state": "on"},
        {"entity_id": "light.b", "name": "B", "state": "on"},
    ]
    steps = [{"domain": "light", "service": "turn_off",
              "entity_id": ["light.b", "light.a", "light.b"]}]
    out = _validate_steps(steps, entities, [])
    assert out[0]["entity_id"] == ["light.b", "light.a"]


def test_dedup_collapsing_to_one_id_returns_a_string():
    """Single-id steps are strings everywhere else; dedup must not leave a
    one-element list behind for the executor to special-case."""
    entities = [{"entity_id": "light.a", "name": "A", "state": "on"}]
    steps = [{"domain": "light", "service": "turn_on",
              "entity_id": ["light.a", "light.a"]}]
    out = _validate_steps(steps, entities, [])
    assert out[0]["entity_id"] == "light.a"


def test_music_assistant_media_control_is_rewritten_to_media_player():
    """music_assistant owns only play_media. A media_pause landing on that
    domain reaches the executor's music path, which needs a `query` it has not
    got, and the user hears "I didn't catch what you wanted to play"."""
    entities = [{"entity_id": "media_player.spk", "name": "Spotify", "state": "playing"}]
    steps = [{"domain": "music_assistant", "service": "media_pause",
              "entity_id": "media_player.spk"}]
    out = _validate_steps(steps, entities, [])
    assert out[0]["domain"] == "media_player"
    assert out[0]["service"] == "media_pause"
    # Rewriting onto media_player also subjects the id to normal validation,
    # so a hallucinated player is now fuzzy-fixed instead of passed through.
    assert out[0]["entity_id"] == "media_player.spk"


def test_music_assistant_play_media_is_left_alone():
    steps = [{"domain": "music_assistant", "service": "play_media",
              "entity_id": "media_player.spk", "query": "Blinding Lights"}]
    out = _validate_steps(steps, [], [])
    assert out[0]["domain"] == "music_assistant"
    assert out[0]["query"] == "Blinding Lights"


# ── scoping a command to the kind of device the user named ──────────────────

# Mirrors the real house: the fans and lights ARE switch.* entities, so a
# domain-only filter would drop every device the user actually meant.
_HOUSE = [
    {"entity_id": "fan.office", "name": "Office Ceiling Fan", "state": "on"},
    {"entity_id": "switch.office_2_gang_right", "name": "Office Ceiling Fan", "state": "on"},
    {"entity_id": "switch.living_room_3_gang_2_left", "name": "Living Room Ceiling Fan", "state": "on"},
    {"entity_id": "switch.master_bedroom_2_gang_2_left", "name": "Master Bedroom Ceiling Light 1", "state": "on"},
    {"entity_id": "switch.atx_control_atx_power", "name": "ATX Control ATX Power", "state": "on"},
    {"entity_id": "switch.kitchen_hob", "name": "Kitchen Hob", "state": "on"},
    {"entity_id": "switch.hallway_water_heater", "name": "Hallway Water Heater", "state": "on"},
]


def test_a_fan_command_does_not_cut_power_to_a_pc():
    """The bug this guard exists for: "turn off all the fans" returned the fans
    AND switch.atx_control_atx_power, and the executor cut power to a PC."""
    steps = [
        {"domain": "switch", "service": "turn_off",
         "entity_id": ["switch.office_2_gang_right", "switch.living_room_3_gang_2_left"]},
        {"domain": "switch", "service": "turn_off",
         "entity_id": "switch.atx_control_atx_power"},
    ]
    out = _validate_steps(steps, _HOUSE, [], "turn off all the fans")
    kept = {e for s in out
            for e in ([s["entity_id"]] if isinstance(s["entity_id"], str) else s["entity_id"])}
    assert "switch.atx_control_atx_power" not in kept
    assert kept == {"switch.office_2_gang_right", "switch.living_room_3_gang_2_left"}


def test_switch_backed_fans_survive_a_fan_command():
    """Most fans here are switch.* entities. Filtering on domain alone would
    drop every one of them."""
    steps = [{"domain": "switch", "service": "turn_off",
              "entity_id": ["switch.office_2_gang_right",
                            "switch.living_room_3_gang_2_left"]}]
    out = _validate_steps(steps, _HOUSE, [], "turn off all the fans")
    assert out[0]["entity_id"] == ["switch.office_2_gang_right",
                                   "switch.living_room_3_gang_2_left"]


def test_a_light_command_spares_the_hob_and_the_water_heater():
    steps = [{"domain": "switch", "service": "turn_off",
              "entity_id": ["switch.master_bedroom_2_gang_2_left",
                            "switch.kitchen_hob",
                            "switch.hallway_water_heater"]}]
    out = _validate_steps(steps, _HOUSE, [], "turn off all the lights")
    assert out[0]["entity_id"] == "switch.master_bedroom_2_gang_2_left"


def test_everything_crosses_device_types_on_purpose():
    """"Turn off everything" means everything — the guard must stand down."""
    steps = [{"domain": "switch", "service": "turn_off",
              "entity_id": ["switch.kitchen_hob", "switch.atx_control_atx_power"]}]
    out = _validate_steps(steps, _HOUSE, [], "turn off everything")
    assert len(out[0]["entity_id"]) == 2


def test_no_device_word_means_no_filtering():
    """"Make it dark" names no device type, so there is nothing to scope to and
    guessing would be worse than leaving the plan alone."""
    steps = [{"domain": "switch", "service": "turn_off",
              "entity_id": "switch.master_bedroom_2_gang_2_left"}]
    out = _validate_steps(steps, _HOUSE, [], "make it dark")
    assert out[0]["entity_id"] == "switch.master_bedroom_2_gang_2_left"


def test_compound_command_keeps_both_kinds():
    steps = [
        {"domain": "switch", "service": "turn_off",
         "entity_id": "switch.master_bedroom_2_gang_2_left"},
        {"domain": "switch", "service": "turn_off",
         "entity_id": "switch.office_2_gang_right"},
    ]
    out = _validate_steps(steps, _HOUSE, [],
                          "turn off the lights and the office fan")
    kept = {e for s in out
            for e in ([s["entity_id"]] if isinstance(s["entity_id"], str) else s["entity_id"])}
    assert kept == {"switch.master_bedroom_2_gang_2_left", "switch.office_2_gang_right"}


def test_an_area_step_survives_when_its_domain_is_the_one_named():
    areas = [{"area_id": "living_room", "name": "Living Room", "entities": []}]
    steps = [{"domain": "light", "service": "turn_off", "area_id": "living_room"}]
    out = _validate_steps(steps, _HOUSE, areas, "turn off the living room lights")
    assert out == steps


def test_a_fan_command_cannot_switch_off_a_whole_room():
    """An area step names no entity, so its domain is the only thing to check.
    "turn off all the fans" produced switch.turn_off over the kitchen, which
    would have taken the hob with it."""
    areas = [{"area_id": "kitchen", "name": "Kitchen", "entities": []}]
    steps = [
        {"domain": "fan", "service": "turn_off", "entity_id": "fan.office"},
        {"domain": "switch", "service": "turn_off", "area_id": "kitchen"},
    ]
    out = _validate_steps(steps, _HOUSE, areas, "turn off all the fans")
    assert out == [{"domain": "fan", "service": "turn_off", "entity_id": "fan.office"}]


def test_area_steps_are_untouched_when_no_device_type_is_named():
    areas = [{"area_id": "kitchen", "name": "Kitchen", "entities": []}]
    steps = [{"domain": "switch", "service": "turn_off", "area_id": "kitchen"}]
    out = _validate_steps(steps, _HOUSE, areas, "turn off everything")
    assert out == steps


def test_transcript_is_optional():
    """Callers that pass no transcript get the old behaviour, unfiltered."""
    steps = [{"domain": "switch", "service": "turn_off",
              "entity_id": "switch.atx_control_atx_power"}]
    assert _validate_steps(steps, _HOUSE, []) == steps


def test_a_step_with_no_target_is_dropped():
    """A step with neither entity_id nor area_id reaches HA as an empty service
    call, which answers 400 and the user hears a total failure."""
    entities = [{"entity_id": "light.k", "name": "Kitchen Light", "state": "off"}]
    out = _validate_steps([{"domain": "light", "service": "turn_on"}],
                          entities, [], "turn on")
    assert out == []


def test_a_music_step_without_an_entity_survives():
    """The runner injects the player after validation, so a music step is allowed
    to have no entity_id."""
    out = _validate_steps(
        [{"domain": "music_assistant", "service": "play_media", "query": "X"}],
        [], [], "play X")
    assert len(out) == 1
