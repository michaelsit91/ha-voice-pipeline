from pipeline import vocabulary as v

# Trimmed from the live house 2026-09-20. Every switch carries a mirrored
# light.*/fan.* entity for the same physical relay, and "Kitchen Light 1" is
# wired to a living-room gang but assigned to the kitchen area -- which is why
# group membership comes from area_id and never from the entity_id prefix.
LIVE_ENTITIES = [
    {"entity_id": "switch.living_room_3_gang_1_center", "name": "Kitchen Light 1"},
    {"entity_id": "light.living_room_3_gang_1_center",  "name": "Kitchen Light 1"},
    {"entity_id": "switch.kitchen_2_gang_right",        "name": "Kitchen Light 2"},
    {"entity_id": "light.kitchen_2_gang_right_2",       "name": "Kitchen Light 2"},
    {"entity_id": "switch.kitchen_hob",                 "name": "Kitchen Hob"},
    {"entity_id": "switch.office_2_gang_right",         "name": "Office Ceiling Fan"},
    {"entity_id": "fan.office_2_gang_right",            "name": "Office Ceiling Fan"},
]
KITCHEN = {"area_id": "kitchen", "name": "Kitchen", "entities": [
    "switch.living_room_3_gang_1_center", "light.living_room_3_gang_1_center",
    "switch.kitchen_2_gang_right", "light.kitchen_2_gang_right_2",
    "switch.kitchen_hob"]}
OFFICE = {"area_id": "office", "name": "Office", "entities": [
    "switch.office_2_gang_right", "fan.office_2_gang_right"]}
AREAS = [{"area_id": "living_room", "name": "Living Room", "entities": []},
         OFFICE, KITCHEN,
         {"area_id": "master_bedroom", "name": "Master Bedroom", "entities": []}]


def test_the_merged_table_is_the_union_of_both_old_tables():
    """The gate had switch and no climate; the planner had climate and no
    switch. A word added to one silently did not apply to the other."""
    assert set(v.KIND_WORDS) == {"light", "fan", "cover", "climate", "switch"}
    assert "aircon" in v.KIND_WORDS["climate"]
    assert "plugs" in v.KIND_WORDS["switch"]


def test_plural_kinds_are_derived_not_hand_listed():
    assert "lights" in v.PLURAL_KINDS and "fans" in v.PLURAL_KINDS
    assert "light" not in v.PLURAL_KINDS


def test_kind_of_names_the_domain_and_its_words():
    domain, words = v.kind_of("turn off the kitchen lights")
    assert domain == "light" and "lamps" in words
    assert v.kind_of("play something relaxing") == ("", ())


def test_scope_of_returns_nothing_for_a_broad_term():
    """"turn off everything" means everything -- the guard switches off."""
    assert v.scope_of("turn off everything") == (set(), ())


def test_names_an_area_tolerates_stt_damage_but_rejects_a_roomless_command():
    assert v.names_an_area("turn off the kitchen lights", AREAS) is True
    assert v.names_an_area("tun off the kichen lites", AREAS) is True
    assert v.names_an_area("turn off the lights", AREAS) is False
    assert v.names_an_area("switch off the lights please", AREAS) is False


def test_resolve_group_dispatches_once_per_physical_device():
    """Zigbee2MQTT exposes each relay twice; acting on both is wasteful and
    doubles the HA calls to one gang."""
    got = v.resolve_group(KITCHEN, v.KIND_WORDS["light"], "light", LIVE_ENTITIES)
    assert got == ["light.kitchen_2_gang_right_2", "light.living_room_3_gang_1_center"]


def test_resolve_group_membership_ignores_the_entity_id_prefix():
    got = v.resolve_group(KITCHEN, v.KIND_WORDS["light"], "light", LIVE_ENTITIES)
    assert "light.living_room_3_gang_1_center" in got
    assert "light.living_room_3_gang_1_center" not in v.resolve_group(
        OFFICE, v.KIND_WORDS["light"], "light", LIVE_ENTITIES)


def test_resolve_group_excludes_appliances_in_the_room():
    got = v.resolve_group(KITCHEN, v.KIND_WORDS["light"], "light", LIVE_ENTITIES)
    assert "switch.kitchen_hob" not in got


def test_resolve_group_prefers_the_native_domain_entity():
    assert v.resolve_group(OFFICE, v.KIND_WORDS["fan"], "fan",
                           LIVE_ENTITIES) == ["fan.office_2_gang_right"]


# Measured against the live roster 2026-09-26. The SKIP cases resolve with both
# a high score and a clear margin; every case needing real language understanding
# falls through to the model, which is the whole point of keeping that call.
RESOLVE_ROSTER = [
    {"entity_id": "light.office_2_gang_left",        "name": "Office Light"},
    {"entity_id": "switch.kitchen_hob",              "name": "Kitchen Hob"},
    {"entity_id": "light.hallway_cabinet",           "name": "Hallway Cabinet Light"},
    {"entity_id": "light.guest_room_1",              "name": "Guest Room Light 1"},
    {"entity_id": "light.guest_room_2",              "name": "Guest Room Light 2"},
    {"entity_id": "light.living_room_balcony",       "name": "Living Room Balcony Light"},
]


def test_resolve_entity_takes_an_unambiguous_exact_name():
    assert v.resolve_entity("turn off the office light",
                            RESOLVE_ROSTER) == "light.office_2_gang_left"
    assert v.resolve_entity("turn off the kitchen hob",
                            RESOLVE_ROSTER) == "switch.kitchen_hob"


def test_resolve_entity_defers_when_two_candidates_tie():
    """"the guest room light" matches Guest Room Light 1 and 2 equally. Measured
    margin 0 — the model must break the tie, not a coin flip."""
    assert v.resolve_entity("turn off the guest room light", RESOLVE_ROSTER) == ""


def test_resolve_entity_defers_on_stt_damage():
    """"oface" scored 58 against Office Light. Recovering a garbled name is
    exactly what the logit call is for."""
    assert v.resolve_entity("tun off the oface light", RESOLVE_ROSTER) == ""


def test_resolve_entity_defers_when_the_command_names_no_device():
    assert v.resolve_entity("turn off the thing", RESOLVE_ROSTER) == ""
    assert v.resolve_entity("make it dark", RESOLVE_ROSTER) == ""


def test_resolve_entity_defers_on_a_partial_room_qualifier():
    """"balcony light" scored 68 against "Living Room Balcony Light" — under
    threshold, because dropping the room name is a real ambiguity in a house
    that can have two."""
    assert v.resolve_entity("turn on the balcony light", RESOLVE_ROSTER) == ""


def test_resolve_entity_returns_empty_for_an_empty_roster():
    assert v.resolve_entity("turn off the office light", []) == ""


MIRRORED_ROSTER = [
    {"entity_id": "switch.office_2_gang_left",  "name": "Office Light"},
    {"entity_id": "light.office_2_gang_left",   "name": "Office Light"},
    {"entity_id": "switch.office_2_gang_right", "name": "Office Ceiling Fan"},
    {"entity_id": "fan.office_2_gang_right",    "name": "Office Ceiling Fan"},
    {"entity_id": "switch.office_airconditioning", "name": "Office Airconditioning"},
]


def test_resolve_entity_collapses_a_zigbee_mirror_to_the_named_kind():
    """Zigbee2MQTT exposes each relay twice under one friendly name, so on the
    live roster the best and runner-up scores always tie and nothing would ever
    resolve. One score per name; the spoken kind picks the domain."""
    assert v.resolve_entity("turn off the office light",
                            MIRRORED_ROSTER) == "light.office_2_gang_left"
    assert v.resolve_entity("turn on the office ceiling fan",
                            MIRRORED_ROSTER) == "fan.office_2_gang_right"


def test_resolve_entity_defers_a_mirror_when_no_kind_is_spoken():
    roster = [{"entity_id": "switch.x_relay", "name": "Office Gadget"},
              {"entity_id": "light.x_relay",  "name": "Office Gadget"}]
    assert v.resolve_entity("turn off the office gadget", roster) == ""


def test_resolve_entity_does_not_let_a_bare_room_name_win_another_kind():
    """Final review 2026-10-13: this house has switch.office named just "Office".
    token_set_ratio scores a name that is a subset of the transcript at 100, so
    "turn off the office fan" resolved to that switch. A spoken kind the best
    name does not carry means the model decides."""
    roster = [{"entity_id": "switch.office", "name": "Office"}, *MIRRORED_ROSTER]
    assert v.resolve_entity("turn off the office fan", roster) == ""
