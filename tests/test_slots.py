import pytest
from pipeline.decide import slots


@pytest.mark.parametrize("transcript", [
    "turn off the kitchen lights", "turn off all the office fans",
    "turn off every light in the kitchen", "kitchen lights off",
    "turn off both bedroom lamps",
])
def test_plural_and_quantified_commands_are_group_scope(transcript):
    assert slots.is_group_scope(transcript) is True


@pytest.mark.parametrize("transcript", [
    "turn off the office light", "is the office light on",
    "pause the music", "turn off the kitchen water heater",
])
def test_singular_commands_are_single_scope(transcript):
    assert slots.is_group_scope(transcript) is False


@pytest.mark.parametrize("transcript,expected", [
    ("set volume to 40 percent", 0.4),
    ("set the volume to 40%", 0.4),
    ("volume 100 percent", 1.0),
    ("set volume to 7 percent", 0.07),
])
def test_percentage_maps_to_a_volume_level(transcript, expected):
    assert slots.percentage(transcript) == pytest.approx(expected)


@pytest.mark.parametrize("transcript", [
    "turn it down",          # volume_down, not a percentage
    "louder",
    "set volume to eleven",  # words, not digits
    "turn off the lights",
])
def test_percentage_returns_none_rather_than_guessing(transcript):
    assert slots.percentage(transcript) is None


def test_percentage_clamps_out_of_range_values():
    """"set volume to 400 percent" is a mishearing, not a request for 4.0."""
    assert slots.percentage("set volume to 400 percent") == 1.0


@pytest.mark.parametrize("transcript,expected", [
    ("set the aircon to 22", 22),
    ("set the aircon to 22 degrees", 22),
    ("aircon 25 degrees", 25),
])
def test_temperature_reads_the_number(transcript, expected):
    assert slots.temperature(transcript) == expected


@pytest.mark.parametrize("transcript", [
    "turn the aircon to high",     # not numeric
    "set the aircon to 90",        # outside a plausible thermostat range
    "set the aircon to 2",
    "turn on the aircon",
])
def test_temperature_returns_none_outside_a_plausible_range(transcript):
    assert slots.temperature(transcript) is None


@pytest.mark.parametrize("transcript", [
    "set volume to 20 percent",    # number could be volume, not temperature
    "wake me up at 22",            # number could be time, not temperature
    "turn off the lights in room 25",  # number could be room number, not temperature
    "play some music class at 22",  # "class" substring shouldn't match anchor
    "turn off the lights in classroom 20",  # "classroom" shouldn't match anchor
    "set a timer for 25 cycles",    # "cycles" shouldn't match anchor
    "play 22 carat gold",           # "carat" shouldn't match anchor
])
def test_temperature_requires_anchor_not_guessing(transcript):
    """Bare numbers in [16,32] without temperature anchor return None to defer."""
    assert slots.temperature(transcript) is None


@pytest.mark.parametrize("transcript,expected", [
    ("play blinding lights", "blinding lights"),
    ("put on hotel california", "hotel california"),
    ("queue up some jazz", "some jazz"),
    ("play blainding lites", "blainding lites"),
    ("put on the weeknd", "the weeknd"),  # artist is "The Weeknd"
    ("play the wall", "the wall"),        # album is "The Wall"
    ("play the beatles", "the beatles"),  # artist is "The Beatles"
])
def test_music_query_strips_the_verb(transcript, expected):
    assert slots.music_query(transcript) == expected


@pytest.mark.parametrize("transcript", ["play", "put on", "play the"])
def test_music_query_returns_none_when_nothing_was_named(transcript):
    assert slots.music_query(transcript) is None


def test_hesitation_short_circuits_but_not_stop_the_music():
    assert slots.is_hesitation("hold on") is True
    assert slots.is_hesitation("等一下") is True
    assert slots.is_hesitation("stop the music") is False
    assert slots.is_hesitation("stop playing") is False


# The action is a property of the words. A rule that fires saves a model call on
# the voice path; one that does not returns None and the model decides, as before.
@pytest.mark.parametrize("transcript,service", [
    ("turn on the office light", "turn_on"),
    ("turn the office light off", "turn_off"),
    ("switch off the hallway cabinet lamp", "turn_off"),
    ("turn of the ofice fan", "turn_off"),
    ("tun of the oface seeling fan", "turn_off"),
    ("tern on the office lait", "turn_on"),
    ("power off the TV", "turn_off"),
    ("turn off everything", "turn_off"),
    ("toggle the bedroom fan", "toggle"),
    ("is the guest room fan on", "get_state"),
    ("are the kitchen lights off?", "get_state"),
    ("is the office light running", "get_state"),
    ("what's the status of the office fan", "get_state"),
    ("louder", "volume_up"),
    ("turn the volume down", "volume_down"),
    ("set volume to 40 percent", "volume_set"),
    ("pause the music", "media_pause"),
    ("stop the music", "media_stop"),
    ("play blinding lights", "play_media"),
    ("set the aircon to 22", "set_temperature"),
])
def test_service_rules(transcript, service):
    assert slots.service(transcript) == service


@pytest.mark.parametrize("transcript", [
    "make the guest room dark",      # no verb a rule can read: the model decides
    "turn of events",                # "turn of" is fixed only before a device phrase
    "is it on sale",                 # a question, but not about a device state
    "he said he turned off the lights yesterday",
    "dim the kitchen lights",
])
def test_service_rules_decline_what_they_cannot_read(transcript):
    assert slots.service(transcript) is None


@pytest.mark.parametrize("transcript,cjk", [
    ("打开办公室灯", True), ("办公室灯开着吗", True),
    ("turn on the office light", False), ("play 周杰伦", True),
])
def test_is_cjk(transcript, cjk):
    assert slots.is_cjk(transcript) is cjk
