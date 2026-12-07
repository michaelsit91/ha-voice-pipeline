"""Decisions that need no model, because they are properties of the words.

Every function here returns None or False rather than guessing. That value
becomes a Defer to the planner, so an unreadable slot costs a slower answer and
never a wrong action.
"""
import re

from pipeline.vocabulary import GROUP_QUANTIFIERS, KIND_WORDS, PLURAL_KINDS

# Words that signal the user is pausing, retracting, or didn't mean to issue a
# command. "stop" carries a negative lookahead so "stop the music", "stop
# playing", "stop the song" and "stop the track" fall through to media control.
HESITATION_PATTERNS = re.compile(
    r"\b(hold on|hold up|wait|never mind|nevermind|forget it|forget that|"
    r"cancel|stop(?!\s+(?:\w+\s+)*(?:music|playing|song|track))|abort|"
    r"actually|scratch that|no wait|hang on)\b"
    r"|等一下|等等|算了|不对|取消|停一下|不用了|算了吧|不是这个",
    re.IGNORECASE,
)

_PERCENT_RE = re.compile(r"(\d{1,3})\s*(?:%|(?:percent|per cent)\b)", re.IGNORECASE)

# A thermostat request outside this range is a mishearing, not an instruction.
_TEMP_MIN, _TEMP_MAX = 16, 32
_TEMP_RE = re.compile(r"\b(\d{1,2})\s*(?:degrees?|c\b|°)?", re.IGNORECASE)

_MUSIC_VERB_RE = re.compile(
    r"^\s*(?:please\s+)?(?:play|put on|queue up|queue)\s+(.+?)\s*$",
    re.IGNORECASE,
)


def is_hesitation(transcript: str) -> bool:
    return bool(HESITATION_PATTERNS.search(transcript))


def is_group_scope(transcript: str) -> bool:
    """Whether the command covers more than the one device it names.

    Decided without a model, on purpose. Measured on the live 4B, the
    single/group question carries no usable signal: background speech read
    single 52.9% / group 45.2%, while an explicit plural room command read
    single 79.9% / group 19.4% -- so every room command executed on one
    arbitrary device. Scope is syntactic, so morphology decides it exactly.
    """
    t = transcript.lower()
    if any(re.search(rf"\b{q}\b", t) for q in GROUP_QUANTIFIERS):
        return True
    return any(re.search(rf"\b{p}\b", t) for p in PLURAL_KINDS)


# Joins two commands in one utterance. The gate answers one service on one
# target, so a compound command is the planner's.
_COMPOUND_RE = re.compile(r"\b(?:and|then|also|plus)\b|,", re.IGNORECASE)
# Asks for a level, which no on/off service can carry.
_LEVEL_RE = re.compile(r"\b(?:dim|dimmer|brighten|brighter|brightness)\b",
                       re.IGNORECASE)


def is_compound(transcript: str) -> bool:
    return bool(_COMPOUND_RE.search(transcript))


def is_level_request(transcript: str) -> bool:
    return bool(_LEVEL_RE.search(transcript)) or percentage(transcript) is not None


def percentage(transcript: str) -> float | None:
    """A volume_level 0.0-1.0, or None if no percentage was spoken."""
    m = _PERCENT_RE.search(transcript)
    if not m:
        return None
    return min(int(m.group(1)), 100) / 100


def temperature(transcript: str) -> int | None:
    """A thermostat target, or None if none was spoken in a plausible range.

    Requires an anchor: either a temperature unit (degrees, °, C) or a climate
    device word (thermostat, aircon, airconditioning, heater). Without an anchor,
    the number could be a volume (20 from "set volume to 20%"), time (22 from
    "wake me at 22"), or room number (25 from "room 25"), so we return None
    to defer to the planner rather than guessing.
    """
    t = transcript.lower()
    # Check for temperature unit (word-bounded for alphabetic forms, separate
    # handling for degree symbol which is not a word character)
    has_temp_unit = bool(re.search(
        r"\b(?:degree|degrees|celsius|c)\b|°c?",
        t
    ))
    has_climate_word = any(
        re.search(rf"\b{re.escape(w)}\b", t) for w in KIND_WORDS["climate"]
    )

    if not (has_temp_unit or has_climate_word):
        return None

    for m in _TEMP_RE.finditer(transcript):
        value = int(m.group(1))
        if _TEMP_MIN <= value <= _TEMP_MAX:
            return value
    return None


def music_query(transcript: str) -> str | None:
    """What to search for, or None if the verb named nothing.

    Handed to Music Assistant raw. MA's own search plus the existing rapidfuzz
    re-rank against the heard query resolves most STT damage; when it resolves
    nothing the executor reports not_found and the planner gets one retry to
    correct the title.
    """
    m = _MUSIC_VERB_RE.match(transcript)
    if not m:
        return None
    query = m.group(1).strip()
    if query.lower() in ("the", "a", "an"):
        return None
    return query or None


_CJK_RE = re.compile(r'[一-鿿㐀-䶿＀-￯]')

# Two characters: one can be an incidental punctuation or a loanword glyph.
_CJK_MIN_CHARS = 2


def is_cjk(text: str) -> bool:
    return len(_CJK_RE.findall(text)) >= _CJK_MIN_CHARS


# STT verb damage measured on real transcripts. Fixed only before a device
# phrase ("the", "my", "all"), so "turn of events" reaches no rule.
_VERB_FIXES = [
    (re.compile(r"\b(?:tun|tern|torn)\b(?=\s+(?:on|off?)\b)", re.IGNORECASE), "turn"),
    (re.compile(r"\b(turn|switch|power) of (?=(?:the|my|all|every)\b)", re.IGNORECASE), r"\1 off "),
    (re.compile(r"\bswich\b", re.IGNORECASE), "switch"),
]
_QUESTION_RE = re.compile(
    r"^\s*(?:is|are|was|were|does|do)\b.*\b(?:on|off|open|closed|running)\b\s*\??\s*$"
    r"|^\s*what(?:'s|\s+is)\s+the\s+(?:state|status)\s+of\b",
    re.IGNORECASE)
_ON_OFF_RE = re.compile(r"\b(?:turn|switch|power)\b(?:\s+[\w'-]+){0,6}?\s+(on|off)\b",
                        re.IGNORECASE)
_VOLUME_UP_RE = re.compile(r"\b(?:louder|volume up|turn (?:up the volume|the volume up))\b",
                           re.IGNORECASE)
_VOLUME_DOWN_RE = re.compile(
    r"\b(?:quieter|softer|volume down|turn (?:down the volume|the volume down))\b", re.IGNORECASE)
_VOLUME_WORD_RE = re.compile(r"\bvolume\b", re.IGNORECASE)
_PAUSE_RE = re.compile(r"^\s*(?:please\s+)?pause\b", re.IGNORECASE)
_STOP_MEDIA_RE = re.compile(r"\bstop (?:the )?(?:music|playing|song|track)\b", re.IGNORECASE)
_TOGGLE_RE = re.compile(r"\btoggle\b", re.IGNORECASE)


def service(transcript: str) -> str | None:
    """The action the words state outright, or None for the model to decide.

    Order matters: a question is checked first so "is the light on" can never
    become turn_on, and media and temperature come before on/off so "turn the
    volume down" is not read as a switch.
    """
    t = transcript
    for pattern, fix in _VERB_FIXES:
        t = pattern.sub(fix, t)
    if _QUESTION_RE.search(t):
        return "get_state"
    if temperature(t) is not None:
        return "set_temperature"
    if percentage(t) is not None and _VOLUME_WORD_RE.search(t):
        return "volume_set"
    if _VOLUME_UP_RE.search(t):
        return "volume_up"
    if _VOLUME_DOWN_RE.search(t):
        return "volume_down"
    if _PAUSE_RE.search(t):
        return "media_pause"
    if _STOP_MEDIA_RE.search(t):
        return "media_stop"
    if music_query(t):
        return "play_media"
    if _TOGGLE_RE.search(t):
        return "toggle"
    m = _ON_OFF_RE.search(t)
    if m:
        return "turn_on" if m.group(1).lower() == "on" else "turn_off"
    return None
