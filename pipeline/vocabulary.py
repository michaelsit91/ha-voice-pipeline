"""What kinds of device exist in this house, and how names and rooms resolve.

Single source of truth for both decision producers. This existed twice --
_KIND_WORDS in the gate and _DEVICE_WORDS in the planner -- with different
contents, so a device word added to one silently did not apply to the other.
"""
import logging
import re

log = logging.getLogger("pipeline")

# Keyed by the domain the word implies, but matched against the entity NAME too:
# in a Zigbee house most lights and fans are switch.* entities
# ("switch.office_2_gang_right" is named "Office Ceiling Fan"), so a
# domain-only filter would drop every real device the user meant.
KIND_WORDS: dict[str, tuple[str, ...]] = {
    "light":   ("light", "lights", "lamp", "lamps", "downlight", "downlights"),
    "fan":     ("fan", "fans"),
    "cover":   ("blind", "blinds", "curtain", "curtains", "shutter", "shutters"),
    "climate": ("thermostat", "aircon", "airconditioning", "heater"),
    "switch":  ("switch", "switches", "plug", "plugs", "socket", "sockets"),
}

# Phrases that deliberately cross device types. They switch the kind guard off
# rather than narrowing it -- "turn off everything" means everything.
BROAD_TERMS = ("everything", "every thing", "all devices", "anything",
               "the whole house", "all of it")

# Words that make a command cover more than the one device it names.
GROUP_QUANTIFIERS = ("all", "every", "both", "whole")

# Derived, not hand-listed, so adding a kind word cannot forget its plural.
PLURAL_KINDS = tuple(w for words in KIND_WORDS.values()
                     for w in words if w.endswith("s"))


def words(text: str) -> list[str]:
    return [w for w in re.split(r"\W+", text.lower()) if len(w) > 2]


def kind_of(transcript: str) -> tuple[str, tuple[str, ...]]:
    """(domain, name words) for the kind of device the transcript names."""
    t = transcript.lower()
    for domain, kind in KIND_WORDS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", t) for w in kind):
            return domain, kind
    return "", ()


def scope_of(transcript: str) -> tuple[set[str], tuple[str, ...]]:
    """(domains, name words) the transcript scopes itself to, or empty if it
    names no device type -- in which case nothing is filtered."""
    t = transcript.lower()
    if any(b in t for b in BROAD_TERMS):
        return set(), ()
    domains, found = set(), []
    for domain, kind in KIND_WORDS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", t) for w in kind):
            domains.add(domain)
            found.extend(kind)
    return domains, tuple(found)


def names_an_area(transcript: str, areas: list[dict], min_score: int = 80) -> bool:
    """Whether any transcript word names a known area, tolerating STT damage.

    Screens the area decision. Measured on the live 4B, the area question cannot
    report "no room named": "turn off the lights" reads Living Room 84.6% -- a
    prior, not a resolution. Screening first keeps the call to transcripts that
    actually name a room, while staying loose enough for STT damage ("kichen"
    scores 92.3 against "Kitchen").
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return False
    spoken = words(transcript)
    if not spoken:
        return False
    return any(
        fuzz.ratio(w, part) >= min_score
        for area in areas
        for part in words(area.get("name", ""))
        for w in spoken
    )


def resolve_group(area: dict, kind_words: tuple[str, ...], domain: str,
                  entities: list[dict]) -> list[str]:
    """Every entity in the area that is the kind of device the user named.

    Resolved to explicit entity_ids rather than handed to HA as domain +
    area_id: in this house the kitchen ceiling lights are switch.* Zigbee
    relays, so light.turn_off with area_id=kitchen would match nothing at all.
    Matching the name as a substring is deliberate -- "Kitchen Downlight" is a
    light -- while "Kitchen Hob" on the same gang is not, and is excluded.
    """
    members = set(area.get("entities", ()))
    matched: list[tuple[str, str]] = []
    for e in entities:
        eid = e["entity_id"]
        if eid not in members:
            continue
        name = e.get("name", "").lower()
        if eid.split(".")[0] == domain or any(w in name for w in kind_words):
            matched.append((eid, e.get("name", "")))

    # Zigbee2MQTT exposes one physical relay twice -- "Kitchen Light 2" is both
    # switch.kitchen_2_gang_right and light.kitchen_2_gang_right_2 -- so matching
    # on domain OR name collects both and dispatches to the same gang twice.
    # Collapse by friendly name, preferring the kind's own domain.
    by_name: dict[str, list[str]] = {}
    for eid, name in matched:
        by_name.setdefault(name.lower(), []).append(eid)

    out: list[str] = []
    for eids in by_name.values():
        native = [e for e in eids if e.split(".")[0] == domain]
        out.extend(sorted(native) if native else sorted(eids))
    return sorted(out)


# Thresholds restored from the deleted regex fast path (FAST_PATH_MIN_SCORE /
# FAST_PATH_MARGIN). They are deliberately strict: a wrong confident match
# actuates the wrong device, while a miss costs one ~47ms model call.
_RESOLVE_MIN_SCORE = 82
_RESOLVE_MIN_MARGIN = 8


def resolve_entity(transcript: str, entities: list[dict],
                   min_score: int = _RESOLVE_MIN_SCORE,
                   min_margin: int = _RESOLVE_MIN_MARGIN) -> str:
    """The entity_id a transcript names outright, or "" to ask the model.

    Measured on the live 4B, every gate decision costs ~47ms flat regardless of
    prompt size -- the cost is the HTTP round-trip and the proxy's inference
    lock, not prefill. So the only way to make the gate faster is to ask fewer
    questions. An exact spoken name needs no language understanding to resolve,
    and about half of single-device commands are exact.

    Returns "" whenever the answer is not obvious: a tie between two candidates,
    a name damaged by STT, or a command naming no device at all. Those are
    precisely the cases the logit call exists to handle.
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return ""
    # One score per friendly name: Zigbee2MQTT exposes each relay twice under
    # the same name, and scoring both would make every live match a tie.
    by_name: dict[str, list[str]] = {}
    for e in entities:
        by_name.setdefault(e.get("name", "").lower(), []).append(e["entity_id"])
    if not by_name:
        return ""
    scored = sorted(
        ((fuzz.token_set_ratio(transcript.lower(), name), name) for name in by_name),
        reverse=True,
    )
    best_score, best_name = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0
    if best_score < min_score or (best_score - runner_up) < min_margin:
        return ""
    eids = by_name[best_name]
    domain, kind_words = kind_of(transcript)
    # A name that is a subset of the transcript scores 100, so a bare "Office"
    # would win "turn off the office fan". The kind spoken must be the kind found.
    if domain and not any(w in best_name.split() for w in kind_words) \
            and not any(eid.split(".")[0] == domain for eid in eids):
        return ""
    if len(eids) == 1:
        return eids[0]
    native = [eid for eid in eids if eid.split(".")[0] == domain]
    return native[0] if len(native) == 1 else ""
