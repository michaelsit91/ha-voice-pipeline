"""One question per function. Prompt text lives here and nowhere else."""
import re
from dataclasses import dataclass

_LETTERS = "ABCDEFGHIJ"


@dataclass(frozen=True)
class Decision:
    value: str          # resolved answer ("" when unresolvable)
    confidence: float   # percentage mass on the winning option


# Keyed by LETTER, not number. Two-digit keys are unreachable under
# max_tokens:1 -- only the first token is read, so "10" arrives as "1" and
# aliases onto turn_on. Measured: "set volume to 40 percent" read '1'=99.3%.
SERVICES: list[tuple[str, str, str]] = [
    ("A", "turn_on",         "Explicitly turn ON (user said: on, start, open, enable, activate)"),
    ("B", "turn_off",        "Explicitly turn OFF (user said: off, stop, close, kill, dim, disable, shut)"),
    ("C", "toggle",          "Toggle without direction (user said: toggle, switch — NOT turn on/off)"),
    ("D", "get_state",       "Query current state (user said: is it on, what is, check, status)"),
    ("E", "volume_up",       "Volume up (user said: louder, increase volume, volume up, turn up)"),
    ("F", "volume_down",     "Volume down (user said: quieter, lower volume, volume down, turn down)"),
    ("G", "media_stop",      "Stop media (user said: stop music, stop playing, stop that)"),
    ("H", "media_pause",     "Pause media (user said: pause, pause that, pause the music)"),
    ("I", "play_media",      "Play music (user said: play, put on, queue up)"),
    ("J", "volume_set",      "Set volume to a specific percentage (user said: set volume to 40 percent)"),
    ("K", "set_temperature", "Set a temperature (user said: set the aircon to 22, 22 degrees)"),
]
_SVC_LIST_STR = "\n".join(f"{k}) {label}" for k, _, label in SERVICES)
SVC_MAP = {k.lower(): svc for k, svc, _ in SERVICES}

# Everything static goes in the system prompt and the user message carries only
# what varies. This model is hybrid (recurrent + attention), so llama.cpp reuses
# the prompt cache up to a message boundary, never part-way into a message:
# static text in the user message was re-read on every new utterance (440 ms on
# the 35B), in the system message it is reused (120 ms).
_INTENT_SYS = (
    "Smart home command detector. "
    "Reply yes if the transcript is a command or question addressed to a smart home assistant "
    "about one of the known devices. "
    "Reply no if it is background speech: past-tense narrative, third-party conversation, "
    "TV or movie dialogue, song lyrics, or speech not addressed to the assistant. "
    "Reply with ONLY one word: yes or no."
)
_SERVICE_SYS = ("Identify the action in a smart home voice command. "
                "Reply with ONLY the letter of the best matching action.")
_ENTITY_SYS = ("Match a smart home voice command to exactly ONE specific device. "
               "Reply with ONLY the letter of the best matching device. "
               "If STT has garbled the name, pick the closest sounding device.")
# Only ever asked once vocabulary.names_an_area has matched, so the question is
# which known room was meant -- not whether one was named at all.
_AREA_SYS = ("Identify which room a smart home voice command refers to. "
             "Reply with ONLY the letter.")


TRANSCRIPT_LAST = "Transcript: {t}\n\nBest match letter:"


def _sanitise_name(name: str) -> str:
    """Strip characters that could break the option structure of a prompt."""
    name = name.replace("\n", " ").replace("\r", " ")
    return re.sub(r"\b[A-Z]\)", "", name).strip()[:40]


def build_entity_list(entities: list[dict]) -> tuple[list[tuple[str, str, str]], str]:
    """Map up to 10 entities onto letters A-J.

    Planner-only domains stay in the list on purpose: filtering them out asked
    the model to match "set the aircon to 22" against a list with the aircon
    removed, and it answered confidently anyway. The router's domain check after
    selection is what defers them.
    """
    capped = entities[:len(_LETTERS)]
    mapping = [(_LETTERS[i], e["entity_id"], _sanitise_name(e["name"]))
               for i, e in enumerate(capped)]
    return mapping, "\n".join(f"{l}) {n}" for l, _, n in mapping)


def roster_names(entities: list[dict]) -> str:
    """Every device name in the roster, sorted and de-duplicated, so the text is
    identical on every utterance and stays in the prompt cache."""
    return ", ".join(sorted({_sanitise_name(e["name"]) for e in entities}))


def build_area_list(areas: list[dict]) -> tuple[list[tuple[str, str]], str]:
    capped = areas[:len(_LETTERS)]
    mapping = [(_LETTERS[i], a["area_id"]) for i, a in enumerate(capped)]
    prompt = "\n".join(f"{_LETTERS[i]}) {_sanitise_name(a['name'])}"
                       for i, a in enumerate(capped))
    return mapping, prompt


async def is_directed(client, transcript: str, device_names: str) -> Decision:
    choice = await client.choose(
        f"{_INTENT_SYS}\n\nKnown devices: {device_names}.",
        f"Transcript: {transcript}",
        ["yes", "no"],
    )
    return Decision(value=choice.top, confidence=choice.probs.get(choice.top, 0.0))


async def which_service(client, transcript: str) -> Decision:
    choice = await client.choose(
        f"{_SERVICE_SYS}\n\nActions:\n{_SVC_LIST_STR}",
        TRANSCRIPT_LAST.format(t=transcript),
        list(SVC_MAP),
    )
    return Decision(value=SVC_MAP.get(choice.top, ""),
                    confidence=choice.probs.get(choice.top, 0.0))


async def which_entity(client, transcript: str,
                       entity_map: list[tuple[str, str, str]]) -> Decision:
    options = [l.lower() for l, _, _ in entity_map]
    choice = await client.choose(
        _ENTITY_SYS,
        "Devices:\n" + "\n".join(f"{l}) {n}" for l, _, n in entity_map)
        + "\n\n" + TRANSCRIPT_LAST.format(t=transcript),
        options,
    )
    by_letter = {l.lower(): eid for l, eid, _ in entity_map}
    # Mass on the option actually chosen, not the highest mass offered -- an
    # off-menu reply (choice.top not in by_letter) must read as 0.0 confidence,
    # not as a near-miss on whichever candidate happened to lead.
    return Decision(value=by_letter.get(choice.top, ""),
                    confidence=choice.probs.get(choice.top, 0.0))


async def which_area(client, transcript: str,
                     area_map: list[tuple[str, str]],
                     area_prompt: str) -> Decision:
    """`area_prompt` comes from build_area_list -- area_map carries ids, and the
    model must be shown the room NAMES."""
    options = [l.lower() for l, _ in area_map]
    choice = await client.choose(
        f"{_AREA_SYS}\n\nRooms:\n{area_prompt}",
        TRANSCRIPT_LAST.format(t=transcript),
        options,
    )
    by_letter = {l.lower(): aid for l, aid in area_map}
    # Same off-menu handling as which_entity: mass on the chosen option, not
    # the highest mass offered.
    return Decision(value=by_letter.get(choice.top, ""),
                    confidence=choice.probs.get(choice.top, 0.0))
