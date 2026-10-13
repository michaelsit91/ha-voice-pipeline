# ha-voice-pipeline

A local voice assistant pipeline for [Home Assistant](https://www.home-assistant.io/) that replaces the default conversation agent with a fast, LLM-driven intent planner backed by [Ollama](https://ollama.ai/).

Say *"turn on the kitchen light"* and the pipeline:
1. Queries HA for relevant devices and areas
2. Sends the transcript + device list to a local Ollama model
3. Parses the structured JSON response (intent, target entities, confirmation phrase)
4. Executes the HA service calls in parallel
5. Returns spoken text → Piper TTS → speaker — **or returns nothing at all**, which is
   the normal outcome for a successful action (see [Response behaviour](#response-behaviour))

Common commands never reach steps 2–3: a deterministic fast path answers them
without touching the LLM.

Optional integration:
- **Music Assistant** — voice-controlled music playback with satellite player routing,
  including fuzzy catalog search re-ranked against the heard transcript

---

## Requirements

| Dependency | Purpose |
|---|---|
| Home Assistant | Smart home controller |
| Ollama (local) | LLM for intent parsing — any model that follows JSON schema |
| Docker / Docker Compose | Container runtime |
| Music Assistant *(optional)* | Music playback integration |

---

## Quick start

### 1. Configure

```bash
cp config.env.example config.env
```

Edit `config.env` with your values:

```env
HA_URL=http://homeassistant.local:8123
HA_TOKEN=your_ha_long_lived_access_token
OLLAMA_URL=http://homeassistant.local:11434
MODEL=your_ollama_model_name
```

See `config.env.example` for all available options.

### 2. Set up the Docker network

The container runs on an external Docker network named `llm-voice_default`. Create it if it doesn't exist:

```bash
docker network create llm-voice_default
```

### 3. Build and run

```bash
docker compose up -d --build
```

The container exposes port `18795` (configurable via `PORT` in `config.env`).

### 4. Install the Home Assistant integration

Install through HACS: **HACS → Integrations → ⋮ → Custom repositories**, add
`https://github.com/michaelsit91/ha-voice-pipeline` as an **Integration**, install
**HA Voice Pipeline**, and restart HA. Without HACS, copy
`custom_components/ha_voice_pipeline/` into your HA config directory and restart.

Then **Settings → Devices & Services → Add Integration → HA Voice
Pipeline** and give it the pipeline URL (`http://<your-docker-host>:18795`). The
config flow probes `/health/deep`, so a wrong URL or a down dependency is
rejected at setup rather than at the first voice command.

Then **Settings → Voice assistants**, set the conversation agent to **Voice
Pipeline**, and assign the assistant to your satellite(s).

The integration is ~120 lines and imports no LLM SDK. It exists because the
pipeline needs exactly one field of an OpenAI response — the assistant message
text — and no tool calling, streaming or prompt templating. Routing that through
`extended_openai_conversation` meant depending on the `openai` package, whose
`~=2.21.0` pin collided with HA core's 2.45 and took voice down for 20 days.

**Two release cadences.** The Docker service is deployed from the branch and
carries no version. The integration is versioned by
`custom_components/ha_voice_pipeline/manifest.json`, bumped **only** when files
under `custom_components/` change, and a matching git tag is cut so HACS offers
a release rather than the default branch. A service-only change must not bump it.

No brand asset is shipped, so HACS shows its generic integration icon.

It also forwards the satellite. `ConversationInput.satellite_id` is slugged the
same way `music_assistant_client.py` slugs it and passed as `?satellite=`, so a
`"play …"` lands on the speaker that heard it. Without it `resolve_player()`
falls back to the first player it discovered, which is one arbitrary speaker.

---

## Response behaviour

This is the part that surprises people. The service does **not** speak a confirmation
after every command, and that is deliberate.

### Silent acknowledgement

A successful action can return an **empty response body**. The satellite plays its
own success chime (firmware `on_end`), so speaking "OK" on top of it is slower and
redundant. The empty string is the ack.

The gate's EXECUTE path returns `"Done."` for a simple action; the satellite chime
carries the acknowledgement.

Speech is produced only when the words carry information the chime cannot:

| Outcome | Spoken response |
|---|---|
| Gate EXECUTE, action succeeded | `"Done."` — the chime is the real ack |
| Hesitation / cancellation | `""` — silence |
| `intent="ignore"` (non-directed speech) | `""` — silence |
| Planner-path action, single step, succeeded | `"Done."` |
| Planner-path action, multiple steps, succeeded | the planner's `ok_response`, with a random prefix |
| Device already in the requested state | the planner's `already_response` |
| State query | e.g. `"The office light is on."` |
| Partial failure | one sentence composed by a micro-LLM call |
| Total failure | the planner's `fail_response`, else `"Sorry, I couldn't complete that."` |

**If you are writing or reading tests: an empty string is a pass, not a failure.**
Stale assertions expecting spoken text after a successful action have already bitten
this repo once. `tests/test_spoken_ux.py` documents the contract.

### `intent="ignore"` — non-directed speech

The planner's JSON schema allows three intents: `action`, `query`, and `ignore`. `ignore`
is chosen when the transcript is not addressed to the assistant at all — TV or movie
dialogue, background conversation between people, song lyrics, or a meaningless fragment
picked up by a false wake.

When the planner returns `ignore`, `run_pipeline` logs it and returns `""` rather than
speaking "Sorry, I didn't understand that command." Talking over the room is worse than
staying quiet. The planner is also instructed to choose `ignore` only on *positive*
evidence of non-direction: brevity alone is not evidence, so `"make it dark"` and
`"louder"` remain commands.

`ignore` is a legitimate empty plan, so it does **not** trigger the thinking retry
described below.

### Hesitation / cancellation

Before any Home Assistant or Ollama call, `run_pipeline` tests the transcript against
`_HESITATION_PATTERNS` in `pipeline/agents/planner.py` — `hold on`, `wait`, `never mind`,
`forget it`, `cancel`, `abort`, `actually`, `scratch that`, `hang on`, plus Chinese
equivalents (`等一下`, `算了`, `取消`, …). A match short-circuits immediately and returns
`""`. Zero network calls, zero latency.

`stop` is included, but with a negative lookahead so `"stop the music"`, `"stop playing"`,
`"stop the song"` and `"stop the track"` are *not* treated as hesitation — those fall
through to the media-stop fast path.

### The OpenJev gate

`pipeline/decide/` reads typed option logits from the same model the
planner uses — one forward pass per decision, `max_tokens: 1`, no text generated
— and routes the transcript to IGNORE, EXECUTE or PLANNER. It replaced a regex +
fuzzy-match fast path. The technique is [SemIf](https://github.com/TheoLeeCJ/SemIf)'s
(MIT); this is an independent implementation over HTTP, so no model is loaded
in-process and the gate costs no extra VRAM.

Decisions are asked **in order**, not concurrently: llama-router serialises
concurrent requests onto one upstream instance whatever `--parallel` says
(`asyncio.gather` 429 ms vs 432 ms for a plain loop), so a settled answer
stopping the remaining calls is a real saving. Background speech costs one call.

| Call | Question | Outcome |
|---|---|---|
| A | directed speech, or background? | `no` ≥ `JEV_BG_THRESHOLD` → IGNORE; `yes` < `JEV_CMD_THRESHOLD` → PLANNER |
| — | single device, or a whole room? | **no model call** — see below |
| D | which service? | `play_media` → EXECUTE with the spoken query (one planner retry if Music Assistant finds nothing); volume/media → EXECUTE on the satellite's player; `volume_set` / `set_temperature` take their value from the transcript or defer |
| E | which room? *(group only)* | < `JEV_AREA_THRESHOLD` → PLANNER |
| C | which entity? *(single only)* | < `JEV_ENT_THRESHOLD` → PLANNER; `climate.*` → PLANNER |

Any gate failure falls through to the planner, so an unreachable model degrades
to the pre-gate behaviour rather than an error.

#### Configuration

| Env var | Default | Effect |
|---|---:|---|
| `ACTION_AUTHORITY` | `gate_then_planner` | `gate` forbids the planner from actuating; see `docs/superpowers/specs/2026-10-13-action-authority-design.md` |
| `JEV_BG_THRESHOLD` | 80 | `no` mass at or above this → `Plan(ignore)` |
| `JEV_CMD_THRESHOLD` | 70 | `yes` mass below this → defer to the planner |
| `JEV_ENT_THRESHOLD` | 80 | entity confidence below this → defer |
| `JEV_AREA_THRESHOLD` | 70 | area confidence below this → defer |
| `JEV_AREA_NAME_MIN` | 80 | fuzzy score a transcript word needs against an area name before the area decision runs at all |

The `JEV_*` values are conditional option scores, not calibrated confidence: a
threshold is a tuning knob, not a probability of being right.

Under `gate` the planner still runs on a deferral, because it is what turns
background speech into IGNORE, but it may only ignore, read state, or correct the
title of a music request the gate already routed. Anything else is refused with
`Sorry, I couldn't tell what to do.` Any other value stops the service at startup.

Every request logs one `OUTCOME` line — which producer answered, its intent, the
deferral reason, whether it was blocked, the `domain.service`s it ran, and the
latency — with no transcript and no entity id:

```bash
docker logs ha-voice-pipeline 2>&1 | grep -o 'OUTCOME .*' | cut -d' ' -f2- | jq -c
```

#### Scope is decided without the model

The gate originally asked the model whether the target was one device or a group.
Measured on qwen3.5-4b, that question carries no usable signal:

| Transcript | `single` | `group` |
|---|---:|---:|
| `turn off the kitchen lights` | 79.9% | 19.4% |
| `turn off the office light` | 79.9% | 19.4% |
| `honey I told you he was coming back tomorrow` | 52.9% | 45.2% |

A plural room command and a singular device command read *identically*, so every
room-wide command fell under the threshold and executed on one arbitrary device.
Scope is a syntactic property of the transcript, so `_is_group_scope` decides it
from morphology — a plural device noun, or `all` / `every` / `both` / `whole`.

#### Rooms resolve to entity_ids, never to an area_id

Once scope is known, the area question separates cleanly (`kitchen` 99.9%,
`office` 100.0%). Two guards sit around it:

- **It cannot report "no room named."** `turn off the lights` reads Living Room
  84.6% — a prior, not a resolution. So call E only runs once a transcript word
  has fuzzy-matched a known area name at `JEV_AREA_NAME_MIN` (default 80), which
  still tolerates STT damage: `kichen` scores 92.3 against `Kitchen`.
- **The step carries explicit `entity_id`s.** In this house the kitchen ceiling
  lights are `switch.*` Zigbee relays, so `light.turn_off` with
  `area_id: kitchen` would match nothing at all. `_resolve_group` intersects
  area membership with the kind of device named, and collapses the mirrored
  `switch.*`/`light.*` pair Zigbee2MQTT creates for one physical relay so the
  gang is not dispatched to twice.

### Adaptive thinking retry

`plan()` runs at most two passes over Ollama:

| Pass | `think` | Token budget | When it runs |
|---|---|---|---|
| 1 | off | `OLLAMA_NUM_PREDICT` (1024) | always |
| 2 | on | `OLLAMA_NUM_PREDICT_THINK` (8192) | only if pass 1 failed |

Pass 1 is the low-latency default. Pass 2 runs only if pass 1 either failed to parse as
JSON, or parsed but produced no actionable steps after entity validation — so the
thinking cost is paid only when the cheap pass was not good enough. The retry also
re-sends the prompt with an explicit "Reply with ONLY the JSON object" instruction.

The two budgets are separate on purpose: reasoning tokens are drawn from the same budget
as the answer, so running a thinking pass at 1024 makes the model spend its entire budget
reasoning and return empty content, which the planner then sees as unparseable.

Both passes run the response through `_validate_steps`, which fuzzy-repairs or drops
hallucinated `entity_id`s and `area_id`s. Fuzzy repair is confined to the candidate's own
domain, so a hallucinated `fan.*` id can never resolve to a `light.*` entity.

---

## Music Assistant (optional)

Set `MA_CONFIG_ENTRY_ID` in `config.env` (HA → **Settings → Devices & Services → Music
Assistant → ⚙ → Copy entry ID**). At startup, and on every `POST /reload`, the pipeline
discovers the satellite → MA player map so a `"play …"` command lands on the speaker that
heard it. Pass the satellite as a query parameter: `/v1/chat/completions?satellite=<name>`.

Music search goes through Music Assistant's own search service, and results are re-ranked
with rapidfuzz against the heard query so the best acoustic match wins even when STT
misheard the words. **The pipeline never handles Spotify tokens itself** — MA owns that
auth, and two clients refreshing the same PKCE refresh-token chain is what revoked it
previously. This is also why `cryptography` is no longer a dependency.

> `MA_DATA_PATH`, `MA_SETTINGS_JSON` and `LIBRESPOT_DEVICE_NAME` still appear in
> `config.env.example`, but no code reads them and `docker-compose.yml` no longer mounts
> the MA data directory. They are leftovers from the removed Spotify Connect sync feature.

---

## Running tests

Install dev dependencies:

```bash
pip install -r requirements-dev.txt
```

Unit tests (no HA required):

```bash
pytest tests/test_router.py tests/test_slots.py tests/test_decisions.py tests/test_music_executor.py tests/test_music_control.py -v
```

Integration tests (require live HA + Ollama — set env vars first):

```bash
export $(grep -v '^#' config.env | xargs)
pytest tests/ -v -s
```

Piper TTS end-to-end tests (require `HA_PIPELINE_ID`):

```bash
export HA_PIPELINE_ID=your_pipeline_id
pytest tests/test_piper_tts.py -v -s
```

Find your pipeline ID in **HA Settings → Voice assistants** → copy the ID from the URL.

---

## Architecture

```
Voice satellite
    │  transcript
    ▼
Home Assistant  ──▶  /v1/chat/completions
                           │
                     runner.py
                      ├─ planner (Ollama LLM) ──▶ JSON intent
                      ├─ executor ──▶ HA service calls
                      └─ [music] ──▶ Music Assistant search + play
                           │
                     spoken text
                    ▼
              Piper TTS ──▶ speaker
```

### Key files

| File | Responsibility |
|---|---|
| `pipeline/server.py` | FastAPI app, OpenAI-compatible `/v1/chat/completions` |
| `pipeline/runner.py` | Orchestration: entity filtering, gate → plan → execute |
| `pipeline/decide/router.py` | Option-logit decision tree: returns a `Plan`, or a named `Defer` to the planner |
| `pipeline/agents/planner.py` | LLM prompt, JSON schema, entity validation |
| `pipeline/agents/executor.py` | HA service execution, volume steps, response variation |
| `pipeline/ha_client.py` | HA REST API client |
| `pipeline/music_assistant_client.py` | Music Assistant search + satellite discovery |
| `pipeline/spotify_search.py` | Fuzzy music search over Music Assistant's own search |
| `custom_components/ha_voice_pipeline/` | The Home Assistant conversation agent |

---

## Security note

This service has **no authentication** on the `/v1/chat/completions` endpoint. It is designed to run on a private home network and should not be exposed to the internet. Restrict access with your router/firewall or Docker network rules.
