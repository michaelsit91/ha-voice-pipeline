# OpenJEV-Centred Architecture — Design Spec

_Date: 2026-09-20 · Scope: ha-voice-pipeline (service + shipped HA integration) · Mode: **gate-primary** — the option-logit gate owns every decision expressible as a closed choice plus deterministic slot extraction; the planner becomes an explicit escape hatch._

## Goal

Restructure the pipeline so the OpenJEV option-logit gate is the primary decision
mechanism rather than a fast path bolted in front of a planner, and ship the Home
Assistant conversation agent from this repository as a HACS-installable custom
repository.

Two measurable outcomes:

1. Commands that today reach the planner because the gate cannot express them —
   room/group commands, `volume_set` to a percentage, `climate.set_temperature`,
   `play_media` — are answered by the gate in 2–3 forward passes with no
   generated tokens.
2. The integration installs through HACS instead of being hand-copied into the HA
   config directory.

## Why now — what the current structure costs

Three defects found on 2026-09-20 share one root cause: the gate and the planner
hold the same knowledge in two places with no shared type between them.

- **Room commands executed on one arbitrary device.** `GateResult` carried a
  single flat step while the planner returned a rich dict, so no test could
  assert "a plural room command produces the same shape from either path".
- **The climate guard was self-defeating.** `_build_entity_list` dropped
  `climate.*` from the candidate list, so the domain check that was supposed to
  defer the aircon never saw it; the model picked a Kitchen Water Heater at 95%.
- **Two definitions of a "light".** `_KIND_WORDS` (gate) and `_DEVICE_WORDS`
  (planner) encode the same facts about this house with different contents. A
  word added to one silently does not apply to the other.

Additionally `pipeline/agents/jev_gate.py` has reached 510 lines doing five jobs
(HTTP transport, prompt text, scope morphology, area fuzzy-matching, group
resolution, routing), and `runner.py` hand-translates `GateResult` into the step
dict the executor wants, at a second `execute()` call site with different
arguments from the planner's.

## Non-goals

- Retiring the planner. It remains the fallback and the only producer of STT
  correction, natural `ok_response` phrasing, multi-clause plans, and CJK
  handling.
- Adopting `semif_phase1` as a dependency. It is torch + transformers, BF16,
  `device_map={"": "cuda:0"}`, and hard-fails unless exactly one CUDA device is
  visible — a second ~8GB copy of the 4B, invisible to the vram-manager registry.
  The technique is reimplemented over HTTP; the code is not vendored.
- Changing the `/v1/chat/completions` contract the integration speaks, the
  silent-acknowledgement behaviour, or the executor's HA service allowlist.
- Any change to vram-manager.

---

## Architecture

Eight units. Dependencies point one way: transport ← knowledge ← decisions ←
orchestration. Nothing below imports anything above it.

| Unit | Responsibility | Depends on |
|---|---|---|
| `pipeline/decide/logit_client.py` | One forward pass, `max_tokens: 1`, returns option probabilities | httpx, `_http.PooledClient` |
| `pipeline/vocabulary.py` | Single source of truth: device kinds, plural forms, quantifiers, area name matching, group resolution | rapidfuzz |
| `pipeline/decide/slots.py` | Deterministic extraction: hesitation, group scope, percentage, temperature, music query. Pure functions, no I/O | vocabulary |
| `pipeline/decide/decisions.py` | One typed question per function. Prompt text lives here | logit_client |
| `pipeline/decide/router.py` | The decision tree. Returns `Plan` or `Defer` | slots, decisions, vocabulary |
| `pipeline/plan.py` | The `Step` / `Plan` / `Defer` types | — |
| `pipeline/agents/planner.py` | Fallback producer; returns `Plan` | vocabulary, ollama_client |
| `pipeline/agents/executor.py` | Consumes a `Plan` | ha_client, music_assistant_client |

`vocabulary.py` is the unit that removes the split-brain: the planner's
`_scope_of` and `_drop_offtarget` and the gate's `_kind_of` and `_resolve_group`
all read one definition of what a light, a fan, a cover and a switch are in this
house.

### The `Plan` type

```python
@dataclass(frozen=True)
class Step:
    domain: str
    service: str
    entity_id: str | tuple[str, ...] = ""
    area_id: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Plan:
    intent: Literal["action", "query", "ignore", "hesitation"]
    steps: tuple[Step, ...] = ()
    ok_response: str = ""
    already_response: str = ""
    fail_response: str = ""
    source: Literal["gate", "planner", "hesitation"] = "gate"
    needs_ma_player: bool = False

@dataclass(frozen=True)
class Defer:
    reason: str
```

`Step.data` carries the service-specific payload (`volume_level`, `temperature`,
`query`, `artist`, `media_type`) so `Step` does not grow a field per service. The
executor's existing `_ALLOWED_SERVICE_DATA` allowlist validates it unchanged —
that allowlist is the security boundary and keeps its current behaviour.

`router.route()` returns `Plan | Defer`. `Defer` exists rather than `None` so the
reason reaches the log, which is how the threshold tuning stays auditable.

---

## Data flow

```
transcript
 |
 +- slots.hesitation ------------------------> Plan(hesitation)              0 calls
 |
 +- router.route(transcript, ctx)
 |   |
 |   +- decisions.is_directed   bg  >= BG  --> Plan(ignore)                  1 call
 |   |                          cmd <  CMD --> Defer(low_cmd)
 |   |
 |   +- slots.is_group_scope               (morphology, no model call)
 |   |
 |   +- decisions.which_service ------------> service                        1 call
 |   |   +- play_media      -> slots.music_query  -> Step(needs_ma_player) | Defer
 |   |   +- volume_set      -> slots.percentage   -> Step(needs_ma_player) | Defer
 |   |   +- volume_up/down, media_stop/pause      -> Step(needs_ma_player)
 |   |   +- set_temperature -> slots.temperature  -> falls through to which_entity
 |   |                                               (a room has several climate
 |   |                                                entities; one must be named)
 |   |
 |   +- group  -> decisions.which_area -> vocabulary.resolve_group -> Step   1 call
 |   +- single -> decisions.which_entity                           -> Step   1 call
 |
 +- Defer -> planner.plan() ----------------> Plan(source="planner")       1-2 calls
                                                     |
                                              executor.execute(plan, ...)
```

A typical command costs 2–3 forward passes and generates no tokens.

### Scope is decided without the model

Measured on the live qwen3.5-4b through the vram-manager proxy, 2026-09-20:

| Transcript | `single` | `group` |
|---|---:|---:|
| `turn off the kitchen lights` | 79.9% | 19.4% |
| `turn off the office light` | 79.9% | 19.4% |
| `honey I told you he was coming back tomorrow` | 52.9% | 45.2% |

A plural room command and a singular device command read identically, so the
question carries no signal and every room command fell below `MULTI_THRESHOLD`.
Scope is a syntactic property of the transcript, so `slots.is_group_scope`
decides it from morphology: a plural device noun, or `all` / `every` / `both` /
`whole`.

### Rooms resolve to entity_ids, never to an area_id

With scope known, area selection separates cleanly — `kitchen` 99.9%, `office`
100.0%, `living_room` 99.9%. Two guards surround it:

- **The area question cannot report "no room named."** `turn off the lights`
  reads Living Room 84.6% — a prior, not a resolution. So `which_area` runs only
  after `vocabulary.names_an_area()` has fuzzy-matched a transcript word against
  a known area name at `AREA_NAME_MIN` (default 80), which still tolerates STT
  damage: `kichen` scores 92.3 against `Kitchen`.
- **The step carries explicit `entity_id`s.** In this house the kitchen ceiling
  lights are `switch.*` Zigbee relays, so `light.turn_off` with
  `area_id: kitchen` matches nothing at all. `vocabulary.resolve_group()`
  intersects area membership with the kind of device named, and collapses the
  mirrored `switch.*`/`light.*` pair Zigbee2MQTT creates for one physical relay,
  preferring the kind's native domain, so the gang is not dispatched to twice.

### Planner-domain entities stay in the candidate list

`which_entity` is offered every candidate including `climate.*`. Filtering them
out did not protect the climate path, it broke it. The domain check runs *after*
selection, so the model can name the device the user meant and the router then
defers it.

---

## Deterministic slots

Each is pure, testable without a model, and returns `None` when it does not
apply — which becomes a `Defer`, never a guess.

| Slot | Input shape | Produces |
|---|---|---|
| `hesitation` | `hold on`, `never mind`, `等一下` … with the existing `stop(?!…music)` lookahead | short-circuit `Plan` |
| `is_group_scope` | plural device noun, or `all`/`every`/`both`/`whole` | bool |
| `percentage` | `to 40 percent`, `to 40%` | `volume_level` 0.0–1.0 |
| `temperature` | `to 22`, `to 22 degrees` | `temperature` int |
| `music_query` | strips a leading `play` / `put on` / `queue up` | query string |

The executor's allowlist already permits both new services and their data —
`_ALLOWED_SERVICE_DATA` has `volume_set: {volume_level}` and
`set_temperature: {temperature, target_temp_high, target_temp_low}`, and
`_ALLOWED_SERVICES` has `climate.set_temperature` and `media_player.volume_set`.
So no change to the security boundary is required, and none should be made.

`volume_set` and `set_temperature` are **added to the service option list**,
which changes that decision's probability distribution. Every recorded service
fixture is therefore invalidated and must be re-measured against the live 4B
before the router's tests are trusted. This is tracked as explicit work, not an
afterthought.

### The music escape hatch

Handing the raw phrase to Music Assistant loses the model's title correction
(`blainding lites` → `Blinding Lights`). Rather than drop the capability:

1. Router emits `Step(music_assistant.play_media, data={"query": <raw>})`.
2. Executor searches; Music Assistant's own search plus the existing rapidfuzz
   re-rank against the heard query resolves most STT damage.
3. If search returns nothing, the executor reports outcome `not_found`.
4. `runner.py` retries **once** through the planner for title correction.

The common case pays one call; badly garbled titles still work. This is the only
retry loop in the design and is documented as such so it does not breed.

---

## Error handling

The invariant is unchanged: **gate failure is never user-visible.** Any decision
raising becomes `Defer("gate_error")`, and the planner answers — the behaviour
the pipeline had before the gate existed. An unreachable model degrades; it does
not error.

Three additions:

- **`LogitClient` sends `X-Consumer: ha-voice-pipeline`.** Today the gate sends
  no such header. It is not being deprioritised — vram-manager's
  `_consumer_priority(None)` returns `True`, so unidentified callers keep voice
  semantics — but the gate is now on the critical path of every command and is
  relying on a default rather than declaring its class, and because
  `monitor.note_consumer()` only fires for identified callers, every gate call is
  invisible on the dashboard mesh.
- **Startup slot assertion.** Borrowed from SemIf's `_slot_ids`: every answer
  token must be a single normalised token. A slot that is not reads 0% and
  silently turns its decision into a `Defer`, so a model or prompt swap that
  breaks the contract fails loudly at import instead of quietly degrading.
- **One documented threshold table.** Every tunable in one place in the README.

### Thresholds

| Env var | Default | Effect |
|---|---:|---|
| `JEV_BG_THRESHOLD` | 80 | `no` ≥ this → `Plan(ignore)` |
| `JEV_CMD_THRESHOLD` | 70 | `yes` < this → `Defer` |
| `JEV_ENT_THRESHOLD` | 80 | entity confidence < this → `Defer` |
| `JEV_AREA_THRESHOLD` | 70 | area confidence < this → `Defer` |
| `JEV_AREA_NAME_MIN` | 80 | fuzzy score a transcript word needs against an area name before `which_area` runs at all |

`JEV_MULTI_THRESHOLD` is **removed**. It gated the single/group question, which
no longer exists; leaving it configurable would advertise a knob that does
nothing.

These are conditional option scores, not calibrated confidence — SemIf states
this explicitly and it is worth repeating: a threshold is a tuning knob, not a
probability of correctness.

---

## Testing

| Unit | Style | Why |
|---|---|---|
| `slots`, `vocabulary` | Pure unit, no mocks | Deterministic; the bulk of the logic lives here and should be the cheapest to test |
| `decisions` | Fixture replay of recorded live distributions | Pins routing to how the model actually behaves, not how the prompt reads. Pattern already established in `tests/test_jev_gate.py` |
| `router` | Table-driven: transcript → expected `Plan` | One table covering both `Plan` and `Defer` outcomes |
| `Plan` contract | One test per source | Proves the executor accepts a `Plan` from gate and planner alike — the test that could not exist before |

A fake logit client replays recorded `(top_token, {target: pct})` pairs keyed by
which decision is being asked, so the suite is offline and deterministic. Every
probability in the fixtures is a real measurement with the date recorded.

The real-roster fixtures stay: mirrored `switch.*`/`light.*` pairs, a
`Kitchen Light 1` wired to a living-room gang, and an appliance in the room that
must be excluded.

Gates on completion: the existing suite stays green (276 tests as of
2026-09-20 — note `tests/test_latency.py` needs `PIPELINE_URL` set, as
`homeassistant.local` does not resolve from the dev host), and live validation
re-runs the three commands measured today.

---

## HACS packaging

The repository becomes both a Docker service and a HACS custom repository. HACS
permits this: it requires exactly one integration directory under
`custom_components/`, and unrelated files at the root are explicitly allowed.

| Item | Action |
|---|---|
| `custom_components/ha_voice_pipeline/` | Already the only integration dir. No change |
| `hacs.json` (new, root) | `name`, `render_readme`, minimum `homeassistant` version |
| `manifest.json` | Add `issue_tracker` — HACS-required and currently missing |
| Brand icon | **Intentionally not shipped.** HACS falls back to its generic integration icon; the integration will appear unbranded in the HACS list. Recorded here so it reads as a decision, not an omission |
| Releases | Git tags so HACS offers the 5 latest releases rather than only the default branch |
| README | HACS custom-repository install instructions replacing the manual copy steps |

### Two release cadences

The Docker service and the integration version independently. The convention,
to be documented in the README: `custom_components/ha_voice_pipeline/manifest.json`
`version` is bumped only when integration files change, and a git tag is cut for
it. The service has no version field and is deployed from the branch. Without
this written down, a service-only change would either bump the integration
version misleadingly or leave HACS showing a stale release.

### Integration design notes

The integration stays deliberately thin — it POSTs a transcript and reads one
field back — and imports no LLM SDK. That is the point: routing this through
`extended_openai_conversation` meant depending on `openai`, whose `~=2.21.0` pin
collided with HA core's 2.45 and took voice down for 20 days (Aug 5–25 2026).

Constraints discovered on HA 2026.9.3, recorded so they are not rediscovered:

- `supported_languages` is an **abstract property** on `ConversationEntity`.
  Setting `_attr_supported_languages` alone leaves the class uninstantiable.
- Do not set `has_entity_name=True` with `_attr_name=None` when the entity owns
  no device — it registers as `conversation.ha_voice_pipeline_<entry_id>` with no
  friendly name.
- `ConversationInput.satellite_id` is documented only as "unique identifier" and
  has been an entity_id in some releases and a registry id in others; accept
  both. It is slugged exactly as `music_assistant_client.py` slugs it and passed
  as `?satellite=`. Without it, `resolve_player()` falls back to the first
  discovered player, which is one arbitrary speaker.

---

## Is this a "system 1" model?

No, and it is worth recording why, because the answer redirects every future
optimisation.

The gate runs `qwen3.5-4b` — the same general chat model the planner uses. It has
the *interface* of a system-1 decision layer (one forward pass, no sampling, typed
output over a closed option set) but none of the substance: no distillation, no
classifier head, no training. SemIf is in the same position — it describes itself
as reproducing "TypeSafe's Jev interface pattern using open-source models", and
loads Qwen3.5-4B through `transformers`. So this design is at parity with the
reference implementation, not behind it. "Decision-native readout" is the accurate
term; "a system 1 model" would be borrowing someone else's marketing.

**Measured 2026-09-26, and this is the load-bearing number:** each decision costs
~47 ms, flat, regardless of prompt size.

| Decision | Prompt | Median |
|---|---:|---:|
| `is_directed` | 161 tokens | 47.9 ms |
| `which_service` | 232 tokens | 48.7 ms |
| `which_entity` | 130 tokens | 47.1 ms |

A 232-token prompt costs the same as a 130-token one, so gate latency is **not**
prefill-dominated — it is HTTP round-trip plus the vram-manager serialisation
lock. Three consequences:

- **Shrinking prompts buys nothing.** Do not spend effort there.
- **Removing a call saves the full ~47 ms** — a third of the gate's ~141 ms.
  Elimination is the only lever that moves.
- **A genuine system-1 model would also buy nothing while it lives behind HTTP.**
  The overhead is transport, not compute. It would have to run in-process to pay
  off — which is exactly the `semif_phase1` arrangement this spec rejects on VRAM
  grounds. A faster model on the far side of the same socket is still ~47 ms.

The architecture keeps the option open regardless: `LogitClient.choose(system,
user, options) -> Choice` is model-agnostic, so a different decision backend drops
in without touching the router, slots or vocabulary.

Future work, deliberately not in this plan: a distilled classifier for
`is_directed` (the one decision every utterance pays) needs labelled data and a
training pipeline, and by the measurement above would only pay off in-process.

## Migration

Behaviour-preserving by construction: the executor's service allowlist, the
silent-acknowledgement contract, and the `/v1/chat/completions` request and
response shapes are untouched, so the deployed integration and the satellites
need no change.

Ordering that keeps the suite green at every step:

1. `pipeline/plan.py` — types only, nothing consumes them yet.
2. `pipeline/vocabulary.py` — extracted from the gate and planner; both switch to
   it; existing tests must stay green with no behaviour change.
3. `pipeline/decide/slots.py` — move existing deterministic logic, then add
   percentage, temperature and music query.
4. `pipeline/decide/logit_client.py` and `decisions.py` — transport and questions
   split out; re-measure the service decision with its two new options.
5. `pipeline/decide/router.py` — the tree, returning `Plan | Defer`.
6. `planner.py` returns `Plan`; `executor.py` accepts `Plan`; `runner.py`'s two
   `execute()` call sites collapse to one.
7. Delete `pipeline/agents/jev_gate.py`.
8. HACS packaging and README.

## Risks

| Risk | Mitigation |
|---|---|
| Re-measured service distribution shifts existing routing once `volume_set` and `set_temperature` join the option list | Re-measure every service fixture before trusting router tests; treat any threshold change as a finding to report, not to silently absorb |
| Slot regexes over-match (`"turn it down"` is `volume_down`, not `volume_set` to a percentage) | Slots return `None` rather than guessing; `None` is a `Defer`. Cover the near-miss phrasings in the pure unit tests |
| Appliance lights in a room — `Washing Machine Light` sits in the Kitchen and its name contains "light" | Implementation **keeps today's behaviour**: it is included in `turn off the kitchen lights`. Flagged to the operator as a question; changing it is a one-line exclusion list in `vocabulary.py` and must not be guessed at |
| A large refactor of working code regresses something the suite does not cover | Migration is ordered so the suite is green after every step; step 2 is explicitly a no-behaviour-change extraction |
| HACS validation warns about the missing brand asset | Accepted and documented above |
