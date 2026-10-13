# Action Authority — Design Spec (addendum)

_Date: 2026-10-13 · Scope: ha-voice-pipeline · Extends
`2026-09-20-openjev-architecture-design.md`, which remains the governing spec.
Nothing here changes it; this adds two things on top._

## Goal

The option-logit gate, not the generative planner, decides which device
actions run. Reach that in two moves:

1. **Finish the 2026-09-20 spec (Tasks 7–10).** The router exists and is
   tested but is not wired in: `runner.py` still calls `jev_gate.py`.
2. **Add an `ACTION_AUTHORITY` switch** whose strict setting forbids the
   planner from actuating anything, plus **one structured outcome line per
   utterance**, so whether to flip the switch is decided by measurement.

## State as of 2026-10-13

- `feat/openjev-architecture`: Tasks 1–6 committed, 359 tests pass offline.
- Live 4B through `:8890/llm` still returns `top_logprobs`; the gate contract
  holds. Mass splits across casings (`yes` −0.42, `Yes` −1.07), which
  `LogitClient` already accumulates.
- Production runs the 2026-09-20 `jev_gate.py`. Its log shows 264 gate
  executions to 36 planner fallthroughs, and the logged fallthroughs ended
  `intent=ignore`, mostly the transcript `hello`. The planner is currently
  working as a **background-speech filter** behind a gate that scored `hello`
  as a command at ≥70%. Any strict mode must keep that filter.
- Traffic is light and mostly test bursts (none logged after 2026-09-26), so
  the existing log cannot settle the question. That is why we measure.

## Non-goals

- Retiring the planner. It stays the producer of `ignore`, read-only queries,
  CJK handling and music title correction.
- A clarifying dialogue turn ("kitchen or office?"). It needs conversation
  state the `/v1/chat/completions` contract does not carry. Revisit only if
  the outcome data shows `low_entity` defers dominate.
- A trained classifier, prompt shrinking: measured and rejected 2026-09-26.
- Changing the executor allowlist, the silent-ack contract, or vram-manager.

---

## 1. `ACTION_AUTHORITY`

| Value | Who may actuate | Default |
|---|---|---|
| `gate_then_planner` | gate; planner on any `Defer` (2026-09-20 behaviour) | **yes** |
| `gate` | gate only | no |

Under `gate`, a `Defer` still goes to the planner, because the planner is what
turns `hello` into `ignore`. The difference is the planner's **authority**, not
whether it runs:

| Planner returns | `gate_then_planner` | `gate` |
|---|---|---|
| `ignore` | silent | silent |
| `query`, every step `get_state` | read states, speak them | same; read-only |
| `action` | execute | **not executed**; reply `"Sorry, I couldn't tell what to do."`, log `planner_action_blocked` |
| music retry (below) | allowed | allowed |

**The one permitted planner action under `gate`:** the 2026-09-20 music
escape hatch. The gate already chose `music_assistant.play_media`, the search
returned `not_found`, and the planner retries title correction only. The
retry is accepted only if the planner's plan is exactly one
`music_assistant.play_media` step, so the planner changes the query string
and never the service or target. Anything else is blocked like any planner
action.

The check lives in one function in `runner.py`, `_authorised(plan, mode)`,
applied immediately before the single `_execute` call that Task 7 creates.
Both producers pass through it, so it cannot be bypassed by adding a path.

Unknown values fail at startup (`ValueError`), not at first utterance: a typo
must not silently mean "permissive".

## 2. One outcome line per utterance

`runner.py` emits exactly one line per transcript at the end of the request:

```
OUTCOME {"source": "gate|planner|hesitation", "intent": "action|query|ignore|hesitation",
         "defer": "<reason>|null", "blocked": false,
         "services": ["light.turn_off"], "ms": 142}
```

- `source` and `intent` describe the plan that finally ran, so a gate
  `ignore` and a planner `ignore` stay distinguishable. `defer` is the
  router's named reason (or `no_ma_player`, `music_not_found`), `null` when
  the gate answered.
- `services` lists `domain.service` only, never entity ids or the transcript.
  The transcript is already logged at INFO by existing lines, and does not
  need a second copy in a line meant for counting.
- `blocked` is true only under `ACTION_AUTHORITY=gate`.

No report script. `docker logs ha-voice-pipeline | grep OUTCOME | cut -d' ' -f2- | jq`
answers every question below. The data must decide the next step before any
tooling is justified.

### What the data decides

After two weeks of real use under the default mode:

| Observation | Action |
|---|---|
| `source=planner` with `intent=action` is rare, and the deferred commands are ones you can live with failing | Set `ACTION_AUTHORITY=gate` |
| One `defer` reason dominates those actions (e.g. `low_entity_*`) | Fix that branch of the router or its threshold, then re-measure |
| `low_entity` dominates and the gate's top choice was usually right | Then the clarifying-turn idea above earns a spec |

---

## 3. Re-measure before wiring (new Task 0)

The 2026-09-20 fixtures predate several model-side changes (the 4B lost its
mmproj on 2026-10-13, and the prompt-cache cap changed). Before Task 7, replay
every recorded fixture prompt against the live 4B and diff the distributions.
Any change in the chosen option is a finding to report, not to absorb by
editing the fixture. Unchanged distributions to within 2 points need no action.

## Testing

| What | How |
|---|---|
| `_authorised` | Table: every `(mode, plan.source, plan.intent, step shape)` → allow/block, including the music retry accepted and a two-step "music retry" rejected |
| Startup validation | Bad `ACTION_AUTHORITY` raises at import |
| Outcome line | One line per request on each path (gate, planner, hesitation, ignore, blocked, and a raised exception), parsed as JSON; contains no entity id and no transcript |
| Strict mode end-to-end | Runner test: a `Defer` whose planner returns an action produces no HA service call and the fixed reply |
| Live | Task 8 Step 6's validation, run once per mode |

## Risks

| Risk | Mitigation |
|---|---|
| Strict mode blocks real commands the planner used to save ("lights off and play jazz", CJK) | It is off by default and flipped only on data. The blocked reply is spoken, not silent, so a failure is noticed |
| `hello` scored as a command at ≥70% means `JEV_CMD_THRESHOLD` may be too low | Out of scope to retune blind; the outcome line will show how many `low_entity` defers end `ignore` |
| Two weeks of light traffic is too little data | The decision table needs counts, not a date. Extend the window rather than flip on thin data |

## Open question for the operator (from 2026-09-20, still open)

`"turn off the kitchen lights"` includes **Washing Machine Light**
(`light.kitchen_2_gang_left`). Keep it in the group, or add an exclusion?
The plan keeps today's behaviour unless you say otherwise.
