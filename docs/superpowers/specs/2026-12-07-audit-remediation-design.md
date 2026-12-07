# Audit Remediation — Design

_Date: 2026-12-07 · Scope: ha-voice-pipeline · Source: read-only audit of
`master` at `a235bfe`._

## Intent

A full-repo audit found 18 issues. This change fixes the ones that are real,
fixable without new measurement, and worth the churn. It does not change what
the pipeline decides — every fix here is about a command that already reached
the right decision being executed wrongly, wasted, or reported wrongly.

## What the audit got wrong

Two findings were stated with a cause that the live house disproves. The fix
changes shape because of it.

**Finding 8 (roster de-duplication).** The audit said two devices sharing a
friendly name in *different areas* collapse. Reading the live roster
(`/api/states`, 84 controllable entities → 56 names) shows 27 of those
collapses are correct and load-bearing: Zigbee2MQTT exposes one physical relay
twice, as `switch.office_2_gang_right` and `fan.office_2_gang_right`, both
named "Office Ceiling Fan". Keeping both double-dispatches the same gang.

The real casualty is same-*domain* same-name entities. Four media players are
all named "TV" (`smart_tv_pro`, `tv`, `tv_2`, `tv_3`); three are dropped
silently and become uncontrollable by voice. So the rule is not "de-duplicate
per area" — areas are not available at that call site. It is: **collapse across
domains (a Zigbee mirror), keep everything within one domain (distinct
devices).** That preserves all 27 mirror collapses and stops dropping the TVs.

**Finding 4 (music plays anything).** The audit proposed a floor inside
`rank_results`. That alone does not work: `_resolve_media` falls through to a
raw Music Assistant search whenever the fuzzy result is empty, and MA's own
search is fuzzy too, so it would return a song anyway. The floor has to decide
the miss, not just reorder. Measured separation on this catalog: real matches
score 73.3–88.9 (`blainding lites` → "Blinding Lights" = 73.3), nonsense scores
30.8–38.9 (`blorble blurp`, `something`, `play something`). A floor of 60 sits
in that gap with margin on both sides.

## Goals

- No credential can reach git or sit in the working tree.
- A command that reached the right decision executes it correctly.
- No model call is spent producing a result that is already known.
- The container log contains the lines that matter.

## Non-goals

- **No change to what the gate or planner decides.** Thresholds, prompts,
  `ACTION_AUTHORITY`, and the defer reasons stay as they are.
- **No thinking effort, no clarification turns, no multi-turn.** These are
  blocked on outcome data that does not exist yet (see below). Parking them is
  deliberate, not an omission.
- **No house learning.** Parked by the owner until mishearings are shown to
  repeat. The alias-table idea needs recurrence data to be worth building.
- **No dependency changes.** rapidfuzz stays; it earns its place.

## Anti-goals

- Do not make the gate or planner *slower* to fix a correctness bug. Every fix
  here removes work or adds a branch; none adds a model call.
- Do not turn a silent degrade into a user-visible failure. Where the current
  code degrades quietly, the fix must degrade *honestly* (a spoken "I couldn't
  find that"), not crash.
- Do not break an existing `config.env`. Nothing here removes a variable the
  code reads.

## Constraints

- The pipeline is stateless and has no volume mount; nothing may write durable
  state from inside the container.
- Thinking stays off on every path. A thinking retry measured 17–65 s and up to
  6,420 tokens, past the 60 s client timeout (`pipeline/agents/planner.py:472`).
- The gate is intentionally sequential; concurrency buys nothing here.
- Empty response string is a pass, not a failure — the documented contract in
  `tests/test_spoken_ux.py`.
- The executor's allowlist is the security boundary; fixes must not widen it.

## Approaches considered

**One plan for all 18 findings.** Rejected. Findings 10, 11 and house learning
depend on outcome data, and finding 14 means that data has never been collected:
of 4,611 retained log lines, 4,605 are health-check probes and there are zero
`OUTCOME` lines across 38 hours. Planning a thinking retry or a clarifying turn
before measuring would be guessing on a voice path, where a wrong guess costs
latency that cannot be recovered.

**Fix everything except the blocked three, in one branch.** Chosen. The
remaining findings are independent, each is small, each has a test that can
fail, and none changes a decision. One branch, many commits.

**Split security out into its own immediate change.** Chosen as the first
commits, not a separate branch — they are two lines and a deletion, and leaving
a live HA token one `git add -A` away from history is worse than branch purity.

## The fixes, as decided

| # | Fix | Where |
|---|-----|-------|
| 2 | `.gitignore`: `config.env` → `config.env*` | `.gitignore:1` |
| 3 | Delete the MA-admin-JWT script (untracked, broken, feature removed) | `scripts/` |
| 1 | Skip translation when the target is English — `ok_response` is always English (`planner.py:104`) | `executor.py:_translate_reply` |
| 4 | Confident-match floor of 60; a below-floor result is a miss, not a fallthrough | `executor.py:_resolve_media` |
| 5 | `resolve_player` returns `None` for an unknown slug; delete the never-wired `resolve_player_fresh` | `music_assistant_client.py:86` |
| 6 | Coerce and clamp `volume_level`; treat a value > 1 as a spoken percent | `executor.py:_run_step` |
| 7 | Drop a step with neither `entity_id` nor `area_id` (after the music early-continue) | `planner.py:_validate_steps` |
| 8 | Collapse across domains only; keep same-domain same-name entities | `ha_client.py:_fetch_entities` |
| 9 | Hesitation short-circuits before the roster fetch, still recording the OUTCOME line | `runner.py:_run` |
| 13 | Delete two assertions that cannot fail; add a de-duplication test | `tests/` |
| 14 | `--no-access-log` on uvicorn | `Dockerfile:7` |
| 15 | `/status` reports whether Music Assistant is configured | `server.py:175` |
| 16 | Require the *effective* LLM URL, not `LLM_URL` specifically | `server.py:78` |
| 17 | Remove the unreachable `return result`; drop dead config variables | `planner.py:515`, `config.env.example` |
| 12 | Document the 12 env vars the code reads but the example omits | `config.env.example` |

## Left out, deliberately

- **The five `except ImportError` guards around rapidfuzz.** Unreachable, since
  rapidfuzz is pinned — but removing them turns a silent degrade into a crash
  at the gate, and the guard's current behaviour (return `""`, defer to the
  planner) is the safe one. Neutral churn; not worth the risk.
- **Collapsing `SpotifySearch` into a function.** It touches the
  `spotify_search=None` parameter threaded through `runner` → `executor`. A
  naming win, not a behaviour win.
- **Removing `LLM_URL` / `VRAM_MANAGER_URL` / `JEV_LLM_URL` down to one.**
  Deleting a variable breaks every existing `config.env`. Finding 16's real
  defect is the startup requirement, which is fixed in two lines.

## Known risk introduced

The music floor at 60 is measured against an English catalog. A badly misheard
CJK title could score below it and now returns an honest "I couldn't find that"
instead of playing something. That is the intended trade — a wrong song reported
as a hit is worse than an admitted miss — but the constant is the one to tune
first if CJK playback regresses.

Keeping same-domain same-name entities grows the roster from 56 to about 60,
which changes the planner's prompt cache size slightly and makes "the TV"
ambiguous. Ambiguity that defers is better than a device that silently does not
exist.