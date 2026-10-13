# Action Authority Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the option-logit gate the authority over which Home Assistant actions run: finish wiring the `decide/` router in, add an `ACTION_AUTHORITY` switch that can forbid the planner from actuating, and log one outcome line per utterance so the switch is flipped on evidence.

**Architecture:** This plan wraps the unfinished 2026-09-20 plan. Its Tasks 7–10 are executed **verbatim from that document** (they are fully specified there, with code), interleaved with three new tasks defined here. Every action from either producer passes through one function, `runner._execute`, which is where the authority check lives, so it cannot be bypassed by adding a path.

**Tech Stack:** Python 3.12, FastAPI, httpx, rapidfuzz, pytest + pytest-asyncio. No new runtime dependencies.

**Spec:** `docs/superpowers/specs/2026-10-13-action-authority-design.md`, extending `docs/superpowers/specs/2026-09-20-openjev-architecture-design.md`. Read both.

## Execution order

| # | Task | Defined in |
|---|---|---|
| 1 | Task 0: Re-measure the decisions against today's live 4B | this plan |
| 2 | Task 7: Planner, executor and runner speak `Plan` | `docs/superpowers/plans/2026-09-20-openjev-architecture.md` |
| 3 | Task 11: One outcome line per utterance | this plan |
| 4 | Task 12: `ACTION_AUTHORITY` | this plan |
| 5 | Task 8: Delete `jev_gate.py`, deploy, validate live | 2026-09-20 plan |
| 6 | Task 13: Validate strict mode live, then return to default | this plan |
| 7 | Task 10: Skip the entity call when the name already resolves | 2026-09-20 plan |
| 8 | Task 9: HACS packaging | 2026-09-20 plan |

Tasks 11 and 12 land **before** Task 8 so the first deploy already emits outcome lines; the two-week measurement window starts at that deploy.

## Global Constraints

- Everything in the 2026-09-20 plan's Global Constraints section applies, **except** its baseline: the suite is **359 passing** on `feat/openjev-architecture` at `d1faf26` (measured 2026-10-13, `tests/test_latency.py` excluded).
- Work on `feat/openjev-architecture`. Commit after every task.
- `ACTION_AUTHORITY` values are exactly `gate_then_planner` (default) and `gate`. Any other value raises `ValueError` at import.
- The blocked reply is exactly `"Sorry, I couldn't tell what to do."`
- The outcome line is `OUTCOME ` followed by compact JSON with exactly the keys `source`, `intent`, `defer`, `blocked`, `services`, `ms`. It never contains a transcript or an entity id.
- **Washing Machine Light stays in "kitchen lights" groups.** Operator decision 2026-10-13: include for now. Add no exclusion list.
- Do not touch `executor.py`'s `_ALLOWED_SERVICES` / `_ALLOWED_SERVICE_DATA`, the silent-ack contract, or vram-manager.
- Run the suite with: `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_latency.py` (add `PIPELINE_URL=http://127.0.0.1:18795` and drop the `--ignore` when the service is running locally).

## Review Focus

1. **A typo in `ACTION_AUTHORITY`** (`ACTION_AUTHORITY=gate_only`) must stop the service at startup, never silently run permissive. → Task 12, `test_an_unknown_authority_is_refused`.
2. **Background speech under strict mode** (`hello`, where the gate defers and the planner says `ignore`) must stay silent, not speak the blocked reply. → Task 12, `test_strict_mode_keeps_background_speech_silent`.
3. **A mixed planner plan** (`get_state` plus `turn_off`) under strict mode must be blocked whole, not partly executed. → Task 12, `test_strict_mode_blocks_a_query_that_also_actuates`.
4. **A "music retry" that is not a single `play_media` step** must be blocked under strict mode, or the retry becomes a back door for any planner action. → Task 12, `test_music_retry_is_only_a_single_play_media_step`.
5. **An exception mid-pipeline** must still produce exactly one outcome line, or crashes vanish from the counts. → Task 11, `test_an_exception_still_emits_one_outcome_line`.

---

### Task 0: Re-measure the decisions against today's live 4B

The fixtures in `tests/test_decisions.py` were measured 2026-09-20. The 4B has been reconfigured since (mmproj removed 2026-10-13, prompt-cache cap changed). This task makes the measurement a committed, repeatable live test, skipped by default, so the next model change can be checked with one command.

**Files:**
- Create: `tests/test_decisions_live.py`

**Interfaces:**
- Consumes: `pipeline.decide.decisions.{is_directed, which_service, which_area, build_area_list}`, `pipeline.decide.logit_client.LogitClient(base_url, model, api_token="")`.
- Produces: nothing other tasks import.

- [ ] **Step 1: Write the live test**

```python
# tests/test_decisions_live.py
"""Replays the 2026-09-20 fixture measurements against the live model.

Skipped unless JEV_LIVE=1. A changed choice is a finding to report, not a
fixture to edit: the offline fixtures pin how the router behaves, and this
file is how we learn the model underneath them moved.

Run: JEV_LIVE=1 JEV_LLM_URL=http://127.0.0.1:8890/llm \
     .venv/bin/python -m pytest tests/test_decisions_live.py -v
"""
import os

import pytest

from pipeline.decide import decisions as d
from pipeline.decide.logit_client import LogitClient

pytestmark = pytest.mark.skipif(os.getenv("JEV_LIVE") != "1",
                                reason="live model test; set JEV_LIVE=1")

# A recorded confidence may drift this many points before it counts as moved.
TOLERANCE_POINTS = 2.0

AREAS = [{"area_id": "kitchen", "name": "Kitchen"},
         {"area_id": "office", "name": "Office"}]


@pytest.fixture
def client():
    return LogitClient(os.getenv("JEV_LLM_URL", "http://127.0.0.1:8890/llm"),
                       os.getenv("JEV_MODEL", "qwen3.5-4b"))


# (transcript, expected value, confidence measured 2026-09-20)
DIRECTED = [
    ("turn off the office light", "yes", 99.9),
    ("honey I told you he was coming back", "no", 72.5),
]
SERVICE = [
    ("turn off the office light", "turn_off", 100.0),
    ("set volume to 40 percent", "volume_set", 99.9),
    ("set the aircon to 22", "set_temperature", 99.9),
]
AREA = [
    ("turn off the kitchen lights", "kitchen", 99.9),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,value,recorded", DIRECTED)
async def test_is_directed_matches_the_recording(client, transcript, value, recorded):
    got = await d.is_directed(client, transcript, "Office Light")
    assert got.value == value
    assert got.confidence == pytest.approx(recorded, abs=TOLERANCE_POINTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,value,recorded", SERVICE)
async def test_which_service_matches_the_recording(client, transcript, value, recorded):
    got = await d.which_service(client, transcript)
    assert got.value == value
    assert got.confidence == pytest.approx(recorded, abs=TOLERANCE_POINTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript,value,recorded", AREA)
async def test_which_area_matches_the_recording(client, transcript, value, recorded):
    area_map, prompt = d.build_area_list(AREAS)
    got = await d.which_area(client, transcript, area_map, prompt)
    assert got.value == value
    assert got.confidence == pytest.approx(recorded, abs=TOLERANCE_POINTS)
```

- [ ] **Step 2: Confirm it skips offline**

Run: `.venv/bin/python -m pytest tests/test_decisions_live.py -q`
Expected: `6 skipped`.

- [ ] **Step 3: Run it live**

Run: `JEV_LIVE=1 JEV_LLM_URL=http://127.0.0.1:8890/llm .venv/bin/python -m pytest tests/test_decisions_live.py -v`
Expected: `6 passed`.

If any case fails: **stop and report** the transcript, recorded vs measured value and confidence. Do not edit the recorded numbers or any offline fixture to make it pass. A changed *value* means router behaviour has changed and the operator decides what happens next. A *confidence* drift beyond 2 points with the same value: re-record that number with today's date in a comment, and report it.

- [ ] **Step 4: Commit**

```bash
git add tests/test_decisions_live.py
git commit -m "test(decisions): live replay of the recorded distributions"
```

---

### Task 7 (from the 2026-09-20 plan)

Execute **Task 7** of `docs/superpowers/plans/2026-09-20-openjev-architecture.md` exactly as written. Tasks 11 and 12 below assume its result: `runner.py` has `run_pipeline(...)`, a helper `_inject_ma_player(plan, ma, satellite) -> Plan | None`, a thin wrapper `_execute(plan, ha, ollama, ma, spotify_search, entities) -> str` through which **every** call to `executor.execute` goes (the main call and the music retry), and imports `MUSIC_NOT_FOUND`, `execute`, `plan_with_llm`, `RouteContext`, `route`, `Defer`, `Plan`.

Before moving on, verify that last property:

Run: `grep -n "await execute(" pipeline/runner.py`
Expected: exactly one line, inside `_execute`.

---

### Task 11: One outcome line per utterance

**Files:**
- Modify: `pipeline/runner.py`
- Create: `tests/test_outcome.py`

**Interfaces:**
- Consumes: Task 7's `run_pipeline`, `_execute`, `_inject_ma_player`; `Plan`, `Defer`.
- Produces: `runner._Outcome` (dataclass with `source: str`, `intent: str`, `defer: str | None`, `blocked: bool`, `services: list[str]`, `record(plan: Plan) -> None`, `line(ms: int) -> str`); `_execute` gains a required `outcome: _Outcome` parameter and an optional `music_retry: bool = False` parameter (used by Task 12).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_outcome.py
"""One OUTCOME line per utterance: the evidence ACTION_AUTHORITY is flipped on."""
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipeline.runner import run_pipeline
from tests.test_router import _Scripted

OFFICE = {"entity_id": "light.office_2_gang_left", "name": "Office Light",
          "state": "on"}


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if msg.startswith("OUTCOME "):
            self.lines.append(msg)


@pytest.fixture
def outcomes():
    # server.py sets propagate=False on this logger, so caplog cannot be relied on.
    h = _Lines()
    logger = logging.getLogger("pipeline")
    logger.addHandler(h)
    yield h.lines
    logger.removeHandler(h)


def _ha(entities=(OFFICE,)):
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=list(entities))
    ha.get_areas = AsyncMock(return_value=[])
    return ha


def _ollama(planned: dict):
    o = MagicMock()
    o.chat = AsyncMock(return_value=json.dumps(planned))
    return o


def _parse(lines):
    assert len(lines) == 1, lines
    return json.loads(lines[0].removeprefix("OUTCOME "))


_GATE_TURN_OFF = dict(intent=("yes", {"yes": 99.9}), service=("b", {"b": 100.0}),
                      entity=("a", {"a": 97.0}))


@pytest.mark.asyncio
async def test_a_gate_action_reports_its_service_and_no_defer(outcomes):
    with patch("pipeline.runner.execute", AsyncMock(return_value="")):
        await run_pipeline("turn off the office light", _ha(), MagicMock(),
                           jev=_Scripted(**_GATE_TURN_OFF))
    got = _parse(outcomes)
    assert got == {"source": "gate", "intent": "action", "defer": None,
                   "blocked": False, "services": ["light.turn_off"],
                   "ms": got["ms"]}
    assert isinstance(got["ms"], int)


@pytest.mark.asyncio
async def test_a_deferral_records_the_router_reason(outcomes):
    jev = _Scripted(intent=("yes", {"yes": 40.0, "no": 55.0}))
    planned = {"intent": "ignore", "steps": []}
    await run_pipeline("hello", _ha(), _ollama(planned), jev=jev)
    got = _parse(outcomes)
    assert got["defer"] == "low_cmd_40pct"
    assert (got["source"], got["intent"]) == ("planner", "ignore")


@pytest.mark.asyncio
async def test_no_gate_client_is_a_named_deferral(outcomes):
    planned = {"intent": "ignore", "steps": []}
    await run_pipeline("hello", _ha(), _ollama(planned), jev=None)
    assert _parse(outcomes)["defer"] == "no_gate_client"


@pytest.mark.asyncio
async def test_hesitation_is_counted(outcomes):
    await run_pipeline("never mind", _ha(), MagicMock(),
                       jev=_Scripted(**_GATE_TURN_OFF))
    got = _parse(outcomes)
    assert (got["source"], got["intent"]) == ("hesitation", "hesitation")


@pytest.mark.asyncio
async def test_the_line_names_no_entity_and_no_transcript(outcomes):
    with patch("pipeline.runner.execute", AsyncMock(return_value="")):
        await run_pipeline("turn off the office light", _ha(), MagicMock(),
                           jev=_Scripted(**_GATE_TURN_OFF))
    assert "office" not in outcomes[0].lower()


@pytest.mark.asyncio
async def test_an_exception_still_emits_one_outcome_line(outcomes):
    ha = _ha()
    ha.get_entities = AsyncMock(side_effect=RuntimeError("HA down"))
    with pytest.raises(RuntimeError):
        await run_pipeline("turn off the office light", ha, MagicMock(),
                           jev=_Scripted(**_GATE_TURN_OFF))
    assert _parse(outcomes)["source"] == ""
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_outcome.py -q`
Expected: FAIL — no `OUTCOME` line is emitted (`assert len(lines) == 1`).

- [ ] **Step 3: Add `_Outcome` to `pipeline/runner.py`**

Add `json`, `time` and the dataclass imports to the top of the file, and the type next to the other module-level definitions:

```python
import json
import time
from dataclasses import asdict, dataclass, field


@dataclass
class _Outcome:
    """One line per utterance, for counting. Holds no transcript and no entity
    id: the transcript is already logged at INFO, and this line is meant for
    grep | jq, not for reading back what someone said."""
    source: str = ""
    intent: str = ""
    defer: str | None = None
    blocked: bool = False
    services: list[str] = field(default_factory=list)

    def record(self, plan: Plan) -> None:
        self.source, self.intent = plan.source, plan.intent
        self.services = [f"{s.domain}.{s.service}" for s in plan.steps]

    def line(self, ms: int) -> str:
        return "OUTCOME " + json.dumps({**asdict(self), "ms": ms},
                                       separators=(",", ":"))
```

- [ ] **Step 4: Thread it through the runner**

Rename Task 7's `run_pipeline` body to `_run`, taking `outcome` as its last argument, and make `run_pipeline` the timing wrapper:

```python
async def run_pipeline(transcript, ha, ollama, jev=None, ma=None,
                       satellite=None, spotify_search=None) -> str:
    outcome = _Outcome()
    started = time.monotonic()
    try:
        return await _run(transcript, ha, ollama, jev, ma, satellite,
                          spotify_search, outcome)
    finally:
        log.info(outcome.line(round((time.monotonic() - started) * 1000)))
```

Inside `_run`, make exactly these additions to Task 7's code:

1. Where the router result is a `Defer`, before calling the planner:
   `outcome.defer = decided.reason`. (With `jev is None`, `decided` is already `Defer("no_gate_client")`, so this covers it.)
2. Immediately after `plan` is final (after the planner fallback, before the `ignore`/`hesitation` early return): `outcome.record(plan)`.
3. Where `_inject_ma_player` returns `None` and the planner is called instead: `outcome.defer = "no_ma_player"`.
4. In the music retry branch, before calling the planner: `outcome.defer = "music_not_found"`, and pass `music_retry=True` to that `_execute` call.

Then give `_execute` the new parameters and record the plan it is about to run, so a re-plan overwrites the earlier record:

```python
async def _execute(plan, ha, ollama, ma, spotify_search, entities,
                   outcome: _Outcome, music_retry: bool = False) -> str:
    outcome.record(plan)
    return await execute(plan, ha, ollama, ma=ma, spotify_search=spotify_search,
                         entity_names={e["entity_id"]: e["name"] for e in entities})
```

Pass `outcome` at both `_execute` call sites. `music_retry` is accepted but unused until Task 12, which is the next commit.

- [ ] **Step 5: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_outcome.py -q`
Expected: `6 passed`.

- [ ] **Step 6: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_latency.py`
Expected: all passing. Existing runner tests that patch `pipeline.runner.execute` keep working because `_execute` still calls the module-level `execute`.

- [ ] **Step 7: Commit**

```bash
git add pipeline/runner.py tests/test_outcome.py
git commit -m "feat(runner): one OUTCOME line per utterance"
```

---

### Task 12: `ACTION_AUTHORITY`

**Files:**
- Modify: `pipeline/runner.py`
- Modify: `config.env.example`, `README.md`
- Create: `tests/test_authority.py`

**Interfaces:**
- Consumes: `_Outcome`, `_execute(..., outcome, music_retry=False)` from Task 11; `Plan`, `Step`.
- Produces: `runner.ACTION_AUTHORITIES: tuple[str, ...]`, `runner.ACTION_AUTHORITY: str`, `runner.BLOCKED_REPLY: str`, `runner._parse_authority(value: str) -> str`, `runner._authorised(plan: Plan, mode: str, music_retry: bool = False) -> bool`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_authority.py
"""Under ACTION_AUTHORITY=gate the planner may say no, may read, and may
correct a music title the gate already chose. It may not actuate."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipeline import runner
from pipeline.plan import Plan, Step
from pipeline.runner import _authorised, _parse_authority, run_pipeline

OFFICE = {"entity_id": "light.office_2_gang_left", "name": "Office Light",
          "state": "on"}


def _ha():
    ha = MagicMock()
    ha.get_entities = AsyncMock(return_value=[OFFICE])
    ha.get_areas = AsyncMock(return_value=[])
    ha.get_state = AsyncMock(return_value={"entity_id": OFFICE["entity_id"],
                                           "state": "on"})
    return ha


def _ollama(planned: dict):
    o = MagicMock()
    o.chat = AsyncMock(return_value=json.dumps(planned))
    return o


_TURN_OFF = Step(domain="light", service="turn_off",
                 entity_id="light.office_2_gang_left")
_READ = Step(domain="light", service="get_state",
             entity_id="light.office_2_gang_left")
_PLAY = Step(domain="music_assistant", service="play_media",
             data={"query": "Blinding Lights"})


@pytest.mark.parametrize("value", ["gate_then_planner", "gate"])
def test_the_two_authorities_parse(value):
    assert _parse_authority(value) == value


@pytest.mark.parametrize("value", ["gate_only", "", "GATE", "planner"])
def test_an_unknown_authority_is_refused(value):
    with pytest.raises(ValueError):
        _parse_authority(value)


@pytest.mark.parametrize("plan,music_retry,allowed", [
    # The gate always has authority.
    (Plan(intent="action", source="gate", steps=(_TURN_OFF,)), False, True),
    # The planner may decline, cancel and read.
    (Plan(intent="ignore", source="planner"), False, True),
    (Plan(intent="hesitation", source="hesitation"), False, True),
    (Plan(intent="query", source="planner", steps=(_READ,)), False, True),
    # The planner may not actuate.
    (Plan(intent="action", source="planner", steps=(_TURN_OFF,)), False, False),
    (Plan(intent="query", source="planner", steps=(_READ, _TURN_OFF)), False, False),
    # A music title correction is allowed only as the retry, only as one play_media step.
    (Plan(intent="action", source="planner", steps=(_PLAY,)), True, True),
    (Plan(intent="action", source="planner", steps=(_PLAY,)), False, False),
    (Plan(intent="action", source="planner", steps=(_PLAY, _TURN_OFF)), True, False),
    (Plan(intent="action", source="planner", steps=(_TURN_OFF,)), True, False),
])
def test_strict_authority_table(plan, music_retry, allowed):
    assert _authorised(plan, "gate", music_retry) is allowed


def test_the_default_authority_allows_any_plan():
    plan = Plan(intent="action", source="planner", steps=(_TURN_OFF, _PLAY))
    assert _authorised(plan, "gate_then_planner") is True


def test_strict_mode_blocks_a_query_that_also_actuates():
    plan = Plan(intent="query", source="planner", steps=(_READ, _TURN_OFF))
    assert _authorised(plan, "gate") is False


def test_music_retry_is_only_a_single_play_media_step():
    two = Plan(intent="action", source="planner", steps=(_PLAY, _PLAY))
    assert _authorised(two, "gate", music_retry=True) is False


_PLANNER_TURN_OFF = {
    "intent": "action",
    "steps": [{"domain": "light", "service": "turn_off",
               "entity_id": "light.office_2_gang_left"}],
    "ok_response": "", "already_response": "", "fail_response": "",
}


@pytest.mark.asyncio
async def test_strict_mode_does_not_execute_a_planner_action(monkeypatch):
    monkeypatch.setattr(runner, "ACTION_AUTHORITY", "gate")
    with patch("pipeline.runner.execute", AsyncMock(return_value="")) as ex:
        out = await run_pipeline("lights off and play jazz", _ha(),
                                 _ollama(_PLANNER_TURN_OFF), jev=None)
    ex.assert_not_awaited()
    assert out == runner.BLOCKED_REPLY


@pytest.mark.asyncio
async def test_default_mode_still_executes_a_planner_action():
    with patch("pipeline.runner.execute", AsyncMock(return_value="")) as ex:
        await run_pipeline("lights off and play jazz", _ha(),
                           _ollama(_PLANNER_TURN_OFF), jev=None)
    ex.assert_awaited_once()


@pytest.mark.asyncio
async def test_strict_mode_keeps_background_speech_silent(monkeypatch):
    monkeypatch.setattr(runner, "ACTION_AUTHORITY", "gate")
    out = await run_pipeline("hello", _ha(),
                             _ollama({"intent": "ignore", "steps": []}), jev=None)
    assert out == ""
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_authority.py -q`
Expected: FAIL at import — `cannot import name '_authorised'`.

- [ ] **Step 3: Add the authority to `pipeline/runner.py`**

Add `import os` if absent, then at module level:

```python
ACTION_AUTHORITIES = ("gate_then_planner", "gate")
BLOCKED_REPLY = "Sorry, I couldn't tell what to do."


def _parse_authority(value: str) -> str:
    # Raised at import so a typo stops the container instead of silently
    # meaning "permissive".
    if value not in ACTION_AUTHORITIES:
        raise ValueError(f"ACTION_AUTHORITY={value!r}; "
                         f"expected one of {ACTION_AUTHORITIES}")
    return value


ACTION_AUTHORITY = _parse_authority(
    os.getenv("ACTION_AUTHORITY", "gate_then_planner"))


def _authorised(plan: Plan, mode: str, music_retry: bool = False) -> bool:
    """Under "gate" the planner may decline, read, and correct the title of a
    music request the gate already routed. It may not choose an action."""
    if mode == "gate_then_planner" or plan.source != "planner":
        return True
    if plan.intent in ("ignore", "hesitation"):
        return True
    if plan.intent == "query" and all(s.service == "get_state"
                                      for s in plan.steps):
        return True
    return (music_retry and len(plan.steps) == 1
            and (plan.steps[0].domain, plan.steps[0].service)
            == ("music_assistant", "play_media"))
```

- [ ] **Step 4: Enforce it in `_execute`**

`ACTION_AUTHORITY` is read at call time, as a module global, so tests can monkeypatch it:

```python
async def _execute(plan, ha, ollama, ma, spotify_search, entities,
                   outcome: _Outcome, music_retry: bool = False) -> str:
    outcome.record(plan)
    if not _authorised(plan, ACTION_AUTHORITY, music_retry):
        outcome.blocked = True
        log.warning("AUTHORITY | planner action blocked: %s", outcome.services)
        return BLOCKED_REPLY
    return await execute(plan, ha, ollama, ma=ma, spotify_search=spotify_search,
                         entity_names={e["entity_id"]: e["name"] for e in entities})
```

- [ ] **Step 5: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_authority.py tests/test_outcome.py -q`
Expected: all passing.

If `test_strict_mode_does_not_execute_a_planner_action` fails because the planner's `_validate_steps` dropped the step (so the reply is "didn't understand" instead of the blocked reply), check that `OFFICE` is in `ha.get_entities` and that the planner received it as a candidate. Do not loosen the assertion.

- [ ] **Step 6: Document the switch**

Append to `config.env.example`:

```
# Who may trigger device actions. gate_then_planner (default): the planner
# acts when the gate defers. gate: the planner may only ignore, read state,
# or correct a music title; anything else is refused with a spoken reply.
# Any other value stops the service at startup.
ACTION_AUTHORITY=gate_then_planner
```

Add one row to the README threshold table written in Task 8 Step 4. If Task 8 has not run yet, add it under a `## Configuration` heading and Task 8 will place its table beside it:

```markdown
| `ACTION_AUTHORITY` | `gate_then_planner` | `gate` forbids the planner from actuating; see `docs/superpowers/specs/2026-10-13-action-authority-design.md` |
```

Check the container actually receives it:

Run: `grep -n "env_file\|config.env" docker-compose.yml`
Expected: the service loads `config.env`. If it does not, stop and report rather than adding a compose `environment:` entry.

- [ ] **Step 7: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_latency.py`
Expected: all passing.

- [ ] **Step 8: Commit**

```bash
git add pipeline/runner.py tests/test_authority.py config.env.example README.md
git commit -m "feat(runner): ACTION_AUTHORITY can forbid the planner from actuating"
```

---

### Task 8 (from the 2026-09-20 plan)

Execute **Task 8** of `docs/superpowers/plans/2026-09-20-openjev-architecture.md` exactly as written, including Step 6's deploy and live validation with the device-state snapshot and restore.

Add one check to its Step 6, after the curl loop:

Run: `docker logs ha-voice-pipeline --since 5m | grep '^.*OUTCOME ' | sed 's/.*OUTCOME //' | python3 -m json.tool --json-lines`
Expected: one JSON object per transcript sent. The kitchen and office commands show `"source": "gate"`, `"defer": null`.

Record the deploy date in the commit message body. The two-week measurement window starts then.

---

### Task 13: Validate strict mode live, then return to default

**Files:**
- Modify (temporarily, reverted in this task): `config.env`

**Interfaces:**
- Consumes: the deployed service from Task 8.
- Produces: nothing; a live finding recorded in the commit message.

- [ ] **Step 1: Snapshot device states**

```bash
set -a; . /home/vertiq/ha-voice-pipeline/config.env; set +a
for E in light.office_2_gang_left switch.kitchen_2_gang_right switch.living_room_3_gang_1_center; do
  curl -s -H "Authorization: Bearer $HA_TOKEN" "$HA_URL/api/states/$E" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["entity_id"],d["state"])'
done | tee /tmp/strict-snapshot.txt
```

- [ ] **Step 2: Switch to strict mode and recreate**

```bash
cd /home/vertiq/ha-voice-pipeline
sed -i 's/^ACTION_AUTHORITY=.*/ACTION_AUTHORITY=gate/' config.env
grep -q '^ACTION_AUTHORITY=' config.env || echo 'ACTION_AUTHORITY=gate' >> config.env
docker compose up -d --force-recreate && sleep 12
```

- [ ] **Step 3: Send three utterances**

```bash
for T in "turn off the office light" "lights off and play jazz" "hello"; do
  echo "=== $T"
  curl -s -m 120 http://127.0.0.1:18795/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$T\"}]}"; echo
done
docker logs ha-voice-pipeline --since 3m | grep -E "OUTCOME|AUTHORITY"
```

Expected:
- `turn off the office light`: executes (office light goes off), `"source":"gate"`, `"blocked":false`.
- `lights off and play jazz`: if the gate defers, the reply contains `Sorry, I couldn't tell what to do.`, `"blocked":true`, and no device changed. If the gate answers it itself, report that as a finding (the gate took a two-clause command), not a failure of this task.
- `hello`: empty reply, `"intent":"ignore"`, `"blocked":false`.

- [ ] **Step 4: Return to the default and restore devices**

```bash
sed -i 's/^ACTION_AUTHORITY=.*/ACTION_AUTHORITY=gate_then_planner/' config.env
docker compose up -d --force-recreate && sleep 12
docker logs ha-voice-pipeline --since 1m | grep -c "ValueError"   # expect 0
```

Then restore every entity in `/tmp/strict-snapshot.txt` whose state changed, using `light.turn_on` / `switch.turn_on` as appropriate, and re-read them to confirm.

- [ ] **Step 5: Record the result**

`config.env` is not committed. Record the three observed `OUTCOME` lines in an empty commit so the finding lives in history:

```bash
git commit --allow-empty -m "test(live): strict authority validated on the deployed service

<paste the three OUTCOME lines and the observed replies>"
```

---

### Task 10 (from the 2026-09-20 plan)

Execute **Task 10** of `docs/superpowers/plans/2026-09-20-openjev-architecture.md` exactly as written. Then redeploy (`docker compose up -d --build`) and re-run Task 8 Step 6's curl loop: the office command's `OUTCOME` line must be unchanged, and its gate log should show no `entity` decision.

---

### Task 9 (from the 2026-09-20 plan)

Execute **Task 9** of `docs/superpowers/plans/2026-09-20-openjev-architecture.md` exactly as written.

---

## After the plan: the decision

Not a task; it is two weeks out and belongs to the operator. Once real use has accumulated (counts, not just a date; see the spec's decision table):

```bash
docker logs ha-voice-pipeline 2>&1 | grep -o 'OUTCOME .*' | cut -d' ' -f2- \
  | jq -s 'group_by([.source,.intent,.defer]) | map({k: .[0] | [.source,.intent,.defer], n: length}) | sort_by(-.n)'
```

Container logs do not survive a recreate. If the window spans a redeploy, save `docker logs ha-voice-pipeline 2>&1 | grep OUTCOME` to a file **before** each recreate.

## Done when

- Everything in the 2026-09-20 plan's "Done when" list holds.
- `tests/test_decisions_live.py` passes against the live 4B, or its failures are reported and decided.
- Every request logs exactly one `OUTCOME` line, including requests that raise.
- `ACTION_AUTHORITY=gate` was validated live (Task 13), and production is back on `gate_then_planner`.
- The full suite passes.
