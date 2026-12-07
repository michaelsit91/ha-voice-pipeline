# Audit Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the 15 audit findings that are real, testable, and do not depend on outcome data that does not yet exist.

**Architecture:** One branch, many small commits. No fix changes what the gate or planner decides; each corrects a command that already reached the right decision. Every behavioural change lands with a test that fails before the fix and passes after.

**Tech Stack:** Python 3.12, FastAPI, httpx, rapidfuzz, pytest + pytest-asyncio.

**Spec:** `docs/superpowers/specs/2026-12-07-audit-remediation-design.md`

## Global Constraints

- Thinking stays `False` on every path. Never add a model call to a hot path.
- The executor's `_ALLOWED_SERVICES` / `_ALLOWED_SERVICE_DATA` are the security boundary. No fix widens them.
- An empty response string is a pass, not a failure (`tests/test_spoken_ux.py`).
- Do not remove an environment variable the code reads.
- Do not turn a silent degrade into a crash. Degrade honestly, with a spoken reply.
- Match the existing style: `log.info("TAG | …")`, module-level `_CONSTANTS`, no new dependencies.
- Run tests with `.venv/bin/python -m pytest … -p no:cacheprovider`. The three server-importing test files (`test_server_contract.py`, `test_music_server.py`, `test_error_path_ux.py`) cannot be collected in this environment — `pydantic_core` is built for a different Python. Exclude them, do not try to fix them.

## Review Focus

The five ways this change could bite someone using the house, most likely first:

1. **A music request that used to "work" now says it couldn't find it.** The floor at 60 is measured on an English catalog; a misheard CJK title may now miss. Pinned by `TestMatchFloor` in Task 3.
2. **"Turn on the TV" now names four devices instead of silently picking one.** Same-domain entities are kept. Pinned by `test_same_domain_names_are_distinct` in Task 7, and by the roster-size check in that task.
3. **A music command with no satellite now fails instead of playing somewhere.** `resolve_player` returns `None`. Pinned by `test_resolve_player_unknown_slug_returns_none` in Task 4 — the honest failure is the point.
4. **A volume command the model answered with a percent now works instead of failing.** Pinned by `test_volume_level_above_one_is_read_as_a_percent` in Task 5.
5. **A hesitation now skips the OUTCOME line, skewing the data the parked features wait on.** Pinned by `test_hesitation_still_records_an_outcome` in Task 8.

---

### Task 1: Remove the credential exposures

**Files:**
- Modify: `.gitignore:1`
- Delete: `scripts/configure_ma_spotify_connect.py`

**Interfaces:**
- Consumes: nothing.
- Produces: nothing later tasks depend on.

- [ ] **Step 1: Widen the ignore pattern**

Change `.gitignore` line 1 from `config.env` to `config.env*`.

- [ ] **Step 2: Verify the backup is now ignored**

Run: `git check-ignore -v config.env.bak-pre-primary && git status --short`
Expected: the file is reported as ignored, and `git status --short` no longer lists it. Also confirm `git add -An` stages nothing.

- [ ] **Step 3: Delete the Music Assistant admin script**

Delete `scripts/configure_ma_spotify_connect.py`. It forges an MA admin JWT from a plaintext `JWT_SECRET`, is untracked (`scripts/` is ignored), and no longer imports correctly — its Spotify Connect feature was removed.

- [ ] **Step 4: Commit**

```bash
git add .gitignore
git commit -m "fix(security): ignore config.env backups, drop the MA admin script"
```

---

### Task 2: Stop translating English into English

**Files:**
- Modify: `pipeline/agents/executor.py:365-369` (`_translate_reply`)
- Test: `tests/test_spoken_ux.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `_translate_reply(reply: str, language: str, llm: LLMClient) -> str` — unchanged signature, but `language="en"` now returns `reply` untouched and makes no LLM call.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_spoken_ux.py`:

```python
@pytest.mark.asyncio
async def test_english_reply_is_not_sent_to_the_llm():
    """ok_response is ALWAYS English (planner prompt), so an English reply
    needs no translation call."""
    llm = MagicMock()
    llm.chat = AsyncMock(side_effect=AssertionError("must not be called"))
    assert await _translate_reply("The kitchen light is off.", "en", llm) == \
           "The kitchen light is off."
    llm.chat.assert_not_awaited()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_spoken_ux.py::test_english_reply_is_not_sent_to_the_llm -p no:cacheprovider`
Expected: FAIL — the LLM call happens.

- [ ] **Step 3: Add the guard**

In `_translate_reply`, extend the existing early-return to cover English:

```python
    if not reply or target == "en" or target not in _TTS_LANGUAGES:
        return reply
```

One line of the existing condition. Add a comment naming why: the planner's `ok_response` is always English, so `en → en` is a wasted call on the slowest path in the pipeline.

- [ ] **Step 4: Run the test and the file to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_spoken_ux.py -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/agents/executor.py tests/test_spoken_ux.py
git commit -m "perf(executor): skip the English-to-English translation call"
```

---

### Task 3: Require a confident music match

**Files:**
- Modify: `pipeline/agents/executor.py:259-288` (`_resolve_media`), add `_MIN_MATCH_SCORE` near `_SEARCH_LIMIT`'s neighbours in the executor's constants
- Test: `tests/test_spotify_playback.py`

**Interfaces:**
- Consumes: `rank_results(query, artist_hint, items) -> list[dict]` — unchanged, still returns every item with a `score`.
- Produces: `_MIN_MATCH_SCORE: float = 60.0` in `pipeline/agents/executor.py`. `_resolve_media` returns `None` when the best fuzzy score is below it, instead of falling through to the raw MA search.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_spotify_playback.py`:

```python
class TestMatchFloor:
    """Measured separation on this catalog: real matches score 73.3-88.9,
    nonsense scores 30.8-38.9. 60 sits in the gap."""

    def test_a_nonsense_query_is_a_miss_not_a_song(self):
        ma = MagicMock()
        ma.search = AsyncMock(return_value=[{"uri": "spotify://x", "name": "Wrong",
                                            "artist": "Someone"}])
        sp = MagicMock()
        sp.search = AsyncMock(return_value=[
            {"uri": "u3", "name": "Bohemian Rhapsody", "artist": "Queen", "score": 27.8}])
        out = asyncio.run(_resolve_media("blorble blurp", None, "track", ma, sp))
        assert out is None
        ma.search.assert_not_awaited()   # no raw-search fallthrough

    def test_a_real_match_still_plays(self):
        ma = MagicMock()
        sp = MagicMock()
        sp.search = AsyncMock(return_value=[
            {"uri": "u1", "name": "Blinding Lights", "artist": "The Weeknd", "score": 86.7}])
        out = asyncio.run(_resolve_media("blinding lights", None, "track", ma, sp))
        assert out["name"] == "Blinding Lights"
```

- [ ] **Step 2: Run them to verify the first fails**

Run: `.venv/bin/python -m pytest tests/test_spotify_playback.py::TestMatchFloor -p no:cacheprovider`
Expected: the nonsense test FAILS (a song is returned), the real-match test passes.

- [ ] **Step 3: Add the floor**

Add `_MIN_MATCH_SCORE = 60.0` as a module constant in `pipeline/agents/executor.py`, with a one-line comment giving the measured gap (real ≥ 73.3, nonsense ≤ 38.9) and noting it is the constant to tune first if CJK playback regresses.

In `_resolve_media`, inside the `if sp:` block, after `best = sp[0]`:

```python
        if best["score"] < _MIN_MATCH_SCORE:
            log.info("MUSIC | no confident match for %r (best %.0f)", query, best["score"])
            return None
```

The `return None` is the point: it skips the raw MA fallthrough, which is fuzzy too and would return a song anyway. A `None` here reaches the existing miss path — `MUSIC_NOT_FOUND` for a gate-sourced query (planner gets one correction chance), a spoken "couldn't find" for a planner-sourced one.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_spotify_playback.py -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/agents/executor.py tests/test_spotify_playback.py
git commit -m "fix(music): a search with no confident match is a miss, not a song"
```

---

### Task 4: Never play music in the wrong room

**Files:**
- Modify: `pipeline/music_assistant_client.py:86-107`
- Test: `tests/test_music_assistant_client.py:104-126`, `tests/test_spotify_playback.py:120-145`

**Interfaces:**
- Consumes: nothing.
- Produces: `MusicAssistantClient.resolve_player(satellite_slug: str | None) -> str | None` — returns `None` when a slug was given but is absent from the map. `resolve_player_fresh` is **deleted**.

- [ ] **Step 1: Rewrite the resolve_player tests**

In `tests/test_music_assistant_client.py`, replace `test_resolve_player_unknown_slug_falls_back_to_first` — it currently encodes the wrong-room behaviour as intended:

```python
def test_resolve_player_unknown_slug_returns_none():
    """A renamed player or an MA restart must not route music to whichever
    room happens to sort first."""
    ma = _client({"respeaker_lite": "media_player.respeaker_lite_media_player_2"})
    assert ma.resolve_player("office") is None
```

Leave `test_resolve_player_known_slug`, `test_resolve_player_none_falls_back_to_first` and `test_resolve_player_empty_map_returns_none` as they are — the no-satellite fallback is still correct.

In `tests/test_spotify_playback.py`, delete the three `resolve_player_fresh` tests (lines ~120-145), since the method is gone.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_music_assistant_client.py -p no:cacheprovider`
Expected: `test_resolve_player_unknown_slug_returns_none` FAILS.

- [ ] **Step 3: Make resolve_player strict and delete the dead method**

In `pipeline/music_assistant_client.py`:

```python
    def resolve_player(self, satellite_slug: str | None) -> str | None:
        """MA player entity_id for slug. None when the slug is unknown -- a
        renamed player or an MA restart must not play in whichever room sorts
        first. /reload re-discovers."""
        if satellite_slug is None:
            return next(iter(self._satellite_map), None)
        return self._satellite_map.get(satellite_slug)
```

Delete `resolve_player_fresh` entirely. It was written for exactly this fault and its own test says so, but production called `resolve_player` — it is referenced only by its tests.

- [ ] **Step 4: Run the affected suites**

Run: `.venv/bin/python -m pytest tests/test_music_assistant_client.py tests/test_music_control.py tests/test_music_retry.py tests/test_music_runner.py -p no:cacheprovider`
Expected: PASS. Those suites mock `resolve_player`, so the strict change does not reach them.

- [ ] **Step 5: Commit**

```bash
git add pipeline/music_assistant_client.py tests/test_music_assistant_client.py tests/test_spotify_playback.py
git commit -m "fix(music): an unknown satellite gets no player, not the wrong room"
```

---

### Task 5: Accept a volume level the model actually sends

**Files:**
- Modify: `pipeline/agents/executor.py:160-167` (`_run_step`, where `extra` is built)
- Test: `tests/test_executor_allowlist.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `_volume_level(value) -> float | None` in `pipeline/agents/executor.py`. Returns the clamped 0.0–1.0 level, or `None` when the value is not a number.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_executor_allowlist.py`:

```python
class TestVolumeLevel:
    def test_a_percent_is_read_as_a_percent(self):
        """The planner is asked for 0.0-1.0 and regularly echoes the spoken
        percent instead. HA rejects 40; 40% is 0.4."""
        assert _volume_level(40) == 0.4
        assert _volume_level("40") == 0.4

    def test_a_fraction_passes_through_clamped(self):
        assert _volume_level(0.4) == 0.4
        assert _volume_level(1.7) == 1.0
        assert _volume_level(-3) == 0.0

    def test_a_non_number_is_dropped_not_guessed(self):
        assert _volume_level("loud") is None

    @pytest.mark.asyncio
    async def test_a_bad_level_never_reaches_ha(self):
        ha = MagicMock()
        ha.call_service = AsyncMock(return_value={})
        step = {"domain": "media_player", "service": "volume_set",
                "entity_id": "media_player.spk", "volume_level": "loud"}
        result = await _run_step(step, ha)
        assert "volume_level" not in ha.call_service.await_args.kwargs
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_executor_allowlist.py::TestVolumeLevel -p no:cacheprovider`
Expected: FAIL — `_volume_level` does not exist.

- [ ] **Step 3: Implement `_volume_level` and call it**

Add to `pipeline/agents/executor.py`:

```python
def _volume_level(value) -> float | None:
    """HA's volume_set takes 0.0-1.0. A model echoing the spoken percent
    ("40") means 40%, not full volume. None means drop the parameter."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f > 1.0:
        f /= 100.0
    return round(max(0.0, min(1.0, f)), 2)
```

In `_run_step`, immediately after `extra` is built and before the `volume_up/down` branch:

```python
    if "volume_level" in extra:
        lvl = _volume_level(extra["volume_level"])
        if lvl is None:
            log.warning("EXEC | dropped unreadable volume_level %r", extra["volume_level"])
            extra.pop("volume_level")
        else:
            extra["volume_level"] = lvl
```

This sits in `_run_step`, so both the gate path and the planner path are covered. `_run_volume_step` keeps its own clamp — it computes a delta, not a spoken number.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_executor_allowlist.py -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/agents/executor.py tests/test_executor_allowlist.py
git commit -m "fix(executor): coerce a planner volume_level instead of failing the step"
```

---

### Task 6: Drop a step that names no target

**Files:**
- Modify: `pipeline/agents/planner.py:354-383` (`_validate_steps`)
- Test: `tests/test_validate_steps.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `_validate_steps(steps, entities, areas, transcript="") -> list[dict]` — unchanged signature; a step with neither `entity_id` nor `area_id` is now dropped.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_validate_steps.py`:

```python
def test_a_step_with_no_target_is_dropped():
    """A step with neither entity_id nor area_id reaches HA as an empty
    service call, which answers 400 and the user hears a total failure."""
    ents = [{"entity_id": "light.k", "name": "Kitchen Light", "state": "off"}]
    out = _validate_steps([{"domain": "light", "service": "turn_on"}], ents, [], "turn on")
    assert out == []


def test_a_music_step_without_an_entity_survives():
    """The runner injects the player after validation, so a music step is
    allowed to have no entity_id."""
    out = _validate_steps(
        [{"domain": "music_assistant", "service": "play_media", "query": "X"}],
        [], [], "play X")
    assert len(out) == 1
```

- [ ] **Step 2: Run to verify the first fails**

Run: `.venv/bin/python -m pytest tests/test_validate_steps.py -p no:cacheprovider`
Expected: the first test FAILS (the step survives), the music test passes.

- [ ] **Step 3: Add the drop**

In `_validate_steps`, place the check **after** the `music_assistant` early-continue at line 336-338 and after the entity/area validation, just before `cleaned.append(step)`:

```python
        if not step.get("entity_id") and not step.get("area_id"):
            log.warning("PLAN | dropped step — no entity_id or area_id: %s.%s",
                        step.get("domain"), step.get("service"))
            continue
```

Placement matters: music steps `continue` earlier, so they are never tested here, and the runner's `_inject_ma_player` still supplies their player.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_validate_steps.py tests/test_plan_contract.py -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/agents/planner.py tests/test_validate_steps.py
git commit -m "fix(planner): a step naming no device is dropped, not sent empty"
```

---

### Task 7: Stop silently dropping same-named devices

**Files:**
- Modify: `pipeline/ha_client.py:78-84` (`_fetch_entities`)
- Test: `tests/test_ha_cache.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `HAClient._fetch_entities() -> list[dict]` — unchanged shape; entities sharing a friendly name now collapse only when their domains differ.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_ha_cache.py`:

Call `_fetch_entities` directly with a mocked HTTP response, so the de-duplication code itself is under test rather than the cache around it:

```python
@pytest.mark.asyncio
async def test_mirror_pair_collapses_but_same_domain_names_survive():
    """Zigbee exposes one relay as switch.x and light.x under one name — that
    pair collapses. Four media_player entities all named 'TV' are distinct
    devices; dropping three makes them uncontrollable with no log line."""
    ha = HAClient("http://test", "token")
    body = [
        {"entity_id": "media_player.tv",   "state": "on",
         "attributes": {"friendly_name": "TV"}},
        {"entity_id": "media_player.tv_2", "state": "on",
         "attributes": {"friendly_name": "TV"}},
        {"entity_id": "media_player.tv_3", "state": "on",
         "attributes": {"friendly_name": "TV"}},
        {"entity_id": "switch.office_2_gang_right", "state": "off",
         "attributes": {"friendly_name": "Office Ceiling Fan"}},
        {"entity_id": "fan.office_2_gang_right", "state": "off",
         "attributes": {"friendly_name": "Office Ceiling Fan"}},
    ]
    r = MagicMock()
    r.json.return_value = body
    r.raise_for_status.return_value = None
    ha._get_client = MagicMock(return_value=r)

    out = await ha._fetch_entities()
    ids = {e["entity_id"] for e in out}
    assert {"media_player.tv", "media_player.tv_2", "media_player.tv_3"} <= ids
    assert sum(1 for e in out if e["name"] == "Office Ceiling Fan") == 1
```

`HAClient` and `MagicMock` are already imported by `tests/test_ha_cache.py`; add `HAClient` to the import if it is not there.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ha_cache.py -p no:cacheprovider`
Expected: FAIL — the TVs collapse to one.

- [ ] **Step 3: Collapse across domains only**

Replace the `by_name` block in `_fetch_entities`:

```python
        by_name: dict[str, list[dict]] = {}
        for e in raw:
            by_name.setdefault(e["name"], []).append(e)
        # Zigbee2MQTT exposes one physical relay twice -- switch.x and light.x
        # under one friendly name -- so a name spanning two domains collapses to
        # the richer entity. A name inside ONE domain is distinct devices
        # (four media_player entities are all named "TV"), and dropping them
        # makes them uncontrollable by voice with no log line.
        out: list[dict] = []
        for group in by_name.values():
            domains = {e["entity_id"].split(".")[0] for e in group}
            winners = group if len(domains) == 1 else [
                max(group, key=lambda e: e["_attr_count"])]
            out.extend(winners)
        return [{"entity_id": e["entity_id"], "name": e["name"], "state": e["state"]}
                for e in out]
```

- [ ] **Step 4: Run the tests and the cache suite**

Run: `.venv/bin/python -m pytest tests/test_ha_cache.py tests/test_router.py tests/test_vocabulary.py -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/ha_client.py tests/test_ha_cache.py
git commit -m "fix(ha): only collapse Zigbee mirrors, keep same-named devices"
```

---

### Task 8: Short-circuit hesitation before any network call

**Files:**
- Modify: `pipeline/runner.py:124-137` (`_run`)
- Test: `tests/test_router.py` or a new `tests/test_hesitation.py`

**Interfaces:**
- Consumes: `pipeline.decide.slots.is_hesitation(transcript) -> bool` (already exists, already used by `router.py:54`).
- Produces: `_run(...)` — unchanged signature; returns `""` for a hesitation without calling `ha.get_entities` / `ha.get_areas`.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.asyncio
async def test_hesitation_makes_no_ha_call():
    """The README promises zero network calls. The roster fetch ran first."""
    ha = MagicMock()
    ha.get_entities = AsyncMock()
    ha.get_areas = AsyncMock()
    outcome = _Outcome()
    out = await _run("um, never mind", ha, MagicMock(), None, None, None, None, outcome)
    assert out == ""
    ha.get_entities.assert_not_awaited()
    ha.get_areas.assert_not_awaited()


@pytest.mark.asyncio
async def test_hesitation_still_records_an_outcome():
    """The parked features wait on OUTCOME lines. Skipping the line would
    skew the data they are meant to read."""
    outcome = _Outcome()
    await _run("never mind", MagicMock(), MagicMock(), None, None, None, None, outcome)
    assert outcome.intent == "hesitation"
    assert outcome.source == "hesitation"
```

- [ ] **Step 2: Run to verify they fail**

Run: the test file with `-p no:cacheprovider`
Expected: both FAIL — the roster fetch is awaited.

- [ ] **Step 3: Move the check to the top of `_run`**

Insert as the first statements of `_run`, before the `asyncio.gather`:

```python
    if slots.is_hesitation(transcript):
        # Before the roster fetch: the README promises zero network calls, and
        # the fetch ran first. Record the outcome anyway -- the parked features
        # wait on these lines.
        outcome.record(Plan(intent="hesitation", source="hesitation"))
        log.info("IGNORE | hesitation: %r", transcript)
        return ""
```

`router.py:54` keeps its own check — it is still correct for direct `route()` callers and its tests. Do not remove it.

- [ ] **Step 4: Run the tests**

Run: the test file plus `tests/test_router.py tests/test_slots.py -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/runner.py tests/
git commit -m "perf(runner): hesitation short-circuits before the roster fetch"
```

---

### Task 9: Ops hygiene — log noise, status, startup requirement, dead code

**Files:**
- Modify: `Dockerfile:7`, `pipeline/server.py:78-79`, `pipeline/server.py:175`, `pipeline/agents/planner.py:515`, `config.env.example`
- Test: no new test for the Dockerfile; `config.env.example` is verified by the script in Step 4.

**Interfaces:**
- Consumes: nothing.
- Produces: `/status` returns `spotify_search_enabled` reflecting whether Music Assistant is configured (`bool(_ma._config_entry_id)`) instead of a constant `true`.

- [ ] **Step 1: Silence the access log**

Append `--no-access-log` to the uvicorn command in `Dockerfile:7`. The app's own `IN` / `OUT` / `OUTCOME` lines are not access logs, so every line that matters survives. Of 4,611 retained lines, 4,605 were health-check probes.

- [ ] **Step 2: Require the effective LLM URL**

In `_lifespan`, replace the `LLM_URL` requirement with a check on `_EFFECTIVE_LLM_URL`, and name both variables in the message:

```python
    if not _EFFECTIVE_LLM_URL:
        raise RuntimeError("LLM_URL (or VRAM_MANAGER_URL) is required")
```

`_resolve_llm_url` ignores `LLM_URL` entirely when `VRAM_MANAGER_URL` is set, so requiring `LLM_URL` demands a variable nothing reads.

- [ ] **Step 3: Make `/status` report something real**

`_spotify_search` is constructed unconditionally at `server.py:60`, so `spotify_search_enabled` is always `true`. Change it to `bool(_ma._config_entry_id)` — fuzzy music search rides on Music Assistant, so that is what actually decides whether it works.

- [ ] **Step 4: Remove the dead code and fix the example config**

- Delete the unreachable `return result` at `pipeline/agents/planner.py:515`. Both loop iterations return inside the loop: attempt 0 returns when it has steps, is `ignore`, or… and attempt 1 always returns because `attempt == 1`.
- In `config.env.example`, delete the variables no code reads: `MA_DATA_PATH`, `MA_SETTINGS_JSON`, `LIBRESPOT_DEVICE_NAME`, `FAST_PATH_ENABLED`, `FAST_PATH_MIN_SCORE`, `FAST_PATH_MARGIN`. The fast path was deleted; its thresholds now live in `vocabulary.py`.
- Add the variables the code reads but the example omits, with the README's one-line explanations: `JEV_LLM_URL`, `JEV_MODEL`, `JEV_BG_THRESHOLD` (80), `JEV_CMD_THRESHOLD` (70), `JEV_ENT_THRESHOLD` (80), `JEV_AREA_THRESHOLD` (70), `JEV_AREA_NAME_MIN` (80), `JEV_RULE_CMD_THRESHOLD`, `VRAM_MANAGER_TOKEN`, `LLM_NUM_CTX` (8192), `LLM_NUM_PREDICT` (1024), `LLM_CONSUMER`. Note in `LLM_NUM_CTX` that it must match wyoming-voice's `LLM_NUM_CTX`, because the LLM keeps one runner per model name and reloads when the context size changes.

Verify with:

```bash
for v in $(grep -rhoE 'os\.(getenv|environ\.get|environ)\(\s*"[A-Z_0-9]+"' pipeline/ custom_components/ | grep -oE '"[A-Z_0-9]+"' | tr -d '"' | sort -u); do
  grep -q "^$v" config.env.example || echo "UNDOCUMENTED: $v"; done
```

Expected: no output.

- [ ] **Step 5: Commit**

```bash
git add Dockerfile pipeline/server.py pipeline/agents/planner.py config.env.example
git commit -m "chore(ops): readable logs, honest /status, documented env vars"
```

---

### Task 10: Remove the tests that cannot fail

**Files:**
- Modify: `tests/test_planner_adaptive.py:26,37`

**Interfaces:**
- Consumes: nothing.
- Produces: nothing.

- [ ] **Step 1: Delete the vacuous assertions**

Remove both `assert all(c.kwargs.get("think") in (False, None) for c in llm.chat.await_args_list)` lines. `LLMClient.chat` has no `think` parameter — thinking is set inside the request body — so `kwargs.get("think")` is always `None` and the assertion passes whatever the real value is. The invariant is genuinely pinned one level down, in `tests/test_llm_client.py`, which asserts `sent["json"]["think"] is False`. Leave that test alone.

- [ ] **Step 2: Run the suite**

Run: `.venv/bin/python -m pytest tests/test_planner_adaptive.py -p no:cacheprovider`
Expected: PASS, and the tests now assert only what they can see.

- [ ] **Step 3: Run the whole offline suite**

Run: `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_error_path_ux.py --ignore=tests/test_music_server.py --ignore=tests/test_server_contract.py -p no:cacheprovider`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_planner_adaptive.py
git commit -m "test: drop assertions that cannot fail"
```

---

## Deviations from the plan, as implemented

- **Task 6 broke two benchmark cases.** `_validate_steps` now drops a step with no
  target, so `tests/test_planner_accuracy.py`'s ambiguous cases ("turn on the
  light", "make it dark") returned 0 steps and failed their `≥1 step` check. That
  check was passing on a plan that could not execute: the model emits
  `{"domain":"light","service":"turn_on"}` for both, which 400'd at HA (verified
  against the live instance) and spoke `FAIL_REPLY`. The checks now assert the
  property that matters for ambiguous input — the plan actuates nothing
  untargeted — so 0 steps is a pass and a surviving step must name a known target.
- **Task 4 gained an edge case.** `satellite` arrives from a query param, so
  `?satellite=` is `""`, not `None`. `resolve_player` treats empty as
  "unspecified" and keeps the first-player fallback; only a *named* unknown slug
  gets no player. Pinned by `test_resolve_player_empty_slug_is_not_a_satellite`.
- **Task 9 also fixed two stale docs.** `README.md` named `_HESITATION_PATTERNS`
  in `pipeline/agents/planner.py` (they live in `pipeline/decide/slots.py`),
  described a fast path that no longer exists in the code, and `const.py` sized
  `DEFAULT_TIMEOUT` around the deleted thinking retry.
- **Task 8's test went into `tests/test_outcome.py`**, not a new file — that file
  already owns the OUTCOME-line contract and had a `_Scripted` gate helper.
- **Task 9's rationale for `spotify_search_enabled` was wrong.** The plan claimed
  MA configuration "is what actually decides whether it works". Post-deploy
  probing disproves it: the config entry is loaded, but MA's Spotify provider
  failed to load with `Spotify playback authorization required`, so
  `music_assistant/search` returns 200 with every result list empty and every
  query misses. The flag reports *configuration*, not *capability*. Making it
  report capability needs a provider probe on `/status`, which is a new feature;
  nothing outside the endpoint and a type-only test reads the key, so it was left
  alone. Restore the Spotify auth in MA before trusting either the flag or
  finding 4's `_MIN_MATCH_SCORE = 60.0` against live data — with zero candidates
  returned, the floor is untested in production.

### Verification note: which tests are offline

`tests/conftest.py` hands session-scoped **live** `ha` / `llm` fixtures to any test
that asks for them. Four files do, and they drive real lights and a real model:
`test_agents.py`, `test_pipeline.py`, `test_pipeline_advanced.py`,
`test_planner_accuracy.py`. They flake independently of this change — the bedroom
case fails 1 run in 5 on `master`'s roster too, and `test_pipeline.py` fails when a
living-room light does not settle. The offline set is the other 37 files, minus the
three that cannot be collected here (`pydantic_core` built for a different Python)
and `test_latency.py` / `test_decisions_live.py` / `test_piper_tts.py`, which need
live services:

```bash
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider \
  --ignore=tests/test_agents.py --ignore=tests/test_pipeline.py \
  --ignore=tests/test_pipeline_advanced.py --ignore=tests/test_planner_accuracy.py \
  --ignore=tests/test_decisions_live.py --ignore=tests/test_latency.py \
  --ignore=tests/test_piper_tts.py --ignore=tests/test_server_contract.py \
  --ignore=tests/test_music_server.py --ignore=tests/test_error_path_ux.py
```

347 passed, stable over three runs.

## After the plan

Findings 10 (thinking effort), 11 (ambiguity) and house learning stay parked. Task 9 Step 1 is what unblocks them: with the access log off, `OUTCOME` lines become greppable, and a week of real usage answers whether `low_entity` defers dominate and whether mishearings repeat. Re-read `docs/superpowers/specs/2026-10-13-action-authority-design.md:36-38` when that data exists.