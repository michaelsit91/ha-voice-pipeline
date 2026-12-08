"""The music watchdog: a dead provider must be noticed once, not silently."""
import pytest

from pipeline import music_watchdog as mw


class _MA:
    def __init__(self, result):
        self._result = result
        self.calls = []

    async def search(self, name, media_type="track", artist=None, limit=3):
        self.calls.append(name)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _HA:
    def __init__(self):
        self.sent = []

    async def call_service(self, domain, service, entity_id=None, **kwargs):
        self.sent.append((domain, service, kwargs.get("message")))


async def test_probe_reads_capability_not_status():
    """Empty results are the failure signal: MA answers 200 with nothing in them."""
    assert await mw.probe(_MA([])) is False
    assert await mw.probe(_MA([{"uri": "spotify:track:1"}])) is True


async def test_probe_swallows_a_transport_error():
    """A dead HA must read as broken music, not crash the watchdog."""
    assert await mw.probe(_MA(RuntimeError("down"))) is False


async def test_alerts_once_on_the_transition_and_stays_quiet(monkeypatch):
    monkeypatch.setattr(mw, "ALERT_TO", "notify.mobile_app_iphone_17")
    monkeypatch.setattr(mw, "ALERT_EVERY_S", 0.0)
    ha = _HA()
    state: dict = {}

    await mw.cycle(_MA([]), ha, state)                 # healthy None -> broken
    assert len(ha.sent) == 1
    assert ha.sent[0][:2] == ("notify", "mobile_app_iphone_17")

    await mw.cycle(_MA([]), ha, state)                 # still broken
    assert len(ha.sent) == 1, "a repeat outage must not re-alert"

    await mw.cycle(_MA([{"uri": "spotify:track:1"}]), ha, state)
    assert len(ha.sent) == 1, "recovery must not alert"


async def test_cooldown_suppresses_a_second_alert(monkeypatch):
    monkeypatch.setattr(mw, "ALERT_TO", "notify.mobile_app_iphone_17")
    monkeypatch.setattr(mw, "ALERT_EVERY_S", 3600.0)
    ha = _HA()
    state: dict = {}

    await mw.cycle(_MA([]), ha, state)
    state["healthy"] = True                            # force a fresh transition
    await mw.cycle(_MA([]), ha, state)
    assert len(ha.sent) == 1, "inside the cooldown the alert is held back"


async def test_first_alert_is_not_swallowed_by_the_cooldown(monkeypatch):
    """A container started inside the cooldown window must still alert.

    monotonic() counts seconds since boot, so comparing it against a 0.0
    default measured boot uptime instead of time-since-last-alert and held
    back the very first outage. Pinned here because the other cooldown tests
    only pass by luck of how long the host has been up.
    """
    monkeypatch.setattr(mw, "ALERT_TO", "notify.mobile_app_iphone_17")
    monkeypatch.setattr(mw, "ALERT_EVERY_S", 21600.0)
    monkeypatch.setattr(mw.time, "monotonic", lambda: 5.0)   # booted 5 s ago
    ha = _HA()

    await mw.cycle(_MA([]), ha, {})
    assert len(ha.sent) == 1, "a fresh outage must alert even inside the cooldown"


async def test_no_alert_target_means_log_only(monkeypatch):
    monkeypatch.setattr(mw, "ALERT_TO", "")
    ha = _HA()
    await mw.cycle(_MA([]), ha, {})
    assert ha.sent == []


async def test_watchdog_sleeps_before_probing(monkeypatch):
    """Probing at startup would race MA's own start-up."""
    slept = []
    monkeypatch.setattr(mw, "PROBE_EVERY_S", 0.0)

    async def _sleep(seconds):
        slept.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(mw.asyncio, "sleep", _sleep)
    with pytest.raises(KeyboardInterrupt):
        await mw.watchdog(_MA([]), _HA())
    assert slept == [0.0]