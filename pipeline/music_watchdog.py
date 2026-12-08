"""Watch the one capability that can die silently.

When an MA provider unloads, music_assistant/search still answers HTTP 200 with
every result list empty, so /health/deep stays green while playback is dead
house-wide. That is how the Spotify outage ran unnoticed for five days.

This probes the capability rather than any one failure mode, so upgrade drift,
revoked credentials and a provider unload are all caught the same way.
"""
import asyncio, logging, os, time

log = logging.getLogger("pipeline")

PROBE_QUERY   = os.getenv("MUSIC_PROBE_QUERY", "the beatles")
PROBE_EVERY_S = float(os.getenv("MUSIC_PROBE_INTERVAL_S", "1800"))
# Set to a notify platform (e.g. notify.mobile_app_iphone_17) to push the outage.
ALERT_TO      = os.getenv("MUSIC_ALERT_TO", "")
ALERT_EVERY_S = float(os.getenv("MUSIC_ALERT_COOLDOWN_S", "21600"))

# Read by /status. None until the first probe lands.
health: dict = {"healthy": None, "checked_at": None}


async def probe(ma) -> bool:
    """True when MA search can still return music."""
    try:
        return bool(await ma.search(PROBE_QUERY, limit=1))
    except Exception as exc:
        log.warning("MUSIC | probe error: %s", exc)
        return False


async def cycle(ma, ha, state: dict) -> None:
    """One probe. Alerts on the outage transition only, then at most once per
    cooldown — polling every 30 minutes must not become a notification every
    30 minutes for as long as the outage lasts."""
    ok = await probe(ma)
    previous = state.get("healthy")
    state["healthy"] = ok
    state["checked_at"] = time.time()
    health["healthy"] = ok
    health["checked_at"] = state["checked_at"]

    if ok is previous:
        return
    if ok:
        log.info("MUSIC | search healthy")
        return

    now = time.monotonic()
    last = state.get("last_alert")
    # monotonic() counts seconds since boot, which is routinely less than the
    # cooldown, so a 0.0 default swallowed the first alert of any container
    # started within the window. last_alert is only set once one goes out, so
    # its absence means never alerted and must always be allowed through.
    if last is not None and now - last < ALERT_EVERY_S:
        return
    state["last_alert"] = now
    log.error("MUSIC | search returned nothing — the music provider is dead")
    if not ALERT_TO:
        return
    domain, _, service = ALERT_TO.partition(".")
    try:
        await ha.call_service(domain, service, message=(
            "Music search is returning nothing — playback is down. "
            "Re-run setup for the provider in Music Assistant."))
    except Exception as exc:
        log.warning("MUSIC | alert failed: %s", exc)


async def watchdog(ma, ha) -> None:
    state: dict = {}
    while True:
        await asyncio.sleep(PROBE_EVERY_S)
        await cycle(ma, ha, state)