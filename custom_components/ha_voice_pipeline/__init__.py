"""HA Voice Pipeline: a conversation agent backed by the local pipeline service.

Deliberately not built on the OpenAI SDK. The pipeline exposes an
OpenAI-shaped endpoint, but this agent uses exactly one field of it -- the
assistant message text -- and needs no tool calling, streaming or prompt
templating. Depending on the SDK for that is what broke voice for 20 days when
extended_openai_conversation's `openai~=2.21.0` pin collided with core's 2.45.
"""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

PLATFORMS = [Platform.CONVERSATION]


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def _async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)
