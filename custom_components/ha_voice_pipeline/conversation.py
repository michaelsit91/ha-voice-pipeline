"""Conversation entity that forwards a transcript to the pipeline service."""

from __future__ import annotations

import logging
import re
from typing import Literal

import aiohttp
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, CONF_URL, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er, intent
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import CONF_TIMEOUT, DEFAULT_TIMEOUT

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    async_add_entities([VoicePipelineAgent(hass, entry)])


def _satellite_slug(entity_id: str) -> str:
    """assist_satellite.respeaker_lite_assist_satellite → respeaker_lite

    Mirrors pipeline/music_assistant_client.py:_satellite_slug. The pipeline
    keys its satellite→Music Assistant player map on this slug, and falls back
    to the first player it discovered when the slug is absent -- so sending
    nothing means every "play ..." lands on one arbitrary speaker regardless of
    which satellite heard it.
    """
    s = re.sub(r"^assist_satellite\.", "", entity_id)
    return re.sub(r"_assist_satellite$", "", s)


class VoicePipelineAgent(conversation.ConversationEntity):
    """Sends the transcript to the pipeline and speaks whatever comes back."""

    # No has_entity_name: this agent owns no device to inherit a name from, and
    # leaving the name unset registered it as conversation.ha_voice_pipeline_<id>
    # with no friendly name at all.
    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self._attr_name = entry.title
        self._attr_unique_id = entry.entry_id

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """The pipeline delegates language handling to the model, which answers
        in English whatever it was asked in, so no list is declared. Implemented
        as a property because the base class makes it abstract -- setting
        _attr_supported_languages alone leaves the class uninstantiable.
        """
        return MATCH_ALL

    @property
    def _base_url(self) -> str:
        return self.entry.data[CONF_URL].rstrip("/")

    def _resolve_satellite(self, satellite_id: str | None) -> str | None:
        """The pipeline wants a slug. `satellite_id` is documented only as a
        unique identifier, and has been an entity_id in some releases and a
        registry id in others, so accept either rather than guess."""
        if not satellite_id:
            return None
        if "." in satellite_id:
            return _satellite_slug(satellite_id)
        entry = er.async_get(self.hass).async_get(satellite_id)
        return _satellite_slug(entry.entity_id) if entry else None

    async def async_process(
        self, user_input: conversation.ConversationInput
    ) -> conversation.ConversationResult:
        response = intent.IntentResponse(language=user_input.language)

        params = {}
        satellite = self._resolve_satellite(user_input.satellite_id)
        if satellite:
            params["satellite"] = satellite

        headers = {"Content-Type": "application/json"}
        if api_key := self.entry.data.get(CONF_API_KEY):
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            async with async_get_clientsession(self.hass).post(
                f"{self._base_url}/v1/chat/completions",
                params=params,
                headers=headers,
                json={"messages": [{"role": "user", "content": user_input.text}]},
                timeout=aiohttp.ClientTimeout(
                    total=self.entry.data.get(CONF_TIMEOUT, DEFAULT_TIMEOUT)
                ),
            ) as result:
                result.raise_for_status()
                payload = await result.json()
            speech = payload["choices"][0]["message"]["content"] or ""
        except (aiohttp.ClientError, TimeoutError) as err:
            _LOGGER.error("Voice pipeline unreachable: %s", err)
            response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                "Sorry, the voice pipeline is not responding.",
            )
            return conversation.ConversationResult(
                response=response, conversation_id=user_input.conversation_id
            )
        except (KeyError, IndexError, ValueError) as err:
            _LOGGER.error("Voice pipeline returned an unusable response: %s", err)
            response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                "Sorry, something went wrong.",
            )
            return conversation.ConversationResult(
                response=response, conversation_id=user_input.conversation_id
            )

        # An empty string is the pipeline's silent acknowledgement: the satellite
        # plays its own success chime, so speaking "OK" over it is slower and
        # redundant. Setting empty speech is what keeps the chime-only path.
        response.async_set_speech(speech)
        return conversation.ConversationResult(
            response=response, conversation_id=user_input.conversation_id
        )
