"""Config flow: collect the pipeline URL and verify it before creating the entry."""

from __future__ import annotations

from typing import Any

import aiohttp
import voluptuous as vol
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult
from homeassistant.const import CONF_API_KEY, CONF_URL
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import CONF_TIMEOUT, DEFAULT_TIMEOUT, DOMAIN

STEP_USER_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_URL, default="http://homeassistant.local:18795"): str,
        vol.Optional(CONF_API_KEY, default=""): str,
        vol.Optional(CONF_TIMEOUT, default=DEFAULT_TIMEOUT): vol.Coerce(int),
    }
)


class VoicePipelineConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for HA Voice Pipeline."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}

        if user_input is not None:
            url = user_input[CONF_URL].rstrip("/")
            self._async_abort_entries_match({CONF_URL: url})
            # /health/deep, not /health: a body-only verdict let a 20-day
            # dependency outage report healthy, so the deep probe is the one
            # that 503s when Home Assistant or the model is unreachable.
            try:
                async with async_get_clientsession(self.hass).get(
                    f"{url}/health/deep",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as result:
                    if result.status == 503:
                        errors["base"] = "degraded"
                    else:
                        result.raise_for_status()
            except (aiohttp.ClientError, TimeoutError):
                errors["base"] = "cannot_connect"

            if not errors:
                return self.async_create_entry(
                    title="Voice Pipeline", data={**user_input, CONF_URL: url}
                )

        return self.async_show_form(
            step_id="user", data_schema=STEP_USER_SCHEMA, errors=errors
        )
