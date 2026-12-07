"""Constants for the HA Voice Pipeline conversation agent."""

DOMAIN = "ha_voice_pipeline"

CONF_TIMEOUT = "timeout"

# The planner is two LLM calls on a miss (parse, then one retry) against a ~1s
# gate path, so a cold worst case is several seconds. Long enough not to cut that
# off, short enough that a wedged pipeline still returns an error to the satellite.
DEFAULT_TIMEOUT = 60
