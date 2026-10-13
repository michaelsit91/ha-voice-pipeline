"""Constants for the HA Voice Pipeline conversation agent."""

DOMAIN = "ha_voice_pipeline"

CONF_TIMEOUT = "timeout"

# The planner's thinking retry runs at an 8192-token budget, so a cold worst
# case is far slower than the ~1s gate path. Long enough not to cut that off,
# short enough that a wedged pipeline still returns an error to the satellite.
DEFAULT_TIMEOUT = 60
