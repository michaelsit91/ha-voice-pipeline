"""The one shape both decision producers return.

The gate used to return a flat GateResult carrying a single step while the
planner returned a rich dict, so no test could assert the two paths agree -- and
runner.py hand-translated between them at two divergent execute() call sites.
That gap is why a room command silently executing on one arbitrary device went
unnoticed. One type, one contract, one place to test it.
"""
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

Intent = Literal["action", "query", "ignore", "hesitation"]
Source = Literal["gate", "planner", "hesitation"]


@dataclass(frozen=True)
class Step:
    domain: str
    service: str
    entity_id: str | tuple[str, ...] = ""
    area_id: str = ""
    # Service-specific payload (volume_level, temperature, query, artist,
    # media_type). Kept in one mapping so Step does not grow a field per
    # service; the executor's _ALLOWED_SERVICE_DATA validates it unchanged.
    data: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        """The flat dict shape pipeline/agents/executor.py already consumes.

        This is deliberately a boundary adapter: the executor reads steps with
        .get() throughout, and rewriting it to take dataclasses would be a large
        change to the one module that holds the HA service allowlist.
        """
        out: dict = {"domain": self.domain, "service": self.service}
        if self.entity_id:
            out["entity_id"] = (list(self.entity_id)
                                if isinstance(self.entity_id, tuple)
                                else self.entity_id)
        if self.area_id:
            out["area_id"] = self.area_id
        out.update(self.data)
        return out


@dataclass(frozen=True)
class Plan:
    intent: Intent
    steps: tuple[Step, ...] = ()
    ok_response: str = ""
    source: Source = "gate"
    # ISO code of the language the user spoke (from STT). The executor
    # translates the spoken reply into it when Kokoro can read it.
    language: str = ""
    # True -> runner injects ma.resolve_player(satellite) into every step that
    # names no device of its own (volume, media control, music).
    needs_ma_player: bool = False


@dataclass(frozen=True)
class Defer:
    """'Planner, please.' Carries why, so threshold tuning stays auditable."""
    reason: str
