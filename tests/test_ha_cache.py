import pytest
from unittest.mock import AsyncMock
from pipeline.ha_client import HAClient


def _client(ttl: float, areas_ttl: float = 300) -> HAClient:
    ha = HAClient("http://test", "token")
    ha._cache_ttl = ttl
    ha._areas_ttl = areas_ttl
    ha._cache.clear()
    return ha


@pytest.mark.asyncio
async def test_entities_cached_within_ttl():
    ha = _client(ttl=10)
    ha._fetch_entities = AsyncMock(return_value=[{"entity_id": "light.a", "name": "A", "state": "on"}])
    await ha.get_entities()
    await ha.get_entities()
    ha._fetch_entities.assert_awaited_once()


@pytest.mark.asyncio
async def test_areas_cached_within_ttl():
    ha = _client(ttl=10)
    ha._fetch_areas = AsyncMock(return_value=[{"area_id": "kitchen", "name": "Kitchen"}])
    await ha.get_areas()
    await ha.get_areas()
    ha._fetch_areas.assert_awaited_once()


@pytest.mark.asyncio
async def test_cache_refetches_after_expiry():
    ha = _client(ttl=10)
    ha._fetch_entities = AsyncMock(return_value=[{"entity_id": "light.a", "name": "A", "state": "on"}])
    await ha.get_entities()
    ts, val = ha._cache["entities"]
    ha._cache["entities"] = (ts - 1000, val)
    await ha.get_entities()
    assert ha._fetch_entities.await_count == 2


@pytest.mark.asyncio
async def test_clear_cache_forces_refetch():
    ha = _client(ttl=10)
    ha._fetch_entities = AsyncMock(return_value=[{"entity_id": "light.a", "name": "A", "state": "on"}])
    await ha.get_entities()
    ha.clear_cache()
    await ha.get_entities()
    assert ha._fetch_entities.await_count == 2


@pytest.mark.asyncio
async def test_ttl_zero_disables_cache():
    ha = _client(ttl=0)
    ha._fetch_entities = AsyncMock(return_value=[{"entity_id": "light.a", "name": "A", "state": "on"}])
    await ha.get_entities()
    await ha.get_entities()
    assert ha._fetch_entities.await_count == 2


@pytest.mark.asyncio
async def test_get_state_is_never_cached():
    ha = _client(ttl=10)
    sent = []

    class _Resp:
        def raise_for_status(self): pass
        def json(self): return {"entity_id": "light.a", "state": "on", "attributes": {}}

    class _FakeClient:
        is_closed = False
        async def get(self, *a, **k):
            sent.append(a)
            return _Resp()

    ha._client = _FakeClient()
    ha._loop = None
    await ha.get_state("light.a")
    await ha.get_state("light.a")
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_mirror_pair_collapses_but_same_domain_names_survive():
    """Zigbee exposes one relay as switch.x and fan.x under one name — that pair
    collapses to the richer entity. Four media_player entities all named 'TV' are
    distinct devices; dropping three makes them uncontrollable with no log line."""
    ha = _client(ttl=10)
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
         "attributes": {"friendly_name": "Office Ceiling Fan",
                        "supported_features": 4}},
    ]

    class _Resp:
        def raise_for_status(self): pass
        def json(self): return body

    class _FakeClient:
        is_closed = False
        async def get(self, *a, **k): return _Resp()

    ha._client = _FakeClient()
    ha._loop = None
    out = await ha._fetch_entities()
    ids = {e["entity_id"] for e in out}
    assert {"media_player.tv", "media_player.tv_2", "media_player.tv_3"} <= ids
    assert sum(1 for e in out if e["name"] == "Office Ceiling Fan") == 1
