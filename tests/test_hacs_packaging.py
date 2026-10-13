# tests/test_hacs_packaging.py
"""HACS rejects a repository for reasons that never show up locally, so the
requirements are asserted here rather than discovered by a user."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CC = ROOT / "custom_components"


def test_exactly_one_integration_directory():
    """HACS: "there can only be one subdirectory to custom_components"."""
    assert [p.name for p in CC.iterdir() if p.is_dir()] == ["ha_voice_pipeline"]


def test_manifest_has_every_hacs_required_key():
    m = json.loads((CC / "ha_voice_pipeline" / "manifest.json").read_text())
    for key in ("domain", "documentation", "issue_tracker", "codeowners",
                "name", "version"):
        assert m.get(key), f"manifest.json is missing {key}"


def test_hacs_json_declares_the_minimum_home_assistant_version():
    h = json.loads((ROOT / "hacs.json").read_text())
    assert h["name"]
    assert h["homeassistant"]


def test_the_integration_imports_no_llm_sdk():
    """The reason this integration exists: extended_openai_conversation's
    openai~=2.21.0 pin against core 2.45 took voice down for 20 days."""
    for py in (CC / "ha_voice_pipeline").glob("*.py"):
        src = py.read_text()
        for banned in ("import openai", "from openai"):
            assert banned not in src, f"{py.name} imports an LLM SDK"
