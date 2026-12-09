# tests/test_app_config.py
"""
Settings parsing: the course's .env uses the comma form
(API_KEYS=key-abc123,key-def456) and the app reads lists back.
"""
import pytest
from src.app.config import Settings

pytestmark = pytest.mark.unit


def test_api_keys_comma_form(monkeypatch):
    monkeypatch.setenv("API_KEYS", "key-abc123, key-def456,,")
    s = Settings(_env_file=None)
    assert s.api_keys == ["key-abc123", "key-def456"]


def test_allowed_origins_comma_form(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://a.com,https://b.com")
    assert Settings(_env_file=None).allowed_origins == ["https://a.com", "https://b.com"]


def test_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    s = Settings(_env_file=None)
    assert s.api_keys == []
    assert s.allowed_origins == ["*"]


def test_json_list_form_still_accepted(monkeypatch):
    monkeypatch.setenv("API_KEYS", '["k1","k2"]')
    assert Settings(_env_file=None).api_keys == ["k1", "k2"]
