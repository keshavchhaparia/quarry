"""Boot gates outside local profile."""
from __future__ import annotations

import pytest


def test_refuse_dev_token_outside_local(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "production")
    monkeypatch.delenv("QUARRY_PROFILE", raising=False)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.setenv("QUARRY_API_TOKENS", "dev-token")
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "x")
    from quarry.config import settings
    settings.cache_clear()
    with pytest.raises(SystemExit, match="QUARRY_API_TOKENS"):
        settings().validate_for_boot(role="api")
    settings.cache_clear()


def test_refuse_local_storage_outside_local(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "production")
    monkeypatch.delenv("QUARRY_PROFILE", raising=False)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "local")
    monkeypatch.setenv("QUARRY_API_TOKENS", "real-token")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "x")
    from quarry.config import settings
    settings.cache_clear()
    with pytest.raises(SystemExit, match="STORAGE_BACKEND"):
        settings().validate_for_boot(role="api")
    settings.cache_clear()


def test_local_profile_allows_dev_defaults(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "local")
    monkeypatch.delenv("QUARRY_PROFILE", raising=False)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.setenv("QUARRY_API_TOKENS", "dev-token")
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "local")
    from quarry.config import settings
    settings.cache_clear()
    settings().validate_for_boot(role="api")  # must not raise
    settings.cache_clear()


def test_unset_env_refuses_local_and_dev_token(monkeypatch):
    """Needle: unset must NOT default into local weak modes."""
    monkeypatch.delenv("QUARRY_ENV", raising=False)
    monkeypatch.delenv("QUARRY_PROFILE", raising=False)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "local")
    monkeypatch.setenv("QUARRY_API_TOKENS", "dev-token")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "x")
    from quarry.config import settings
    settings.cache_clear()
    with pytest.raises(SystemExit, match="STORAGE_BACKEND"):
        settings().validate_for_boot(role="api")
    settings.cache_clear()


def test_railway_env_refuses_local_claim(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "local")
    monkeypatch.setenv("RAILWAY_ENVIRONMENT", "production")
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "local")
    monkeypatch.setenv("QUARRY_API_TOKENS", "dev-token")
    from quarry.config import settings
    settings.cache_clear()
    with pytest.raises(SystemExit, match="RAILWAY_ENVIRONMENT"):
        settings().validate_for_boot(role="api")
    settings.cache_clear()


def test_unset_role_argument_refused(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "local")
    from quarry.config import settings
    settings.cache_clear()
    with pytest.raises(SystemExit, match="api|worker"):
        settings().validate_for_boot(role="")
    settings.cache_clear()


def test_refuse_cased_or_unknown_storage_outside_local(monkeypatch):
    """Needle: Local/LOCAL/typo must not skip the gate or fall through to LocalStore."""
    monkeypatch.setenv("QUARRY_ENV", "production")
    monkeypatch.delenv("QUARRY_PROFILE", raising=False)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.setenv("QUARRY_API_TOKENS", "real-token")
    monkeypatch.setenv("QUARRY_ANSWER_TOKEN", "x")
    from quarry.config import settings
    for bad in ("Local", "LOCAL", "filesystem", "local "):
        monkeypatch.setenv("QUARRY_STORAGE_BACKEND", bad)
        settings.cache_clear()
        with pytest.raises(SystemExit, match="STORAGE_BACKEND"):
            settings().validate_for_boot(role="api")
    settings.cache_clear()


def test_store_refuses_unknown_backend(monkeypatch):
    monkeypatch.setenv("QUARRY_ENV", "local")
    monkeypatch.delenv("QUARRY_PROFILE", raising=False)
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "Local")
    from quarry import storage
    from quarry.config import settings
    settings.cache_clear()
    storage.objects._store = None
    # case-normalized "local" under local profile is OK
    s = storage.objects.store()
    assert s.__class__.__name__ == "LocalStore"
    storage.objects._store = None
    monkeypatch.setenv("QUARRY_STORAGE_BACKEND", "not-a-backend")
    settings.cache_clear()
    with pytest.raises(RuntimeError, match="unknown QUARRY_STORAGE_BACKEND"):
        storage.objects.store()
    storage.objects._store = None
    settings.cache_clear()
