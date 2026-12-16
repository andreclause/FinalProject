"""Unit tests for the acquire step. No real network calls: a fake session
stands in for requests, so the tests are fast and work offline."""

import json
import os
import time

import pytest

import sec_client


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """Returns the given responses in order and records each URL requested."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, headers=None, timeout=None):
        self.urls.append(url)
        assert "User-Agent" in headers
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_sleeping(monkeypatch):
    monkeypatch.setattr(sec_client.time, "sleep", lambda seconds: None)


def test_format_cik():
    assert sec_client.format_cik(320193) == "0000320193"
    assert sec_client.format_cik("0000320193") == "0000320193"
    with pytest.raises(ValueError):
        sec_client.format_cik("AAPL")


def test_user_agent_required(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "")
    with pytest.raises(sec_client.MissingUserAgentError):
        sec_client.get_user_agent()


def test_user_agent_needs_an_email(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "just a name")
    with pytest.raises(sec_client.MissingUserAgentError):
        sec_client.get_user_agent()


def test_download_ok():
    session = FakeSession(FakeResponse(200, {"ok": True}))
    assert sec_client.download_json("https://x", "me me@x.com", session=session) == {"ok": True}


def test_download_retries_server_errors():
    session = FakeSession(FakeResponse(503), FakeResponse(429), FakeResponse(200, {"ok": True}))
    assert sec_client.download_json("https://x", "me me@x.com", session=session) == {"ok": True}
    assert len(session.urls) == 3


def test_download_gives_up_after_max_retries():
    session = FakeSession(*[FakeResponse(503) for _ in range(sec_client.config.MAX_RETRIES)])
    with pytest.raises(sec_client.SecApiError, match="Gave up"):
        sec_client.download_json("https://x", "me me@x.com", session=session)


def test_download_404_fails_fast():
    session = FakeSession(FakeResponse(404))
    with pytest.raises(sec_client.CompanyNotFoundError):
        sec_client.download_json("https://x", "me me@x.com", session=session)
    assert len(session.urls) == 1


def test_download_403_explains_user_agent():
    session = FakeSession(FakeResponse(403))
    with pytest.raises(sec_client.SecApiError, match="SEC_USER_AGENT"):
        sec_client.download_json("https://x", "me me@x.com", session=session)


def test_cache_is_written_then_reused(tmp_path):
    cache_file = tmp_path / "raw" / "data.json"
    session = FakeSession(FakeResponse(200, {"n": 1}))
    first = sec_client.get_json_cached("https://x", cache_file, user_agent="me me@x.com", session=session)
    second = sec_client.get_json_cached("https://x", cache_file, user_agent="me me@x.com", session=session)
    assert first == second == {"n": 1}
    assert len(session.urls) == 1  # second call came from the cache
    assert json.loads(cache_file.read_text()) == {"n": 1}


def test_stale_cache_used_when_download_fails(tmp_path):
    cache_file = tmp_path / "data.json"
    cache_file.write_text(json.dumps({"old": True}))
    old = time.time() - 30 * 24 * 3600
    os.utime(cache_file, (old, old))
    session = FakeSession(*[FakeResponse(500) for _ in range(sec_client.config.MAX_RETRIES)])
    data = sec_client.get_json_cached("https://x", cache_file, user_agent="me me@x.com",
                                      max_age_days=7, session=session)
    assert data == {"old": True}


def test_offline_without_cache_raises(tmp_path):
    with pytest.raises(sec_client.NotInCacheError):
        sec_client.get_json_cached("https://x", tmp_path / "missing.json", offline=True)
