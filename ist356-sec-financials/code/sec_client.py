"""Acquire step: download data from the SEC, with caching and error handling.

Two SEC sources are used:
- company_tickers.json: maps stock tickers (AAPL) to SEC company IDs (CIKs)
- companyfacts/CIK##########.json: every number a company has filed in XBRL

Every download is saved to cache/raw/. A later run reuses the saved file
instead of calling the SEC again, unless the file is older than max_age_days.
"""

import json
import logging
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

import config

log = logging.getLogger(__name__)


class SecApiError(Exception):
    """The SEC could not give us the data we asked for."""


class CompanyNotFoundError(SecApiError):
    """The SEC has no company facts for this CIK (HTTP 404)."""


class MissingUserAgentError(SecApiError):
    """SEC_USER_AGENT is not set, so the SEC would reject our requests."""


class NotInCacheError(SecApiError):
    """Offline mode was requested but the file was never downloaded."""


def get_user_agent() -> str:
    """Read the SEC User-Agent (your name + email) from the environment / .env file.

    The SEC requires every automated request to say who is making it. The value
    is personal, so it lives in .env (which git ignores), not in the code.
    """
    load_dotenv()
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not user_agent or "@" not in user_agent:
        raise MissingUserAgentError(
            "Set SEC_USER_AGENT in a .env file at the repo root, e.g.\n"
            '    SEC_USER_AGENT="Jane Doe jdoe@syr.edu"\n'
            "(copy .env.example to .env and edit it)."
        )
    return user_agent


def format_cik(cik) -> str:
    """Return a CIK as the 10-digit, zero-padded string the SEC URLs need.

    >>> format_cik(320193)
    '0000320193'
    """
    digits = str(cik).strip()
    if not digits.isdigit():
        raise ValueError(f"CIK must be all digits, got {cik!r}")
    return digits.zfill(10)


def is_fresh(path: Path, max_age_days: float) -> bool:
    """True if the cached file exists and is younger than max_age_days."""
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds < max_age_days * 24 * 60 * 60


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def download_json(url: str, user_agent: str, session=None) -> dict:
    """GET a URL from the SEC and return the parsed JSON.

    Retries on network errors, rate limiting (429) and SEC server errors (5xx),
    waiting longer after each failed try (1s, 2s, 4s...). Fails fast on errors
    that retrying cannot fix (403, 404).
    """
    session = session or requests.Session()
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    last_problem = "no attempts made"

    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            response = session.get(url, headers=headers, timeout=config.REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as e:
            last_problem = f"network error: {e}"
        else:
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError as e:
                    raise SecApiError(f"SEC returned something that is not JSON for {url}") from e
            if response.status_code == 404:
                raise CompanyNotFoundError(f"SEC has no data at {url}")
            if response.status_code == 403:
                raise SecApiError(
                    "SEC refused the request (403). Check that SEC_USER_AGENT in .env "
                    "has your name and a real email address."
                )
            if response.status_code not in (429, 500, 502, 503, 504):
                raise SecApiError(f"Unexpected HTTP {response.status_code} from {url}")
            last_problem = f"HTTP {response.status_code}"

        if attempt < config.MAX_RETRIES:
            wait = 2 ** (attempt - 1)
            log.warning("Attempt %d for %s failed (%s); retrying in %ds", attempt, url, last_problem, wait)
            time.sleep(wait)

    raise SecApiError(f"Gave up on {url} after {config.MAX_RETRIES} tries ({last_problem})")


def get_json_cached(
    url: str,
    cache_file: Path,
    user_agent: str | None = None,
    max_age_days: float = config.CACHE_MAX_AGE_DAYS,
    offline: bool = False,
    session=None,
) -> dict:
    """Return JSON for url, using cache_file when possible.

    1. Fresh cached copy -> use it (no request).
    2. offline=True -> use whatever copy is cached, however old.
    3. Otherwise download it, save it, and pause briefly (SEC rate limit).
    4. If the download fails but an old copy exists, fall back to the old copy.
    """
    cache_file = Path(cache_file)

    if is_fresh(cache_file, max_age_days):
        log.info("cache hit  %s", cache_file)
        return read_json(cache_file)

    if offline:
        if cache_file.exists():
            log.info("offline    %s (using cached copy)", cache_file)
            return read_json(cache_file)
        raise NotInCacheError(f"Offline mode, and {cache_file} has never been downloaded")

    if user_agent is None:
        user_agent = get_user_agent()

    try:
        log.info("download   %s", url)
        data = download_json(url, user_agent, session=session)
    except CompanyNotFoundError:
        raise
    except SecApiError:
        if cache_file.exists():
            log.warning("Download failed; using the older cached copy of %s", cache_file)
            return read_json(cache_file)
        raise

    write_json(data, cache_file)
    time.sleep(config.SECONDS_BETWEEN_REQUESTS)
    return data


def fetch_ticker_table(raw_dir: Path, **kwargs) -> dict:
    """The SEC's ticker -> CIK list, as a dict like {"0": {"cik_str": ..., "ticker": ..., "title": ...}}."""
    return get_json_cached(config.TICKERS_URL, Path(raw_dir) / "company_tickers.json", **kwargs)


def fetch_company_facts(cik, raw_dir: Path, **kwargs) -> dict:
    """All XBRL facts one company has filed with the SEC."""
    cik10 = format_cik(cik)
    url = config.COMPANY_FACTS_URL.format(cik=cik10)
    return get_json_cached(url, Path(raw_dir) / f"companyfacts_CIK{cik10}.json", **kwargs)
