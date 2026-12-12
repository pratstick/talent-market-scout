"""What every jobs API client shares: call cap, pacing, cache, retries and safe errors."""

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import httpx

from .models import Posting

CACHE_TTL_SECONDS = 24 * 60 * 60

# httpx logs full URLs at INFO, and some APIs take their keys in the query string.
logging.getLogger("httpx").setLevel(logging.WARNING)

COUNTRY_NAMES = {
    "at": "austria", "au": "australia", "be": "belgium", "br": "brazil", "ca": "canada",
    "ch": "switzerland", "de": "germany", "es": "spain", "fr": "france", "gb": "united kingdom",
    "in": "india", "it": "italy", "mx": "mexico", "nl": "netherlands", "nz": "new zealand",
    "pl": "poland", "sg": "singapore", "us": "united states", "za": "south africa",
}


class JobsAPIError(RuntimeError):
    """A search failed. Messages never include the URL or headers, which can hold keys."""


class JobsAuthError(JobsAPIError):
    """Keys were rejected or the plan is used up. Retrying or broadening cannot help."""


class JobsBudgetError(JobsAPIError):
    """This run has used its allowance of API calls."""


class JobsClient(ABC):
    """Create one per run: the call cap counts over the client's lifetime."""

    source: str           # credited in the brief
    snippets_only: bool   # True if descriptions are cut short, so skills are undercounted
    page_size: int
    default_max_calls: int
    calls_per_minute: int

    def __init__(
        self,
        http: Optional[httpx.Client] = None,
        max_calls: Optional[int] = None,
        cache_dir: Optional[Path] = None,
        max_attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._http = http or httpx.Client(timeout=30)
        self.max_calls = max_calls or self.default_max_calls
        self.calls_made = 0  # real HTTP requests, including retries; cache hits are free
        self._cache_dir = cache_dir
        self._max_attempts = max_attempts
        self._sleep, self._clock = sleep, clock
        self._recent: deque[float] = deque(maxlen=self.calls_per_minute)

    def search(
        self, country: str, title: str, where: str = "", max_days_old: int = 30, page: int = 1
    ) -> tuple[list[Posting], Optional[int]]:
        """Return one page of postings and the total number the API says match."""
        where = where.strip()
        if where.lower() == COUNTRY_NAMES.get(country):
            where = ""  # the country is already a filter of its own
        query = {
            "country": country, "title": title.lower().strip(), "where": where,
            "max_days_old": max_days_old, "page": page,
        }
        cache_file = self._cache_file(query)
        data = _read_cache(cache_file)
        if data is None:
            data = self._send(self._build_request(**query))
            self._rows(data)  # raises if the shape is wrong, so bad data is never cached
            _write_cache(cache_file, data)
        rows, total = self._rows(data)
        return [p for p in map(self._parse, rows) if p], total

    @abstractmethod
    def _build_request(
        self, country: str, title: str, where: str, max_days_old: int, page: int
    ) -> httpx.Request: ...

    @abstractmethod
    def _rows(self, data: dict) -> tuple[list, Optional[int]]:
        """The raw postings and total, or JobsAPIError if the response is not as expected."""

    @abstractmethod
    def _parse(self, raw: dict) -> Optional[Posting]:
        """None for records too broken to cite; every other missing field is tolerated."""

    def _send(self, request: httpx.Request) -> dict:
        problem = "unknown error"
        for attempt in range(1, self._max_attempts + 1):
            if self.calls_made >= self.max_calls:
                raise JobsBudgetError(f"this run's limit of {self.max_calls} API calls is used up")
            self._pace()
            self.calls_made += 1
            delay = 2.0**attempt
            try:
                response = self._http.send(request)
            except httpx.TimeoutException:
                problem = "request timed out"
            except httpx.TransportError as exc:
                problem = f"network error ({type(exc).__name__})"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        data = None
                    if isinstance(data, dict):
                        return data
                    problem = "response was not valid JSON"
                elif status in (401, 402, 403):
                    raise JobsAuthError(
                        f"{self.source} refused the request (HTTP {status}). "
                        "Check the key in .env, and that the plan has calls left."
                    )
                elif status == 429 or status >= 500:
                    problem = "rate limit reached" if status == 429 else f"server error {status}"
                    if status == 429:
                        delay = 30.0  # usually a per-minute limit, so a short wait is wasted
                    delay = _retry_after(response) or delay
                else:
                    raise JobsAPIError(f"{self.source} rejected the search (HTTP {status})")
            if attempt < self._max_attempts:
                self._sleep(min(delay, 60))
        raise JobsAPIError(f"{problem} after {self._max_attempts} attempts")

    def _pace(self) -> None:
        """Wait if one more call would exceed the per-minute limit."""
        if len(self._recent) == self._recent.maxlen:
            wait = 60 - (self._clock() - self._recent[0])
            if wait > 0:
                self._sleep(wait)
        self._recent.append(self._clock())

    def _cache_file(self, query: dict) -> Optional[Path]:
        """Named by a hash of the search only; keys are never part of it."""
        if self._cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps([self.source, query], sort_keys=True).encode())
        return self._cache_dir / f"{digest.hexdigest()[:24]}.json"


class FailoverClient:
    """Uses the main source until it fails for good (credits gone, key refused, or down after
    retries), then the backup for the rest of the run. Stands in for a JobsClient."""

    def __init__(self, main: JobsClient, backup: JobsClient):
        self._main, self._backup = main, backup
        self._switched = False
        self._main_worked = False

    def search(self, *args, **kwargs) -> tuple[list[Posting], Optional[int]]:
        if not self._switched:
            try:
                result = self._main.search(*args, **kwargs)
                self._main_worked = True
                return result
            except JobsBudgetError:
                raise  # our own per-run cap; switching source would defeat it
            except JobsAPIError:
                self._switched = True
        return self._backup.search(*args, **kwargs)

    @property
    def _used(self) -> list[JobsClient]:
        if not self._switched:
            return [self._main]
        return [self._main, self._backup] if self._main_worked else [self._backup]

    @property
    def source(self) -> str:
        names = " and ".join(c.source for c in self._used)
        return f"{names} (backup, because the main source failed)" if self._switched else names

    @property
    def snippets_only(self) -> bool:
        return any(c.snippets_only for c in self._used)

    @property
    def calls_made(self) -> int:
        return self._main.calls_made + self._backup.calls_made

    @property
    def max_calls(self) -> int:
        return self._main.max_calls + (self._backup.max_calls if self._switched else 0)


def _read_cache(path: Optional[Path]) -> Optional[dict]:
    """Return a fresh cached response, or None. A damaged file counts as a miss."""
    try:
        if path is None or time.time() - path.stat().st_mtime > CACHE_TTL_SECONDS:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_cache(path: Optional[Path], data: dict) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass  # the cache is a convenience; never fail a run over it


def _retry_after(response: httpx.Response) -> Optional[float]:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


def number(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
