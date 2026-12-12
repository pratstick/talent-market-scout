"""Adzuna: wide coverage, but descriptions are cut to 500 characters."""

from typing import Optional

import httpx

from .jobs_api import JobsAPIError, JobsClient, number
from .models import Posting

BASE_URL = "https://api.adzuna.com/v1/api/jobs"


class AdzunaClient(JobsClient):
    source = "The Adzuna API"
    snippets_only = True
    page_size = 50
    default_max_calls = 8  # the trial plan allows only 25 calls a month
    calls_per_minute = 5  # the trial plan's limit

    def __init__(self, app_id: str, app_key: str, **options):
        super().__init__(**options)
        self._auth = {"app_id": app_id, "app_key": app_key}

    def _build_request(self, country, title, where, max_days_old, page) -> httpx.Request:
        params = {
            **self._auth,
            "title_only": title,  # `what` also matches ad text, which is mostly noise
            "max_days_old": max_days_old,
            "results_per_page": self.page_size,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        return self._http.build_request("GET", f"{BASE_URL}/{country}/search/{page}", params=params)

    def _rows(self, data: dict) -> tuple[list, Optional[int]]:
        if not isinstance(data.get("results"), list):
            raise JobsAPIError("Adzuna returned an unexpected response shape")
        return data["results"], data.get("count")

    def _parse(self, raw: dict) -> Optional[Posting]:
        if not isinstance(raw, dict) or not raw.get("id") or not raw.get("title"):
            return None
        return Posting(
            id=f"adzuna:{raw['id']}",
            title=_text(raw["title"]),
            company=(raw.get("company") or {}).get("display_name"),
            location=(raw.get("location") or {}).get("display_name"),
            description=_text(raw.get("description")),
            created=raw.get("created"),
            url=raw.get("redirect_url"),
            salary_min=number(raw.get("salary_min")),
            salary_max=number(raw.get("salary_max")),
            salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        )


def _text(value) -> str:
    """Repair UTF-8 that Adzuna sometimes delivers decoded as Latin-1."""
    text = str(value or "")
    if "â\u0080" in text or "Ã" in text:
        try:
            return text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
    return text
