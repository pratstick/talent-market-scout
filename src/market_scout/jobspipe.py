"""JobsPipe: full job descriptions, read from employers' own hiring systems."""

from typing import Optional

import httpx

from .jobs_api import JobsAPIError, JobsClient, number
from .models import Posting

SEARCH_URL = "https://api.jobspipe.dev/v1/jobs/search"

# Employer career sites only. JobsPipe also offers LinkedIn, Indeed and other job boards; we
# leave them out because those sites' own terms restrict automated collection.
EMPLOYER_SYSTEMS = [
    "greenhouse", "workday", "ashby", "lever", "workable", "recruitee", "personio",
    "smartrecruiters", "oracle", "icims", "successfactors", "breezy", "paylocity", "manatal",
    "jobscore", "teamtailor", "pinpoint", "hirehive", "bamboohr", "eploy", "applicantpro",
    "jazzhr", "hireology", "adp", "dayforce", "careerplug", "occupop", "oleeo",
]

# Cities whose old and new names both appear in ads.
CITY_NAMES = [
    {"bangalore", "bengaluru"}, {"gurgaon", "gurugram"}, {"bombay", "mumbai"},
    {"madras", "chennai"}, {"calcutta", "kolkata"}, {"mysore", "mysuru"},
]


class JobsPipeClient(JobsClient):
    source = "JobsPipe, employer career sites only"
    snippets_only = False
    page_size = 25         # every posting returned costs a credit
    default_max_calls = 12  # so a run costs at most 300 credits; most cost under 100
    calls_per_minute = 60

    def __init__(self, api_key: str, **options):
        super().__init__(**options)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def _build_request(self, country, title, where, max_days_old, page) -> httpx.Request:
        body = {
            "job_title_or": [title],
            "job_country_code_or": [country.upper()],
            "posted_at_max_age_days": max_days_old,
            "source_or": EMPLOYER_SYSTEMS,
            "include_total_results": True,
            "limit": self.page_size,
            "offset": (page - 1) * self.page_size,
        }
        if where:
            place = where.split(",")[0].strip()  # "Austin, Texas" is stored as city and region
            names = next((n for n in CITY_NAMES if place.lower() in n), {place})
            body["job_location_or"] = sorted(names)
        return self._http.build_request("POST", SEARCH_URL, json=body, headers=self._headers)

    def _rows(self, data: dict) -> tuple[list, Optional[int]]:
        if not isinstance(data.get("data"), list):
            raise JobsAPIError("JobsPipe returned an unexpected response shape")
        return data["data"], (data.get("metadata") or {}).get("total_results")

    def _parse(self, raw: dict) -> Optional[Posting]:
        if not isinstance(raw, dict) or not raw.get("id") or not raw.get("job_title"):
            return None
        observed = raw.get("salary_type") == "observed"  # otherwise it is a benchmark estimate
        return Posting(
            id=f"jobspipe:{raw['id']}",
            title=raw["job_title"],
            company=raw.get("company"),
            location=raw.get("location"),
            description=raw.get("description") or "",
            created=raw.get("date_posted"),
            url=raw.get("url") or raw.get("source_url"),
            salary_min=number(raw.get("min_annual_salary")) if observed else None,
            salary_max=number(raw.get("max_annual_salary")) if observed else None,
            salary_currency=raw.get("salary_currency") if observed else None,
        )
