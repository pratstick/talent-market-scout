"""Settings and the limits that bound a run."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

MAX_CLARIFY_ROUNDS = 2      # after this we assume and say so, rather than nag the user
MAX_BROADEN = 2             # set by the brief: "at most twice"
MIN_RELEVANT_POSTINGS = 30  # below this, quartiles and skill shares are too noisy
TARGET_POSTINGS = 100       # fixed, not chosen by the model, so repeat runs read the same amount
MAX_TOOL_ROUNDS = 3         # model turns that may call tools, per search attempt
MAX_CALLS_PER_ROUND = 6     # protects the jobs API quota from a burst of parallel calls


class ConfigError(RuntimeError):
    """A required setting is missing."""


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    model: str
    fallback_model: str
    jobs_source: str             # "jobspipe" or "adzuna"
    max_api_calls: int | None    # None means the source's own default
    jobspipe_api_key: str = ""
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""


SOURCE_KEYS = {
    "jobspipe": ("JOBSPIPE_API_KEY",),
    "adzuna": ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"),
}


def load_settings() -> Settings:
    load_dotenv()
    source = (os.getenv("SCOUT_JOBS_SOURCE") or "jobspipe").lower()
    if source not in SOURCE_KEYS:
        raise ConfigError(f"SCOUT_JOBS_SOURCE must be one of: {', '.join(SOURCE_KEYS)}.")
    missing = [name for name in ("GOOGLE_API_KEY", *SOURCE_KEYS[source]) if not os.getenv(name)]
    if missing:
        raise ConfigError(f"Missing {', '.join(missing)}. Copy .env.example to .env and fill it in.")
    raw_cap = os.getenv("SCOUT_MAX_API_CALLS")
    if raw_cap and (not raw_cap.isdigit() or int(raw_cap) < 1):
        raise ConfigError("SCOUT_MAX_API_CALLS must be a whole number of at least 1.")
    return Settings(
        google_api_key=os.environ["GOOGLE_API_KEY"],
        model=os.getenv("SCOUT_MODEL") or "gemini-4-hydrogen",
        fallback_model=os.getenv("SCOUT_FALLBACK_MODEL") or "gemini-3.5-flash-lite",
        jobs_source=source,
        max_api_calls=int(raw_cap) if raw_cap else None,
        jobspipe_api_key=os.getenv("JOBSPIPE_API_KEY", ""),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
    )
