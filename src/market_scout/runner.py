"""Runs the graph one step at a time. Shared by the command line and the web page."""

from pathlib import Path
from typing import Iterator

from langgraph.types import Command

from .adzuna import AdzunaClient
from .config import Settings
from .jobs_api import FailoverClient, JobsClient
from .jobspipe import JobsPipeClient
from .models import HiringRequest

PROGRESS = {
    "assess_clarity": "Checked whether the request is clear",
    "plan_search": "Planned the search",
    "run_searches": "Searched for postings",
    "finish_pages": "Read any remaining result pages",
    "filter_postings": "Filtered postings for relevance",
    "broaden_search": "Too few postings, widening the search",
    "analyse_batch": "Analysed a batch of postings",
    "aggregate": "Computed the market figures",
    "write_brief": "Wrote the brief",
}


def make_client(settings: Settings, cache_dir: Path) -> JobsClient | FailoverClient:
    """The chosen source, with Adzuna as backup for JobsPipe if its keys are set. Adzuna has
    the smaller free allowance, so it is only called when JobsPipe cannot answer."""
    options = {"max_calls": settings.max_api_calls, "cache_dir": cache_dir}
    adzuna = None
    if settings.adzuna_app_id and settings.adzuna_app_key:
        adzuna = AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key, **options)
    if settings.jobs_source == "adzuna":
        return adzuna
    jobspipe = JobsPipeClient(settings.jobspipe_api_key, **options)
    return FailoverClient(jobspipe, adzuna) if adzuna else jobspipe


def run_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": 4}


def advance(graph, thread_id: str, step: HiringRequest | list[str]) -> Iterator[tuple[str, object]]:
    """Run until the graph pauses or ends. Pass a request to start, or answers to resume.

    Yields ("progress", text) as it goes, then one of ("questions", list), ("brief", brief)
    or ("stopped", reason)."""
    config = run_config(thread_id)
    start = {"request": step} if isinstance(step, HiringRequest) else Command(resume=step)
    for update in graph.stream(start, config, stream_mode="updates"):
        for node in update:
            if node in PROGRESS:
                yield "progress", PROGRESS[node]
        if "__interrupt__" in update:
            yield "questions", update["__interrupt__"][0].value["questions"]
            return
    state = graph.get_state(config).values
    if state.get("error"):
        yield "stopped", state["error"]
    else:
        yield "brief", state["brief"]
