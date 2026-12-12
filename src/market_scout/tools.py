"""The jobs API as a LangChain tool the model can call."""

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from .jobs_api import JobsClient
from .models import CountryCode


class SearchJobsArgs(BaseModel):
    country: CountryCode
    title: str = Field(
        min_length=2, description="One short job title. Ads must have every word in their title"
    )
    where: str = Field(default="", description="Place name; leave empty for the whole country")
    max_days_old: int = Field(default=30, ge=1, le=90)
    page: int = Field(default=1, ge=1, le=10, description="Ask for later pages to read more matches")


def make_search_tool(client: JobsClient) -> BaseTool:
    @tool(args_schema=SearchJobsArgs, response_format="content_and_artifact")
    def search_jobs(
        country: str, title: str, where: str = "", max_days_old: int = 30, page: int = 1
    ) -> tuple[str, dict]:
        """Search live job postings. Returns one page; the reply says how many match in total."""
        postings, total = client.search(country, title, where, max_days_old, page)
        sample = "; ".join(dict.fromkeys(p.title for p in postings[:10])) or "none"
        # The model reads this short summary; the full postings travel as the artifact.
        summary = f"{len(postings)} postings on page {page}, {total} in total. Sample titles: {sample}"
        return summary, {"postings": postings, "total": total}

    return search_jobs
