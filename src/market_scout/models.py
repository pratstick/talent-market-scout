"""Pydantic models: what the LLM must return, and what we store in state."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

# Supported countries: the ones Adzuna serves, so either source works. A Literal stops the model inventing a code.
CountryCode = Literal[
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
]


Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class HiringRequest(BaseModel):
    role: str = Field(description="Specific occupation, e.g. 'Mechanical Engineer'")
    location: str = Field(description="City, region or country to search, as a place name")
    country: Optional[CountryCode] = Field(
        default=None, description="Country code of the location; null if unknown or not in the list"
    )
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None
    currency: Optional[str] = Field(default=None, description="ISO code, only if the user gave one")


class ClarityAssessment(BaseModel):
    """The LLM's verdict on whether the request can be searched as it stands."""

    is_clear: bool
    request: HiringRequest = Field(description="Best current reading of the request")
    questions: list[str] = Field(
        default_factory=list, description="1-3 targeted questions if unclear, otherwise empty"
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Anything assumed rather than stated by the user"
    )


class Clarification(BaseModel):
    question: str
    answer: str


class SearchPlan(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=4, description="Closest title variants")
    broader_titles: list[str] = Field(
        default_factory=list, max_length=4,
        description="Adjacent titles for the same job, used only if results are thin",
    )
    location: str = Field(description="Place name to search")
    broader_location: str = Field(
        description="The next larger area, used only if results are still thin; "
        "the country name if there is nothing between"
    )
    max_days_old: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=100, ge=30, le=300, description="Leave at the default")


class PostingVerdict(BaseModel):
    n: int = Field(description="The posting's number in the list")
    relevant: bool


class RelevanceVerdict(BaseModel):
    """One verdict per posting, so the model cannot silently skip any."""

    verdicts: list[PostingVerdict]


class Posting(BaseModel):
    """One job ad. Salary is kept exactly as the API gave it; analysis normalises it."""

    id: str
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    description: str = ""
    created: Optional[str] = None
    url: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None  # None means the country's own currency
    salary_is_predicted: bool = False  # the API's estimate, not disclosed by the employer

    @property
    def discloses_pay(self) -> bool:
        return not self.salary_is_predicted and bool(self.salary_min or self.salary_max)


class SearchRecord(BaseModel):
    """Audit trail of one API call, so the brief can show where its data came from."""

    attempt: int
    args: dict
    returned: int = 0
    total_available: Optional[int] = None
    error: Optional[str] = None


# --- Analysis: what the LLM extracts, then what code computes from it ------


class SkillMention(BaseModel):
    as_written: str = Field(description="The exact words in the posting, copied character for character")
    name: str = Field(description="The standard name, e.g. 'PostgreSQL' for 'Postgres'")


class PostingSkills(BaseModel):
    n: int = Field(description="The posting's number in the list")
    skills: list[SkillMention]


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


class Fact(BaseModel):
    """One computed finding and the postings that support it."""

    id: str
    text: str
    posting_ids: list[str]
    confidence: Confidence


class PayStats(BaseModel):
    currency: str
    disclosed: int
    posting_ids: list[str]  # postings whose pay was usable
    median: Optional[int] = None
    q1: Optional[int] = None
    q3: Optional[int] = None


class MarketStats(BaseModel):
    postings: int
    analysed: int
    facts: list[Fact]
    pay: PayStats
    top_employers: list[tuple[str, int]]
    top_skills: list[tuple[str, int]]
    outlook: Outlook
    outlook_reason: str


# --- The brief --------------------------------------------------------------


class DraftFinding(BaseModel):
    fact_id: str
    finding: str = Field(description="One plain sentence for a client")


class BriefDraft(BaseModel):
    """The wording the LLM writes. Counts, confidence and outlook are not its to choose."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    findings: list[DraftFinding] = Field(description="One per fact")
    suggested_title: str = Field(description="Job title to advertise, as candidates would search it")
    lead_skills: list[str] = Field(description="3-6 skills from the skills fact, most important first")


class Insight(BaseModel):
    topic: str
    finding: str
    evidence: str
    confidence: Confidence
    postings_behind_it: int
    posting_ids: list[str]


class SalaryBand(BaseModel):
    currency: str
    minimum: int
    maximum: int
    period: Literal["year"] = "year"
    based_on_postings: int
    confidence: Confidence


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand]  # null when too few postings disclose pay
    lead_skills: list[str]


class RunNotes(BaseModel):
    clarifications: list[Clarification]
    fetched: int
    relevant: int
    analysed: int
    searches: list[SearchRecord]
    assumptions: list[str]
    limitations: list[str]
    source: str


class EvidencePosting(BaseModel):
    id: str
    title: str
    company: Optional[str]
    location: Optional[str]
    url: Optional[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    run_notes: RunNotes
    evidence: list[EvidencePosting]
