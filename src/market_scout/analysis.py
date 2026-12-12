"""All the arithmetic. No LLM calls: every figure in a brief is computed here from postings."""

import re
from collections import Counter
from datetime import datetime, timezone
from statistics import median, quantiles
from typing import Optional

from .models import Confidence, Fact, MarketStats, PayStats, Posting

# Currency, and the plausible range for a full-time annual salary in it. The range decides
# whether a figure is annual, monthly or hourly; anything that fits none of them is excluded.
COUNTRY_PAY = {
    "in": ("INR", 100_000, 15_000_000),
    "us": ("USD", 15_000, 800_000),
    "gb": ("GBP", 12_000, 500_000),
    "ca": ("CAD", 20_000, 800_000),
    "au": ("AUD", 25_000, 800_000),
    "nz": ("NZD", 25_000, 700_000),
    "sg": ("SGD", 15_000, 800_000),
    "za": ("ZAR", 40_000, 6_000_000),
    "br": ("BRL", 15_000, 1_500_000),
    "mx": ("MXN", 60_000, 5_000_000),
    "pl": ("PLN", 35_000, 1_200_000),
    "ch": ("CHF", 30_000, 800_000),
}
EURO_PAY = ("EUR", 12_000, 500_000)
HOURS_PER_YEAR, MONTHS_PER_YEAR = 2080, 12

MAX_PAY_SPREAD = 5    # a range like 300k-2.5M says nothing useful about its midpoint
MIN_PAY_FOR_BAND = 5  # with fewer salaries, quartiles describe individuals, not a market
TOP_N = 10
LARGER_MARKET = 1.25  # mention unread matches only if they would change the picture

# Confidence thresholds. Around 50 postings, a 50% share is accurate to roughly +/-14 points;
# around 20 it is +/-22, usable only with a caveat.
HIGH_N, MEDIUM_N = 50, 20
HIGH_COVERAGE = 0.5       # share of the relevant postings that actually carry the evidence
MAX_CONSISTENT_IQR = 0.6  # middle-50% width / median; wider means the evidence disagrees

# Outlook thresholds
HIGH_DEMAND_LISTED = 300
MANY_EMPLOYERS = 15

SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgressql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "reactjs": "React", "react": "React",
    "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "mspowerbi": "Power BI",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "amazonwebservices": "AWS", "aws": "AWS",
    "googlecloud": "GCP", "googlecloudplatform": "GCP", "gcp": "GCP",
    "microsoftazure": "Azure", "azure": "Azure", "golang": "Go", "sklearn": "scikit-learn",
    "mssqlserver": "SQL Server", "microsoftsqlserver": "SQL Server", "sqlserver": "SQL Server",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "3dcad": "CAD", "cad": "CAD", "nx": "Siemens NX", "siemensnx": "Siemens NX",
    "msoffice": "Microsoft Office", "microsoftofficesuite": "Microsoft Office",
}


# Skills whose name is also an ordinary word: only the model's reading counts these.
ORDINARY_WORDS = {"excel", "access", "word", "go", "make", "swift", "rust", "spark", "assembly"}


def skill_key(name: str) -> str:
    """Ignore case, spacing and punctuation, but keep C, C++ and C# apart."""
    return re.sub(r"[^\w+#]|_", "", name.lower())


def canonical_skill(name: str) -> str:
    name = re.sub(r"(?<=[A-Z]{2})s$", "", " ".join(name.split()))  # "P&IDs" is "P&ID"
    return SKILL_ALIASES.get(skill_key(name), name)


def mentions(text: str, phrase: str) -> bool:
    """True if phrase appears in text as a whole word, ignoring case and spacing."""
    phrase = " ".join(phrase.lower().split())
    text = " ".join(text.lower().split())
    return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def names_skill(text: str, skill: str) -> bool:
    """True if the ad contains the skill's standard name, matching case. Catches mentions the
    model missed. Short names such as R and C are skipped: they also match 'R&D'."""
    if len(skill) < 3 or skill.lower() in ORDINARY_WORDS:
        return False
    return re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text) is not None


def annual_pay(posting: Posting, country: str) -> Optional[float]:
    """Midpoint as an annual figure, or None if it is absent, estimated or unusable."""
    if not posting.discloses_pay:
        return None
    currency, low, high = COUNTRY_PAY.get(country, EURO_PAY)
    if posting.salary_currency and posting.salary_currency.upper() != currency:
        return None  # one currency per brief; converting would need a dated exchange rate
    ends = [v for v in (posting.salary_min, posting.salary_max) if v and v > 0]
    if not ends or max(ends) > MAX_PAY_SPREAD * min(ends):
        return None
    mid = sum(ends) / len(ends)
    for periods in (1, MONTHS_PER_YEAR, HOURS_PER_YEAR):
        if low <= mid * periods <= high:
            return mid * periods
    return None


def confidence(n: int, coverage: float, consistent: bool = True, local: bool = True) -> Confidence:
    if n < MEDIUM_N:
        return "Low"
    if n >= HIGH_N and coverage >= HIGH_COVERAGE and consistent and local:
        return "High"
    return "Medium"


def pay_stats(postings: list[Posting], country: str) -> PayStats:
    usable = {p.id: pay for p in postings if (pay := annual_pay(p, country)) is not None}
    stats = PayStats(
        currency=COUNTRY_PAY.get(country, EURO_PAY)[0],
        disclosed=sum(p.discloses_pay for p in postings),
        posting_ids=list(usable),
    )
    values = list(usable.values())
    if values:
        stats.median = round(median(values))
    if len(values) >= MIN_PAY_FOR_BAND:
        q1, _, q3 = quantiles(values, n=4, method="inclusive")
        stats.q1, stats.q3 = round(q1), round(q3)
    return stats


def hiring_outlook(
    total: int, listed: int, employers: int, min_postings: int, cut_short: bool, place: str
) -> tuple[str, str]:
    """Ads show demand, not supply, so this rates competition between employers. A thin
    market counts as hard only if the search itself ran properly."""
    if total < min_postings and not cut_short:
        return "Hard to fill", (
            f"Only {total} relevant postings in {place} even after widening the search, "
            "which suggests a niche role with a small talent pool."
        )
    if max(total, listed) >= HIGH_DEMAND_LISTED:
        return "Hard to fill", (
            f"At least {max(total, listed)} open postings in {place} are chasing the same profile."
        )
    if employers >= MANY_EMPLOYERS:
        return "Competitive", f"{employers} employers are advertising for the same profile in {place}."
    if total < min_postings:  # the search was cut short: few ads read is not few ads open
        return "Competitive", (
            f"A cautious default, not a finding: the search was cut short after {total} relevant "
            f"postings in {place}, too few to rate this market."
        )
    return "Favourable", f"Only {employers} named employers are competing for this profile in {place}."


def analyse(
    postings: list[Posting],
    skills_by_posting: dict[str, list[str]],
    *,
    country: str,
    place: str,
    max_days_old: int,
    listed: int,
    area_widened: bool,
    search_cut_short: bool,
    min_postings: int,
    snippets_only: bool = False,
    now: Optional[datetime] = None,
) -> MarketStats:
    """Turn postings into facts, each carrying the ids of the postings behind it."""
    now = now or datetime.now(timezone.utc)
    total, ids, local = len(postings), [p.id for p in postings], not area_widened
    facts: list[Fact] = []

    def add(fact_id: str, text: str, backing: list[str], consistent: bool = True) -> None:
        tag = confidence(len(backing), len(backing) / total if total else 0, consistent, local)
        facts.append(Fact(id=fact_id, text=text, posting_ids=backing, confidence=tag))

    # `listed` is the largest match count of any one search: overlapping totals cannot be added.
    text = f"{total} relevant postings found in {place} from the last {max_days_old} days."
    if listed > LARGER_MARKET * total:
        text += f" The largest single search for this role lists {listed}, so the market may exceed this sample."
    add("demand", text, ids)

    ages = {p.id: age for p in postings if (age := _age_days(p, now)) is not None}
    if ages:
        fresh = sum(age <= 7 for age in ages.values())
        add(
            "recency",
            f"{_share(fresh, len(ages))} were posted in the last 7 days; "
            f"the median ad is {round(median(ages.values()))} days old.",
            list(ages),
        )

    names: dict[str, str] = {}
    employers: Counter = Counter()
    for p in postings:
        if p.company:
            key = p.company.lower().strip()
            names.setdefault(key, p.company.strip())
            employers[key] += 1
    top_employers = [(names[k], n) for k, n in employers.most_common(5)]
    if employers:
        listing = ", ".join(f"{name} ({n})" for name, n in top_employers)
        add(
            "employers",
            f"{len(employers)} named employers are hiring. Most ads: {listing}.",
            [p.id for p in postings if p.company],
        )

    pay = pay_stats(postings, country)
    usable = len(pay.posting_ids)
    if total:
        add(
            "pay_disclosure",
            f"{_share(pay.disclosed, total)} postings disclose pay; {usable} of those are usable.",
            ids,
        )
    if pay.median is not None:
        text, consistent = f"Median annual pay is {pay.currency} {pay.median:,}", False
        if pay.q1 is not None and pay.q3 is not None:
            text += f", with the middle 50% between {pay.currency} {pay.q1:,} and {pay.currency} {pay.q3:,}"
            consistent = (pay.q3 - pay.q1) / pay.median <= MAX_CONSISTENT_IQR
        add("pay_level", f"{text}, based on {usable} postings.", pay.posting_ids, consistent)

    # Skills: a set of keys per posting means each posting counts once, whatever it repeats.
    labels: dict[str, str] = {}
    keys_by_posting: dict[str, set[str]] = {}
    for i in ids:
        if i in skills_by_posting:
            skills = [canonical_skill(s) for s in skills_by_posting[i]]
            keys_by_posting[i] = {skill_key(s) for s in skills}
            for s in skills:
                labels.setdefault(skill_key(s), s)
    # The model finds which skills matter; code then checks every ad for each one by name.
    for p in postings:
        if p.id in keys_by_posting:
            text = f"{p.title} {p.description}"
            keys_by_posting[p.id] |= {k for k, label in labels.items() if names_skill(text, label)}
    counts = Counter(key for keys in keys_by_posting.values() for key in keys)
    top = counts.most_common(TOP_N)
    top_skills = [(labels[key], n) for key, n in top]
    if top_skills:
        top_keys = {key for key, _ in top}
        listing = ", ".join(f"{s} ({n})" for s, n in top_skills)
        add(
            "skills",
            f"Most-requested skills, by postings naming them: {listing}. "
            + (
                f"Read from {len(keys_by_posting)} short ad extracts, so true demand is higher."
                if snippets_only
                else f"Read from {len(keys_by_posting)} full job descriptions."
            ),
            [i for i, keys in keys_by_posting.items() if keys & top_keys],
        )

    outlook, reason = hiring_outlook(
        total, listed, len(employers), min_postings, search_cut_short, place
    )
    return MarketStats(
        postings=total, analysed=len(keys_by_posting), facts=facts, pay=pay,
        top_employers=top_employers, top_skills=top_skills,
        outlook=outlook, outlook_reason=reason,
    )


def _share(n: int, of: int) -> str:
    return f"{n} of {of} ({round(100 * n / of)}%)"


def _age_days(posting: Posting, now: datetime) -> Optional[int]:
    try:
        created = datetime.fromisoformat(posting.created or "")
    except ValueError:
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return max((now - created).days, 0)
