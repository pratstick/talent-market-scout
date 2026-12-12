"""Checks the model's draft against the facts, assembles the brief, and renders Markdown."""

import re

from .analysis import skill_key
from .models import (
    BriefDraft,
    EvidencePosting,
    Insight,
    MarketBrief,
    MarketStats,
    Posting,
    Recommendations,
    RunNotes,
    SalaryBand,
)

_NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
MAX_LEAD_SKILLS = 6


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def draft_problems(draft: BriefDraft, stats: MarketStats, context: str) -> list[str]:
    """Reasons to reject the draft. The key check: no number that the facts do not contain."""
    facts = {f.id: f for f in stats.facts}
    given = numbers(context)
    allowed = given | numbers(stats.outlook_reason)
    for fact in facts.values():
        allowed |= numbers(fact.text)

    problems = []
    if extra := numbers(draft.summary) - allowed:
        problems.append(f"summary uses numbers that are not in the facts: {sorted(extra)}")
    for item in draft.findings:
        if item.fact_id not in facts:
            problems.append(f"unknown fact_id {item.fact_id!r}")
        elif extra := numbers(item.finding) - numbers(facts[item.fact_id].text) - given:
            problems.append(f"finding {item.fact_id} uses numbers not in its fact: {sorted(extra)}")
    return problems


def fallback_draft(stats: MarketStats, role: str) -> BriefDraft:
    """Plain wording taken straight from the facts, used if the model's draft is unusable."""
    return BriefDraft(
        summary=" ".join([*(f.text for f in stats.facts[:1]), stats.outlook_reason]),
        findings=[],
        suggested_title=role,
        lead_skills=[],
    )


def assemble(
    draft: BriefDraft,
    stats: MarketStats,
    notes: RunNotes,
    postings: dict[str, Posting],
    role: str,
    location: str,
) -> MarketBrief:
    """Combine the model's wording with the computed figures, tags and outlook."""
    wording = {item.fact_id: item.finding for item in draft.findings}
    known = {skill_key(s): s for s, _ in stats.top_skills}
    lead = list(dict.fromkeys(known[k] for s in draft.lead_skills if (k := skill_key(s)) in known))
    lead = lead or list(known.values())

    band, pay = None, stats.pay
    if pay.q1 is not None and pay.q3 is not None:
        band = SalaryBand(
            currency=pay.currency,
            minimum=pay.q1,
            maximum=pay.q3,
            based_on_postings=len(pay.posting_ids),
            confidence=next(f.confidence for f in stats.facts if f.id == "pay_level"),
        )
    return MarketBrief(
        role=role,
        location=location,
        summary=draft.summary,
        insights=[
            Insight(
                topic=f.id,
                finding=wording.get(f.id, f.text),
                evidence=f.text,
                confidence=f.confidence,
                postings_behind_it=len(f.posting_ids),
                posting_ids=f.posting_ids,
            )
            for f in stats.facts
        ],
        recommendations=Recommendations(
            job_title=draft.suggested_title, salary_band=band, lead_skills=lead[:MAX_LEAD_SKILLS]
        ),
        hiring_outlook=stats.outlook,
        outlook_reason=stats.outlook_reason,
        run_notes=notes,
        evidence=[
            EvidencePosting(id=i, title=p.title, company=p.company, location=p.location, url=p.url)
            for i, p in postings.items()
        ],
    )


def to_markdown(brief: MarketBrief) -> str:
    rec, notes = brief.recommendations, brief.run_notes
    if band := rec.salary_band:
        pay = (
            f"{band.currency} {band.minimum:,} to {band.maximum:,} a year "
            f"(middle 50% of {band.based_on_postings} postings, {band.confidence} confidence)"
        )
    else:
        pay = "Not enough disclosed pay to recommend a band"
    lines = [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        brief.summary,
        "",
        f"**Hiring outlook: {brief.hiring_outlook}.** {brief.outlook_reason}",
        "",
        "## Insights",
        "",
        "| Finding | Confidence | Postings |",
        "|---|---|---|",
        *(f"| {_cell(i.finding)} | {i.confidence} | {i.postings_behind_it} |" for i in brief.insights),
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {pay}",
        f"- **Lead with these skills:** {', '.join(rec.lead_skills) or 'Not enough evidence'}",
        "",
        "## Run notes",
        "",
        f"- **Postings:** {notes.fetched} fetched, {notes.relevant} relevant, "
        f"{notes.analysed} analysed for skills",
    ]
    if notes.clarifications:
        lines.append("- **Questions asked:**")
        lines += [f"  - {c.question} **{c.answer or '(no answer)'}**" for c in notes.clarifications]
    else:
        lines.append("- **Questions asked:** none, the request was clear")
    lines.append("- **Searches:**")
    for s in notes.searches:
        result = f"failed: {s.error}" if s.error else f"{s.returned} of {s.total_available} returned"
        where = s.args.get("where") or "whole country"
        lines.append(f"  - \"{s.args.get('title')}\", {where}, page {s.args.get('page', 1)}: {result}")
    for label, items in (("Assumptions", notes.assumptions), ("Limitations", notes.limitations)):
        lines.append(f"- **{label}:**" + ("" if items else " none"))
        lines += [f"  - {item}" for item in items]
    lines += ["", f"Source: {notes.source}. Posting ids and links are in the JSON version.", ""]
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")
