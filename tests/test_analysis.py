"""The figures, and the checks that stop the model changing them."""

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from test_graph import CFG, CLEAR, DRAFT, REQUEST, FakeLLM, client, serving

from market_scout.analysis import (
    analyse,
    annual_pay,
    canonical_skill,
    confidence,
    hiring_outlook,
    mentions,
    skill_key,
)
from market_scout.brief import draft_problems, to_markdown
from market_scout.graph import build_graph
from market_scout.models import BriefDraft, Posting

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def post(i, **kw):
    return Posting(id=str(i), title="Data Analyst", **kw)


def stats(postings, skills=None, **kw):
    args = {
        "country": "us", "place": "Austin", "max_days_old": 30, "listed": 0,
        "area_widened": False, "search_cut_short": False, "min_postings": 1, "now": NOW,
    }
    return analyse(postings, skills or {}, **{**args, **kw})


@pytest.mark.parametrize(
    "country,low,high,expected",
    [
        ("us", 80_000, 100_000, 90_000),  # annual
        ("us", 40, 50, 93_600),  # hourly
        ("us", 5_000, None, 60_000),  # monthly, one end only
        ("in", 50_000, 50_000, 600_000),  # monthly rupees
        ("in", 300_000, 2_500_000, None),  # range too wide to mean anything
        ("us", 2, 2, None),  # fits no period
        ("us", None, None, None),
    ],
)
def test_pay_is_normalised_to_a_year(country, low, high, expected):
    assert annual_pay(post(1, salary_min=low, salary_max=high), country) == expected


def test_pay_in_another_currency_is_not_mixed_in():
    assert annual_pay(post(1, salary_min=90_000, salary_currency="EUR"), "us") is None
    assert annual_pay(post(1, salary_min=90_000, salary_currency="USD"), "us") == 90_000


def test_estimated_pay_is_not_disclosed_pay():
    s = stats([post(1, salary_min=90_000, salary_is_predicted=True)])
    assert s.pay.disclosed == 0 and s.pay.median is None


def test_median_and_middle_half():
    pay = [50_000, 60_000, 70_000, 80_000, 90_000]
    s = stats([post(i, salary_min=v) for i, v in enumerate(pay)])
    assert (s.pay.q1, s.pay.median, s.pay.q3) == (60_000, 70_000, 80_000)


def test_too_few_salaries_give_no_band():
    s = stats([post(1, salary_min=50_000), post(2, salary_min=60_000)])
    assert s.pay.median == 55_000 and s.pay.q1 is None


def test_skill_variants_merge_and_count_once_per_posting():
    s = stats(
        [post(1), post(2)],
        {"1": ["Postgres", "PostgreSQL", "postgres"], "2": ["Power-BI", "C++", "C#"]},
    )
    assert dict(s.top_skills) == {"PostgreSQL": 1, "Power BI": 1, "C++": 1, "C#": 1}


def test_mentions_the_model_missed_are_counted():
    ads = [post(1, description="CAD and R&D"), post(2, description="Strong CAD skills. Excel at work.")]
    s = stats(ads, {"1": ["CAD", "R", "Excel"], "2": []})
    assert dict(s.top_skills) == {"CAD": 2, "R": 1, "Excel": 1}


def test_skill_must_be_written_in_the_ad():
    assert mentions("Uses Power  BI daily", "power bi")
    assert mentions("C++, SQL", "C++")
    assert not mentions("Django developer", "Go")
    assert skill_key("C") != skill_key("C++")
    assert canonical_skill("  Some   Tool ") == "Some Tool"
    assert canonical_skill("P&IDs") == "P&ID" and canonical_skill("Pandas") == "Pandas"


def test_confidence_thresholds():
    assert confidence(50, 0.5) == "High"
    assert confidence(50, 0.49) == "Medium"
    assert confidence(50, 1, consistent=False) == "Medium"
    assert confidence(50, 1, local=False) == "Medium"
    assert confidence(19, 1) == "Low"


def test_outlook_covers_each_level():
    assert hiring_outlook(5, 5, 4, 30, False, "X")[0] == "Hard to fill"
    assert hiring_outlook(100, 400, 60, 30, False, "X")[0] == "Hard to fill"
    assert hiring_outlook(60, 60, 20, 30, False, "X")[0] == "Competitive"
    assert hiring_outlook(60, 60, 5, 30, False, "X")[0] == "Favourable"


@pytest.mark.parametrize("found", [0, 5, 29])
def test_a_search_cut_short_is_never_called_favourable(found):
    outlook, reason = hiring_outlook(found, found, 4, 30, True, "X")
    assert outlook == "Competitive" and "cut short" in reason
    # Enough postings were read, so the failure does not change the rating.
    assert hiring_outlook(30, 30, 4, 30, True, "X")[0] == "Favourable"


def test_dates_that_are_missing_bad_or_in_the_future():
    future = (NOW + timedelta(hours=5)).isoformat()
    rows = [post(1), post(2, created="soon"), post(3, created=future)]
    recency = next(f for f in stats(rows).facts if f.id == "recency")
    assert recency.posting_ids == ["3"] and "0 days old" in recency.text


def test_invented_numbers_are_caught():
    s = stats([post(i, company=f"C{i}") for i in range(3)])
    ok = BriefDraft(
        summary="3 postings.", findings=[], suggested_title="Data Analyst", lead_skills=[]
    )
    assert draft_problems(ok, s, "") == []
    bad = ok.model_copy(update={"summary": "About 450 postings."})
    assert "450" in draft_problems(bad, s, "")[0]


def test_figures_trace_to_postings_and_batches_merge():
    llm = FakeLLM([CLEAR])
    out = build_graph(llm, serving(50)).invoke({"request": REQUEST}, CFG)
    brief = out["brief"]
    assert llm.batches == 5  # 100 postings in parallel batches of 20
    assert out["stats"].top_skills == [("PostgreSQL", 100)]  # the invented "Rust" is dropped
    known = {e.id for e in brief.evidence}
    for insight in brief.insights:
        assert insight.postings_behind_it == len(insight.posting_ids)
        assert set(insight.posting_ids) <= known
    assert "Not enough disclosed pay" in to_markdown(brief)


def test_rejected_drafts_fall_back_to_the_facts():
    llm = FakeLLM([CLEAR])
    llm.drafts = [DRAFT.model_copy(update={"summary": "Pay rose 77%."})]
    brief = build_graph(llm, serving(50)).invoke({"request": REQUEST}, CFG)["brief"]
    assert "77" not in brief.summary and "100 relevant postings" in brief.summary
    assert any("no model draft" in a for a in brief.run_notes.assumptions)


def test_no_postings_still_gives_a_brief():
    empty = client(lambda r: httpx.Response(200, json={"results": [], "count": 0}))
    brief = build_graph(FakeLLM([CLEAR]), empty).invoke({"request": REQUEST}, CFG)["brief"]
    assert brief.hiring_outlook == "Hard to fill"
    assert all(i.confidence == "Low" for i in brief.insights)
    assert brief.recommendations.salary_band is None


def test_more_than_200_postings():
    s = stats([post(i, company=f"C{i}") for i in range(450)], listed=900)
    assert s.postings == 450 and "900" in s.facts[0].text
