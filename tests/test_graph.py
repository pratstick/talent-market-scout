"""Graph and client tests. The model and Adzuna's server are fakes; everything else is real."""

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from market_scout.adzuna import AdzunaClient
from market_scout.graph import build_graph
from market_scout.jobs_api import FailoverClient, JobsAPIError, JobsAuthError
from market_scout.jobspipe import JobsPipeClient
from market_scout.llm import LLMError
from market_scout.models import (
    BatchSkills,
    BriefDraft,
    ClarityAssessment,
    HiringRequest,
    Posting,
    PostingSkills,
    RelevanceVerdict,
    SearchPlan,
    SkillMention,
)
from market_scout.nodes import _drop_reposts, names_role

CFG = {"configurable": {"thread_id": "t"}}
REQUEST = HiringRequest(role="Data Analyst", location="Bangalore")
CLEAR = ClarityAssessment(
    is_clear=True, request=HiringRequest(role="Data Analyst", location="Bangalore", country="in")
)
UNCLEAR = ClarityAssessment(
    is_clear=False,
    request=HiringRequest(role="Engineer", location="Texas", country="us"),
    questions=["Which kind of engineer?", "Whole state or one city?"],
    assumptions=["provisional guess"],
)
PLAN = SearchPlan(
    titles=["Data Analyst"], broader_titles=["BI Analyst"],
    location="Bangalore", broader_location="Karnataka",
)


DRAFT = BriefDraft(
    summary="A busy market.", findings=[], suggested_title="Data Analyst", lead_skills=["PostgreSQL"]
)


class FakeLLM:
    def __init__(self, clarity, relevance="all", calls_per_turn=1):
        self.clarity = list(clarity)
        self.clarity_prompts = []
        self.relevance = relevance
        self.calls_per_turn = calls_per_turn
        self.turns = 0
        self.batches = 0
        self.drafts = [DRAFT]

    def structured(self, schema, messages, fast=False):
        if schema is ClarityAssessment:
            self.clarity_prompts.append(messages[-1].content)
            return self.clarity.pop(0) if len(self.clarity) > 1 else self.clarity[0]
        if schema is SearchPlan:
            return PLAN
        if schema is RelevanceVerdict and self.relevance == "fail":
            raise LLMError("down")
        if schema is BatchSkills:
            self.batches += 1
            count = messages[-1].content.count("Uses Postgres")
            found = [
                SkillMention(as_written="Postgres", name="Postgres"),
                SkillMention(as_written="Rust", name="Rust"),  # invented: not in the ads
            ]
            return BatchSkills(
                postings=[PostingSkills(n=i + 1, skills=found) for i in range(count)]
            )
        if schema is BriefDraft:
            return self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        lines = messages[-1].content.split("Postings:\n")[1].splitlines()
        return RelevanceVerdict(
            verdicts=[{"n": int(line.split(".")[0]), "relevant": True} for line in lines]
        )

    def call_tools(self, messages, tools, required):
        self.turns += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs", "id": f"c{self.turns}-{i}", "type": "tool_call",
                    "args": {"country": "in", "title": "data analyst", "page": min(self.turns, 10)},
                }
                for i in range(self.calls_per_turn)
            ],
        )


def job(i, **extra):
    return {"id": str(i), "title": "Data Analyst", "company": {"display_name": f"Co {i}"},
            "description": "Uses Postgres", **extra}


def client(handler):
    return AdzunaClient(
        "id", "SECRET", http=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None, max_calls=100,
    )


def serving(per_page):
    def handler(request):
        page = int(request.url.path.rsplit("/", 1)[1])
        jobs = [job(page * 1000 + i) for i in range(per_page)]
        return httpx.Response(200, json={"results": jobs, "count": 999})

    return client(handler)


def test_clear_request_skips_the_pause():
    out = build_graph(FakeLLM([CLEAR]), serving(50)).invoke({"request": REQUEST}, CFG)
    assert "__interrupt__" not in out
    assert out["broaden_count"] == 0
    assert len(out["relevant_ids"]) == 100  # stopped at the target, after two pages


def test_pause_resumes_on_the_same_thread_with_answers():
    llm = FakeLLM([UNCLEAR, CLEAR])
    graph = build_graph(llm, serving(50))
    paused = graph.invoke({"request": REQUEST}, CFG)
    assert paused["__interrupt__"][0].value["questions"] == UNCLEAR.questions
    assert graph.get_state(CFG).next == ("ask_user",)

    out = graph.invoke(Command(resume=["Mechanical", "Houston"]), CFG)
    assert [c.answer for c in out["clarifications"]] == ["Mechanical", "Houston"]
    assert len(llm.clarity_prompts) == 2  # resuming did not repeat the first assessment
    assert "Houston" in llm.clarity_prompts[1]
    assert "provisional guess" not in out["assumptions"]


def test_vague_answers_stop_after_two_rounds():
    graph = build_graph(FakeLLM([UNCLEAR]), serving(50))
    graph.invoke({"request": REQUEST}, CFG)
    second = graph.invoke(Command(resume=["dunno"]), CFG)
    assert second["__interrupt__"]
    out = graph.invoke(Command(resume=["", ""]), CFG)
    assert "__interrupt__" not in out
    assert out["clarify_rounds"] == 2
    assert out["assumptions"] == ["provisional guess"]
    assert len(out["clarifications"]) == 4


def test_unsupported_country_asks_then_stops_cleanly():
    nowhere = ClarityAssessment(is_clear=True, request=HiringRequest(role="Nurse", location="Dubai"))
    graph = build_graph(FakeLLM([nowhere]), serving(50))
    assert "Which country" in graph.invoke({"request": REQUEST}, CFG)["__interrupt__"][0].value["questions"][0]
    graph.invoke(Command(resume=["Dubai"]), CFG)
    out = graph.invoke(Command(resume=["Dubai"]), CFG)
    assert out["error"] and "plan" not in out


def test_thin_market_broadens_exactly_twice_then_continues():
    out = build_graph(FakeLLM([CLEAR]), serving(1)).invoke({"request": REQUEST}, CFG)
    assert out["broaden_count"] == 2
    assert out["plan"].location == "Karnataka" and out["plan"].max_days_old == 90
    assert {s.attempt for s in out["search_log"]} == {1, 2, 3}
    assert len(out["assumptions"]) == 2


def test_api_outage_finishes_with_errors_logged_and_no_key_leak():
    def down(request):
        raise httpx.ReadTimeout("slow", request=request)

    out = build_graph(FakeLLM([CLEAR]), client(down)).invoke({"request": REQUEST}, CFG)
    assert out["relevant_ids"] == []
    assert "Every job search failed" in out["error"] and "brief" not in out
    assert all("timed out" in s.error for s in out["search_log"])
    assert "SECRET" not in str(out)


def test_excess_parallel_calls_are_declined_but_answered():
    out = build_graph(FakeLLM([CLEAR], calls_per_turn=8), serving(50)).invoke({"request": REQUEST}, CFG)
    first_turn = [m for m in out["messages"] if getattr(m, "tool_call_id", "").startswith("c1-")]
    assert len(first_turn) == 8
    assert sum("Not run" in m.content for m in first_turn) == 2


def test_relevance_falls_back_to_titles():
    """Word order differs from the role, so the rule passes these on to the (failing) model."""
    jobs = [job(i, title="Analyst, Data") for i in range(50)]
    api = client(lambda r: httpx.Response(200, json={"results": jobs, "count": 50}))
    out = build_graph(FakeLLM([CLEAR], relevance="fail"), api).invoke({"request": REQUEST}, CFG)
    assert len(out["relevant_ids"]) == 50
    assert "keywords" in out["assumptions"][0]


def test_client_retries_rate_limit_then_succeeds():
    replies = [httpx.Response(429, headers={"retry-after": "1"}), httpx.Response(200, json={"results": [job(1)], "count": 1})]
    postings, total = client(lambda r: replies.pop(0)).search("in", "data analyst")
    assert (len(postings), total) == (1, 1)


def test_bad_keys_fail_immediately():
    seen = []
    with pytest.raises(JobsAuthError) as err:
        client(lambda r: seen.append(1) or httpx.Response(401)).search("in", "x")
    assert len(seen) == 1 and "SECRET" not in str(err.value)


@pytest.mark.parametrize("body", [{"json": {}}, {"json": []}, {"text": "<html>"}])
def test_malformed_response_is_an_adzuna_error(body):
    with pytest.raises(JobsAPIError):
        client(lambda r: httpx.Response(200, **body)).search("in", "x")


def test_messy_records_are_parsed_or_skipped():
    rows = [{"id": 1}, {"id": 2, "title": "A", "company": None, "salary_min": "n/a"},
            {"id": 3, "title": "B", "salary_min": 5, "salary_is_predicted": "1"}]
    postings, _ = client(lambda r: httpx.Response(200, json={"results": rows})).search("in", "x")
    assert [p.id for p in postings] == ["adzuna:2", "adzuna:3"]
    assert postings[0].salary_min is None and postings[1].salary_is_predicted


def test_reposts_collapse_to_the_copy_with_pay():
    a = Posting(id="1", title="Data Analyst", company="Acme", location="Pune")
    b = Posting(id="2", title="data  analyst", company="ACME", location="Pune", salary_min=10)
    anon = [Posting(id=i, title="Data Analyst") for i in ("3", "4")]
    assert [p.id for p in _drop_reposts([a, b, *anon])] == ["2", "3", "4"]


def test_call_cap_counts_retries_and_stops_the_run():
    c = AdzunaClient(
        "id", "SECRET", sleep=lambda s: None, max_calls=2,
        http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),
    )
    out = build_graph(FakeLLM([CLEAR]), c).invoke({"request": REQUEST}, CFG)
    assert c.calls_made == 2
    assert out["budget_spent"] and out["broaden_count"] == 0
    assert any("call limit" in a for a in out["assumptions"])


def test_cache_saves_calls_hides_keys_and_survives_damage(tmp_path):
    def make():
        ok = lambda r: httpx.Response(200, json={"results": [job(1)], "count": 1})
        http = httpx.Client(transport=httpx.MockTransport(ok))
        return AdzunaClient("id", "SECRET", http=http, cache_dir=tmp_path)

    first, second, third = make(), make(), make()
    assert first.search("in", "data analyst") == second.search("in", "data analyst")
    assert (first.calls_made, second.calls_made) == (1, 0)
    second.search("in", "data analyst", page=2)
    assert second.calls_made == 1  # a different search is a different entry
    for f in tmp_path.iterdir():
        assert "SECRET" not in f.name + f.read_text()
        f.write_text("{broken")
    third.search("in", "data analyst")
    assert third.calls_made == 1


def test_calls_are_paced_to_the_minute_limit():
    now, waits = [0.0], []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    ok = lambda r: httpx.Response(200, json={"results": [], "count": 0})
    c = AdzunaClient(
        "id", "SECRET", http=httpx.Client(transport=httpx.MockTransport(ok)),
        sleep=sleep, clock=lambda: now[0],
    )
    for page in range(1, 7):
        c.search("in", "x", page=page)
        now[0] += 10
    assert waits == [10]  # the sixth call waits until the first is a minute old


def test_jobspipe_request_and_parsing():
    import json

    sent = []
    rows = [
        {"id": "a", "job_title": "Data Analyst", "company": "Co", "salary_type": "observed",
         "min_annual_salary": 10, "max_annual_salary": 20, "salary_currency": "USD"},
        {"id": "b", "job_title": "Data Analyst", "salary_type": "estimated", "min_annual_salary": 10},
        {"id": "c"},
    ]

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"data": rows, "metadata": {"total_results": 31}})

    c = JobsPipeClient("SECRET", http=httpx.Client(transport=httpx.MockTransport(handler)))
    postings, total = c.search("in", "Data Analyst", "Bengaluru, India", 30, 2)
    assert total == 31 and [p.id for p in postings] == ["jobspipe:a", "jobspipe:b"]
    assert [p.discloses_pay for p in postings] == [True, False]  # an estimate is not disclosure
    assert sent[0]["job_location_or"] == ["bangalore", "bengaluru"]
    assert sent[0]["offset"] == 25 and "linkedin" not in sent[0]["source_or"]
    c.search("in", "Data Analyst", "India")
    assert "job_location_or" not in sent[1]  # a country name is not a city


def test_titles_naming_the_role_are_accepted_by_rule():
    assert names_role("Sr. Mechanical Engineer, Mechanisms (Starmind)", "Mechanical Engineer")
    assert not names_role("Mechanical Design Engineer", "Mechanical Engineer")  # left to the model
    assert not names_role("Data Analyst Recruiter", "Data Analyst")
    assert names_role("Technical Recruiter", "Recruiter")
    assert not names_role("Data Engineer", "")


def test_market_size_ignores_searches_for_other_roles():
    def handler(request):
        other = "bi analyst" in str(request.url.params["title_only"])
        return httpx.Response(200, json={"results": [job(1)], "count": 5000 if other else 1})

    class OtherTitle(FakeLLM):
        def call_tools(self, messages, tools, required):
            reply = super().call_tools(messages, tools, required)
            if self.turns > 1:
                reply.tool_calls[0]["args"]["title"] = "BI Analyst"
            return reply

    out = build_graph(OtherTitle([CLEAR]), client(handler)).invoke({"request": REQUEST}, CFG)
    assert "5000" not in out["stats"].facts[0].text + out["stats"].outlook_reason


def test_failover_switches_once_and_names_the_backup():
    calls = []

    def out_of_credits(request):
        calls.append(1)
        return httpx.Response(402)

    main = JobsPipeClient("K", http=httpx.Client(transport=httpx.MockTransport(out_of_credits)))
    both = FailoverClient(main, serving(50))
    assert len(both.search("in", "data analyst")[0]) == 50
    both.search("in", "data analyst", page=2)
    assert len(calls) == 1  # the failed source is not asked again
    assert both.snippets_only and "Adzuna" in both.source and "JobsPipe" not in both.source


def test_backup_is_untouched_while_the_main_source_works():
    ok = lambda r: httpx.Response(200, json={"data": [], "metadata": {"total_results": 0}})
    main = JobsPipeClient("K", http=httpx.Client(transport=httpx.MockTransport(ok)))
    backup = serving(50)
    both = FailoverClient(main, backup)
    both.search("in", "data analyst")
    assert backup.calls_made == 0 and both.source == main.source


def paged(total, size=50):
    """A server holding `total` matching jobs, served `size` at a time."""

    def handler(request):
        start = (int(request.url.path.rsplit("/", 1)[1]) - 1) * size
        jobs = [job(i) for i in range(start, min(start + size, total))]
        return httpx.Response(200, json={"results": jobs, "count": total})

    return client(handler)


class StopsEarly(FakeLLM):
    """Reads the first page of the planned search, then decides it is finished."""

    def call_tools(self, messages, tools, required):
        if not required:
            return AIMessage(content="done")
        reply = super().call_tools(messages, tools, required)
        reply.tool_calls[0]["args"] = {"country": "in", "title": "data analyst", "where": "Bangalore"}
        return reply


@pytest.mark.parametrize("total,expected,calls", [(57, 57, 2), (40, 40, 1), (5000, 100, 2)])
def test_unread_pages_are_finished_up_to_the_target(total, expected, calls):
    api = paged(total)
    out = build_graph(StopsEarly([CLEAR]), api).invoke({"request": REQUEST}, CFG)
    assert len(out["relevant_ids"]) == expected
    assert api.calls_made == calls  # the page the model already read is not fetched again


def test_the_exact_role_is_searched_even_if_the_model_does_not():
    class WrongTitle(StopsEarly):
        def call_tools(self, messages, tools, required):
            reply = super().call_tools(messages, tools, required)
            for call in reply.tool_calls:
                call["args"]["title"] = "BI Analyst"
            return reply

    out = build_graph(WrongTitle([CLEAR]), paged(57)).invoke({"request": REQUEST}, CFG)
    assert [s.args["title"] for s in out["search_log"]] == ["BI Analyst", "Data Analyst", "Data Analyst"]
