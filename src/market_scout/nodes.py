"""Graph nodes and routing functions. Nodes return only the state fields they change."""

import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import Send, interrupt

from . import prompts
from .analysis import analyse, canonical_skill, mentions
from .brief import assemble, draft_problems, fallback_draft
from .config import (
    MAX_BROADEN,
    MAX_CALLS_PER_ROUND,
    MAX_CLARIFY_ROUNDS,
    MAX_TOOL_ROUNDS,
    MIN_RELEVANT_POSTINGS,
    TARGET_POSTINGS,
)
from .jobs_api import JobsAPIError, JobsAuthError, JobsBudgetError, JobsClient
from .llm import LLM, LLMError
from .models import (
    BatchSkills,
    BriefDraft,
    Clarification,
    ClarityAssessment,
    Posting,
    RelevanceVerdict,
    RunNotes,
    SearchPlan,
    SearchRecord,
)
from .state import BatchInput, ScoutState
from .tools import make_search_tool

CAP_NOTE = "Stopped searching early: the run's API call limit was reached."
RELEVANCE_BATCH = 50
SKILLS_BATCH = 20        # full ads are long; small batches keep every posting labelled
MAX_AD_CHARS = 12000     # longer than nearly every ad


class Nodes:
    def __init__(self, llm: LLM, client: JobsClient):
        self._llm = llm
        self._client = client
        self._search = make_search_tool(client)

    # --- Steps 1-2: intake and clarify ------------------------------------

    def intake(self, state: ScoutState) -> dict:
        """Tidy the input and initialise the counters that routing depends on."""
        request = state["request"]
        cleaned = request.model_copy(
            update={"role": request.role.strip(), "location": request.location.strip()}
        )
        return {
            "request": cleaned,
            "clarify_rounds": 0,
            "broaden_count": 0,
            "tool_rounds": 0,
            "budget_spent": False,
        }

    def assess_clarity(self, state: ScoutState) -> dict:
        """Decide whether to ask. Questions are written here, not in ask_user, because
        LangGraph re-runs an interrupted node from its first line on resume."""
        can_ask = state["clarify_rounds"] < MAX_CLARIFY_ROUNDS
        history = "\n".join(
            f"Q: {c.question}\nA: {c.answer or '(no answer)'}" for c in state.get("clarifications", [])
        )
        system = prompts.CLARIFY if can_ask else f"{prompts.CLARIFY}\n\n{prompts.CLARIFY_FINAL}"
        verdict = self._llm.structured(
            ClarityAssessment,
            [
                SystemMessage(system),
                HumanMessage(
                    f"Request: {state['request'].model_dump_json(exclude_none=True)}\n"
                    f"Answers so far:\n{history or '(none)'}"
                ),
            ],
        )
        request = verdict.request
        questions = [q.strip() for q in verdict.questions if q.strip()][:3]

        if not can_ask:
            is_clear = True
        elif request.country is None:
            # Nothing can be searched without a supported country, whatever the model said.
            is_clear = False
            questions = questions or [
                "Which country should I search? I cover Australia, Austria, Belgium, Brazil, Canada, "
                "France, Germany, India, Italy, Mexico, the Netherlands, New Zealand, Poland, "
                "Singapore, South Africa, Spain, Switzerland, the UK and the US."
            ]
        else:
            is_clear = verdict.is_clear or not questions

        if not is_clear:
            # Assumptions are provisional until the user has answered, so do not record them.
            return {"request": request, "is_clear": False, "pending_questions": questions}
        update = {
            "request": request,
            "is_clear": True,
            "pending_questions": [],
            "assumptions": verdict.assumptions,
        }
        if request.country is None:
            update["error"] = "No supported country could be identified, so there is nothing to search."
        return update

    def ask_user(self, state: ScoutState) -> dict:
        """Pause. The value passed to Command(resume=...) becomes `answers`."""
        questions = state["pending_questions"]
        answers = interrupt({"questions": questions})
        if isinstance(answers, str):
            answers = [answers]
        answers = [str(a).strip() for a in answers][: len(questions)]
        answers += [""] * (len(questions) - len(answers))
        return {
            "clarifications": [
                Clarification(question=q, answer=a) for q, a in zip(questions, answers)
            ],
            "clarify_rounds": state["clarify_rounds"] + 1,
            "pending_questions": [],
        }

    # --- Step 3: plan and gather ------------------------------------------

    def plan_search(self, state: ScoutState) -> dict:
        request = state["request"]
        plan = self._llm.structured(
            SearchPlan,
            [SystemMessage(prompts.PLAN), HumanMessage(request.model_dump_json(exclude_none=True))],
        ).model_copy(update={"target_postings": TARGET_POSTINGS})
        return {
            "plan": plan,
            "tool_rounds": 0,
            "messages": [HumanMessage(_search_brief(plan, request.country, plan.titles))],
        }

    def search_agent(self, state: ScoutState) -> dict:
        """The model picks the searches. The first turn of each attempt must call the tool."""
        reply = self._llm.call_tools(
            [SystemMessage(prompts.SEARCH), *state["messages"]],
            [self._search],
            required=state["tool_rounds"] == 0,
        )
        return {"messages": [reply], "tool_rounds": state["tool_rounds"] + 1}

    def run_searches(self, state: ScoutState) -> dict:
        """Execute the model's tool calls. Failures go back to the model as messages."""
        attempt = state["broaden_count"] + 1
        messages, log, found = [], [], {}
        budget_spent = False
        for index, call in enumerate(state["messages"][-1].tool_calls):
            record = SearchRecord(attempt=attempt, args=call["args"])
            if index >= MAX_CALLS_PER_ROUND:
                # Every tool call needs a reply, even one we decline to run.
                messages.append(_tool_error(call, "Not run: too many searches in one turn."))
                continue
            try:
                message = self._search.invoke({**call, "type": "tool_call"})
            except JobsAuthError:
                raise  # bad keys: no retry or wider search can fix this
            except Exception as exc:  # API failure or invalid arguments from the model
                budget_spent = budget_spent or isinstance(exc, JobsBudgetError)
                record.error = str(exc)
                messages.append(_tool_error(call, f"Search failed: {exc}"))
            else:
                postings: list[Posting] = message.artifact["postings"]
                record.returned = len(postings)
                record.total_available = message.artifact["total"]
                found.update({p.id: p for p in postings})
                # Postings now live in state; keep the message history small.
                messages.append(message.model_copy(update={"artifact": None}))
            log.append(record)
        update = {"messages": messages, "search_log": log, "postings": found}
        if budget_spent:
            update["budget_spent"] = True
            update["assumptions"] = [CAP_NOTE]
        return update

    def finish_pages(self, state: ScoutState) -> dict:
        """Read every page of the search for the exact role, up to the target. The model picks
        the searches but sometimes stops early, and a skipped page changes the pay figures."""
        if state["budget_spent"]:
            return {}
        request, plan = state["request"], state["plan"]
        attempt = state["broaden_count"] + 1
        args = {
            "country": request.country, "title": request.role, "where": plan.location,
            "max_days_old": plan.max_days_old,
        }
        done = {
            s.args.get("page", 1): s
            for s in state.get("search_log", [])
            if s.attempt == attempt and not s.error and _same_search(s.args, args)
        }
        log, found, budget_spent = [], {}, False
        for page in range(1, MAX_CALLS_PER_ROUND + 1):  # enough pages to reach the target
            if page not in done:
                record = SearchRecord(attempt=attempt, args={**args, "page": page})
                log.append(record)
                try:
                    postings, record.total_available = self._client.search(**record.args)
                except JobsAuthError:
                    raise
                except JobsAPIError as exc:
                    record.error = str(exc)
                    budget_spent = isinstance(exc, JobsBudgetError)
                    break
                record.returned = len(postings)
                found.update({p.id: p for p in postings})
                done[page] = record
            read = sum(s.returned for s in done.values())
            if not done[page].returned or read >= min(
                done[page].total_available or 0, plan.target_postings
            ):
                break
        update = {"search_log": log, "postings": found}
        if budget_spent:
            update["budget_spent"] = True
            update["assumptions"] = [CAP_NOTE]
        return update

    def filter_postings(self, state: ScoutState) -> dict:
        """Judge relevance of new postings, then drop re-posted duplicates. Titles that name
        the role are accepted by rule, so the same postings always give the same figures; the
        model judges only the rest."""
        postings = state.get("postings", {})
        judged = state.get("relevance", {})
        request = state["request"]
        new = [p for p in postings.values() if p.id not in judged]
        verdicts: dict[str, bool] = {}
        if not request.seniority:  # with a seniority, every title needs a closer look
            verdicts = {p.id: True for p in new if names_role(p.title, request.role)}
            new = [p for p in new if p.id not in verdicts]
        fell_back = False
        for start in range(0, len(new), RELEVANCE_BATCH):
            batch = new[start : start + RELEVANCE_BATCH]
            try:
                relevant = self._judge(state, batch)
            except LLMError:
                fell_back = True
                relevant = {p.id for p in batch if _title_matches(p.title, state["plan"])}
            verdicts.update({p.id: p.id in relevant for p in batch})

        merged = {**judged, **verdicts}
        kept = _drop_reposts([p for p in postings.values() if merged[p.id]])
        update = {"relevance": verdicts, "relevant_ids": [p.id for p in kept], "error": None}
        if fell_back:
            update["assumptions"] = [
                "Some postings were judged relevant by title keywords because the model was unavailable."
            ]
        log = state.get("search_log", [])
        if not kept and log and all(s.error for s in log):
            # An outage is not evidence of a thin market, so do not write a brief about it.
            update["error"] = (
                f"Every job search failed, so there is no evidence to report. Last problem: {log[-1].error}"
            )
        return update

    def _judge(self, state: ScoutState, batch: list[Posting]) -> set[str]:
        # Short numbers instead of long ids: fewer tokens, and nothing to mistype.
        listing = "\n".join(
            f"{n}. {p.title} | {p.description[:150]}" for n, p in enumerate(batch, 1)
        )
        verdict = self._llm.structured(
            RelevanceVerdict,
            [
                SystemMessage(prompts.RELEVANCE),
                HumanMessage(
                    f"Requested: {state['request'].model_dump_json(exclude_none=True)}\n\n"
                    f"Postings:\n{listing}"
                ),
            ],
        )
        by_number = {v.n: v.relevant for v in verdict.verdicts}
        missing = [n for n in range(1, len(batch) + 1) if n not in by_number]
        if len(missing) > len(batch) // 10:
            raise LLMError(f"No verdict for {len(missing)} of {len(batch)} postings")
        return {p.id for n, p in enumerate(batch, 1) if by_number.get(n)}

    def broaden_search(self, state: ScoutState) -> dict:
        """Widen in a fixed order: first titles and dates, then the area. Changing the
        place last keeps the pay evidence local for as long as possible."""
        plan, count = state["plan"], state["broaden_count"] + 1
        if count == 1:
            plan = plan.model_copy(update={"max_days_old": 90})
            titles = [*plan.titles, *plan.broader_titles]
            note = "Widened the search to adjacent titles and the last 90 days: too few postings."
        else:
            plan = plan.model_copy(update={"location": plan.broader_location})
            titles = [*plan.titles, *plan.broader_titles]
            note = f"Widened the search area to {plan.location}: still too few postings."
        return {
            "plan": plan,
            "broaden_count": count,
            "tool_rounds": 0,
            "assumptions": [note],
            "messages": [
                HumanMessage(
                    "Too few relevant postings. Search again with this wider plan.\n"
                    + _search_brief(plan, state["request"].country, titles)
                )
            ],
        }

    # --- Step 4: analyse ---------------------------------------------------

    def analyse_batch(self, task: BatchInput) -> dict:
        """Label one batch of postings with skills. Batches run in parallel through Send."""
        batch = task["batch"]
        listing = "\n\n".join(f"{n}. {p.title}\n{p.description[:MAX_AD_CHARS]}" for n, p in enumerate(batch, 1))
        try:
            result = self._llm.structured(
                BatchSkills, [SystemMessage(prompts.SKILLS), HumanMessage(listing)], fast=True
            )
        except LLMError:
            return {}  # these postings stay unanalysed, and the brief reports the shortfall
        found: dict[str, list[str]] = {}
        for item in result.postings:
            if 1 <= item.n <= len(batch):
                posting = batch[item.n - 1]
                text = f"{posting.title} {posting.description}"
                # Drop anything the model cannot point to in the ad itself.
                found[posting.id] = [
                    canonical_skill(s.name) for s in item.skills if mentions(text, s.as_written)
                ]
        return {"skills": found}

    def aggregate(self, state: ScoutState) -> dict:
        """Merge the batches and compute every figure. No model involved."""
        plan, log = state["plan"], state.get("search_log", [])
        stats = analyse(
            [state["postings"][i] for i in state["relevant_ids"]],
            state.get("skills", {}),
            country=state["request"].country,
            place=plan.location,
            max_days_old=plan.max_days_old,
            # Only searches for the role itself say how large its market is.
            listed=max(
                (
                    s.total_available or 0
                    for s in log
                    if names_role(s.args.get("title", ""), state["request"].role)
                ),
                default=0,
            ),
            area_widened=state["broaden_count"] >= MAX_BROADEN,
            search_cut_short=state["budget_spent"] or any(s.error for s in log),
            min_postings=MIN_RELEVANT_POSTINGS,
            snippets_only=self._client.snippets_only,
        )
        return {"stats": stats}

    # --- Step 5: the brief -------------------------------------------------

    def write_brief(self, state: ScoutState) -> dict:
        """The model words the brief; code supplies and checks every figure in it."""
        request, stats = state["request"], state["stats"]
        assumptions = list(state.get("assumptions", []))
        draft = self._draft(state)
        if draft is None:
            draft = fallback_draft(stats, request.role)
            assumptions.append("Wording comes straight from the figures: no model draft passed the checks.")
        notes = RunNotes(
            clarifications=state.get("clarifications", []),
            fetched=len(state.get("postings", {})),
            relevant=stats.postings,
            analysed=stats.analysed,
            searches=state.get("search_log", []),
            assumptions=assumptions,
            limitations=_limitations(state, self._client),
            source=self._client.source,
        )
        relevant = {i: state["postings"][i] for i in state["relevant_ids"]}
        return {"brief": assemble(draft, stats, notes, relevant, request.role, request.location)}

    def _draft(self, state: ScoutState) -> BriefDraft | None:
        """Two tries at a draft that passes the checks, telling the model what was wrong."""
        request, stats = state["request"], state["stats"]
        facts = "\n".join(f"[{f.id}] ({f.confidence} confidence) {f.text}" for f in stats.facts)
        messages = [
            SystemMessage(prompts.BRIEF),
            HumanMessage(
                f"Request: {request.model_dump_json(exclude_none=True)}\n\nFacts:\n{facts}\n\n"
                f"Hiring outlook: {stats.outlook}. {stats.outlook_reason}"
            ),
        ]
        context = f"{request.role} {request.location} {request.seniority or ''}"
        correction = []
        for _ in range(2):
            try:
                draft = self._llm.structured(BriefDraft, messages + correction)
            except LLMError:
                return None
            problems = draft_problems(draft, stats, context)
            if not problems:
                return draft
            correction = [
                HumanMessage("Your last draft was rejected. Fix this: " + "; ".join(problems))
            ]
        return None


# --- Routing: every decision the graph makes ------------------------------


def route_clarity(state: ScoutState) -> str:
    if state.get("error"):
        return "stop"
    return "clear" if state["is_clear"] else "unclear"


def route_agent(state: ScoutState) -> str:
    return "search" if state["messages"][-1].tool_calls else "done"


def route_after_search(state: ScoutState) -> str:
    """Let the model page further until it hits the target or its turn limit."""
    if state["budget_spent"] or state["tool_rounds"] >= MAX_TOOL_ROUNDS:
        return "done"
    if len(state.get("postings", {})) >= state["plan"].target_postings:
        return "done"
    return "continue"


def route_enough(state: ScoutState) -> str | list[Send]:
    """Broaden, stop, or fan the postings out to parallel analysis batches."""
    ids = state["relevant_ids"]
    can_broaden = state["broaden_count"] < MAX_BROADEN and not state["budget_spent"]
    if len(ids) < MIN_RELEVANT_POSTINGS and can_broaden:
        return "broaden_search"
    if state.get("error"):
        return END
    if not ids:
        return "aggregate"  # nothing to label, but the brief should still say so
    postings = [state["postings"][i] for i in ids]
    return [
        Send("analyse_batch", {"batch": postings[i : i + SKILLS_BATCH]})
        for i in range(0, len(postings), SKILLS_BATCH)
    ]


# --- Helpers --------------------------------------------------------------


def _search_brief(plan: SearchPlan, country: str, titles: list[str]) -> str:
    return (
        f"Country: {country}\nWhere: {plan.location}\nTitles: {', '.join(titles)}\n"
        f"Max days old: {plan.max_days_old}\nTarget postings: {plan.target_postings}"
    )


def _same_search(a: dict, b: dict) -> bool:
    """True if two sets of search arguments differ only in page, case or spacing."""

    def key(args: dict) -> tuple:
        text = [str(args.get(k) or "").lower().strip() for k in ("country", "title", "where")]
        return (*text, args.get("max_days_old", 30))

    return key(a) == key(b)


def _tool_error(call: dict, text: str) -> ToolMessage:
    return ToolMessage(text, tool_call_id=call["id"], name=call["name"], status="error")


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#]+", text.lower()))


def _title_matches(title: str, plan: SearchPlan) -> bool:
    return any(_words(t) <= _words(title) for t in [*plan.titles, *plan.broader_titles])


def _drop_reposts(postings: list[Posting]) -> list[Posting]:
    """Same title, employer and place under different ids is one job. Keep the copy with
    disclosed pay. Postings with no employer cannot be matched safely, so all are kept."""
    kept: dict[tuple, Posting] = {}
    for p in postings:
        if p.company:
            key = tuple(" ".join((v or "").lower().split()) for v in (p.title, p.company, p.location))
        else:
            key = (p.id,)
        if key not in kept or (not kept[key].discloses_pay and p.discloses_pay):
            kept[key] = p
    return list(kept.values())


# Jobs about a role rather than in it, e.g. "Data Analyst Recruiter".
_ABOUT_THE_ROLE = {"recruiter", "recruitment", "sourcer", "trainer", "instructor", "teacher", "tutor"}


def names_role(title: str, role: str) -> bool:
    """True if the title contains the role's words together and in order."""
    words, wanted = (re.findall(r"[a-z0-9+#]+", text.lower()) for text in (title, role))
    if not wanted or _ABOUT_THE_ROLE & (set(words) - set(wanted)):
        return False
    return any(words[i : i + len(wanted)] == wanted for i in range(len(words)))


def _limitations(state: ScoutState, client: JobsClient) -> list[str]:
    request, stats = state["request"], state["stats"]
    notes = [
        f"Counts cover one source ({client.source}), not every job ad in the market.",
        "Job ads show employer demand, not how many candidates exist, so the outlook is a proxy.",
    ]
    if client.snippets_only:
        notes.append("Skills come from shortened ad text, so their counts are lower bounds.")
    if stats.analysed < stats.postings:
        notes.append(f"{stats.postings - stats.analysed} postings could not be analysed for skills.")
    if unusable := stats.pay.disclosed - len(stats.pay.posting_ids):
        notes.append(f"{unusable} disclosed salaries were excluded: implausible, too wide a range, or another currency.")
    if request.currency and request.currency.upper() != stats.pay.currency:
        notes.append(
            f"Pay is in {stats.pay.currency}, as advertised, not converted to {request.currency.upper()}."
        )
    if request.work_mode:
        notes.append(f"The search does not filter by work mode, so '{request.work_mode}' was not applied.")
    if any(s.error for s in state.get("search_log", [])) and not state["budget_spent"]:
        notes.append("Some searches failed, so the number of postings is understated.")
    return notes
