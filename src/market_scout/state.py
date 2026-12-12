"""The graph's typed state. Fields without a reducer are overwritten by each update."""

import operator
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .models import (
    Clarification,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    SearchPlan,
    SearchRecord,
)


def merge_dicts(left: dict, right: dict) -> dict:
    """Keyed merge: the same posting fetched by two searches is stored once."""
    return {**left, **right}


class ScoutState(TypedDict, total=False):
    # Step 1-2: the request and the conversation about it
    request: HiringRequest
    is_clear: bool
    pending_questions: list[str]
    clarifications: Annotated[list[Clarification], operator.add]
    clarify_rounds: int
    assumptions: Annotated[list[str], operator.add]

    # Step 3: searching
    plan: SearchPlan
    messages: Annotated[list[AnyMessage], add_messages]  # search agent <-> tool turns
    tool_rounds: int       # reset for every search attempt
    broaden_count: int
    budget_spent: bool     # the API call cap was hit, so more searching is pointless
    search_log: Annotated[list[SearchRecord], operator.add]
    postings: Annotated[dict[str, Posting], merge_dicts]   # everything fetched, by id
    relevance: Annotated[dict[str, bool], merge_dicts]     # id -> verdict; judged once each
    relevant_ids: list[str]                                # relevant and de-duplicated

    # Steps 4-5: analysis and brief
    skills: Annotated[dict[str, list[str]], merge_dicts]   # id -> skills; parallel batches merge here
    stats: MarketStats
    brief: MarketBrief

    # Set when the run cannot produce a brief
    error: Optional[str]


class BatchInput(TypedDict):
    """What one parallel analyse_batch task receives through Send."""

    batch: list[Posting]
