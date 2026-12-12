"""Wires nodes and routing into the StateGraph."""

from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from . import models
from .jobs_api import JobsClient
from .llm import LLM
from .nodes import Nodes, route_after_search, route_agent, route_clarity, route_enough
from .state import ScoutState

# Our own types that the checkpointer may restore from a saved run.
_STATE_MODELS = [
    models.HiringRequest,
    models.Clarification,
    models.SearchPlan,
    models.SearchRecord,
    models.Posting,
    models.Fact,
    models.PayStats,
    models.MarketStats,
    models.RunNotes,
    models.MarketBrief,
]


def make_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=_STATE_MODELS)


def build_graph(
    llm: LLM, client: JobsClient, checkpointer: Optional[BaseCheckpointSaver] = None
):
    """Compile the graph. Without a checkpointer, paused runs are kept in memory."""
    nodes = Nodes(llm, client)
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_clarity", nodes.assess_clarity)
    g.add_node("ask_user", nodes.ask_user)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("search_agent", nodes.search_agent)
    g.add_node("run_searches", nodes.run_searches)
    g.add_node("finish_pages", nodes.finish_pages)
    g.add_node("filter_postings", nodes.filter_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges(
        "assess_clarity",
        route_clarity,
        {"unclear": "ask_user", "clear": "plan_search", "stop": END},
    )
    g.add_edge("ask_user", "assess_clarity")  # re-check, so a vague answer is caught

    g.add_edge("plan_search", "search_agent")
    g.add_conditional_edges(
        "search_agent", route_agent, {"search": "run_searches", "done": "finish_pages"}
    )
    g.add_conditional_edges(
        "run_searches", route_after_search, {"continue": "search_agent", "done": "finish_pages"}
    )
    g.add_edge("finish_pages", "filter_postings")
    g.add_conditional_edges(
        "filter_postings", route_enough, ["broaden_search", "analyse_batch", "aggregate", END]
    )
    g.add_edge("broaden_search", "search_agent")

    g.add_edge("analyse_batch", "aggregate")  # runs once, after every parallel batch
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(serde=make_serde()))
