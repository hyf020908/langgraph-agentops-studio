from __future__ import annotations

# Main workflow graph for the project.
# This module assembles the top-level LangGraph loop that plans, researches,
# analyzes, optionally pauses for human approval, and exports final artifacts.
# `build_agent_graph` is the entrypoint used by the CLI runner and API.

from services.web_search import SearchRequestError, followup_query
from langchain_core.runnables import RunnableLambda
from langgraph.types import interrupt, Command
from langgraph.graph import END, START, StateGraph

from agents.analyst import build_analyst_node
from agents.executor import build_executor_node
from agents.planner import build_initialize_node, build_planner_node
from agents.reviewer import build_human_review_node, build_reviewer_node
from agents.supervisor import build_supervisor_node
from graph.research_subgraph import build_research_node, build_research_subgraph
from graph.routing import supervisor_router
from graph.collaboration import build_collaboration_subgraph
from schemas.state import AgentState
from services.checkpoint import build_checkpointer
from services.runtime import AgentRuntime
from tools.factory import build_tool_registry


def build_agent_graph(runtime: AgentRuntime):
    # Build shared tools once so every node works against the same runtime services.
    tools = build_tool_registry(runtime)
    research_subgraph = build_research_subgraph(runtime, tools)

    graph = StateGraph(AgentState)
    graph.add_node("initialize_task", build_initialize_node(runtime))
    graph.add_node("planner_agent", build_planner_node(runtime))
    graph.add_node("collaboration", build_research_node(build_collaboration_subgraph(runtime)))
    def review_plan(state):
        decision = interrupt({
            "stage": "plan",
            "plan": [step.objective for step in state["plan"]],
            "criteria": state["acceptance_criteria"],
            "queries": state["search_queries"],
        })
        if decision["approved"]:
            return Command(goto="collaboration" if state.get("collaboration") else "supervisor")
        return Command(update={"user_request": state["user_request"] + "\n" + decision["rationale"]},
                       goto="planner_agent")

    graph.add_node("review_plan_gate", review_plan)
    graph.add_node("supervisor", build_supervisor_node(runtime))
    graph.add_node("research_pipeline", build_research_node(research_subgraph))
    graph.add_node("analyst_agent", build_analyst_node(runtime, tools))
    graph.add_node("reviewer_agent", build_reviewer_node(runtime, tools))
    graph.add_node("human_review", build_human_review_node(runtime))
    graph.add_node("executor_agent", build_executor_node(runtime, tools))

    # The outer graph is intentionally small: the supervisor decides whether the
    # run needs more research, analysis, human review, export, or can terminate.
    graph.add_edge(START, "initialize_task")
    graph.add_edge("initialize_task", "planner_agent")
    graph.add_conditional_edges("planner_agent", lambda state: "review_plan_gate" if state.get("review_plan") else "collaboration" if state.get("collaboration") else "supervisor")
    graph.add_edge("collaboration", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "research_pipeline": "research_pipeline",
            "analyst_agent": "analyst_agent",
            "human_review": "human_review",
            "executor_agent": "executor_agent",
            "end": END,
        },
    )
    # Research and execution both report back into the supervisor so routing can
    # react to retries, governance outcomes, and artifact completion.
    graph.add_edge("research_pipeline", "supervisor")
    def route_claims(state):
        if not state.get("claim_retry") and any(row["status"] != "supported" for row in state.get("claim_checks", [])):
            return "prepare_followup"
        return "reviewer_agent"

    def prepare_followup(state):
        return {"claim_retry": True, "search_queries": [
            followup_query(row["claim"]) for row in state["claim_checks"] if row["status"] != "supported"
        ][:3]}

    graph.add_node("prepare_followup", prepare_followup)
    def review_existing_draft(state):
        error = state["search_error"]
        trace = runtime.trace(node="followup_research", status="failed", message=str(error),
                              metadata={"retained_draft": True})
        return {"status": "followup_failed", "execution_trace": [trace]}

    followup = build_research_node(research_subgraph).with_fallbacks(
        [RunnableLambda(review_existing_draft)], exceptions_to_handle=(SearchRequestError,),
        exception_key="search_error",
    )
    graph.add_node("followup_research", followup)
    graph.add_conditional_edges("analyst_agent", route_claims)
    graph.add_edge("prepare_followup", "followup_research")
    graph.add_conditional_edges("followup_research", lambda state: "reviewer_agent" if state.get("status") == "followup_failed" else "analyst_agent")
    graph.add_edge("executor_agent", "supervisor")

    return graph.compile(checkpointer=build_checkpointer(runtime.settings), name="langgraph_agentops_studio")
