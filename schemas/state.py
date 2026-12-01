from __future__ import annotations

# Shared LangGraph state contract.
# `AgentState` is the single mutable record passed between graph nodes. Most
# fields are progressively filled as the workflow moves from planning to
# research, analysis, review, human approval, and export.

from datetime import UTC, datetime
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from schemas.models import (
    ApprovalDecision,
    ArtifactRecord,
    ConflictRecord,
    ContextArtifactPointer,
    ContextCompactionEvent,
    CoverageRecord,
    ErrorInfo,
    EvidenceCompactionMap,
    EvidenceAssessment,
    EvidenceDigest,
    EvidenceRecord,
    FindingRecord,
    GovernanceEvaluation,
    ModelCallRecord,
    PlanStep,
    RecommendationRecord,
    RevisionLedger,
    ReviewFeedback,
    SourceRecord,
    SupportRecord,
    ToolCallRecord,
    TraceEvent,
)
from schemas.collaboration import CollaborationConfig, SpecialistResult
from schemas.models import SearchResult


def append_records(left: list | None, right: list | None) -> list:
    # Reducer used by LangGraph for append-only histories such as traces and
    # reviewer feedback across multiple node executions.
    if isinstance(right, dict) and right.get("__replace__") is True:
        return list(right.get("items", []))
    return (left or []) + (right or [])


def replace_records(items: list) -> dict:
    # LangGraph reducers normally append these histories. Context compaction
    # needs an explicit replacement signal after archived data has been written.
    return {"__replace__": True, "items": items}


class AgentState(TypedDict, total=False):
    user_request: str
    task_type: str
    messages: Annotated[list[BaseMessage], add_messages]
    task_id: str
    collaboration: CollaborationConfig | None
    collaboration_complete: bool
    collaboration_results: Annotated[list[SpecialistResult], append_records]
    mcp_sources: Annotated[list[SearchResult], append_records]
    # Planner-owned fields that define the work the downstream stages execute.
    review_plan: bool
    verify_claims: bool
    claim_checks: list[dict]
    claim_retry: bool
    plan: list[PlanStep]
    acceptance_criteria: list[str]
    search_queries: list[str]
    # Research pipeline outputs: raw-ish sources first, then ranked evidence.
    retrieved_sources: list[SourceRecord]
    retrieved_chunks: list[SourceRecord]
    ranked_evidence: list[EvidenceRecord]
    evidence_assessments: list[EvidenceAssessment]
    evidence_conflicts: list[ConflictRecord]
    evidence_supports: list[SupportRecord]
    coverage_record: CoverageRecord | None
    compacted_evidence: list[EvidenceDigest]
    evidence_compaction_map: list[EvidenceCompactionMap]
    # Analyst and reviewer outputs used to build the final decision artifact.
    findings: list[FindingRecord]
    recommendation: RecommendationRecord | None
    governance_evaluation: GovernanceEvaluation | None
    draft_report: str
    review_feedback: ReviewFeedback | None
    reviewer_history: Annotated[list[ReviewFeedback], append_records]
    revision_ledger: RevisionLedger | None
    revision_count: int
    tool_call_history: Annotated[list[ToolCallRecord], append_records]
    model_call_history: Annotated[list[ModelCallRecord], append_records]
    execution_trace: Annotated[list[TraceEvent], append_records]
    task_memory: dict
    conversation_summary: str
    context_artifacts: list[ContextArtifactPointer]
    context_compaction_history: Annotated[list[ContextCompactionEvent], append_records]
    artifacts: list[ArtifactRecord]
    # Human review fields are populated only when governance or reviewer policy
    # escalates the run into an interrupt/resume cycle.
    human_approval_required: bool
    approval_decision: ApprovalDecision | None
    # Supervisor-owned routing and bookkeeping fields.
    status: str
    error_info: ErrorInfo | None
    retry_count: int
    next_step: str
    sender: str


def initial_state(user_request: str, task_id: str | None = None, task_type: str = "general") -> AgentState:
    # Seed every field the graph expects so nodes can update partial state
    # without repeatedly defending against missing keys.
    run_id = task_id or f"task-{uuid4().hex[:10]}"
    now = datetime.now(UTC).isoformat()
    return {
        "user_request": user_request,
        "task_type": task_type,
        "messages": [HumanMessage(content=user_request)],
        "task_id": run_id,
        "collaboration": None,
        "collaboration_complete": False,
        "collaboration_results": [],
        "mcp_sources": [],
        "plan": [],
        "acceptance_criteria": [],
        "search_queries": [],
        "retrieved_sources": [],
        "retrieved_chunks": [],
        "ranked_evidence": [],
        "evidence_assessments": [],
        "evidence_conflicts": [],
        "evidence_supports": [],
        "coverage_record": None,
        "compacted_evidence": [],
        "evidence_compaction_map": [],
        "findings": [],
        "recommendation": None,
        "governance_evaluation": None,
        "draft_report": "",
        "review_feedback": None,
        "reviewer_history": [],
        "revision_ledger": None,
        "revision_count": 0,
        "tool_call_history": [],
        "model_call_history": [],
        "execution_trace": [
            TraceEvent(
                timestamp=now,
                node="bootstrap",
                status="created",
                message="Initialized task state.",
                metadata={"task_id": run_id},
            )
        ],
        "task_memory": {},
        "conversation_summary": "",
        "context_artifacts": [],
        "context_compaction_history": [],
        "artifacts": [],
        "human_approval_required": False,
        "approval_decision": None,
        "status": "initialized",
        "error_info": None,
        "retry_count": 0,
        "next_step": "planner_agent",
        "sender": "user",
    }
