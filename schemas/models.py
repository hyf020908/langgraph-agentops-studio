from __future__ import annotations

# Pydantic models shared across agents, services, tools, and artifact export.
# These schemas act as the project's data contracts: search results become
# source records, source records become evidence, evidence becomes findings and
# recommendations, and those objects are serialized into run artifacts.

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.collaboration import CollaborationConfig, SpecialistResult


SourceType = Literal["vector", "web_search", "webpage", "unknown"]
ProviderType = Literal[
    "qdrant",
    "milvus",
    "weaviate",
    "chroma",
    "pgvector",
    "pinecone",
    "tavily",
    "jina",
    "exa",
    "openai",
    "deepseek",
    "openai_compatible",
    "memory",
    "unknown",
]


class CitationRecord(BaseModel):
    # Citation entries point back to the source register or vector chunk that
    # supports an evidence statement in reports and artifacts.
    source_id: str
    provider: ProviderType | str = "unknown"
    title: str
    source: str
    url: str | None = None
    chunk_id: str | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieved_at: str | None = None


class SearchResult(BaseModel):
    # Unified retrieval payload before normalization. Both vector results and
    # live web results are coerced into this shape for downstream tools.
    source_id: str
    provider: ProviderType | str = "unknown"
    source_type: SourceType = "unknown"
    title: str
    url: str
    source: str | None = None
    domain: str = "unknown"
    snippet: str
    content: str | None = None
    published_at: str = "unknown"
    retrieved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    credibility: float = Field(default=0.5, ge=0.0, le=1.0)
    chunk_id: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PlanStep(BaseModel):
    # Planner output consumed by later stages and rendered into reports.
    step_id: str
    objective: str
    owner: str
    done_definition: str
    dependencies: list[str] = Field(default_factory=list)


class SourceRecord(BaseModel):
    # Normalized source register entry used by evidence ranking and export.
    source_id: str
    provider: ProviderType | str = "unknown"
    source_type: SourceType = "unknown"
    title: str
    url: str
    source: str = ""
    domain: str
    snippet: str
    content: str | None = None
    chunk_id: str | None = None
    score: float | None = None
    parsed_sections: list[str] = Field(default_factory=list)
    published_at: str = "unknown"
    retrieved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    credibility: float = Field(default=0.5, ge=0.0, le=1.0)
    relevance: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceScoreBreakdown(BaseModel):
    # Intermediate scoring dimensions used by the evidence pipeline to explain
    # why a source was promoted or penalized.
    relevance: float = Field(ge=0.0, le=1.0)
    source_credibility: float = Field(ge=0.0, le=1.0)
    recency: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(ge=0.0, le=1.0)
    corroboration: float = Field(ge=0.0, le=1.0)
    contradiction_penalty: float = Field(ge=0.0, le=1.0)
    extraction_quality: float = Field(ge=0.0, le=1.0)
    actionability: float = Field(ge=0.0, le=1.0)


class ConflictRecord(BaseModel):
    left_source_id: str
    right_source_id: str
    severity: float = Field(ge=0.0, le=1.0)
    reason: str


class SupportRecord(BaseModel):
    source_id: str
    supports_source_id: str
    strength: float = Field(ge=0.0, le=1.0)
    reason: str


class CoverageRecord(BaseModel):
    # Coverage tracks whether the current evidence set answers the task and its
    # acceptance criteria well enough to support a recommendation.
    query_coverage: float = Field(ge=0.0, le=1.0)
    criteria_coverage: float = Field(ge=0.0, le=1.0)
    evidence_count: int = Field(ge=0)
    coverage_notes: list[str] = Field(default_factory=list)


class EvidenceAssessment(BaseModel):
    # Per-source assessment that feeds governance, reporting, and traceability.
    source_id: str
    overall_score: float = Field(ge=0.0, le=1.0)
    score_breakdown: EvidenceScoreBreakdown
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    conflicts_with: list[str] = Field(default_factory=list)
    supports: list[str] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    # Evidence ledger entry shown to analysts, reviewers, and artifact export.
    evidence_id: str
    claim: str
    supporting_sources: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)
    summary: str
    citations: list[CitationRecord] = Field(default_factory=list)
    assessment: EvidenceAssessment | None = None


class ContextArtifactPointer(BaseModel):
    # Pointer to context payloads that have been moved out of active state but
    # remain rehydratable from the run artifact directory.
    artifact_type: Literal["raw_tool_output", "execution_trace_archive", "conversation_summary", "context_manifest"]
    path: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    description: str = ""
    item_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceDigest(BaseModel):
    # Compact analyst-facing evidence view. It preserves lineage to the full
    # evidence ledger instead of replacing `ranked_evidence`.
    digest_id: str
    claim: str
    summary: str
    source_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    citations: list[CitationRecord] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)
    conflict_refs: list[str] = Field(default_factory=list)
    support_refs: list[str] = Field(default_factory=list)


class EvidenceCompactionMap(BaseModel):
    digest_id: str
    evidence_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class RevisionLedger(BaseModel):
    # Active review context passed into revisions. Full reviewer history remains
    # available for audit, while this keeps the next analyst prompt focused.
    resolved_issues: list[str] = Field(default_factory=list)
    open_issues: list[str] = Field(default_factory=list)
    new_issues: list[str] = Field(default_factory=list)
    latest_revision_requests: list[str] = Field(default_factory=list)
    latest_major_risks: list[str] = Field(default_factory=list)
    iteration: int = Field(default=0, ge=0)


class StructuredTaskMemory(BaseModel):
    """Active task memory; authoritative workflow fields remain in state."""

    model_config = {"extra": "forbid"}
    current_goal: str
    current_plan: list[PlanStep] = Field(default_factory=list)
    completed_steps: list[str] = Field(default_factory=list)
    pending_steps: list[str] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    failed_approaches: list[str] = Field(default_factory=list)
    successful_approaches: list[str] = Field(default_factory=list)
    open_issues: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    recent_user_intent: list[str] = Field(default_factory=list)
    compression_level: Literal["deterministic", "semantic", "hierarchical"] = "deterministic"


class ContextCompactionStats(BaseModel):
    trigger_reason: str
    phase: str
    pressure_level: Literal["low", "medium", "high", "critical"]
    estimated_tokens_before: int = Field(default=0, ge=0)
    estimated_tokens_after: int = Field(default=0, ge=0)
    tool_messages_offloaded: int = Field(default=0, ge=0)
    evidence_count_before: int = Field(default=0, ge=0)
    evidence_count_after: int = Field(default=0, ge=0)
    conflicts_preserved: int = Field(default=0, ge=0)
    review_open_issue_count: int = Field(default=0, ge=0)
    artifact_paths: list[str] = Field(default_factory=list)
    fallback_reason: str | None = None


class ContextCompactionEvent(BaseModel):
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    trigger_reason: str
    phase: str
    stats: ContextCompactionStats
    protected_fields: list[str] = Field(default_factory=list)


class FindingRecord(BaseModel):
    # Analyst output: a compact insight grounded in one or more evidence items.
    finding_id: str
    theme: str
    insight: str
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list)
    risk_level: Literal["low", "medium", "high"] = "medium"


class RecommendationRecord(BaseModel):
    # Final machine recommendation before governance and human review gating.
    recommendation_type: Literal["insufficient_evidence", "conditional", "directional"]
    summary: str
    rationale: str
    confidence_level: float = Field(ge=0.0, le=1.0)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    residual_risks: list[str] = Field(default_factory=list)
    # These explicit sections keep the conclusion detailed without hiding
    # decision logic in an unstructured paragraph. Older snapshots remain
    # valid because every new field has a default.
    key_findings: list[str] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    risk_mitigations: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class GovernanceEvaluation(BaseModel):
    # Governance summarizes why a run may require manual approval.
    requires_human_review: bool
    triggered_policies: list[str] = Field(default_factory=list)
    risk_summary: str
    evidence_gaps: list[str] = Field(default_factory=list)
    contradiction_summary: str
    recommendation_confidence: float = Field(ge=0.0, le=1.0)
    required_human_action: str
    overall_risk_score: float = Field(ge=0.0, le=1.0)


class ReviewFeedback(BaseModel):
    # Reviewer feedback either approves the draft, requests revision, or
    # escalates the run to a human decision-maker.
    verdict: Literal["approve", "revise", "escalate"]
    score: float = Field(default=0.5, ge=0.0, le=1.0)
    summary: str
    questions: list[str] = Field(default_factory=list)
    revision_requests: list[str] = Field(default_factory=list)
    major_risks: list[str] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    # Auditable tool invocation captured from actual ToolNode messages or the
    # synchronous registry boundary.
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    node: str = "unknown"
    tool_name: str
    status: Literal["success", "error"]
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_preview: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelCallRecord(BaseModel):
    # A provider-boundary record: input/output are intentionally bounded
    # previews while metadata retains lengths, operation, and duration.
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    node: str
    provider: str
    model: str
    status: Literal["success", "error"]
    input_preview: str = ""
    output_preview: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceEvent(BaseModel):
    # Append-only execution trace emitted by graph nodes and trace tools.
    timestamp: str
    node: str
    status: str
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactRecord(BaseModel):
    # Final outputs persisted under the run directory.
    name: str
    path: str
    media_type: str


class ErrorInfo(BaseModel):
    # Recoverable errors let the supervisor retry research; non-recoverable
    # errors force the workflow toward its best available terminal output.
    stage: str
    message: str
    recoverable: bool = True
    detail: dict[str, Any] = Field(default_factory=dict)


class ApprovalDecision(BaseModel):
    # Payload written back into the graph when a human resumes an interrupt.
    approved: bool
    reviewer: str
    rationale: str


class DecisionRecord(BaseModel):
    # Condensed decision summary exported alongside the full final report.
    task_id: str
    recommendation: str
    confidence: float
    risks: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    approval: ApprovalDecision | None = None


class RunRequest(BaseModel):
    review_plan: bool = False
    verify_claims: bool = False
    task: str = Field(min_length=1, max_length=32000, pattern=r"\S")
    task_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    auto_approve: bool = False
    task_type: str = Field(default="general", min_length=1, max_length=64)
    collaboration: CollaborationConfig | None = None


class ContinueRequest(BaseModel):
    approved: bool
    reviewer: str = Field(default="api-reviewer", min_length=1, max_length=128)
    rationale: str = Field(default="Continuation requested from API.", min_length=1, max_length=4000)


class IngestRequest(BaseModel):
    source_dir: str | None = None
    recreate_collection: bool = False


class IngestResponse(BaseModel):
    status: str
    source_dir: str
    collection: str | None = None
    document_count: int = 0
    chunk_count: int = 0
    embedding_dimensions: int | None = None
    vector_store_provider: str | None = None
    message: str | None = None


class ClaimCheck(BaseModel):
    claim: str
    status: Literal["supported", "contradicted", "insufficient"]
    source_id: str | None = None
    quote: str | None = None


class RunResponse(BaseModel):
    claim_checks: list[ClaimCheck] = Field(default_factory=list)
    queue_job_id: str | None = None
    queue_status: Literal["queued", "running", "done", "failed"] | None = None
    task_id: str
    status: str
    approval_required: bool
    approval_payload: dict[str, Any] | None = None
    artifact_paths: list[str] = Field(default_factory=list)
    review_summary: str | None = None
    execution_trace: list[TraceEvent] = Field(default_factory=list)
    tool_call_history: list[ToolCallRecord] = Field(default_factory=list)
    model_call_history: list[ModelCallRecord] = Field(default_factory=list)
    draft_report: str | None = None
    final_report: str | None = None
    next_nodes: list[str] = Field(default_factory=list)
    collaboration_results: list[SpecialistResult] = Field(default_factory=list)
