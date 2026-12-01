from __future__ import annotations

# Analysis-stage node.
# The analyst converts ranked evidence into findings, synthesizes a recommendation,
# runs governance evaluation, and asks the report-writing tool to produce the
# draft that reviewers and humans will inspect.

from langchain_core.messages import AIMessage

from schemas.models import FindingRecord
from schemas.collaboration import SpecialistResult
from services.claim_checks import verify, format_checks
from services.llm import ProviderReasoningEngine, drain_model_call_history
from services.runtime import AgentRuntime
from tools.factory import ToolRegistry, drain_tool_call_history


def _ledger_field(ledger, field: str) -> list[str]:
    if not ledger:
        return []
    if isinstance(ledger, dict):
        return list(ledger.get(field, []))
    return list(getattr(ledger, field, []))


def build_analyst_node(runtime: AgentRuntime, tools: ToolRegistry):
    def analyst_agent(state):
        # The LLM only produces findings. Recommendation and governance are kept
        # as deterministic services so policy logic stays outside the prompt.
        active_evidence = runtime.context_compaction.project_analyst_evidence(state)
        revision_ledger = state.get("revision_ledger")
        if revision_ledger:
            open_issues = _ledger_field(revision_ledger, "open_issues")
            latest_requests = _ledger_field(revision_ledger, "latest_revision_requests")
            review_context = "; ".join(latest_requests or open_issues) or None
        else:
            review_context = state.get("review_feedback").summary if state.get("review_feedback") else None

        context_kwargs = {}
        collaboration_results = [SpecialistResult.model_validate(item) for item in state.get("collaboration_results", [])]
        if isinstance(runtime.reasoning, ProviderReasoningEngine):
            if runtime.context_compaction.settings.enabled:
                context_kwargs["task_context"] = runtime.context_compaction.build_task_memory(state).model_dump()
            if collaboration_results:
                context_kwargs.setdefault("task_context", {})["specialist_results"] = [item.model_dump() for item in collaboration_results]
        findings = runtime.reasoning.analyze_evidence(
            user_request=state["user_request"],
            ranked_evidence=active_evidence,
            revision_count=state.get("revision_count", 0),
            **context_kwargs,
        )

        recommendation = runtime.recommendation_service.synthesize(
            user_request=state["user_request"],
            findings=findings,
            ranked_evidence=active_evidence,
            evidence_assessments=state.get("evidence_assessments", []),
            coverage_record=state.get("coverage_record"),
        )

        governance = runtime.governance_service.evaluate(
            recommendation=recommendation,
            coverage_record=state.get("coverage_record"),
            evidence_assessments=state.get("evidence_assessments", []),
            conflicts=state.get("evidence_conflicts", []),
            task_type=state.get("task_type", "general"),
            user_request=state["user_request"],
        )
        if any(item.status == "error" for item in collaboration_results):
            governance.requires_human_review = True
            governance.triggered_policies.append("specialist_execution_failed")
            governance.evidence_gaps.append("One or more specialists failed to complete their assigned work.")
            governance.required_human_action = "Review failed specialist work before approving export."

        report_payload = tools.invoke(
            "report_writer_tool",
            {
                # The writer tool receives fully structured state so report
                # rendering does not depend on hidden in-memory objects.
                "user_request": state["user_request"],
                "plan": [step.model_dump() for step in state.get("plan", [])],
                "findings": [finding.model_dump() for finding in findings],
                "ranked_evidence": [record.model_dump() for record in active_evidence],
                "evidence_assessments": [record.model_dump() for record in state.get("evidence_assessments", [])],
                "evidence_conflicts": [record.model_dump() for record in state.get("evidence_conflicts", [])],
                "evidence_supports": [record.model_dump() for record in state.get("evidence_supports", [])],
                "coverage_record": state.get("coverage_record").model_dump() if state.get("coverage_record") else None,
                "acceptance_criteria": state.get("acceptance_criteria", []),
                "review_feedback_summary": review_context,
                "recommendation": recommendation.model_dump(),
                "governance_evaluation": governance.model_dump(),
            },
        )
        checks = []
        if state.get("verify_claims"):
            claims = [item.insight for item in findings] + [recommendation.rationale]
            checks = verify(claims, state.get("retrieved_sources", []), runtime.reasoning.check_claims)
        model_calls = drain_model_call_history(runtime.reasoning)
        tool_calls = drain_tool_call_history(tools)

        trace = runtime.trace(
            node="analyst_agent",
            status="completed",
            message="Synthesized findings, recommendation, and governance evaluation.",
            metadata={
                "finding_count": len(findings),
                "active_evidence_count": len(active_evidence),
                "compacted_evidence_count": len(state.get("compacted_evidence", [])),
                "recommendation_type": recommendation.recommendation_type,
                "requires_human_review": governance.requires_human_review,
            },
        )
        finding_summary = "\n".join(f"- {finding.theme}: {finding.insight}" for finding in findings)
        return {
            "findings": [FindingRecord.model_validate(item) for item in findings],
            "recommendation": recommendation,
            "governance_evaluation": governance,
            "claim_checks": checks,
            "draft_report": report_payload["draft_report"] + format_checks(checks),
            "human_approval_required": governance.requires_human_review,
            "status": "draft_ready",
            "sender": "analyst_agent",
            "messages": [AIMessage(content=f"Analysis complete.\n{finding_summary}")],
            "model_call_history": model_calls,
            "tool_call_history": tool_calls,
            "execution_trace": [trace],
            "error_info": None,
        }

    return analyst_agent
