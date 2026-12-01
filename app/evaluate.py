"""Compare exported research runs against the same annotated task."""

import argparse
import json
import re
from pathlib import Path


def score(directory, labels):
    artifact = json.loads((directory / "run_artifact.json").read_text())
    report = (directory / "final_report.md").read_text()
    snapshot = directory / "state_snapshot.json"
    state = json.loads(snapshot.read_text()) if snapshot.exists() else {}
    facts = labels["fact_patterns"]
    # Exclude the echoed task, acceptance criteria and source titles from fact coverage.
    sections = re.findall(r"^## (?:Recommendation|Findings)\n(.*?)(?=^## |\Z)", report, re.M | re.S)
    answer = "\n".join(sections) if sections else report
    missing = [pattern for pattern in facts if not re.search(pattern, answer, re.I)]
    expected = set(labels["relevant_urls"])
    sources = {
        row["source_id"]: row["url"] for row in state.get("retrieved_sources", [])
    }
    ranked = state.get("ranked_evidence", [])[: labels["k"]]
    hits = {sources.get(s) for row in ranked for s in row["supporting_sources"]}
    checks = artifact.get("claim_checks", [])
    calls = state.get("model_call_history")
    prices = labels.get("usd_per_million_tokens", {})
    cost = 0.0
    for call in calls or []:
        usage = call.get("metadata", {})
        rate = prices.get(call["model"])
        if (
            not rate
            or usage.get("input_tokens") is None
            or usage.get("output_tokens") is None
        ):
            cost = None
            break
        cost += (
            usage["input_tokens"] * rate["input"]
            + usage["output_tokens"] * rate["output"]
        ) / 1_000_000
    return {
        "estimated_model_usd": cost if calls else None,
        "task_id": artifact["task_id"],
        "fact_coverage": 1 - len(missing) / len(facts) if facts else None,
        "missing_patterns": missing,
        "retrieval_recall_at_k": len(hits & expected) / len(expected)
        if state and expected
        else None,
        "judge_support_rate": sum(c["status"] == "supported" for c in checks)
        / len(checks)
        if checks
        else None,
        "recorded_model_calls": len(calls) if calls is not None else None,
        "model_time_ms": sum(c["metadata"]["duration_ms"] for c in calls)
        if calls and all("duration_ms" in c.get("metadata", {}) for c in calls)
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    print(
        json.dumps(
            [score(directory, labels) for directory in args.directories],
            ensure_ascii=False,
            indent=2,
        )
    )
