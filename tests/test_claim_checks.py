from types import SimpleNamespace

from services.claim_checks import verify


def test_verdict_requires_a_source_and_exact_quote():
    source = SimpleNamespace(source_id="s", content="Limit is 20.", snippet="")
    rows = [
        {"index": i, "status": status, "source_id": sid, "quote": quote}
        for i, (status, sid, quote) in enumerate(
            [
                ("supported", "s", "Limit is 20."),
                ("contradicted", "s", "Limit is 20."),
                ("supported", "other", "Limit is 20."),
                ("supported", "s", "Limit is 21."),
            ]
        )
    ]
    result = verify(
        ["20", "21", "unknown", "unknown", "omitted"],
        [source],
        lambda *_: {"checks": rows},
    )
    assert [r["status"] for r in result] == [
        "supported",
        "contradicted",
        "insufficient",
        "insufficient",
        "insufficient",
    ]


def test_evaluate_two_runs_with_same_labels(tmp_path):
    import json
    from app.evaluate import score

    (tmp_path / "final_report.md").write_text("分阶段部署")
    (tmp_path / "run_artifact.json").write_text(
        '{"task_id":"a","claim_checks":[{"status":"supported"}]}'
    )
    snapshot = {
        "retrieved_sources": [{"source_id": "s", "url": "source"}],
        "ranked_evidence": [{"supporting_sources": ["s"]}],
        "model_call_history": [
            {
                "model": "test",
                "metadata": {
                    "duration_ms": 123,
                    "input_tokens": 100,
                    "output_tokens": 50,
                },
            }
        ],
    }
    (tmp_path / "state_snapshot.json").write_text(json.dumps(snapshot))
    labels = {
        "fact_patterns": ["phased|分阶段", "rollback|回滚"],
        "relevant_urls": ["source"],
        "k": 1,
        "usd_per_million_tokens": {"test": {"input": 1, "output": 2}},
    }
    result = score(tmp_path, labels)
    assert result["fact_coverage"] == 0.5
    assert result["estimated_model_usd"] == 0.0002
    assert result["retrieval_recall_at_k"] == result["judge_support_rate"] == 1
    (tmp_path / "final_report.md").write_text("分阶段部署，支持回滚")
    assert score(tmp_path, labels)["fact_coverage"] == 1
