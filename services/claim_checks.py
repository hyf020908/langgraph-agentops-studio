"""Validate model verdicts against the exact excerpts supplied to the judge."""


def verify(claims, sources, judge):
    passages = {
        item.source_id: (item.content or item.snippet)[:3000] for item in sources[:12]
    }
    verdicts = judge(claims, passages).get("checks", []) if passages else []
    results = []
    for index, claim in enumerate(claims):
        row = (
            next(
                (
                    v
                    for v in verdicts
                    if isinstance(v, dict) and v.get("index") == index
                ),
                {},
            )
            if isinstance(verdicts, list)
            else {}
        )
        source = row.get("source_id")
        quote = row.get("quote")
        valid = (
            isinstance(source, str)
            and source in passages
            and isinstance(quote, str)
            and quote.strip()
            and quote in passages[source]
            and row.get("status") in ("supported", "contradicted")
        )
        results.append(
            {
                "claim": claim,
                "status": row["status"] if valid else "insufficient",
                "source_id": source if valid else None,
                "quote": quote if valid else None,
            }
        )
    return results


def format_checks(checks):
    if not checks:
        return ""
    lines = [
        f"- {item['status']}: {item['claim']}"
        + (f" [{item['source_id']}] “{item['quote']}”" if item.get("quote") else "")
        for item in checks
    ]
    return "\n\n## Claim checks\n" + "\n".join(lines) + "\n\n"
