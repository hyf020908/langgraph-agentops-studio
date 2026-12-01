"""Expose one explicitly selected exported report over stdio."""

import argparse
import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

URI = "ui://agentops/report.html"


def build_server(directory: Path):
    # Read once at startup. Tool arguments can never select another file.
    artifact = json.loads((directory / "run_artifact.json").read_text())
    report = (directory / "final_report.md").read_text()
    server = FastMCP("Research report")

    @server.tool(
        meta={"ui": {"resourceUri": URI}},
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def get_research_report(task_id: str) -> dict[str, Any]:
        """Read the research report shared by the operator."""
        if task_id != artifact["task_id"]:
            raise ValueError("This report has not been shared.")
        return {
            "task_id": task_id,
            "report": report,
            "checks": artifact.get("claim_checks", []),
        }

    @server.resource(URI, mime_type="text/html;profile=mcp-app")
    def report_view() -> str:
        return REPORT_HTML

    return server


REPORT_HTML = """<!doctype html><meta charset="utf-8"><title>Research report</title>
<style>body{font:1rem system-ui}pre{white-space:pre-wrap}details{margin:1em 0}</style>
<h2 id="title">Research report</h2><section id="checks"></section><pre id="report"></pre>
<script>
const send = msg => parent.postMessage({jsonrpc:"2.0", ...msg}, "*");
addEventListener("message", ({source,data}) => {
  if(source !== parent || data?.jsonrpc !== "2.0") return;
  if(data.id === 1 && data.result) send({method:"ui/notifications/initialized",params:{}});
  if(data.method === "ui/resource-teardown") send({id:data.id,result:{}});
  if(data.method !== "ui/notifications/tool-result") return;
  const result = data.params.structuredContent;
  if(!result) return;
  document.querySelector("#title").textContent = result.task_id;
  document.querySelector("#report").textContent = result.report;
  const checks = document.querySelector("#checks");
  checks.replaceChildren();
  for(const row of result.checks){
    const item = document.createElement("details"), label = document.createElement("summary");
    label.textContent = row.status + ": " + row.claim;
    item.append(label, document.createTextNode([row.source_id,row.quote].filter(Boolean).join(" ")));
    checks.append(item);
  }
});
send({id:1,method:"ui/initialize",params:{appInfo:{name:"Research report",version:"1.0.0"},
  appCapabilities:{},protocolVersion:"2026-01-26"}});
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build_server(parser.parse_args().directory).run()
