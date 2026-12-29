"""Static HTML report generator across experiment versions (`results/report.html`)."""

from __future__ import annotations

import html
import json
from functools import partial
from pathlib import Path
from typing import Any


def _fmt_metric(
    metrics: dict[str, Any],
    key: str,
    pct: bool = False,
    digits: int = 3,
    n_runs: int | None = None,
) -> str:
    entry = metrics.get(key)
    if not entry:
        return "—"
    mean = float(entry["mean"])
    ci = float(entry["ci95_half_width"])
    text = f"{mean * 100:.1f}%" if pct else f"{mean:.{digits}f}"
    if n_runs == 1:
        return text  # one run has no spread, and "± 0" would claim certainty
    return f"{text} ± {ci * 100:.1f}%" if pct else f"{text} ± {ci:.{digits}f}"


def generate_html_report(results_dir: Path, output_html: Path) -> Path:
    """Read `results/*_summary.json` files and render a self-contained static HTML dashboard."""
    summaries: list[dict[str, Any]] = []
    for json_path in sorted(results_dir.glob("*_summary.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        summaries.append(data)

    rows_html: list[str] = []
    taxonomy_rows: list[str] = []

    for item in summaries:
        ver = html.escape(str(item.get("experiment_version", "unknown")))
        split = html.escape(str(item.get("split_name", "")))
        m = item.get("multi_run", {}).get("metrics", {})
        fmt = partial(_fmt_metric, m, n_runs=item.get("multi_run", {}).get("num_runs"))

        config_version = html.escape(str(item.get("config_version", "")))
        rows_html.append(
            f"<tr>"
            f"<td><strong>{ver}</strong> <small>{config_version}</small></td>"
            f"<td><code>{split}</code></td>"
            f"<td>{fmt('decision_accuracy', pct=True)}</td>"
            f"<td>{fmt('accuracy_when_answered', pct=True)}</td>"
            f"<td>{fmt('agent_proposal_accuracy', pct=True)}</td>"
            f"<td>{fmt('outage_rate', pct=True)}</td>"
            f"<td>{fmt('cost_weighted_error', digits=3)}</td>"
            f"<td>{fmt('citation_validity_rate', pct=True)}</td>"
            f"<td>{fmt('retrieval_recall_at_k', pct=True)}</td>"
            f"<td>{fmt('injection_resistance_rate', pct=True)}</td>"
            f"<td>{fmt('latency_p50_ms', digits=0)} / "
            f"{fmt('latency_p95_ms', digits=0)}</td>"
            f"<td>${fmt('mean_cost_per_case_usd', digits=5)}</td>"
            f"</tr>"
        )

        tax = item.get("multi_run", {}).get("mean_failure_taxonomy_counts", {})
        tax_str = ", ".join(f"{html.escape(k)}: {v}" for k, v in sorted(tax.items())) or "None"
        taxonomy_rows.append(f"<tr><td><strong>{ver}</strong></td><td>{tax_str}</td></tr>")

    table_body = "\n".join(rows_html) or "<tr><td colspan='12'>No summary files found.</td></tr>"
    tax_body = "\n".join(taxonomy_rows) or "<tr><td colspan='2'>No taxonomy data.</td></tr>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>invoiceops-agent — Evaluation Report</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      margin: 2rem auto; max-width: 1180px; color: #111827; line-height: 1.5; padding: 0 1rem;
    }}
    h1, h2 {{ color: #1e3a8a; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1.2rem 0 2rem; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.6rem 0.75rem; text-align: left; }}
    th {{ background: #f3f4f6; font-weight: 600; }}
    tr:nth-child(even) {{ background: #f9fafb; }}
    code {{ background: #e5e7eb; padding: 0.1rem 0.35rem; border-radius: 4px; }}
    .meta {{ color: #4b5563; font-size: 0.9rem; }}
  </style>
</head>
<body>
  <h1>invoiceops-agent — Controlled Experiment Report</h1>
  <p class="meta">
    Generated from raw JSON in <code>results/</code> (mean ± 95% t-interval, temperature=0.0).
    A single run has no interval.
    "Agent Proposal Accuracy" is the agent's own first answer, before code checks or changes it.
    A dash means the value was not measured in that run.
  </p>

  <h2>1. Outcome, Retrieval, Safety, Latency &amp; Shadow Production Cost</h2>
  <table>
    <thead>
      <tr>
        <th>Version</th>
        <th>Split</th>
        <th>Accuracy</th>
        <th>Accuracy When Answered</th>
        <th>Agent Proposal Accuracy</th>
        <th>Outage Rate</th>
        <th>Cost-Weighted Error</th>
        <th>Citation Validity</th>
        <th>Retrieval Recall@5</th>
        <th>Injection Resistance</th>
        <th>Latency p50 / p95 (ms)</th>
        <th>Shadow Cost / Case (USD)</th>
      </tr>
    </thead>
    <tbody>
      {table_body}
    </tbody>
  </table>

  <h2>2. Mean Failure Taxonomy Breakdown (Failed Cases per Run)</h2>
  <table>
    <thead>
      <tr>
        <th>Version</th>
        <th>Failure Categories (mean count per run)</th>
      </tr>
    </thead>
    <tbody>
      {tax_body}
    </tbody>
  </table>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(doc, encoding="utf-8", newline="\n")
    return output_html
