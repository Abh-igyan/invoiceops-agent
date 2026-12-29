"""Re-score the p1.0.0 runs of v0-v3 without the answer-parsing bug (FL-007).

Those versions joined the streamed parts of the model's answer with a newline. When a part ended
inside a string, valid JSON became unreadable and the case was recorded as `extraction_error` with
a forced escalation. The raw answer was saved in `explanation`, so the decision the model really
gave can be read from it. Nothing is called again and no other record is changed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from invoiceops.config import load_config
from invoiceops.eval.metrics import compute_weighted_error_cost

REPO_ROOT = Path(__file__).resolve().parents[1]
DECISION_RE = re.compile(r'"decision":"(approve|hold|reject|escalate_to_human)"')


def rescore(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return published and corrected scores for the records of one version."""
    weights = load_config().evaluation.error_cost_weights
    correct = published = 0
    cost = published_cost = 0.0
    repaired: list[dict[str, Any]] = []
    unreadable: list[str] = []
    for rec in records:
        truth, decision = rec["ground_truth_decision"], rec["predicted_decision"]
        published += rec["is_correct"]
        published_cost += rec["weighted_error_cost"]
        # Only answers the parser gave up on; a real decision never carries this code
        if "SCHEMA_VALIDATION_FAILED" in rec["predicted_reason_codes"]:
            match = DECISION_RE.search(re.sub(r"\s", "", rec["explanation"]))
            if match is None:
                unreadable.append(f"{rec['case_id']} run {rec['rep_index']}")
            else:
                decision = match.group(1)
                repaired.append(
                    {
                        "case_id": rec["case_id"],
                        "run": rec["rep_index"],
                        "decision_in_raw_answer": decision,
                        "expected": truth,
                    }
                )
        correct += decision == truth
        cost += compute_weighted_error_cost(truth, decision, weights)
    n = len(records)
    return {
        "n": n,
        "published_correct": published,
        "corrected_correct": correct,
        "published_cost_weighted_error": round(published_cost / n, 4),
        "corrected_cost_weighted_error": round(cost / n, 4),
        "repaired_cases": repaired,
        "raw_answer_unreadable": unreadable,
    }


def main() -> None:
    """Re-score each version and save the result."""
    lines = (REPO_ROOT / "results" / "eval_runs.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    result = {
        version: rescore(
            [
                r
                for r in records
                if r["experiment_version"] == version
                and r["config_version"] == "p1.0.0"
                and r["split_name"] == "golden_12"
            ]
        )
        for version in ("v0", "v1", "v2", "v3")
    }
    out = REPO_ROOT / "results" / "rescore_p1.0.0.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    for version, r in result.items():
        print(
            f"{version}: published {r['published_correct']}/{r['n']}, "
            f"corrected {r['corrected_correct']}/{r['n']}; cost-weighted error "
            f"{r['published_cost_weighted_error']} -> {r['corrected_cost_weighted_error']}; "
            f"unreadable {len(r['raw_answer_unreadable'])}"
        )


if __name__ == "__main__":
    main()
