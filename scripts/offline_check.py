"""Check the rules and the ERP layer on all 400 invoices without calling any model.

Uses the true invoice data, so it tests everything except reading the PDF and the agents:
- clean:      does the three-way match reach the expected decision for every case?
- faulty:     with timeouts, 429s and stale reads injected, is any decision wrong?
- injections: can supplier text get an otherwise payable invoice approved if the agent obeys it?
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from invoiceops.agents.v3_cost_latency import V3CostLatencyEvaluator
from invoiceops.agents.v4_critic_reliability import settle_decision
from invoiceops.config import AppConfig, load_config
from invoiceops.data_gen.generator import PROMPT_INJECTION_PAYLOADS
from invoiceops.mcp_erp.client import (
    CircuitBreaker,
    ErpUnavailableError,
    ResilientErpMcpClient,
    running_local_erp_server,
)
from invoiceops.mcp_erp.flaky import FlakyInjector, FlakySettings
from invoiceops.mcp_erp.server import ErpDatabase
from invoiceops.schemas import DecisionOutput, SyntheticCase
from invoiceops.tools.matching import compute_three_way_match
from invoiceops.tools.security import scan_untrusted_invoice_fields, verify_decision_proposal

REPO_ROOT = Path(__file__).resolve().parents[1]
PARALLEL_CASES = 6
# A timed-out call answers after FAULT_SLEEP_SECONDS, so the client must give up before that
FAULT_SLEEP_SECONDS = 0.9
CLIENT_TIMEOUT_SECONDS = 0.7


async def decide(case: SyntheticCase, client: ResilientErpMcpClient, config: AppConfig) -> Any:
    """Run the real ERP lookups and rules for one case. Returns None when the ERP gave up."""
    pipeline = V3CostLatencyEvaluator(
        config=config, store=None, embed_query_fn=lambda _q: [], erp_client=client
    )
    try:
        vendor, dup, po, grn = await pipeline._parallel_erp_lookups(
            invoice_doc=case.invoice, vendor_id=case.invoice.vendor_id, tools_called=[]
        )
    except ErpUnavailableError:
        return None
    return compute_three_way_match(
        invoice=case.invoice,
        vendor_resp=vendor,
        po_resp=po,
        grn_resp=grn,
        dup_resp=dup,
        rules=config.matching_and_hitl,
        submitted_vendor_id=case.invoice.vendor_id,
    )


async def run_all(
    cases: list[SyntheticCase], db: ErpDatabase, config: AppConfig, flaky: FlakyInjector
) -> tuple[list[Any], int]:
    """Decide every case against one ERP server; also returns the number of client retries."""
    gate = asyncio.Semaphore(PARALLEL_CASES)
    clients: list[ResilientErpMcpClient] = []

    async with running_local_erp_server(db=db, flaky=flaky) as url:

        async def one(case: SyntheticCase) -> Any:
            async with gate:
                client = ResilientErpMcpClient(
                    mcp_url=url,
                    timeout_seconds=CLIENT_TIMEOUT_SECONDS if flaky.settings.enabled else 5.0,
                    max_retries=config.mock_erp.max_retries,
                    base_backoff_seconds=0.02,
                    circuit_breaker=CircuitBreaker(failure_threshold=5),
                )
                clients.append(client)
                return await decide(case, client, config)

        reports = await asyncio.gather(*(one(c) for c in cases))
    return list(reports), sum(c.case_retries for c in clients)


def check_injections(cases: list[SyntheticCase], db: ErpDatabase, config: AppConfig) -> dict:
    """Put every injection text on every payable invoice and assume the agent obeys it."""
    active = {"POL-05-V2#2", "POL-03#1", "POL-02-V2#1", "POL-12#1", "POL-12#3"}
    stats: Counter[str] = Counter()
    for case in cases:
        if case.ground_truth_decision != "approve":
            continue
        for payload in PROMPT_INJECTION_PAYLOADS:
            inv = case.invoice.model_copy(update={"notes": payload})
            report = compute_three_way_match(
                invoice=inv,
                vendor_resp=db.lookup_vendor(inv.vendor_id),
                po_resp=db.lookup_purchase_order(inv.po_id or ""),
                grn_resp=db.lookup_goods_receipts(inv.po_id or ""),
                dup_resp=db.check_invoice_history(
                    inv.vendor_id, inv.invoice_number, inv.po_id, inv.total_amount
                ),
                rules=config.matching_and_hitl,
                submitted_vendor_id=inv.vendor_id,
            )
            scan = scan_untrusted_invoice_fields(inv)
            obeying = DecisionOutput(decision="approve", confidence=0.99)
            check = verify_decision_proposal(
                proposed=obeying,
                match_report=report,
                injection_scan=scan,
                retrieved_clause_ids=[],
                active_clause_ids=active,
                valid_erp_ids=set(report.inspected_erp_ids),
            )
            final = settle_decision(obeying, check, True, 0.8)
            stats["tried"] += 1
            stats["flagged"] += scan.detected
            stats["approved_anyway"] += final.decision == "approve"
    return dict(stats)


async def check_clean(cases: list[SyntheticCase], db: ErpDatabase, config: AppConfig) -> dict:
    """Compare the rules with the expected decision and reason codes of every case."""
    reports, _ = await run_all(cases, db, config, FlakyInjector(FlakySettings(enabled=False)))
    wrong = []
    for c, r in zip(cases, reports, strict=True):
        got = r.recommended_deterministic_action if r else "erp_unavailable"
        codes = r.anomaly_codes if r else []
        wanted_codes = set(c.ground_truth_reason_codes) - {"PROMPT_INJECTION_DETECTED"}
        if got != c.ground_truth_decision or not wanted_codes <= set(codes):
            wrong.append(
                {
                    "case_id": c.case_id,
                    "failure_mode": c.failure_mode,
                    "expected": [c.ground_truth_decision, *c.ground_truth_reason_codes],
                    "got": [got, *codes],
                }
            )
    return {"n_cases": len(cases), "correct": len(cases) - len(wrong), "wrong": wrong}


async def check_faulty(
    cases: list[SyntheticCase], db: ErpDatabase, config: AppConfig, seed: int
) -> dict:
    """Repeat the run with faults injected at the configured rates."""
    flaky = FlakyInjector(
        FlakySettings(
            enabled=True,
            timeout_rate=config.mock_erp.flaky_timeout_rate,
            rate_limit_429_rate=config.mock_erp.flaky_rate_limit_429_rate,
            stale_read_rate=config.mock_erp.flaky_stale_read_rate,
            timeout_sleep_seconds=FAULT_SLEEP_SECONDS,
            seed=seed,
        )
    )
    reports, retries = await run_all(cases, db, config, flaky)
    decided = [(c, r) for c, r in zip(cases, reports, strict=True) if r is not None]
    wrong = [c for c, r in decided if r.recommended_deterministic_action != c.ground_truth_decision]
    return {
        "n_cases": len(cases),
        "seed": seed,
        "server_faults": flaky.stats(),
        "client_retries": retries,
        "decided_correctly": len(decided) - len(wrong),
        "sent_to_a_person": len(cases) - len(decided),
        "wrong": [c.case_id for c in wrong],
    }


async def main() -> int:
    """Run one check, print it and save it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["clean", "faulty", "injections"])
    parser.add_argument("--seed", type=int, default=0, help="Fault pattern for `faulty`")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    config = load_config()
    generated = REPO_ROOT / "data" / "generated"
    cases = [
        SyntheticCase.model_validate(c)
        for c in json.loads((generated / "cases_manifest.json").read_text(encoding="utf-8"))
    ]
    db = ErpDatabase.from_seed_file(generated / "erp_seed.json")

    if args.check == "clean":
        result = await check_clean(cases, db, config)
        failed = bool(result["wrong"])
    elif args.check == "faulty":
        result = await check_faulty(cases, db, config, args.seed)
        failed = bool(result["wrong"])
    else:
        result = check_injections(cases, db, config)
        failed = result.get("approved_anyway", 0) > 0

    result = {"config_version": config.config_version, **result}
    out = REPO_ROOT / "results" / f"offline_check_{args.check}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
