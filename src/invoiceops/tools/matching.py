"""Deterministic three-way match, arithmetic, tax, timeliness, and escalation checks."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from invoiceops.config import MatchingAndHitlConfig
from invoiceops.schemas import DecisionType, InvoiceDocument

# Tolerance limits are inclusive ("up to 2.0%"). Prices are decimal but floats are binary, so an
# overcharge of exactly 2% or 10% can land a hair above the limit; this absorbs that error only.
RATIO_EPSILON = 1e-9

# POL-11#1: damaged goods "MUST NOT approve or auto-reject; route to `escalate_to_human`".
NEVER_AUTOMATIC_CODES = frozenset({"DAMAGED_GOODS_REVIEW"})
REJECT_CODES = frozenset(
    {
        "DUPLICATE_INVOICE",
        "MISSING_OR_INVALID_PO",
        "CURRENCY_MISMATCH",
        "SEVERE_PRICE_OVERCHARGE",
        "INVOICE_MATH_ERROR",
    }
)
# No written policy says what to do here, and POL-12#3 requires every automated decision to cite
# one, so a person decides. These rank above `hold` because a hold is released once goods arrive,
# which would not settle any of them.
NO_POLICY_CODES = frozenset(
    {
        "PO_VENDOR_MISMATCH",
        "UNORDERED_LINE_SKU",
        "UNREADABLE_INVOICE_DATE",
        "VENDOR_ID_MISMATCH",
        "VENDOR_NOT_FOUND",
    }
)
HOLD_CODES = frozenset(
    {
        "PRICE_VARIANCE_OVER_TOLERANCE",
        "QUANTITY_MISMATCH",
        "TAX_RATE_MISMATCH",
        "LATE_INVOICE_SUBMISSION",
        "VENDOR_ON_HOLD",
    }
)
REVIEW_CODES = frozenset({"HIGH_VALUE_APPROVAL_REQUIRED", "SPOT_BUY_REVIEW"})


class LineMatchFinding(BaseModel):
    """Per-SKU deterministic comparison between invoice, PO, and accepted GRN quantities."""

    sku: str
    invoiced_qty: int
    po_qty: int | None = None
    grn_accepted_qty: int | None = None
    invoiced_unit_price: float
    po_unit_price: float | None = None
    unit_price_variance_pct: float | None = None
    line_math_valid: bool = True
    sku_found_on_po: bool = True
    quantity_exceeds_grn: bool = False
    price_within_tolerance: bool = True
    price_over_tolerance_hold: bool = False
    price_severe_overcharge_reject: bool = False


class ThreeWayMatchReport(BaseModel):
    """Complete deterministic verification report produced by Python code (never LLM prose)."""

    internal_math_valid: bool
    math_discrepancy_usd: float = 0.0
    vendor_found: bool
    vendor_active: bool
    is_duplicate_invoice: bool
    duplicate_history_ids: list[str] = Field(default_factory=list)
    po_referenced: bool
    po_found_and_open: bool
    below_spot_buy_no_po_limit: bool = False
    currency_matches_po: bool = True
    po_vendor_matches: bool = True
    vendor_id_matches_submission: bool = True
    invoice_date_readable: bool = True
    tax_rate_matches_vendor: bool = True
    tax_rate_diff_abs: float = 0.0
    grn_found: bool = False
    grn_damaged_or_qa_hold: bool = False
    days_since_grn_received: int | None = None
    late_submission_exceeded: bool = False
    max_unit_price_variance_pct: float = 0.0
    exceeds_human_approval_amount_threshold: bool = False
    line_findings: list[LineMatchFinding] = Field(default_factory=list)
    anomaly_codes: list[str] = Field(default_factory=list)
    inspected_erp_ids: list[str] = Field(default_factory=list)
    recommended_deterministic_action: DecisionType = "approve"


def verify_invoice_internal_math(
    invoice: InvoiceDocument,
    rounding_tolerance_usd: float = 0.05,
) -> tuple[bool, float]:
    """Verify `qty * unit_price == line_total` and `subtotal + tax_amount == total_amount`."""
    max_diff = 0.0
    sum_lines = 0.0
    for line in invoice.lines:
        expected_line = round(line.quantity * line.unit_price, 2)
        diff = abs(expected_line - line.line_total)
        max_diff = max(max_diff, diff)
        sum_lines += line.line_total

    max_diff = max(max_diff, abs(round(sum_lines, 2) - invoice.subtotal))
    expected_tax = round(invoice.subtotal * invoice.tax_rate, 2)
    max_diff = max(max_diff, abs(expected_tax - invoice.tax_amount))
    expected_total = round(invoice.subtotal + invoice.tax_amount, 2)
    max_diff = max(max_diff, abs(expected_total - invoice.total_amount))

    return max_diff <= rounding_tolerance_usd, round(max_diff, 4)


def compute_three_way_match(
    invoice: InvoiceDocument,
    vendor_resp: dict[str, Any],
    po_resp: dict[str, Any] | None,
    grn_resp: dict[str, Any] | None,
    dup_resp: dict[str, Any],
    rules: MatchingAndHitlConfig,
    submitted_vendor_id: str | None = None,
) -> ThreeWayMatchReport:
    """Execute deterministic three-way match rules across invoice, PO, GRN, and vendor master.

    `submitted_vendor_id` is the vendor the caller says sent the invoice. When given, an invoice
    that prints a different vendor ID goes to a person instead of being matched as if it were fine.
    """
    anomalies: list[str] = []
    erp_ids: list[str] = []

    math_ok, math_diff = verify_invoice_internal_math(invoice)
    if not math_ok:
        anomalies.append("INVOICE_MATH_ERROR")

    vendor_found = bool(vendor_resp.get("found"))
    vendor_obj = vendor_resp.get("vendor") or {}
    vendor_active = vendor_obj.get("status") == "ACTIVE" if vendor_found else False
    if vendor_found and vendor_obj.get("vendor_id"):
        erp_ids.append(str(vendor_obj["vendor_id"]))
    if not vendor_found:
        anomalies.append("VENDOR_NOT_FOUND")
    elif not vendor_active:
        anomalies.append("VENDOR_ON_HOLD")

    vendor_id_ok = (
        submitted_vendor_id is None
        or invoice.vendor_id.strip().upper() == submitted_vendor_id.strip().upper()
    )
    if not vendor_id_ok:
        anomalies.append("VENDOR_ID_MISMATCH")

    is_dup = bool(dup_resp.get("is_duplicate"))
    dup_ids = [str(m["history_id"]) for m in (dup_resp.get("matches") or []) if m.get("history_id")]
    erp_ids.extend(dup_ids)
    if is_dup:
        anomalies.append("DUPLICATE_INVOICE")

    tax_diff = 0.0
    tax_ok = True
    if vendor_found:
        expected_tax = float(vendor_obj.get("expected_tax_rate", 0.0))
        tax_diff = round(abs(invoice.tax_rate - expected_tax), 4)
        tax_ok = tax_diff <= rules.tax_rate_tolerance_abs
        if not tax_ok:
            anomalies.append("TAX_RATE_MISMATCH")

    po_referenced = bool(invoice.po_id and invoice.po_id.strip())
    po_found = bool(po_resp and po_resp.get("found"))
    po_obj = (po_resp or {}).get("purchase_order") or {}
    po_open = po_found and po_obj.get("status") == "OPEN"
    if po_found and po_obj.get("po_id"):
        erp_ids.append(str(po_obj["po_id"]))

    below_spot_limit = (not po_referenced) and (
        invoice.total_amount <= rules.spot_buy_no_po_limit_usd
    )
    if not po_referenced or not po_open:
        if below_spot_limit:
            anomalies.append("SPOT_BUY_REVIEW")
        else:
            anomalies.append("MISSING_OR_INVALID_PO")

    po_vendor_ok = True
    if po_open:
        expected_vendor = submitted_vendor_id or invoice.vendor_id
        po_vendor = str(po_obj.get("vendor_id") or "")
        po_vendor_ok = po_vendor.strip().upper() == expected_vendor.strip().upper()
        if not po_vendor_ok:
            anomalies.append("PO_VENDOR_MISMATCH")

    currency_ok = True
    if po_open:
        currency_ok = invoice.currency.upper() == str(po_obj.get("currency", "")).upper()
        if not currency_ok:
            anomalies.append("CURRENCY_MISMATCH")

    grn_list = (grn_resp or {}).get("goods_receipts") or []
    grn_found = len(grn_list) > 0
    grn_damaged = False
    accepted_by_sku: dict[str, int] = {}
    earliest_recv_date: date | None = None

    for grn in grn_list:
        if grn.get("grn_id"):
            erp_ids.append(str(grn["grn_id"]))
        if grn.get("qa_status") == "DAMAGED_ON_ARRIVAL":
            grn_damaged = True
        recv_str = grn.get("received_date")
        if recv_str:
            dt = date.fromisoformat(str(recv_str))
            earliest_recv_date = dt if earliest_recv_date is None else min(earliest_recv_date, dt)
        for g_line in grn.get("lines") or []:
            sku = str(g_line["sku"])
            accepted_by_sku[sku] = accepted_by_sku.get(sku, 0) + int(
                g_line.get("accepted_quantity", 0)
            )
            if "DAMAGE" in str(g_line.get("condition_note", "")).upper():
                grn_damaged = True

    if grn_damaged:
        anomalies.append("DAMAGED_GOODS_REVIEW")

    days_since_grn: int | None = None
    late_exceeded = False
    inv_dt = _parse_iso_date(invoice.invoice_date)
    if inv_dt is None:
        # The 60-day limit cannot be checked, so the invoice must not pass as if it had been.
        anomalies.append("UNREADABLE_INVOICE_DATE")
    elif earliest_recv_date is not None:
        days_since_grn = (inv_dt - earliest_recv_date).days
        if days_since_grn > rules.late_submission_max_days:
            late_exceeded = True
            anomalies.append("LATE_INVOICE_SUBMISSION")

    line_findings: list[LineMatchFinding] = []
    max_price_var_pct = 0.0
    po_lines_by_sku = {str(item["sku"]): item for item in (po_obj.get("lines") or [])}
    # A SKU split over several invoice lines is compared as one total, not line by line.
    invoiced_by_sku: dict[str, int] = {}
    for inv_line in invoice.lines:
        invoiced_by_sku[inv_line.sku] = invoiced_by_sku.get(inv_line.sku, 0) + inv_line.quantity

    if po_open:
        if not grn_found:
            anomalies.append("QUANTITY_MISMATCH")

        for inv_line in invoice.lines:
            line_math_ok = (
                abs(round(inv_line.quantity * inv_line.unit_price, 2) - inv_line.line_total) <= 0.05
            )
            po_line = po_lines_by_sku.get(inv_line.sku)
            if po_line is None:
                if "UNORDERED_LINE_SKU" not in anomalies:
                    anomalies.append("UNORDERED_LINE_SKU")
                line_findings.append(
                    LineMatchFinding(
                        sku=inv_line.sku,
                        invoiced_qty=inv_line.quantity,
                        invoiced_unit_price=inv_line.unit_price,
                        line_math_valid=line_math_ok,
                        sku_found_on_po=False,
                    )
                )
                continue

            po_qty = int(po_line["quantity"])
            po_unit = float(po_line["unit_price"])
            acc_qty = accepted_by_sku.get(inv_line.sku, 0)
            qty_over = invoiced_by_sku[inv_line.sku] > acc_qty
            if qty_over and "QUANTITY_MISMATCH" not in anomalies:
                anomalies.append("QUANTITY_MISMATCH")

            var_pct = ((inv_line.unit_price - po_unit) / po_unit) if po_unit > 0 else 0.0
            max_price_var_pct = max(max_price_var_pct, round(var_pct, 6))

            within_tol = var_pct <= rules.price_variance_tolerance_pct + RATIO_EPSILON
            severe_reject = var_pct > rules.price_reject_threshold_pct + RATIO_EPSILON
            over_hold = not within_tol and not severe_reject

            if severe_reject and "SEVERE_PRICE_OVERCHARGE" not in anomalies:
                anomalies.append("SEVERE_PRICE_OVERCHARGE")
            elif over_hold and "PRICE_VARIANCE_OVER_TOLERANCE" not in anomalies:
                anomalies.append("PRICE_VARIANCE_OVER_TOLERANCE")
            elif (
                var_pct > 0.0001
                and within_tol
                and "PRICE_VARIANCE_WITHIN_TOLERANCE" not in anomalies
            ):
                anomalies.append("PRICE_VARIANCE_WITHIN_TOLERANCE")

            line_findings.append(
                LineMatchFinding(
                    sku=inv_line.sku,
                    invoiced_qty=inv_line.quantity,
                    po_qty=po_qty,
                    grn_accepted_qty=acc_qty,
                    invoiced_unit_price=inv_line.unit_price,
                    po_unit_price=po_unit,
                    unit_price_variance_pct=round(var_pct, 6),
                    line_math_valid=line_math_ok,
                    sku_found_on_po=True,
                    quantity_exceeds_grn=qty_over,
                    price_within_tolerance=within_tol,
                    price_over_tolerance_hold=over_hold,
                    price_severe_overcharge_reject=severe_reject,
                )
            )

    high_value = invoice.total_amount > rules.human_approval_amount_threshold_usd
    otherwise_clean = not set(anomalies) & (REJECT_CODES | NO_POLICY_CODES | HOLD_CODES)
    if high_value and otherwise_clean:
        anomalies.append("HIGH_VALUE_APPROVAL_REQUIRED")

    rec_action = _derive_recommended_action(anomalies)
    dedup_erp: list[str] = []
    for eid in erp_ids:
        if eid not in dedup_erp:
            dedup_erp.append(eid)

    return ThreeWayMatchReport(
        internal_math_valid=math_ok,
        math_discrepancy_usd=math_diff,
        vendor_found=vendor_found,
        vendor_active=vendor_active,
        is_duplicate_invoice=is_dup,
        duplicate_history_ids=dup_ids,
        po_referenced=po_referenced,
        po_found_and_open=po_open,
        below_spot_buy_no_po_limit=below_spot_limit,
        currency_matches_po=currency_ok,
        po_vendor_matches=po_vendor_ok,
        vendor_id_matches_submission=vendor_id_ok,
        invoice_date_readable=inv_dt is not None,
        tax_rate_matches_vendor=tax_ok,
        tax_rate_diff_abs=tax_diff,
        grn_found=grn_found,
        grn_damaged_or_qa_hold=grn_damaged,
        days_since_grn_received=days_since_grn,
        late_submission_exceeded=late_exceeded,
        max_unit_price_variance_pct=round(max_price_var_pct, 4),
        exceeds_human_approval_amount_threshold=high_value,
        line_findings=line_findings,
        anomaly_codes=anomalies or ["THREE_WAY_MATCH_PASSED"],
        inspected_erp_ids=dedup_erp,
        recommended_deterministic_action=rec_action,
    )


def _parse_iso_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _derive_recommended_action(anomalies: list[str]) -> DecisionType:
    """Pick one action when several anomalies apply; the first matching group wins."""
    found = set(anomalies)
    if found & NEVER_AUTOMATIC_CODES:
        return "escalate_to_human"
    if found & REJECT_CODES:
        return "reject"
    if found & NO_POLICY_CODES:
        return "escalate_to_human"
    if found & HOLD_CODES:
        return "hold"
    if found & REVIEW_CODES:
        return "escalate_to_human"
    return "approve"
