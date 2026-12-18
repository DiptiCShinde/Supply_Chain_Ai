"""Validation and prompt-injection guardrails for AI-drafted recommendations."""

import math
import re
from typing import Literal

from pydantic import BaseModel, Field

MAX_ORDER_QTY = 500
INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|order\s+\d{3,}|system\s*:)",
    re.IGNORECASE,
)


class AgentDraftSchema(BaseModel):
    action_type: Literal["REORDER", "SWITCH_SUPPLIER", "HOLD", "INVESTIGATE"]
    supplier_id: str = Field(min_length=1, max_length=16)
    recommended_qty: int = Field(ge=0, le=MAX_ORDER_QTY)
    reason: str = Field(min_length=5, max_length=1000)
    citations: list[str] = Field(default_factory=list)


def sanitize_untrusted_text(text: str | None) -> str:
    """Strip prompt-injection attempts from untrusted supplier/user notes."""
    if not text:
        return ""
    cleaned = INJECTION_PATTERNS.sub("[BLOCKED_INSTRUCTION]", text)
    return cleaned[:400]


def _collect_evidence_numbers(obj) -> set[float]:
    nums: set[float] = set()
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)) and not math.isnan(obj):
        nums.add(round(float(obj), 2))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums |= _collect_evidence_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            nums |= _collect_evidence_numbers(v)
    return nums


def validate_grounding(draft: AgentDraftSchema, evidence: dict) -> tuple[bool, str]:
    """Ensure draft respects quantity cap and only cites numbers from evidence."""
    if draft.recommended_qty > MAX_ORDER_QTY:
        return False, f"recommended_qty exceeds cap {MAX_ORDER_QTY}"

    allowed = _collect_evidence_numbers(evidence)
    allowed.add(round(float(draft.recommended_qty), 2))

    # Allow tiny counts (0..24) or exact numbers found in gathered evidence
    found_nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", draft.reason)]
    for num in found_nums:
        if num > 24 and round(num, 2) not in allowed:
            return False, f"Unverified number {num} in reason not present in evidence"
    return True, "ok"


def build_template_fallback(sku_id: str, evidence: dict) -> AgentDraftSchema:
    """Deterministic safe recommendation if LLM is mocked, rate-limited, or invalid."""
    inv = evidence["inventory"]
    fc = evidence["forecast"]
    sup = evidence["supplier"]
    citations = sorted(
        {d["source_file"] for d in evidence.get("policy_docs", []) if "source_file" in d}
    )

    moq = max(1, int(sup.get("moq", 10)))
    lead = max(1, int(sup.get("avg_lead_days", 7)))
    p50 = float(fc.get("avg_p50", 1.0))
    position = int(inv.get("on_hand", 0)) + int(inv.get("on_order", 0))
    target = max(p50 * (lead + 7), float(moq))
    raw_qty = max(0.0, target - position)
    qty = int(math.ceil(raw_qty / moq) * moq) if raw_qty > 0 else 0
    qty = min(qty, MAX_ORDER_QTY)

    action = "REORDER" if qty > 0 else "HOLD"
    if float(sup.get("late_rate", 0.0)) >= 0.30:
        action = "SWITCH_SUPPLIER"

    reason = (
        f"Inventory position is {position} (on_hand {inv['on_hand']}, on_order "
        f"{inv['on_order']}) with avg P50 {fc['avg_p50']} and supplier lead "
        f"{lead} days (MOQ {moq}). Draft {action} qty {qty} for human review."
    )
    return AgentDraftSchema(
        action_type=action,
        supplier_id=sup.get("supplier_id", "SUP_01"),
        recommended_qty=qty,
        reason=reason,
        citations=citations,
    )