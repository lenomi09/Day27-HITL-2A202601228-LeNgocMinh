"""LangGraph churn-risk workflow with Human-in-the-Loop.

Flow
----
    Customer Data
      -> evaluate_customer          (agent: proposed_action / confidence_score / reasoning)
      -> route_action               (conditional edge)
           |-- "auto_execute"  --> execute_low_risk_action      (runs immediately)
           |-- "human_review"  --> execute_high_risk_action      (interrupt_before -> waits)

The graph is compiled with ``MemorySaver()`` and
``interrupt_before=["execute_high_risk_action"]`` so that any action needing a
human pauses *before* it runs while the full state is checkpointed.
"""
from __future__ import annotations

from typing import Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from models import (
    DECISION_APPROVE,
    DECISION_AUTO,
    DECISION_REJECT,
    AuditEntry,
    append_audit,
)

AGENT_ID = "churn-agent-v1"

# --------------------------------------------------------------------------- #
# Policy configuration                                                         #
# --------------------------------------------------------------------------- #
# Low-risk action + confidence >= this threshold  ->  auto execute.
CONFIDENCE_THRESHOLD = 0.85

LOW_RISK_ACTIONS = {
    "send_email",
    "send_retention_offer",
    "schedule_call",
    "add_loyalty_points",
    "no_action",
}
HIGH_RISK_ACTIONS = {
    "increase_credit_limit",
    "issue_refund",
    "close_account",
    "waive_fee",
}
# Hard policy override: these ALWAYS go to human review, even at confidence 0.99.
# Checked BEFORE the confidence threshold inside route_action().
HARD_POLICY_ACTIONS = {"increase_credit_limit"}


class GraphState(TypedDict, total=False):
    # --- required by the lab spec ---
    customer_id: str
    proposed_action: str
    confidence_score: float
    reasoning: str
    human_decision: Optional[str]   # approve | reject | edit  (None until reviewed)
    # --- helpers ---
    customer_data: dict
    reviewer_id: Optional[str]
    final_action: Optional[str]     # "executed:<action>" | "aborted:<action>"


# --------------------------------------------------------------------------- #
# Nodes                                                                        #
# --------------------------------------------------------------------------- #
def evaluate_customer(state: GraphState) -> dict:
    """Rule-based churn agent.

    Returns ``proposed_action``, ``confidence_score`` (0.0-1.0) and ``reasoning``.
    Swap the body for an LLM call if desired - the interface stays the same.
    """
    data = state.get("customer_data", {}) or {}

    tenure = float(data.get("tenure_months", 12))
    monthly_charges = float(data.get("monthly_charges", 50.0))
    support_tickets = float(data.get("support_tickets", 0))
    last_login_days = float(data.get("last_login_days", 0))
    payment_failures = float(data.get("payment_failures", 0))
    contract_type = str(data.get("contract_type", "monthly"))

    risk = (
        min(last_login_days / 60.0, 1.0) * 0.35
        + min(support_tickets / 5.0, 1.0) * 0.25
        + min(payment_failures / 3.0, 1.0) * 0.20
        + (0.20 if contract_type == "monthly" else 0.0)
    )
    risk = round(min(risk, 1.0), 2)
    loyal = tenure >= 24

    if risk >= 0.70:
        proposed_action = (
            "increase_credit_limit" if monthly_charges >= 80 else "send_retention_offer"
        )
        # very risky -> the model is less sure the intervention will work
        confidence = round(0.60 + (1.0 - risk) * 0.25, 2)
    elif risk >= 0.40:
        proposed_action = "send_retention_offer"
        confidence = 0.82
    else:
        proposed_action = "send_email"
        confidence = 0.95 if loyal else 0.93

    confidence = max(0.0, min(1.0, confidence))
    reasoning = (
        f"Churn risk {risk:.2f} from last_login_days={last_login_days:.0f}, "
        f"support_tickets={support_tickets:.0f}, payment_failures={payment_failures:.0f}, "
        f"contract={contract_type}, tenure={tenure:.0f}m -> "
        f"propose '{proposed_action}' (confidence {confidence:.2f})."
    )
    return {
        "proposed_action": proposed_action,
        "confidence_score": confidence,
        "reasoning": reasoning,
    }


def execute_low_risk_action(state: GraphState) -> dict:
    """Auto-executed path: perform the action and log an agent audit entry."""
    action = state["proposed_action"]
    # (mock side-effect) e.g. enqueue an email / CRM task here.
    append_audit(
        AuditEntry(
            agent_id=AGENT_ID,
            action=action,
            confidence=float(state["confidence_score"]),
            reviewer_id=None,
            decision=DECISION_AUTO,
            customer_id=state.get("customer_id"),
            reasoning=state.get("reasoning"),
        )
    )
    return {"final_action": f"executed:{action}", "human_decision": DECISION_AUTO}


def execute_high_risk_action(state: GraphState) -> dict:
    """Runs only AFTER the graph is resumed by a human.

    The human audit entry is written by the caller (Streamlit / headless resumer)
    via :func:`record_human_decision` *before* the resume, so a Reject is still
    recorded even though the action is aborted here.
    """
    action = state["proposed_action"]
    decision = state.get("human_decision")

    if decision == DECISION_REJECT:
        return {"final_action": f"aborted:{action}"}

    # approve / edit / fallback -> perform the (possibly edited) action
    return {"final_action": f"executed:{action}"}


# --------------------------------------------------------------------------- #
# Conditional edge                                                             #
# --------------------------------------------------------------------------- #
def route_action(state: GraphState) -> str:
    """Return ``"auto_execute"`` or ``"human_review"``.

    Order matters: the hard policy override is evaluated *before* the confidence
    threshold, so ``increase_credit_limit`` can never be auto-executed.
    """
    action = state["proposed_action"]
    confidence = float(state["confidence_score"])

    # 1. Policy override (hard rule).
    if action in HARD_POLICY_ACTIONS:
        return "human_review"

    # 2. Any high-risk action needs a human.
    if action in HIGH_RISK_ACTIONS:
        return "human_review"

    # 3. Auto-execute a known low-risk action when confident enough.
    if action in LOW_RISK_ACTIONS and confidence >= CONFIDENCE_THRESHOLD:
        return "auto_execute"

    # 4. Low confidence / unknown action -> escalate.
    return "human_review"


# --------------------------------------------------------------------------- #
# Audit helper for the human decision                                          #
# --------------------------------------------------------------------------- #
def record_human_decision(
    state: GraphState | dict,
    decision: str,
    reviewer_id: str,
) -> AuditEntry:
    """Append one AuditEntry for a human approve / reject / edit."""
    return append_audit(
        AuditEntry(
            agent_id=AGENT_ID,
            action=state["proposed_action"],
            confidence=float(state["confidence_score"]),
            reviewer_id=reviewer_id,
            decision=decision,
            customer_id=state.get("customer_id"),
            reasoning=state.get("reasoning"),
        )
    )


# --------------------------------------------------------------------------- #
# Graph builder                                                                #
# --------------------------------------------------------------------------- #
def build_graph(checkpointer: Optional[MemorySaver] = None):
    """Compile the workflow. A fresh ``MemorySaver`` is used unless one is given."""
    builder = StateGraph(GraphState)
    builder.add_node("evaluate_customer", evaluate_customer)
    builder.add_node("execute_low_risk_action", execute_low_risk_action)
    builder.add_node("execute_high_risk_action", execute_high_risk_action)

    builder.add_edge(START, "evaluate_customer")
    builder.add_conditional_edges(
        "evaluate_customer",
        route_action,
        {
            "auto_execute": "execute_low_risk_action",
            "human_review": "execute_high_risk_action",
        },
    )
    builder.add_edge("execute_low_risk_action", END)
    builder.add_edge("execute_high_risk_action", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=["execute_high_risk_action"],
    )


# --------------------------------------------------------------------------- #
# Headless demo:  python graph.py                                              #
# --------------------------------------------------------------------------- #
def _demo() -> None:
    import uuid

    samples = {
        "loyal / healthy": {
            "customer_id": "CUST-1001",
            "tenure_months": 36, "monthly_charges": 45.0, "support_tickets": 0,
            "last_login_days": 2, "payment_failures": 0, "contract_type": "annual",
        },
        "slipping engagement": {
            "customer_id": "CUST-1002",
            "tenure_months": 8, "monthly_charges": 70.0, "support_tickets": 2,
            "last_login_days": 25, "payment_failures": 1, "contract_type": "monthly",
        },
        "high-value at risk": {
            "customer_id": "CUST-1003",
            "tenure_months": 14, "monthly_charges": 95.0, "support_tickets": 5,
            "last_login_days": 60, "payment_failures": 0, "contract_type": "monthly",
        },
    }

    graph = build_graph()
    for label, data in samples.items():
        thread_id = uuid.uuid4().hex
        config = {"configurable": {"thread_id": thread_id}}
        cid = data["customer_id"]

        graph.invoke({"customer_id": cid, "customer_data": data}, config)
        snap = graph.get_state(config)
        v = snap.values
        print(f"\n=== {label} ({cid}) ===")
        print(f"  proposed_action : {v['proposed_action']}")
        print(f"  confidence_score: {v['confidence_score']:.2f}")
        print(f"  reasoning       : {v['reasoning']}")

        if snap.next and "execute_high_risk_action" in snap.next:
            print(f"  -> INTERRUPTED before {snap.next} (state preserved, action not run)")
            # simulate a human approving from another surface
            record_human_decision(v, DECISION_APPROVE, "demo-reviewer")
            graph.update_state(config, {"human_decision": DECISION_APPROVE})
            v = graph.invoke(None, config)
            print(f"  -> resumed: final_action = {v['final_action']}")
        else:
            print(f"  -> AUTO: final_action = {v['final_action']}")

    print("\nAudit entries written to audit_log.json")


if __name__ == "__main__":
    _demo()
