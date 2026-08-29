"""Checks mirroring the lab's "Kiểm tra kết quả" section.

Run:  pytest -q
"""
import uuid

from graph import build_graph, evaluate_customer, route_action

HIGH_RISK_CUSTOMER = {
    "tenure_months": 14, "monthly_charges": 95.0, "support_tickets": 5,
    "last_login_days": 60, "payment_failures": 0, "contract_type": "monthly",
}


def _config():
    return {"configurable": {"thread_id": uuid.uuid4().hex}}


# --- Hard rule -------------------------------------------------------------- #
def test_hard_rule_beats_confidence():
    state = {"proposed_action": "increase_credit_limit", "confidence_score": 0.99}
    assert route_action(state) == "human_review"  # NOT auto_execute


# --- Auto-execute -------------------------------------------------------- #
def test_auto_execute_low_risk_confident():
    state = {"proposed_action": "send_email", "confidence_score": 0.90}
    assert route_action(state) == "auto_execute"


# --- Escalation ---------------------------------------------------------- #
def test_escalate_when_confidence_below_threshold():
    state = {"proposed_action": "send_email", "confidence_score": 0.82}
    assert route_action(state) == "human_review"


# --- Agent reasoning shape --------------------------------------------------- #
def test_agent_output_shape():
    out = evaluate_customer(
        {"customer_id": "c1", "customer_data": {"last_login_days": 10}}
    )
    assert {"proposed_action", "confidence_score", "reasoning"} <= set(out)
    assert 0.0 <= out["confidence_score"] <= 1.0


# --- Interrupt + state preservation --------------------------------------- #
def test_graph_interrupts_before_high_risk_and_keeps_state():
    graph = build_graph()
    cfg = _config()
    graph.invoke({"customer_id": "c9", "customer_data": HIGH_RISK_CUSTOMER}, cfg)

    snap = graph.get_state(cfg)
    assert snap.next == ("execute_high_risk_action",)       # not run yet
    assert snap.values["customer_id"] == "c9"               # customer data preserved
    assert snap.values.get("final_action") is None


# --- Resume after Approve -> execute ------------------------------------- #
def test_resume_after_approve_executes():
    graph = build_graph()
    cfg = _config()
    graph.invoke({"customer_id": "c9", "customer_data": HIGH_RISK_CUSTOMER}, cfg)

    graph.update_state(cfg, {"human_decision": "approve"})
    out = graph.invoke(None, cfg)
    assert out["final_action"].startswith("executed:")


# --- Resume after Reject -> abort -------------------------------------- #
def test_resume_after_reject_aborts():
    graph = build_graph()
    cfg = _config()
    graph.invoke({"customer_id": "c9", "customer_data": HIGH_RISK_CUSTOMER}, cfg)

    graph.update_state(cfg, {"human_decision": "reject"})
    out = graph.invoke(None, cfg)
    assert out["final_action"].startswith("aborted:")
