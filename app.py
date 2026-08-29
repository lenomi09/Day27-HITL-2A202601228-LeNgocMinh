"""Streamlit Human-in-the-Loop review console for the churn-risk agent.

Run:  streamlit run app.py

Flow implemented here
---------------------
1. Build the graph once per session (own MemorySaver, fixed thread_id).
2. "Run agent"  -> graph.invoke(initial_state, config)
3. Read graph.get_state(config):
     * .next empty                       -> low-risk action already auto-executed
     * .next == ("execute_high_risk_action",) -> paused, needs a human
4. Approve / Reject / Edit:
     record_human_decision(...)                      # append AuditEntry
     graph.update_state(config, {...})               # write human_decision
     graph.invoke(None, config)                      # resume the graph
"""
from __future__ import annotations

import uuid

import streamlit as st

from graph import (
    CONFIDENCE_THRESHOLD,
    HARD_POLICY_ACTIONS,
    build_graph,
    record_human_decision,
)
from models import (
    AUDIT_LOG_PATH,
    DECISION_APPROVE,
    DECISION_EDIT,
    DECISION_REJECT,
    read_audit,
)

st.set_page_config(page_title="Day 27 - HITL Churn Agent", page_icon="🧑‍⚖️", layout="wide")

SAMPLE_CUSTOMERS = {
    "Loyal & healthy (auto-execute)": {
        "customer_id": "CUST-1001",
        "tenure_months": 36, "monthly_charges": 45.0, "support_tickets": 0,
        "last_login_days": 2, "payment_failures": 0, "contract_type": "annual",
    },
    "Slipping engagement (escalate)": {
        "customer_id": "CUST-1002",
        "tenure_months": 8, "monthly_charges": 70.0, "support_tickets": 2,
        "last_login_days": 25, "payment_failures": 1, "contract_type": "monthly",
    },
    "High-value at risk (hard policy)": {
        "customer_id": "CUST-1003",
        "tenure_months": 14, "monthly_charges": 95.0, "support_tickets": 5,
        "last_login_days": 60, "payment_failures": 0, "contract_type": "monthly",
    },
}

ss = st.session_state
ss.setdefault("thread_id", uuid.uuid4().hex)
ss.setdefault("graph", build_graph())
ss.setdefault("started", False)


def config() -> dict:
    return {"configurable": {"thread_id": ss.thread_id}}


def new_session() -> None:
    ss.thread_id = uuid.uuid4().hex
    ss.graph = build_graph()
    ss.started = False


# --------------------------------------------------------------------------- #
# Sidebar                                                                      #
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Reviewer")
    reviewer_id = st.text_input("reviewer_id", value="reviewer-01")

    st.divider()
    st.metric("Confidence threshold", f"{CONFIDENCE_THRESHOLD:.2f}")
    st.caption("Hard policy (always human review): "
               + ", ".join(sorted(HARD_POLICY_ACTIONS)))
    st.caption(f"Audit log file: `{AUDIT_LOG_PATH.name}`")

    st.divider()
    if st.button("🔄 New review session", use_container_width=True):
        new_session()
        st.rerun()
    st.caption(f"thread_id = `{ss.thread_id[:8]}…`")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
st.title("🧑‍⚖️ Human-in-the-Loop — Churn Risk Agent")

col_in, col_review = st.columns(2)

with col_in:
    st.subheader("1 · Customer input")
    choice = st.selectbox("Sample customer", list(SAMPLE_CUSTOMERS))
    base = dict(SAMPLE_CUSTOMERS[choice])

    customer_id = st.text_input("customer_id", base["customer_id"])
    a, b = st.columns(2)
    tenure = a.number_input("tenure_months", 0, 240, int(base["tenure_months"]))
    charges = b.number_input("monthly_charges", 0.0, 1000.0, float(base["monthly_charges"]))
    tickets = a.number_input("support_tickets", 0, 50, int(base["support_tickets"]))
    login_days = b.number_input("last_login_days", 0, 365, int(base["last_login_days"]))
    failures = a.number_input("payment_failures", 0, 20, int(base["payment_failures"]))
    contract = b.selectbox(
        "contract_type", ["monthly", "annual"],
        index=0 if base["contract_type"] == "monthly" else 1,
    )

    if st.button("▶ Run agent", type="primary", use_container_width=True):
        new_session()
        customer_data = {
            "tenure_months": tenure, "monthly_charges": charges,
            "support_tickets": tickets, "last_login_days": login_days,
            "payment_failures": failures, "contract_type": contract,
        }
        ss.graph.invoke(
            {"customer_id": customer_id, "customer_data": customer_data}, config()
        )
        ss.started = True
        st.rerun()

with col_review:
    st.subheader("2 · Agent proposal & review")

    if not ss.started:
        st.info("Fill the customer form and press **Run agent**.")
    else:
        snap = ss.graph.get_state(config())
        v = snap.values

        st.write(f"**customer_id:** `{v.get('customer_id')}`")
        m1, m2 = st.columns(2)
        m1.metric("proposed_action", v.get("proposed_action", "—"))
        m2.metric("confidence_score", f"{float(v.get('confidence_score', 0)):.2f}")
        st.progress(min(max(float(v.get("confidence_score", 0)), 0.0), 1.0))
        st.caption(v.get("reasoning", ""))
        st.divider()

        pending = bool(snap.next) and "execute_high_risk_action" in snap.next

        if not pending:
            final = v.get("final_action", "") or ""
            decision = v.get("human_decision")
            if final.startswith("executed:"):
                act = final.split(":", 1)[1]
                if decision in (DECISION_APPROVE, DECISION_EDIT):
                    st.success(f"✅ Human **{decision}** → executed `{act}`")
                else:
                    st.success(f"✅ Auto-executed low-risk action `{act}`")
            elif final.startswith("aborted:"):
                st.warning(f"⛔ Human **reject** → aborted `{final.split(':', 1)[1]}`")
            else:
                st.write(final or "done")
            st.caption("An audit entry was appended to audit_log.json.")
        else:
            st.warning(
                "⏸ Graph interrupted **before** `execute_high_risk_action`. "
                "A human decision is required to continue."
            )
            c_ap, c_rj = st.columns(2)
            if c_ap.button("✅ Approve", use_container_width=True):
                record_human_decision(v, DECISION_APPROVE, reviewer_id)
                ss.graph.update_state(
                    config(),
                    {"human_decision": DECISION_APPROVE, "reviewer_id": reviewer_id},
                )
                ss.graph.invoke(None, config())
                st.rerun()
            if c_rj.button("❌ Reject", use_container_width=True):
                record_human_decision(v, DECISION_REJECT, reviewer_id)
                ss.graph.update_state(
                    config(),
                    {"human_decision": DECISION_REJECT, "reviewer_id": reviewer_id},
                )
                ss.graph.invoke(None, config())
                st.rerun()

            with st.expander("✏️ Edit action, then approve"):
                new_action = st.text_input(
                    "New proposed_action", v.get("proposed_action", "")
                )
                if st.button("💾 Save edit & resume", use_container_width=True):
                    edited = {**v, "proposed_action": new_action}
                    record_human_decision(edited, DECISION_EDIT, reviewer_id)
                    ss.graph.update_state(
                        config(),
                        {
                            "human_decision": DECISION_EDIT,
                            "proposed_action": new_action,
                            "reviewer_id": reviewer_id,
                        },
                    )
                    ss.graph.invoke(None, config())
                    st.rerun()

# --------------------------------------------------------------------------- #
# Audit trail                                                                  #
# --------------------------------------------------------------------------- #
st.divider()
st.subheader("3 · Audit trail")

entries = read_audit()
if entries:
    st.dataframe(list(reversed(entries)), use_container_width=True)
    st.caption(f"{len(entries)} entries · newest first · stored at {AUDIT_LOG_PATH}")
else:
    st.caption("No audit entries yet — run the agent and make a decision.")
