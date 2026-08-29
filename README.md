# Day 27 — Human-in-the-Loop Churn Risk Agent

LangGraph workflow đánh giá **churn risk** của khách hàng. Agent đề xuất hành động
kèm `confidence_score` và `reasoning`; **confidence routing + hard policy rule**
quyết định auto-execute hay dừng lại chờ người duyệt. Hành động rủi ro cao bị
`interrupt_before` chặn lại, một reviewer Approve / Reject / Edit qua Streamlit,
graph resume và mọi quyết định được ghi vào audit log.

```
Customer Data
    |
    v
evaluate_customer            -> proposed_action, confidence_score, reasoning
    |
    v
route_action (Confidence Routing + Hard Rules)
    |
    +--------------------------+---------------------------------+
    | low-risk & confident     | high-risk / hard policy / low confidence
    v                          v
execute_low_risk_action    execute_high_risk_action  <-- interrupt_before (PAUSE)
    | (auto)                    |
    |                          v
    |                    Streamlit review:  Approve | Reject | Edit
    |                          |
    |                    update_state -> invoke(None, config)  (resume)
    |                          |
    +------------+-------------+
                 v
            audit_log.json
```

## 1. Cài đặt dependency

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Yêu cầu Python 3.10+. Thư viện chính: `langgraph`, `langchain`, `streamlit`, `pydantic`.

## 2. Chạy LangGraph workflow (headless)

```bash
python graph.py
```

Chạy 3 khách hàng mẫu qua graph và in ra `proposed_action` / `confidence_score` /
`reasoning`. Khách bị route sang high-risk sẽ **INTERRUPTED** trước
`execute_high_risk_action`; script mô phỏng một reviewer Approve rồi resume.
Mỗi lần chạy sẽ **append** entry vào `audit_log.json`.

## 3. Chạy Streamlit UI

```bash
streamlit run app.py
```

Mở http://localhost:8501:

1. Chọn / chỉnh customer input, bấm **Run agent**.
2. UI hiển thị `proposed_action`, `confidence_score`, `reasoning`.
3. Nếu graph dừng (pending state) → hiện 3 nút **Approve / Reject / Edit**.
4. Bảng **Audit trail** ở dưới đọc trực tiếp từ `audit_log.json`.

## 4. GraphState

| field | ý nghĩa |
|---|---|
| `customer_id` | id khách hàng |
| `proposed_action` | hành động agent đề xuất (có thể bị reviewer sửa khi Edit) |
| `confidence_score` | độ tự tin của agent, `0.0 – 1.0` |
| `reasoning` | giải thích của agent |
| `human_decision` | `None` → `approve` / `reject` / `edit` / `auto_execute` |
| `customer_data`, `reviewer_id`, `final_action` | helper (`executed:<action>` / `aborted:<action>`) |

State được giữ nguyên khi graph interrupt nhờ `MemorySaver` checkpointer.

## 5. Confidence threshold

`CONFIDENCE_THRESHOLD = 0.85` (khai báo trong [`graph.py`](graph.py)).

- `proposed_action` thuộc `LOW_RISK_ACTIONS` **và** `confidence_score >= 0.85` → **auto execute** (`execute_low_risk_action`).
- Ngược lại (confidence thấp, action high-risk, hoặc action lạ) → **human review** (`execute_high_risk_action`, bị interrupt).

## 6. Hard policy rule

`HARD_POLICY_ACTIONS = {"increase_credit_limit"}`.

`increase_credit_limit` **luôn** đi human review, kể cả `confidence_score = 0.99`.
Trong `route_action()` hard rule được kiểm tra **trước** ngưỡng confidence, nên
confidence không bao giờ override được policy. Mọi action trong
`HIGH_RISK_ACTIONS` (`increase_credit_limit`, `issue_refund`, `close_account`,
`waive_fee`) cũng bắt buộc human review.

## 7. Interrupt

```python
builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["execute_high_risk_action"],
)
```

Graph dừng **trước khi** `execute_high_risk_action` chạy. `graph.get_state(config)`
trả `.next == ("execute_high_risk_action",)` và `.values` vẫn còn đầy đủ dữ liệu
khách hàng. `config` phải dùng cùng `thread_id` với lần `invoke` đầu.

## 8. Approve / Reject / Edit

| Thao tác | Xử lý trong `app.py` |
|---|---|
| **Approve** | `record_human_decision(...)` → `update_state(config, {"human_decision": "approve"})` → `invoke(None, config)` → `execute_high_risk_action` thực thi action |
| **Reject** | `update_state(config, {"human_decision": "reject"})` → resume → node trả `aborted:<action>`, không thực thi |
| **Edit** | sửa `proposed_action` → `update_state(config, {"human_decision": "edit", "proposed_action": <new>})` → resume → thực thi action đã sửa |

Mỗi thao tác **append một `AuditEntry` trước khi resume**, nên Reject vẫn được ghi
lại dù action bị hủy.

## 9. Audit log

- **File:** [`audit_log.json`](audit_log.json) ở thư mục gốc repo — một JSON array, **append-only**.
- **Ghi bởi** `models.append_audit()`: đọc list cũ → `append` → ghi qua file `.tmp` rồi `os.replace` (atomic, không mất lịch sử).
- **Mỗi entry (`AuditEntry`)**: `timestamp`, `agent_id`, `action`, `confidence`, `reviewer_id`, `decision` (+ `customer_id`, `reasoning` cho tiện tra cứu).
- `decision` ∈ `{auto_execute, approve, reject, edit}`. Entry auto-execute có `reviewer_id = null`.
- Production nên thay bằng append-only database.

## 10. Test

```bash
pytest -q
```

[`test_workflow.py`](test_workflow.py) kiểm tra: hard rule thắng confidence,
auto-execute, escalation, shape của agent output, interrupt giữ state, resume sau
Approve (execute) và sau Reject (abort).

## 11. Cấu trúc repo

```
Day27-HITL/
├── app.py            # Streamlit UI + human approval + resume graph
├── graph.py          # GraphState, evaluate_customer, route_action,
│                     # execute_low_risk_action, execute_high_risk_action,
│                     # MemorySaver + interrupt_before, build_graph()
├── models.py         # AuditEntry (Pydantic) + append_audit / read_audit
├── test_workflow.py  # pytest
├── audit_log.json    # audit trail (append-only)
├── requirements.txt
└── README.md
```

## 12. Bảo mật

Repo **không** chứa API key / access token / password / private key / `.env` thật
(`.env*` đã nằm trong `.gitignore`). Agent hiện là heuristic rule-based, không gọi
LLM — có thể thay thân hàm `evaluate_customer` bằng một LLM call mà giữ nguyên
interface.
