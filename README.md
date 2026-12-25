# LLM Tool Calling → Support Ticket Triage Agent (Google Gemini API)

A hands-on progression using the official [`google-genai`](https://pypi.org/project/google-genai/) SDK (`gemini-3.5-flash-lite`) with manual function calling—no agent frameworks.

- **Week 1 (`tool_calling_demo.py`)** — First manual tool-calling request with raw JSON inspection, `lookup_order_status`, and chained `lookup_customer`.
- **Week 2 (`triage_agent.py` + `tickets.json`)** — Multi-round support ticket triage agent with 5 tools, a system prompt defining roles/boundaries, a safety cap, human-escalation tracking, and documented prompt-tuning fixes.

## Project Structure

```text
first-tool-call/
├── .env.example          # Template for your API key (safe to commit)
├── .gitignore            # Excludes .env, .venv, and Python cache files
├── README.md             # You are here
├── requirements.txt      # google-genai and python-dotenv
├── tickets.json          # 12 sample support tickets for Week 2
├── tool_calling_demo.py  # Week 1: single/chained manual tool-calling demo
└── triage_agent.py       # Week 2: multi-round triage agent + safety cap
```

## Setup

1. **Get a free API key** from [Google AI Studio](https://aistudio.google.com/apikey).
2. **Create and activate a virtual environment:**
   - PowerShell:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - Command Prompt (`cmd.exe`):
     ```cmd
     python -m venv .venv
     .\.venv\Scripts\activate.bat
     ```
   - macOS / Linux:
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure your `.env` file** (already ignored by `.gitignore`):
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and replace `your_gemini_api_key_here` with your real `GEMINI_API_KEY`.

---

## Week 1: What Is a Tool Call?

With **tool calling**, you describe Python functions (name, description, and JSON schema parameters) alongside your prompt. Instead of guessing, the model returns a structured `function_call` asking *your code* to execute the function and send the result back.

```text
User prompt ("What's the status of order A123?")
        │
        ▼
  Gemini API  ──(returns function_call: lookup_order_status(order_id="A123"))──▶  Your Python code
                                                                                         │
                                                                           runs lookup_order_status("A123")
                                                                                         │
  Gemini API  ◀─────────(sends function_response: {status: "shipped", ...})──────────────┘
        │
        ▼
Final natural-language answer grounded in real tool output
```

Run Week 1:
```bash
python tool_calling_demo.py
python tool_calling_demo.py "Where is order C310 right now?"
python tool_calling_demo.py --no-raw
```

---

## Week 2: Multi-Round Support Ticket Triage Agent

### Toolset

| Tool | Purpose |
| --- | --- |
| `classify_ticket_category(text)` | Keyword-rule classifier returning `billing`, `shipping`, `bug`, or `other` (with matched keywords). |
| `lookup_customer(email)` | Looks up customer name, tier, `order_ids`, and `latest_order_id`. |
| `lookup_order_status(order_id)` | Looks up shipping status, item, carrier, tracking number, and delivery date (`FAKE_ORDERS` + `F710`). |
| `check_refund_eligibility(order_id)` | Checks the 30-day return/cancellation policy (`eligible`, `reason`, `days_since_delivery`). |
| `escalate_to_human(reason)` | *(Stretch goal)* Escalates legal threats, chargebacks, duplicate charges, missing orders, or low-confidence cases and tracks count across the run. |

### Multi-Round Loop & Safety Cap

`run_triage_agent()` keeps calling Gemini and executing every requested tool (logging tool name, arguments, and result on each round) until:
1. The model returns a final text response (no `function_calls`), **or**
2. The loop hits `--max-rounds` (default `5`), logs a `[WARNING]`, stops safely, and marks the ticket escalated.

Because Gemini returns `thought_signature` and `call.id`, each round appends the exact `response.candidates[0].content` and sends tool results back in a `types.Content(role="user", parts=[...])` block with `id=call.id`. Requests are paced by `--delay` (default `4.2s`) to stay within Gemini's free-tier 15 RPM limit (use `--delay 0` on paid tiers), and `429`/`503` responses honor the server's `retry in Xs` delay.

### How to Run

Run all 12 tickets in `tickets.json` and print the summary table:
```bash
python triage_agent.py
```

Run a single ticket:
```bash
python triage_agent.py --ticket T06
```

Verify the safety cap stops a deliberately confusing ticket (`max_rounds=3`, one tool per round):
```bash
python triage_agent.py --test-cap
```

### Real Before → After Fix (Manual Review)

Running the baseline v1 system prompt over all 12 tickets surfaced three real issues that were fixed in v2 by tightening the system prompt and tool descriptions:

| Ticket | v1 Behavior (Before) | v2 Fix | v2 Behavior (After) |
| --- | --- | --- | --- |
| **T06** (duplicate pending charge) | Called irrelevant `check_refund_eligibility("E599")` and did **not** escalate. | Restricted `check_refund_eligibility` to explicit refund/cancel requests; instructed `escalate_to_human` for duplicate charges. | Dropped `check_refund_eligibility` and escalated to `tier-2-human-support` (`ESC-001`). |
| **T08** (error + card charged + package status) | Ignored `classify_ticket_category` (`billing`) and output `Category: shipping` with no escalation. | Added category-consistency rule and escalation guidance for checkout charge issues. | Output `Category: billing`, checked `C310` status, and escalated the charge issue (`ESC-002`). |
| **T05 & T11** (refund/cancel drafts) | Falsely claimed *"I have processed your request"* even though tools are read-only. | Added explicit boundary forbidding claims that refunds/cancellations were executed. | Accurately reports eligibility and states the support team handles execution. |

### Latest Verified Run Summary (12 Tickets)

- **12 / 12** tickets produced a category and grounded draft reply
- **11 / 12** tickets called 2+ distinct tools (up to 4 tools on `T10`)
- **4 / 12** tickets escalated to human (`T06`, `T08`, `T09`, `T12`)
- **Safety cap verified** via `python triage_agent.py --test-cap` (`CAP-TEST` stopped at round 3 with `[WARNING]`)

## Done-When Checklist

### Week 1
- [x] Known order ID (`A123`) returns a correct, tool-grounded answer
- [x] Unknown order ID (`Z999`) returns `not found` and the model reports that honestly
- [x] API key is stored in `.env` (gitignored) and never committed
- [x] Raw API response shows the clear tool-call step before the final answer
- [x] Stretch goal: `lookup_customer(email)` chains two tools in one conversation

### Week 2
- [x] All 12 tickets in `tickets.json` produce a category and draft reply
- [x] Multiple tickets call 2+ different tools before replying (11 of 12)
- [x] Safety cap verified live with `--test-cap`
- [x] Wrong tool/category choices (`T06`, `T08`) and read-only boundary (`T05`, `T11`) fixed and re-verified
- [x] Stretch goal: `escalate_to_human(reason)` implemented and tracked across the sample set

## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=3532)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=3532
