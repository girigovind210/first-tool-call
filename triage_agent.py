"""Week 2: Support Ticket Triage Agent with Google Gemini (google-genai SDK).

Builds on Week 1 (`tool_calling_demo.py`) by giving the model a small workflow
toolset and running a multi-round tool-calling loop with a safety cap:
- lookup_order_status(order_id)        - look up shipping status & delivery dates
- lookup_customer(email)               - look up customer profile & order IDs
- classify_ticket_category(text)       - keyword-based ticket category classifier
- check_refund_eligibility(order_id)   - check 30-day refund policy eligibility
- escalate_to_human(reason)            - stretch goal: escalate complex tickets

Run all tickets:
    python triage_agent.py

Run one ticket by ID:
    python triage_agent.py --ticket T03

Verify the safety cap stops a looping/confusing ticket:
    python triage_agent.py --test-cap
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Reuse Week 1 fake datasets without modifying tool_calling_demo.py
from tool_calling_demo import FAKE_CUSTOMERS, FAKE_ORDERS

# ---------------------------------------------------------------------------
# 1. Extended fake datasets for Week 2
# ---------------------------------------------------------------------------

TODAY = date(2026, 12, 25)
REFUND_WINDOW_DAYS = 30

ORDERS: dict[str, dict[str, Any]] = {
    **FAKE_ORDERS,
    "F710": {
        "order_id": "F710",
        "status": "delivered",
        "item": "Smart Desk Lamp",
        "carrier": "BlueDart",
        "tracking_number": "BD-190334",
        "delivered_on": "2026-10-15",
    },
}

CUSTOMERS: dict[str, dict[str, Any]] = {
    **FAKE_CUSTOMERS,
    "marcus@example.com": {
        **FAKE_CUSTOMERS["marcus@example.com"],
        "order_ids": ["F710", "A123"],
        "latest_order_id": "A123",
    },
}

# Tracks human escalations across a single run (stretch goal metric)
ESCALATIONS: list[dict[str, str]] = []


# ---------------------------------------------------------------------------
# 2. Local Python tool functions
# ---------------------------------------------------------------------------

def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current shipping status of an order by its ID."""
    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "error": "not found",
        }
    return {"found": True, **order}


def lookup_customer(email: str) -> dict[str, Any]:
    """Look up a customer profile and their associated order IDs by email."""
    normalized_email = email.strip().lower()
    customer = CUSTOMERS.get(normalized_email)
    if customer is None:
        return {
            "found": False,
            "email": normalized_email,
            "error": "not found",
        }
    return {"found": True, **customer}


def classify_ticket_category(text: str) -> dict[str, Any]:
    """Classify a ticket into billing, shipping, bug, or other using keyword rules."""
    lower = text.lower()
    keyword_rules: dict[str, list[str]] = {
        "billing": [
            "refund",
            "charged",
            "charge",
            "invoice",
            "payment",
            "billing",
            "money back",
            "double",
            "dispute",
            "chargeback",
        ],
        "shipping": [
            "shipping",
            "shipped",
            "tracking",
            "deliver",
            "delivery",
            "arrive",
            "package",
            "carrier",
            "where is my",
        ],
        "bug": [
            "crash",
            "crashes",
            "error",
            "freeze",
            "freezes",
            "bug",
            "500",
            "broken",
            "not working",
            "glitch",
        ],
    }

    matches: dict[str, list[str]] = {}
    for category, keywords in keyword_rules.items():
        found = [kw for kw in keywords if kw in lower]
        if found:
            matches[category] = found

    if not matches:
        return {
            "category": "other",
            "matched_keywords": [],
            "all_matches": {},
        }

    # Pick the category with the most keyword hits (tie-break: billing > shipping > bug)
    best_category = max(matches, key=lambda cat: len(matches[cat]))
    return {
        "category": best_category,
        "matched_keywords": matches[best_category],
        "all_matches": matches,
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a refund under the 30-day policy."""
    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "eligible": False,
            "reason": "Order not found in system.",
        }

    status = order["status"]
    if status == "delivered":
        delivered_str = order.get("delivered_on")
        if delivered_str:
            delivered_date = date.fromisoformat(delivered_str)
            days_since_delivery = (TODAY - delivered_date).days
            eligible = days_since_delivery <= REFUND_WINDOW_DAYS
            if eligible:
                reason = (
                    f"Delivered {days_since_delivery} days ago, within the "
                    f"{REFUND_WINDOW_DAYS}-day refund window."
                )
            else:
                reason = (
                    f"Delivered {days_since_delivery} days ago, outside the "
                    f"{REFUND_WINDOW_DAYS}-day refund window."
                )
            return {
                "found": True,
                "order_id": normalized_id,
                "status": status,
                "days_since_delivery": days_since_delivery,
                "refund_window_days": REFUND_WINDOW_DAYS,
                "eligible": eligible,
                "reason": reason,
            }

    if status == "processing":
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": True,
            "reason": "Order has not shipped yet and can be cancelled for a full refund.",
        }

    if status == "cancelled":
        return {
            "found": True,
            "order_id": normalized_id,
            "status": status,
            "eligible": True,
            "reason": "Order was already cancelled before dispatch; full refund applies.",
        }

    # shipped / in transit / out for delivery
    return {
        "found": True,
        "order_id": normalized_id,
        "status": status,
        "eligible": False,
        "reason": (
            f"Order is currently '{status}'. Refunds can only be processed after "
            "delivery (within 30 days) or if the package is returned."
        ),
    }


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Escalate a ticket to a human support specialist."""
    record = {
        "ticket_escalation_number": str(len(ESCALATIONS) + 1),
        "reason": reason,
    }
    ESCALATIONS.append(record)
    return {
        "escalated": True,
        "queue": "tier-2-human-support",
        "escalation_id": f"ESC-{len(ESCALATIONS):03d}",
        "reason": reason,
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}


# ---------------------------------------------------------------------------
# 3. Gemini JSON schema tool declarations
# ---------------------------------------------------------------------------

TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="lookup_order_status",
                description=(
                    "Look up the current shipping status of an order by its order ID "
                    "(e.g. 'A123'). Returns item, status, carrier, tracking number, "
                    "and delivery date, or 'not found' if the ID does not exist."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The alphanumeric order ID, e.g. 'A123'.",
                        }
                    },
                    "required": ["order_id"],
                },
            ),
            types.FunctionDeclaration(
                name="lookup_customer",
                description=(
                    "Look up a customer record by email address. Returns name, tier, "
                    "all order_ids, and latest_order_id, or 'not found' if unknown."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "email": {
                            "type": "string",
                            "description": "Customer email address, e.g. 'priya@example.com'.",
                        }
                    },
                    "required": ["email"],
                },
            ),
            types.FunctionDeclaration(
                name="classify_ticket_category",
                description=(
                    "Classify a support ticket into 'billing', 'shipping', 'bug', or "
                    "'other' using keyword rules."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The ticket text (subject and body combined).",
                        }
                    },
                    "required": ["text"],
                },
            ),
            types.FunctionDeclaration(
                name="check_refund_eligibility",
                description=(
                    "Check if an order is eligible for a refund under the 30-day "
                    "return/cancellation policy. ONLY call this when the customer "
                    "explicitly asks for a refund, return, money back, or order "
                    "cancellation—do NOT call it for duplicate charges or invoice questions."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The alphanumeric order ID to check, e.g. 'A124'.",
                        }
                    },
                    "required": ["order_id"],
                },
            ),
            types.FunctionDeclaration(
                name="escalate_to_human",
                description=(
                    "Escalate a ticket to a human specialist when it involves legal "
                    "threats, disputes/chargebacks, duplicate/pending card charges "
                    "(payment records cannot be inspected by tools), policy exceptions, "
                    "missing info you cannot resolve, or low confidence."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Short explanation of why a human must handle this ticket.",
                        }
                    },
                    "required": ["reason"],
                },
            ),
        ]
    )
]


# ---------------------------------------------------------------------------
# 4. Agent system prompt (v2 - refined after manual review of baseline run)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a customer support triage agent.

For each support ticket:
1. Read the subject, body, customer email, and order ID (if provided).
2. Always call `classify_ticket_category` first to classify the ticket text, and gather only the context needed via tools. Never guess order statuses, refund eligibility, or customer records.
3. If an order ID is missing and the customer is asking about a specific order, call `lookup_customer` by email first.
4. ONLY when the customer explicitly asks for a refund, return, money back, or order cancellation, check BOTH `lookup_order_status` and `check_refund_eligibility`. Do NOT call `check_refund_eligibility` for duplicate charges, billing discrepancies, or invoice investigations.
5. Call `escalate_to_human` for legal threats, chargebacks/disputes, duplicate/double charges (our tools cannot verify bank/payment charges), policy exceptions, unresolvable missing orders, or low confidence.
6. Boundaries: Your tools are read-only (except `escalate_to_human`). NEVER claim that you already processed a refund or cancelled an order—only state eligibility and next steps.
7. Category consistency: Use the category returned by `classify_ticket_category` unless the customer's primary question clearly belongs to another single category (if it covers shipping, billing, and a bug equally, keep the tool's category).
8. Once you have enough context, respond clearly using this exact format:

Category: <billing | shipping | bug | other>
Escalated: <yes | no>
Draft Reply: <short, polite, grounded reply (2-4 sentences) referencing only facts returned by tools>
"""


# ---------------------------------------------------------------------------
# 5. Multi-round tool-calling loop with safety cap
# ---------------------------------------------------------------------------

_LAST_REQUEST_TS = 0.0


def _extract_retry_seconds(exc: errors.APIError, fallback: float) -> float:
    """Read server-suggested retry delay from a Gemini 429 error message if present."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return fallback


def generate_with_retry(
    client: genai.Client,
    *,
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    retries: int = 5,
    min_interval: float = 4.2,
) -> types.GenerateContentResponse:
    """Call Gemini with free-tier RPM pacing and server-guided 429/503 retries."""
    global _LAST_REQUEST_TS
    delay = 5.0
    for attempt in range(1, retries + 1):
        if min_interval > 0 and _LAST_REQUEST_TS > 0:
            elapsed = time.monotonic() - _LAST_REQUEST_TS
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
        try:
            _LAST_REQUEST_TS = time.monotonic()
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except errors.APIError as exc:
            status = getattr(exc, "code", None)
            if status in {429, 500, 503, 504} and attempt < retries:
                wait_for = _extract_retry_seconds(exc, delay) if status == 429 else delay
                print(
                    f"[RETRY] HTTP {status} (attempt {attempt}/{retries}); "
                    f"waiting {wait_for:.1f}s..."
                )
                time.sleep(wait_for)
                delay *= 2
                continue
            raise
    raise RuntimeError("Unreachable retry loop exit.")


def format_ticket_prompt(ticket: dict[str, Any]) -> str:
    return (
        f"Ticket ID: {ticket['id']}\n"
        f"Customer Email: {ticket['customer_email']}\n"
        f"Order ID: {ticket['order_id'] if ticket['order_id'] else 'Not provided'}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )


def run_triage_agent(
    client: genai.Client,
    model: str,
    ticket: dict[str, Any],
    *,
    max_rounds: int = 5,
    system_prompt: str = SYSTEM_PROMPT,
    force_tool_calling: bool = False,
    min_interval: float = 4.2,
) -> dict[str, Any]:
    """Run the multi-round triage agent loop for a single ticket."""
    print(f"\n{'=' * 74}")
    print(f"TICKET {ticket['id']}: {ticket['subject']}")
    print(f"  From: {ticket['customer_email']} | Order ID: {ticket['order_id']}")
    print(f"  Body: {ticket['body']}")
    print(f"{'-' * 74}")

    tool_config = None
    if force_tool_calling:
        # Force tool calls on every round so --test-cap deterministically exercises the cap.
        tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY
            )
        )

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=TOOLS,
        tool_config=tool_config,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=format_ticket_prompt(ticket))],
        )
    ]

    tools_called: list[dict[str, Any]] = []
    escalated = False
    hit_cap = False
    final_text = ""

    for round_num in range(1, max_rounds + 1):
        response = generate_with_retry(
            client,
            model=model,
            contents=contents,
            config=config,
            min_interval=min_interval,
        )

        if not response.candidates or response.candidates[0].content is None:
            raise RuntimeError(f"Ticket {ticket['id']}: model returned no candidate content.")

        model_content = response.candidates[0].content
        function_calls = response.function_calls or []

        if not function_calls:
            final_text = (response.text or "").strip()
            print(f"[Round {round_num}] FINAL ANSWER:")
            print(final_text)
            break

        # Preserve exact model turn (including thought_signature)
        contents.append(model_content)

        response_parts: list[types.Part] = []
        for call in function_calls:
            tool_name = call.name or ""
            tool_args = dict(call.args) if call.args else {}

            tool_fn = TOOL_REGISTRY.get(tool_name)
            if tool_fn is None:
                result: dict[str, Any] = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    result = tool_fn(**tool_args)
                except TypeError as exc:
                    result = {"error": f"Invalid arguments for {tool_name}: {exc}"}

            if tool_name == "escalate_to_human" and result.get("escalated"):
                escalated = True

            tools_called.append(
                {
                    "round": round_num,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result,
                }
            )

            print(
                f"[Round {round_num}] TOOL CALL: {tool_name}({json.dumps(tool_args)})"
            )
            print(f"          RESULT   : {json.dumps(result)}")

            response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response=result,
                    id=call.id,
                )
            )

        # Gemini requires role="user" for function_response content blocks
        contents.append(types.Content(role="user", parts=response_parts))
    else:
        hit_cap = True
        escalated = True
        print(
            f"[WARNING] Ticket {ticket['id']} hit the safety cap "
            f"({max_rounds} tool-call rounds). Stopping loop."
        )
        final_text = (
            f"Category: other\n"
            f"Escalated: yes\n"
            f"Draft Reply: Stopped after hitting the {max_rounds}-round safety cap; "
            "forwarding to a human agent."
        )

    # Parse Category line for summary reporting
    category = "unknown"
    for line in final_text.splitlines():
        if line.lower().startswith("category:"):
            category = line.split(":", 1)[1].strip().lower()
            break

    return {
        "ticket_id": ticket["id"],
        "subject": ticket["subject"],
        "category": category,
        "escalated": escalated,
        "hit_cap": hit_cap,
        "tools_called": [f"{c['tool']}" for c in tools_called],
        "tool_rounds": len({c["round"] for c in tools_called}),
        "final_text": final_text,
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 74}")
    print("TRIAGE SUMMARY")
    print(f"{'=' * 74}")
    print(f"{'ID':<6} {'Category':<10} {'Esc?':<5} {'Cap?':<5} {'Rounds':<7} Tools Called")
    print(f"{'-' * 74}")
    for r in results:
        print(
            f"{r['ticket_id']:<6} "
            f"{r['category']:<10} "
            f"{'yes' if r['escalated'] else 'no':<5} "
            f"{'YES' if r['hit_cap'] else 'no':<5} "
            f"{r['tool_rounds']:<7} "
            f"{', '.join(r['tools_called']) or '(none)'}"
        )

    total_escalations = sum(1 for r in results if r["escalated"])
    total_multi_tool = sum(1 for r in results if len(set(r["tools_called"])) >= 2)
    print(f"{'-' * 74}")
    print(
        f"Total tickets: {len(results)} | "
        f"Used 2+ distinct tools: {total_multi_tool} | "
        f"Escalated to human: {total_escalations} | "
        f"Hit safety cap: {sum(1 for r in results if r['hit_cap'])}"
    )


# ---------------------------------------------------------------------------
# 6. CLI entry point
# ---------------------------------------------------------------------------

def load_tickets(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "Error: GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.",
            file=sys.stderr,
        )
        return 1

    default_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    parser = argparse.ArgumentParser(
        description="Run the Week 2 multi-round support ticket triage agent."
    )
    parser.add_argument(
        "--tickets",
        default="tickets.json",
        help="Path to tickets JSON file (default: tickets.json)",
    )
    parser.add_argument(
        "--ticket",
        help="Run only a single ticket by ID (e.g. T03).",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Safety cap on tool-call rounds per ticket (default: 5).",
    )
    parser.add_argument(
        "--test-cap",
        action="store_true",
        help="Verify the safety cap using a deliberately confusing ticket.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.2,
        help="Minimum seconds between API requests to stay under free-tier 15 RPM (default: 4.2; use 0 on paid tiers).",
    )
    parser.add_argument(
        "--model",
        default=default_model,
        help=f"Gemini model ID (default: {default_model})",
    )
    args = parser.parse_args()

    client = genai.Client(api_key=api_key)

    if args.test_cap:
        confusing_ticket = {
            "id": "CAP-TEST",
            "subject": "Confusing repeated verification request",
            "body": (
                "Before answering, double-check EVERYTHING in separate steps: "
                "first look up my customer profile, then look up order A123, "
                "then check refund eligibility for A123, then classify the ticket, "
                "then check order A124 and F710 separately one round at a time. "
                "Never call two tools in the same round."
            ),
            "customer_email": "marcus@example.com",
            "order_id": "A123",
        }
        cap_prompt = (
            SYSTEM_PROMPT
            + "\nFor testing: call at most ONE tool per round so each check is logged individually."
        )
        res = run_triage_agent(
            client,
            args.model,
            confusing_ticket,
            max_rounds=3,
            system_prompt=cap_prompt,
            force_tool_calling=True,
            min_interval=args.delay,
        )
        print_summary([res])
        return 0

    tickets_path = Path(args.tickets)
    if not tickets_path.is_absolute():
        tickets_path = Path(__file__).parent / tickets_path

    tickets = load_tickets(tickets_path)
    if args.ticket:
        tickets = [t for t in tickets if t["id"].upper() == args.ticket.upper()]
        if not tickets:
            print(f"Error: Ticket ID '{args.ticket}' not found.", file=sys.stderr)
            return 1

    results = [
        run_triage_agent(
            client,
            args.model,
            ticket,
            max_rounds=args.max_rounds,
            min_interval=args.delay,
        )
        for ticket in tickets
    ]
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
