"""First Tool-Calling Request with Google Gemini (google-genai SDK).

Demonstrates manual function calling step by step:
1. Define Python tool functions backed by small fake dictionaries.
2. Declare explicit JSON schemas (name, description, parameters) for the model.
3. Send a user prompt and print the raw API response showing the tool call.
4. Execute the requested Python function(s) locally.
5. Send the tool result(s) back to the model in a follow-up request.
6. Print the model's final, tool-grounded natural-language answer.

Includes both the core tool (`lookup_order_status`) and the stretch-goal tool
(`lookup_customer`) so the model can chain multiple calls in one conversation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. Fake backing data (6 orders + 4 customers)
# ---------------------------------------------------------------------------

FAKE_ORDERS: dict[str, dict[str, Any]] = {
    "A123": {
        "order_id": "A123",
        "status": "shipped",
        "item": "Wireless Mechanical Keyboard",
        "carrier": "BlueDart",
        "tracking_number": "BD-884210",
        "estimated_delivery": "2026-12-24",
    },
    "A124": {
        "order_id": "A124",
        "status": "delivered",
        "item": "USB-C Docking Station",
        "carrier": "Delhivery",
        "tracking_number": "DL-441902",
        "delivered_on": "2026-12-20",
    },
    "B205": {
        "order_id": "B205",
        "status": "processing",
        "item": "27-inch 4K Monitor",
        "carrier": None,
        "tracking_number": None,
        "estimated_delivery": "2026-12-29",
    },
    "C310": {
        "order_id": "C310",
        "status": "out for delivery",
        "item": "Noise-Cancelling Headphones",
        "carrier": "FedEx",
        "tracking_number": "FX-773129",
        "estimated_delivery": "2026-12-22",
    },
    "D442": {
        "order_id": "D442",
        "status": "cancelled",
        "item": "Ergonomic Vertical Mouse",
        "carrier": None,
        "tracking_number": None,
        "reason": "Cancelled by customer before dispatch",
    },
    "E599": {
        "order_id": "E599",
        "status": "in transit",
        "item": "Laptop Stand (Aluminum)",
        "carrier": "DHL",
        "tracking_number": "DHL-552014",
        "estimated_delivery": "2026-12-26",
    },
}

FAKE_CUSTOMERS: dict[str, dict[str, Any]] = {
    "priya@example.com": {
        "email": "priya@example.com",
        "name": "Priya Sharma",
        "tier": "gold",
        "order_ids": ["A124", "C310"],
        "latest_order_id": "C310",
    },
    "marcus@example.com": {
        "email": "marcus@example.com",
        "name": "Marcus Lee",
        "tier": "standard",
        "order_ids": ["A123"],
        "latest_order_id": "A123",
    },
    "sofia@example.com": {
        "email": "sofia@example.com",
        "name": "Sofia Alvarez",
        "tier": "silver",
        "order_ids": ["B205", "D442"],
        "latest_order_id": "B205",
    },
    "arjun@example.com": {
        "email": "arjun@example.com",
        "name": "Arjun Mehta",
        "tier": "gold",
        "order_ids": ["E599"],
        "latest_order_id": "E599",
    },
}


# ---------------------------------------------------------------------------
# 2. Local Python tool functions
# ---------------------------------------------------------------------------

def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current shipping status of an order by its ID."""
    normalized_id = order_id.strip().upper()
    order = FAKE_ORDERS.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "error": "not found",
        }
    return {
        "found": True,
        **order,
    }


def lookup_customer(email: str) -> dict[str, Any]:
    """Look up a customer profile and their associated order IDs by email."""
    normalized_email = email.strip().lower()
    customer = FAKE_CUSTOMERS.get(normalized_email)
    if customer is None:
        return {
            "found": False,
            "email": normalized_email,
            "error": "not found",
        }
    return {
        "found": True,
        **customer,
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


# ---------------------------------------------------------------------------
# 3. JSON schema tool declarations (Gemini format)
# ---------------------------------------------------------------------------

LOOKUP_ORDER_STATUS_DECLARATION = types.FunctionDeclaration(
    name="lookup_order_status",
    description=(
        "Look up the current shipping status of an order by its order ID "
        "(for example, 'A123'). Returns item, status, carrier, tracking number, "
        "and estimated or actual delivery date, or 'not found' if the ID does not exist."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The alphanumeric order identifier, e.g. 'A123'.",
            }
        },
        "required": ["order_id"],
    },
)

LOOKUP_CUSTOMER_DECLARATION = types.FunctionDeclaration(
    name="lookup_customer",
    description=(
        "Look up a customer record by email address. Returns the customer's name, "
        "loyalty tier, list of order IDs, and latest_order_id, or 'not found' if "
        "no customer matches that email."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The customer's email address, e.g. 'priya@example.com'.",
            }
        },
        "required": ["email"],
    },
)

TOOLS = [
    types.Tool(
        function_declarations=[
            LOOKUP_ORDER_STATUS_DECLARATION,
            LOOKUP_CUSTOMER_DECLARATION,
        ]
    )
]


# ---------------------------------------------------------------------------
# 4. Helper utilities for readable raw output and the tool-calling loop
# ---------------------------------------------------------------------------

def print_divider(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def format_raw_response(response: types.GenerateContentResponse) -> str:
    """Serialize the SDK response to indented JSON so tool calls are easy to inspect."""
    raw = response.model_dump(
        exclude={"sdk_http_response"},
        exclude_none=True,
        mode="json",
    )
    return json.dumps(raw, indent=2)


def run_tool_calling_turn(
    client: genai.Client,
    model: str,
    user_prompt: str,
    *,
    show_raw: bool = True,
    max_turns: int = 5,
) -> str:
    """Send a user prompt and manually execute any tool calls until the model answers."""
    print_divider(f"USER PROMPT: {user_prompt}")

    config = types.GenerateContentConfig(
        system_instruction=(
            "You are a helpful order-support assistant. Always use the provided tools "
            "to look up customer records and order statuses—never guess or invent data. "
            "If a tool returns 'not found', tell the user honestly."
        ),
        tools=TOOLS,
        # Explicitly disable automatic execution so we inspect and run each call ourselves.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
    ]

    for step in range(1, max_turns + 1):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        if show_raw:
            print(f"\n--- [Step {step}] RAW API RESPONSE ---")
            print(format_raw_response(response))

        if not response.candidates or response.candidates[0].content is None:
            raise RuntimeError("Model returned no candidate content.")

        model_content = response.candidates[0].content
        function_calls = response.function_calls or []

        # No tool calls requested -> we have the final natural-language answer.
        if not function_calls:
            final_text = response.text or ""
            print(f"\n--- [Step {step}] FINAL MODEL ANSWER ---")
            print(final_text)
            return final_text

        # Preserve the exact model content (including any thought signatures).
        contents.append(model_content)

        # Execute each requested tool call locally and collect tool response parts.
        response_parts: list[types.Part] = []
        for call in function_calls:
            tool_name = call.name or ""
            tool_args = dict(call.args) if call.args else {}

            print(f"\n--- [Step {step}] TOOL CALL DETECTED ---")
            print(f"  Tool name : {tool_name}")
            print(f"  Arguments : {json.dumps(tool_args)}")

            tool_fn = TOOL_REGISTRY.get(tool_name)
            if tool_fn is None:
                result: dict[str, Any] = {
                    "found": False,
                    "error": f"Unknown tool: {tool_name}",
                }
            else:
                try:
                    result = tool_fn(**tool_args)
                except TypeError as exc:
                    result = {
                        "found": False,
                        "error": f"Invalid arguments for {tool_name}: {exc}",
                    }

            print(f"  Tool result: {json.dumps(result)}")

            response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response=result,
                    id=call.id,
                )
            )

        # Gemini expects role="user" for Content blocks containing function_response parts.
        contents.append(types.Content(role="user", parts=response_parts))

    raise RuntimeError(f"Exceeded max_turns ({max_turns}) without a final answer.")


# ---------------------------------------------------------------------------
# 5. CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "Error: GEMINI_API_KEY is not set.\n"
            "1. Get a free key at https://aistudio.google.com/apikey\n"
            "2. Copy .env.example to .env and add your key (never commit .env!).",
            file=sys.stderr,
        )
        return 1

    default_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    parser = argparse.ArgumentParser(
        description="Run your first manual tool-calling request with Google Gemini."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Optional single prompt to run. Omit to run the 3-scenario demo.",
    )
    parser.add_argument(
        "--model",
        default=default_model,
        help=f"Gemini model ID (default: {default_model})",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Hide raw JSON API responses.",
    )
    args = parser.parse_args()

    client = genai.Client(api_key=api_key)

    if args.prompt:
        prompts = [args.prompt]
    else:
        prompts = [
            # Scenario 1: Known order ID -> single tool call
            "What's the status of order A123?",
            # Scenario 2: Unknown order ID -> tool returns 'not found', honest answer
            "Can you check order Z999 for me?",
            # Scenario 3 (Stretch goal): Two-part question -> chained tool calls
            "What's the status of the latest order for priya@example.com?",
        ]

    for prompt in prompts:
        run_tool_calling_turn(
            client,
            args.model,
            prompt,
            show_raw=not args.no_raw,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
