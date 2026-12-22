# First Tool-Calling Request (Google Gemini API)

A minimal Python project demonstrating how **LLM tool calling (function calling)** works under the hood using the official [`google-genai`](https://pypi.org/project/google-genai/) SDK.

## What Is a Tool Call?

Normally, an LLM can only reply with text based on its training data. With **tool calling**, you describe Python functions (their name, purpose, and parameter JSON schema) alongside your prompt. Instead of guessing an answer, the model can return a structured request asking *your code* to run one of those functions with specific arguments.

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

Because **your code** executes the function (not the LLM), you stay in full control of data access, error handling, and side effects.

## Project Structure

```text
first-tool-call/
├── .env.example          # Template for your API key (safe to commit)
├── .gitignore            # Excludes .env, .venv, and Python cache files
├── README.md             # You are here
├── requirements.txt      # google-genai and python-dotenv
└── tool_calling_demo.py  # Manual tool-calling loop + 2 tools
```

## Tools Defined

1. **`lookup_order_status(order_id: str) -> dict`** — Core tool backed by 6 fake orders (`A123`, `A124`, `B205`, `C310`, `D442`, `E599`). Returns `{"found": False, "order_id": ..., "error": "not found"}` for unknown IDs.
2. **`lookup_customer(email: str) -> dict`** *(stretch goal)* — Looks up a fake customer profile by email (`priya@example.com`, `marcus@example.com`, `sofia@example.com`, `arjun@example.com`) and returns their `order_ids` and `latest_order_id` so the model can chain both tools in one conversation.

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

## How to Run

Run all three built-in scenarios (known order, unknown order, and chained customer → order lookup):

```bash
python tool_calling_demo.py
```

Or pass a single custom prompt:

```bash
python tool_calling_demo.py "Where is order C310 right now?"
```

Pass `--no-raw` if you want cleaner output without the full raw JSON API responses:

```bash
python tool_calling_demo.py --no-raw
```

## What You'll See

For each prompt, the script prints:
1. The **raw API response** JSON from step 1 showing the `function_call` object (`name` and `args`) — proving the model chose to call a tool instead of guessing.
2. The **local tool execution** (`Tool name`, `Arguments`, and `Tool result` dictionary).
3. The **raw API response** JSON from the follow-up turn.
4. The **final natural-language answer** grounded in the tool output.

## Done-When Checklist

- [x] Known order ID (`A123`) returns a correct, tool-grounded answer
- [x] Unknown order ID (`Z999`) returns `not found` from the tool and the model reports that honestly
- [x] API key is stored in `.env` (gitignored) and never appears in committed code or Git history
- [x] Raw API response is printed, showing the clear tool-call step before the final answer
- [x] Stretch goal: `lookup_customer(email)` lets the model chain two tools in one turn

## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=3532)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=3532
