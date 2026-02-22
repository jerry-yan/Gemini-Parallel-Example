"""
Gemini-powered research agent with parallel tool calling.

Wires retrieve_chunks as a Gemini function-calling tool. When the model
issues multiple retrieve_chunks calls in a single turn (e.g. "compare
NVDA and AMD margins"), they are executed concurrently via a thread pool.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retrieve_chunks import retrieve_chunks

load_dotenv()

# ── Gemini client ────────────────────────────────────────────────────────────

MODEL = "gemini-3.1-pro-preview"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# ── Tool declaration ─────────────────────────────────────────────────────────

RETRIEVE_CHUNKS_DECL = types.FunctionDeclaration(
    name="retrieve_chunks",
    description=(
        "Search through financial documents and research reports. "
        "Use this to find specific data points, analyst opinions, "
        "earnings figures, price targets, or any financial information "
        "from the database of broker research and SEC filings."
    ),
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "query": types.Schema(
                type="STRING",
                description=(
                    "Search terms or question. Be specific. "
                    'Examples: "NVDA Blackwell revenue", "AMD gross margin Q4", '
                    '"Goldman Sachs AAPL price target"'
                ),
            ),
            "mode": types.Schema(
                type="STRING",
                enum=["fts", "vector", "hybrid"],
                description=(
                    "Search mode. "
                    '"fts" for exact terms/numbers/names, '
                    '"vector" for conceptual/thematic queries, '
                    '"hybrid" (default) for best overall results.'
                ),
            ),
            "top_k": types.Schema(
                type="INTEGER",
                description="Number of document chunks to return (1-20, default 10).",
            ),
        },
        required=["query"],
    ),
)

GOOGLE_SEARCH_DECL = types.FunctionDeclaration(
    name="google_search",
    description=(
        "Search the web for real-time information. Use this for current stock "
        "prices, breaking news, recent earnings results, or anything not found "
        "in the internal research database. Prefer retrieve_chunks first for "
        "broker research and SEC filings."
    ),
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "query": types.Schema(
                type="STRING",
                description='Web search query. Examples: "MSFT Q2 2026 earnings results", "NVDA stock price today"',
            ),
        },
        required=["query"],
    ),
)

TOOLS = types.Tool(function_declarations=[RETRIEVE_CHUNKS_DECL, GOOGLE_SEARCH_DECL])

SYSTEM_INSTRUCTION = (
    "You are a financial research assistant with access to two information sources:\n"
    "1. retrieve_chunks — searches an internal database of broker research reports "
    "and SEC filings. ALWAYS try this first for financial questions.\n"
    "2. google_search — searches the web for real-time market data, breaking news, "
    "or anything not covered by the internal database.\n\n"
    "When a question involves multiple companies or topics, call retrieve_chunks "
    "multiple times in parallel — one call per company or sub-topic. "
    "If retrieve_chunks returns insufficient results, supplement with google_search. "
    "Always cite the document title, broker, and date when presenting findings."
)

# Separate config used internally to execute google_search via Gemini grounding
_GOOGLE_SEARCH_CONFIG = types.GenerateContentConfig(
    tools=[types.Tool(google_search=types.GoogleSearch())],
)

CONFIG = types.GenerateContentConfig(
    tools=[TOOLS],
    system_instruction=SYSTEM_INSTRUCTION,
    temperature=0.2,
    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
)


# ── Parallel tool execution ─────────────────────────────────────────────────

def _execute_google_search(query: str) -> str:
    """Run a Google Search via a separate Gemini grounding call."""
    response = client.models.generate_content(
        model=MODEL,
        contents=query,
        config=_GOOGLE_SEARCH_CONFIG,
    )
    return response.text or "No results found."


def _execute_tool_call(fc: types.FunctionCall) -> types.Part:
    """Run a single function call and wrap the result as a FunctionResponse Part."""
    args = dict(fc.args)

    if fc.name == "google_search":
        result = _execute_google_search(args["query"])
    else:
        query = args["query"]
        mode = args.get("mode", "hybrid")
        top_k = args.get("top_k", 10)
        result, _ = retrieve_chunks(query, mode=mode, top_k=int(top_k))

    return types.Part.from_function_response(
        name=fc.name,
        response={"result": result},
    )


def _run_tool_calls_parallel(
    function_calls: list[types.FunctionCall],
) -> list[types.Part]:
    """Execute all function calls concurrently, return Parts in original order."""
    if len(function_calls) == 1:
        return [_execute_tool_call(function_calls[0])]

    results: list[types.Part | None] = [None] * len(function_calls)

    with ThreadPoolExecutor(max_workers=len(function_calls)) as pool:
        future_to_idx = {
            pool.submit(_execute_tool_call, fc): i
            for i, fc in enumerate(function_calls)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()

    return results  # type: ignore[return-value]


# ── Conversation loop ────────────────────────────────────────────────────────

MAX_ROUNDS = 10  # safety cap on tool-call round trips


def chat(user_message: str, history: list[types.Content]) -> tuple[str, list[types.Content]]:
    """
    Send a user message, handle any tool-call rounds, return final text + updated history.
    """
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    for _ in range(MAX_ROUNDS):
        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=CONFIG,
        )

        parts = response.candidates[0].content.parts

        # Gather function calls from the response (may be 0, 1, or many)
        function_calls = [p.function_call for p in parts if p.function_call is not None]

        if not function_calls:
            # No tool calls — check if model actually produced text
            answer_text = response.text or ""
            history.append(response.candidates[0].content)

            if answer_text.strip():
                return answer_text, history

            # Model returned only thinking parts with no visible text.
            # Append its response and loop so it gets another turn to
            # produce the actual answer.
            print("  ↳ Model is still thinking, waiting for answer...")
            continue

        # Log parallel calls
        call_summaries = [f'{fc.name}("{fc.args.get("query", "")}")' for fc in function_calls]
        print(f"  ↳ Tool calls ({len(function_calls)}): {', '.join(call_summaries)}")

        # Execute all tool calls in parallel
        response_parts = _run_tool_calls_parallel(function_calls)

        # Append the model's function-call turn, then our function-response turn
        history.append(response.candidates[0].content)
        history.append(types.Content(role="user", parts=response_parts))

        # Loop back — model will either make more calls or produce a final answer

    return "Sorry, I wasn't able to produce a response after several attempts.", history


# ── Interactive REPL ─────────────────────────────────────────────────────────

def main():
    print("Gemini Research Agent (type 'quit' to exit)\n")

    history: list[types.Content] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        answer, history = chat(user_input, history)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()