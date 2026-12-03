"""Plain-words causes: map each conversation status to what breaks and why."""

from .render import CHECK_SCENARIOS, TOOL_CHATS

NO_CAUSE = ("same", "whitespace only", "works (official one fails)")
TOOL_RESULT_CHATS = ("tool_result", "empty_tool_result", "multi_turn_tools")
REASONING_CHATS = ("history_thinking", "reasoning_field")


def _kind(status: str) -> str:
    """Sort a status by what went wrong, so one root cause is not blamed on each chat it touches."""
    if status == "TOOLS DROPPED":
        return "dropped"
    if status == "different prompt":
        return "different"
    if not status.startswith("FAILS"):
        return "none"
    text = status.lower()
    if "role" in text:
        return "role"
    if "nonetype" in text:
        return "null"
    if "attribute 'content'" in text or "'content' is undefined" in text:
        return "no_content"
    return "other"


def _rules(rows: dict[str, str]):
    kinds = {n: _kind(s) for n, s in rows.items()}
    tools = [n for n in rows if n in TOOL_CHATS]
    yield ([n for n in rows if kinds[n] == "role"],
           "The template only accepts user and assistant messages taking turns.",
           "Chats with a system prompt or a tool result raise an error.")
    yield ([n for n in rows if kinds[n] == "null"],
           ("The template expects every message to have text, but tool calls from OpenAI-style clients "
            "arrive with null content."), "Python apps crash on the first tool call.")
    yield ([n for n in rows if kinds[n] == "no_content"],
           "The template reads a message's content without checking that it exists.",
           "Clients that leave content out of tool calls crash.")
    yield ([n for n in rows if kinds[n] == "dropped"], "The template has no place for tool definitions.",
           "The model never sees your tools, so it can't call them.")
    yield ([n for n in TOOL_RESULT_CHATS if kinds.get(n) == "other"],
           "The template doesn't accept tool results, or a tool call in an earlier turn.",
           "The chat breaks after the first tool call.")
    yield ([n for n in ("string_args_call",) if kinds.get(n) == "other"],
           "The template expects tool arguments as an object, but OpenAI-style clients send a JSON string.",
           "Tool calls from those clients crash.")
    yield ([n for n in ("parallel_calls",) if kinds.get(n) == "other"],
           "The template handles only one tool call per message.",
           "Asking for two things at once breaks the chat.")
    yield ([n for n in ("thinking_off",) if kinds.get(n) == "different"],
           "The thinking switch works differently from the official template.",
           "Thinking may stay on or off when you don't expect it.")
    yield ([n for n in REASONING_CHATS if kinds.get(n) == "different"],
           "Earlier reasoning is kept or removed differently from the official template.",
           "Long chats get a different prompt.")
    yield ([n for n in ("unicode_text",) if kinds.get(n) == "different"],
           "Non-English text is escaped differently.", "Answers in other languages can change.")
    yield ([n for n in tools if kinds[n] == "different"],
           "Tool instructions in the prompt differ from the official ones.",
           "Test tool use before you rely on it.")
    yield ([n for n in rows if kinds[n] == "different"],
           "The prompt differs from the official one.", "The model may answer differently.")


def diagnose(rows: dict[str, str]) -> list[dict]:
    """One entry per cause that applies: the conversations, the cause and the effect."""
    rows = {n: rows[n] for n in CHECK_SCENARIOS if n in rows} | rows
    out, claimed = [], set()
    for names, cause, effect in _rules(rows):
        convs = [n for n in names if n not in claimed and rows[n] not in NO_CAUSE]
        if convs:
            out.append({"conversations": convs, "cause": cause, "effect": effect})
            claimed.update(convs)
    rest = [(n, rows[n]) for n in rows if n not in claimed and rows[n].startswith("FAILS")]
    for text in dict.fromkeys(t for _, t in rest):
        out.append({"conversations": [n for n, t in rest if t == text],
                    "cause": f"The template raises an error on this chat: {text.removeprefix('FAILS:').strip()}.",
                    "effect": "Apps that send this chat fail."})
    return out
