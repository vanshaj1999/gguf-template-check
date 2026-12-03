from gguf_template_check.diagnose import diagnose


def test_null_content_crash_is_named():
    out = diagnose({"null_content_call": "FAILS: TypeError: argument of type 'NoneType' is not iterable"})
    assert out[0]["conversations"] == ["null_content_call"]
    assert "null" in out[0]["cause"] and "crash" in out[0]["effect"]


def test_system_role_refusal_groups_its_chats():
    rows = {"system": "FAILS: TemplateError: Conversation roles must alternate",
            "system_tools": "FAILS: TemplateError: Conversation roles must alternate"}
    out = diagnose(rows)
    assert len(out) == 1 and out[0]["conversations"] == ["system", "system_tools"]


def test_dropped_tools_and_unknown_failures():
    out = diagnose({"tools": "TOOLS DROPPED", "parallel_calls": "FAILS: UndefinedError: x"})
    causes = " ".join(o["cause"] for o in out)
    assert "tool definitions" in causes and "one tool call" in causes


def test_same_rows_give_no_causes():
    assert diagnose({"plain": "same", "tools": "whitespace only"}) == []


def test_one_role_error_is_not_blamed_on_each_chat_it_touches():
    role = "FAILS: TemplateError: Conversation roles must alternate user/assistant/user/assistant"
    out = diagnose({"system": role, "string_args_call": role, "parallel_calls": role, "thinking_off": role})
    assert len(out) == 1 and "taking turns" in out[0]["cause"]
    assert out[0]["conversations"] == ["system", "thinking_off", "string_args_call", "parallel_calls"]


def test_dropped_tools_and_plain_differences_always_get_a_cause():
    out = diagnose({"tool_result": "TOOLS DROPPED", "plain": "different prompt"})
    covered = {n for o in out for n in o["conversations"]}
    assert covered == {"tool_result", "plain"}
