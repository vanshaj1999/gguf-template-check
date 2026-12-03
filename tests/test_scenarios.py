from gguf_template_check.check import LABELS, TOOL_CHATS, compare
from gguf_template_check.render import CHECK_SCENARIOS, EXTRA_SCENARIOS, SCENARIOS, render_all

NEW = {"nested_tool_params", "multi_turn_tools", "empty_tool_result", "unicode_text", "call_without_content_key"}


def test_study_set_is_unchanged():
    assert len(SCENARIOS) == 12 and set(EXTRA_SCENARIOS) == NEW
    assert list(CHECK_SCENARIOS)[:12] == list(SCENARIOS)


def test_every_check_conversation_has_a_label():
    assert set(LABELS) == set(CHECK_SCENARIOS)
    assert {"nested_tool_params", "multi_turn_tools", "empty_tool_result", "call_without_content_key"} <= TOOL_CHATS


def test_render_all_defaults_to_the_study_set():
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    assert set(render_all(tpl)) == set(SCENARIOS)
    assert set(render_all(tpl, scenarios=CHECK_SCENARIOS)) == set(CHECK_SCENARIOS)


def test_tools_dropped_uses_each_conversation_tool_names():
    assert compare("Book Africola", "book_table Book Africola", "nested_tool_params") == "TOOLS DROPPED"
