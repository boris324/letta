import pytest
from unittest.mock import MagicMock

from letta.llm_api.openai_client import fill_image_content_in_messages
from letta.schemas.letta_message_content import MessageContentType


def _make_pydantic_message(role, content=None, tool_returns=None):
    """Build a minimal mock PydanticMessage."""
    m = MagicMock()
    m.role = role
    m.content = content
    m.tool_returns = tool_returns or []
    # is_approval_request / is_summarization_message / is_approval_response for filter
    m.is_approval_request = MagicMock(return_value=False)
    m.is_summarization_message = MagicMock(return_value=False)
    m.is_approval_response = MagicMock(return_value=False)
    m.tool_calls = None
    return m


def _make_text_content(text):
    c = MagicMock()
    c.type = MessageContentType.text
    c.text = text
    return c


def _make_image_content(data="abc123", media_type="image/png", detail="auto"):
    c = MagicMock()
    c.type = MessageContentType.image
    c.source = MagicMock()
    c.source.data = data
    c.source.media_type = media_type
    c.source.detail = detail
    return c


def _make_tool_return(tool_call_id, response="ok"):
    tr = MagicMock()
    tr.tool_call_id = tool_call_id
    tr.func_response = response
    return tr


class TestFillImageContentBasic:

    def test_no_images_passthrough(self):
        pydantic = [
            _make_pydantic_message("system", "sys prompt"),
            _make_pydantic_message("user", [_make_text_content("hello")]),
            _make_pydantic_message("assistant", [_make_text_content("hi")]),
        ]
        openai = [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        result = fill_image_content_in_messages(openai, pydantic)
        assert result == openai

    def test_user_image_gets_expanded(self):
        text_c = _make_text_content("look at this")
        img_c = _make_image_content(data="IMGDATA", media_type="image/jpeg", detail="high")
        pydantic = [
            _make_pydantic_message("user", [text_c, img_c]),
        ]
        openai = [
            {"role": "user", "content": "look at this"},
        ]
        result = fill_image_content_in_messages(openai, pydantic)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        parts = result[0]["content"]
        assert len(parts) == 2
        assert parts[0]["type"] == "text"
        assert parts[0]["text"] == "look at this"
        assert parts[1]["type"] == "image_url"
        assert "IMGDATA" in parts[1]["image_url"]["url"]
        assert parts[1]["image_url"]["detail"] == "high"


class TestFillImageContentWithToolCalls:

    def test_tool_returns_expand_without_breaking_alignment(self):
        """A single pydantic tool message with 2 tool_returns produces 2 openai dicts.
        The user message after it should still get its image content filled."""
        text_c = _make_text_content("describe this image")
        img_c = _make_image_content(data="IMG1", media_type="image/png")

        tr1 = _make_tool_return("call_1", "result 1")
        tr2 = _make_tool_return("call_2", "result 2")

        pydantic = [
            _make_pydantic_message("system", "sys"),
            _make_pydantic_message("assistant", [_make_text_content("thinking")]),
            _make_pydantic_message("tool", tool_returns=[tr1, tr2]),
            _make_pydantic_message("user", [text_c, img_c]),
        ]
        # openai list has the tool message expanded into 2 dicts
        openai = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "thinking"},
            {"role": "tool", "content": "result 1", "tool_call_id": "call_1"},
            {"role": "tool", "content": "result 2", "tool_call_id": "call_2"},
            {"role": "user", "content": "describe this image"},
        ]
        result = fill_image_content_in_messages(openai, pydantic)
        assert len(result) == 5
        # tool messages pass through unchanged
        assert result[2] == {"role": "tool", "content": "result 1", "tool_call_id": "call_1"}
        assert result[3] == {"role": "tool", "content": "result 2", "tool_call_id": "call_2"}
        # user message gets image content
        user_msg = result[4]
        assert user_msg["role"] == "user"
        assert len(user_msg["content"]) == 2
        assert user_msg["content"][1]["type"] == "image_url"

    def test_multiple_tool_expansions(self):
        """Multiple tool messages each with multiple returns."""
        tr1a = _make_tool_return("c1")
        tr1b = _make_tool_return("c2")
        tr1c = _make_tool_return("c3")
        tr2a = _make_tool_return("c4")

        pydantic = [
            _make_pydantic_message("system", "s"),
            _make_pydantic_message("assistant", [_make_text_content("a")]),
            _make_pydantic_message("tool", tool_returns=[tr1a, tr1b, tr1c]),
            _make_pydantic_message("assistant", [_make_text_content("b")]),
            _make_pydantic_message("tool", tool_returns=[tr2a]),
            _make_pydantic_message("user", [_make_text_content("q"), _make_image_content("I2")]),
        ]
        openai = [
            {"role": "system", "content": "s"},
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": "r1", "tool_call_id": "c1"},
            {"role": "tool", "content": "r2", "tool_call_id": "c2"},
            {"role": "tool", "content": "r3", "tool_call_id": "c3"},
            {"role": "assistant", "content": "b"},
            {"role": "tool", "content": "r4", "tool_call_id": "c4"},
            {"role": "user", "content": "q"},
        ]
        result = fill_image_content_in_messages(openai, pydantic)
        assert len(result) == 8
        user_msg = result[7]
        assert user_msg["role"] == "user"
        assert len(user_msg["content"]) == 2
        assert user_msg["content"][1]["type"] == "image_url"

    def test_single_tool_return_no_expansion(self):
        """Tool message with single tool_return doesn't cause misalignment."""
        tr = _make_tool_return("c1")
        pydantic = [
            _make_pydantic_message("assistant", [_make_text_content("a")]),
            _make_pydantic_message("tool", tool_returns=[tr]),
            _make_pydantic_message("user", [_make_text_content("hi"), _make_image_content("X")]),
        ]
        openai = [
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": "r", "tool_call_id": "c1"},
            {"role": "user", "content": "hi"},
        ]
        result = fill_image_content_in_messages(openai, pydantic)
        assert len(result) == 3
        assert result[2]["role"] == "user"
        assert len(result[2]["content"]) == 2

    def test_no_tool_returns_equal_length(self):
        """When there are no tool returns, lists have equal length and work as before."""
        pydantic = [
            _make_pydantic_message("system", "s"),
            _make_pydantic_message("user", [_make_text_content("text"), _make_image_content("I")]),
            _make_pydantic_message("assistant", [_make_text_content("resp")]),
        ]
        openai = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "text"},
            {"role": "assistant", "content": "resp"},
        ]
        result = fill_image_content_in_messages(openai, pydantic)
        assert len(result) == 3
        assert result[1]["role"] == "user"
        assert result[1]["content"][1]["type"] == "image_url"

    def test_empty_lists(self):
        assert fill_image_content_in_messages([], []) == []

    def test_image_detail_default(self):
        img = _make_image_content(data="D", media_type="image/png", detail=None)
        pydantic = [_make_pydantic_message("user", [_make_text_content("t"), img])]
        openai = [{"role": "user", "content": "t"}]
        result = fill_image_content_in_messages(openai, pydantic)
        assert result[0]["content"][1]["image_url"]["detail"] == "auto"
