import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from letta.services.mcp.base_client import AsyncBaseMCPClient, EXPECTED_MCP_TOOL_ERRORS


class FakeContent:
    pass


class FakeTextContent:
    def __init__(self, text):
        self.text = text


class FakeResult:
    def __init__(self, content, is_error=False):
        self.content = content
        self.isError = is_error


class TestBaseMCPClientExecuteTool:
    """Tests for error handling in AsyncBaseMCPClient.execute_tool"""

    @pytest.fixture
    def client(self):
        with patch.object(AsyncBaseMCPClient, "__init__", lambda self, *a, **k: None):
            c = AsyncBaseMCPClient.__new__(AsyncBaseMCPClient)
            c.initialized = True
            c.session = AsyncMock()
            return c

    @pytest.mark.asyncio
    async def test_call_tool_network_error(self, client):
        client.session.call_tool = AsyncMock(side_effect=ConnectionError("connection reset"))
        result, success = await client.execute_tool("my_tool", {"arg": "val"})
        assert success is False
        assert "connection reset" in result

    @pytest.mark.asyncio
    async def test_call_tool_exception_group_unwrap(self, client):
        inner = ValueError("bad value")
        eg = ExceptionGroup("group", [inner])
        client.session.call_tool = AsyncMock(side_effect=eg)
        result, success = await client.execute_tool("my_tool", {})
        assert success is False
        assert "bad value" in result

    @pytest.mark.asyncio
    async def test_malformed_content_returns_error(self, client):
        bad_result = MagicMock()
        bad_result.content = None  # will raise TypeError on iteration
        client.session.call_tool = AsyncMock(return_value=bad_result)
        result, success = await client.execute_tool("my_tool", {})
        assert success is False
        assert "malformed response" in result

    @pytest.mark.asyncio
    async def test_content_piece_attribute_error(self, client):
        broken_piece = MagicMock()
        broken_piece.__str__ = MagicMock(side_effect=RuntimeError("cannot serialize"))
        from mcp.types import TextContent as RealTextContent

        fake_result = FakeResult(content=[broken_piece])
        client.session.call_tool = AsyncMock(return_value=fake_result)
        result, success = await client.execute_tool("my_tool", {})
        assert success is False
        assert "malformed response" in result

    @pytest.mark.asyncio
    async def test_successful_text_content(self, client):
        from mcp.types import TextContent

        text_content = TextContent(type="text", text="hello world")
        fake_result = MagicMock()
        fake_result.content = [text_content]
        fake_result.isError = False
        client.session.call_tool = AsyncMock(return_value=fake_result)
        result, success = await client.execute_tool("my_tool", {})
        assert success is True
        assert result == "hello world"

    @pytest.mark.asyncio
    async def test_empty_content(self, client):
        fake_result = MagicMock()
        fake_result.content = []
        fake_result.isError = False
        client.session.call_tool = AsyncMock(return_value=fake_result)
        result, success = await client.execute_tool("my_tool", {})
        assert success is True
        assert result == "Empty response from tool"

    @pytest.mark.asyncio
    async def test_is_error_flag(self, client):
        from mcp.types import TextContent

        text_content = TextContent(type="text", text="something went wrong")
        fake_result = MagicMock()
        fake_result.content = [text_content]
        fake_result.isError = True
        client.session.call_tool = AsyncMock(return_value=fake_result)
        result, success = await client.execute_tool("my_tool", {})
        assert success is False
        assert result == "something went wrong"


class TestMCPToolExecutor:
    """Tests for error handling in ExternalMCPToolExecutor"""

    @pytest.mark.asyncio
    async def test_unexpected_error_returns_result_instead_of_raising(self):
        from letta.services.tool_executor.mcp_tool_executor import ExternalMCPToolExecutor

        executor = ExternalMCPToolExecutor()
        tool = MagicMock()
        tool.tags = ["mcp_server:test_server"]
        tool.name = "test_tool"
        actor = MagicMock()
        actor.id = "user-123"

        with patch("letta.services.tool_executor.mcp_tool_executor.MCPManager") as MockManager:
            instance = MockManager.return_value
            instance.execute_mcp_server_tool = AsyncMock(
                side_effect=RuntimeError("SSE parse failed")
            )
            result = await executor.execute("my_func", {"x": 1}, tool, actor)

        assert result.status == "error"
        assert "SSE parse failed" in result.func_return

    @pytest.mark.asyncio
    async def test_expected_mcp_error_returns_result(self):
        from letta.services.tool_executor.mcp_tool_executor import ExternalMCPToolExecutor

        executor = ExternalMCPToolExecutor()
        tool = MagicMock()
        tool.tags = ["mcp_server:test_server"]
        tool.name = "test_tool"
        actor = MagicMock()
        actor.id = "user-123"

        class McpError(Exception):
            pass

        with patch("letta.services.tool_executor.mcp_tool_executor.MCPManager") as MockManager:
            instance = MockManager.return_value
            instance.execute_mcp_server_tool = AsyncMock(
                side_effect=McpError("tool not found")
            )
            result = await executor.execute("my_func", {}, tool, actor)

        assert result.status == "error"
        assert "tool not found" in result.func_return

    @pytest.mark.asyncio
    async def test_exception_group_unwrap_in_executor(self):
        from letta.services.tool_executor.mcp_tool_executor import ExternalMCPToolExecutor

        executor = ExternalMCPToolExecutor()
        tool = MagicMock()
        tool.tags = ["mcp_server:test_server"]
        tool.name = "test_tool"
        actor = MagicMock()
        actor.id = "user-123"

        inner = TypeError("bad data from SSE")
        eg = ExceptionGroup("group", [inner])

        with patch("letta.services.tool_executor.mcp_tool_executor.MCPManager") as MockManager:
            instance = MockManager.return_value
            instance.execute_mcp_server_tool = AsyncMock(side_effect=eg)
            result = await executor.execute("my_func", {}, tool, actor)

        assert result.status == "error"
        assert "bad data from SSE" in result.func_return


def test_expected_error_classes_include_parse_errors():
    assert "JSONDecodeError" in EXPECTED_MCP_TOOL_ERRORS
    assert "ValidationError" in EXPECTED_MCP_TOOL_ERRORS
    assert "McpError" in EXPECTED_MCP_TOOL_ERRORS
    assert "BrokenResourceError" in EXPECTED_MCP_TOOL_ERRORS
