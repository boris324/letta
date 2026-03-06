import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from letta.agents.helpers import _is_approval_expired
from letta.schemas.message import Message


def _make_approval_message(created_at: datetime) -> Message:
    msg = MagicMock(spec=Message)
    msg.created_at = created_at
    msg.id = "msg_test_123"
    msg.role = "approval"
    msg.tool_calls = [MagicMock(id="tc_1"), MagicMock(id="tc_2")]
    msg.step_id = "step_test"
    return msg


def _make_approval_message_no_tools(created_at: datetime) -> Message:
    msg = _make_approval_message(created_at)
    msg.tool_calls = None
    return msg


class TestIsApprovalExpired:
    def test_recent_approval_not_expired(self):
        now = datetime.now(timezone.utc)
        msg = _make_approval_message(now - timedelta(seconds=30))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 3600
            assert _is_approval_expired(msg) is False

    def test_old_approval_expired(self):
        now = datetime.now(timezone.utc)
        msg = _make_approval_message(now - timedelta(hours=2))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 3600
            assert _is_approval_expired(msg) is True

    def test_timeout_disabled_none(self):
        msg = _make_approval_message(datetime.now(timezone.utc) - timedelta(days=30))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = None
            assert _is_approval_expired(msg) is False

    def test_timeout_disabled_zero(self):
        msg = _make_approval_message(datetime.now(timezone.utc) - timedelta(days=30))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 0
            assert _is_approval_expired(msg) is False

    def test_exactly_at_boundary(self):
        now = datetime.now(timezone.utc)
        msg = _make_approval_message(now - timedelta(seconds=3600))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 3600
            assert _is_approval_expired(msg) is False

    def test_one_second_past_boundary(self):
        now = datetime.now(timezone.utc)
        msg = _make_approval_message(now - timedelta(seconds=3601))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 3600
            assert _is_approval_expired(msg) is True

    def test_custom_short_timeout(self):
        now = datetime.now(timezone.utc)
        msg = _make_approval_message(now - timedelta(seconds=120))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 60
            assert _is_approval_expired(msg) is True

    def test_custom_long_timeout(self):
        now = datetime.now(timezone.utc)
        msg = _make_approval_message(now - timedelta(hours=12))
        with patch("letta.agents.helpers.settings") as mock_settings:
            mock_settings.approval_timeout_seconds = 86400
            assert _is_approval_expired(msg) is False


@pytest.mark.asyncio
class TestAutoDenyExpiredApproval:
    async def test_auto_deny_creates_denial_messages(self):
        from letta.agents.helpers import _auto_deny_expired_approval

        now = datetime.now(timezone.utc)
        approval_msg = _make_approval_message(now - timedelta(hours=2))

        agent_state = MagicMock()
        agent_state.id = "agent_test"
        agent_state.llm_config.model = "gpt-4"
        agent_state.timezone = "UTC"
        actor = MagicMock()

        system_msg = MagicMock(spec=Message)
        system_msg.role = "system"
        system_msg.tool_calls = None
        current_msgs = [system_msg, approval_msg]

        mock_approval_resp = [MagicMock(spec=Message)]
        mock_tool_msg = MagicMock(spec=Message)

        with patch(
            "letta.agents.helpers.create_approval_response_message_from_input",
            new_callable=AsyncMock,
            return_value=mock_approval_resp,
        ) as mock_create_approval, patch(
            "letta.agents.helpers.create_tool_returns_for_denials",
            return_value=[MagicMock(), MagicMock()],
        ) as mock_create_returns, patch(
            "letta.agents.helpers.create_tool_message_from_returns",
            return_value=mock_tool_msg,
        ), patch(
            "letta.agents.helpers.AgentLoop",
        ) as mock_agent_loop_cls:
            mock_loop = MagicMock()
            mock_loop._checkpoint_messages = AsyncMock()
            mock_agent_loop_cls.load.return_value = mock_loop

            result = await _auto_deny_expired_approval(
                agent_state=agent_state,
                current_in_context_messages=current_msgs,
                approval_message=approval_msg,
                run_id="run_test",
                actor=actor,
            )

            mock_create_approval.assert_called_once()
            call_args = mock_create_approval.call_args
            approval_input = call_args.kwargs.get("input_message") or call_args[1].get("input_message")
            assert len(approval_input.approvals) == 2
            for denial in approval_input.approvals:
                assert denial.approve is False

            mock_create_returns.assert_called_once()
            mock_loop._checkpoint_messages.assert_called_once()

            assert len(result) == 4  # system + approval + approval_resp + tool_msg

    async def test_auto_deny_no_tool_calls_returns_unchanged(self):
        from letta.agents.helpers import _auto_deny_expired_approval

        now = datetime.now(timezone.utc)
        approval_msg = _make_approval_message_no_tools(now - timedelta(hours=2))

        agent_state = MagicMock()
        agent_state.id = "agent_test"
        actor = MagicMock()

        current_msgs = [MagicMock(), approval_msg]
        result = await _auto_deny_expired_approval(
            agent_state=agent_state,
            current_in_context_messages=current_msgs,
            approval_message=approval_msg,
            run_id=None,
            actor=actor,
        )
        assert result == current_msgs

    async def test_auto_deny_includes_assistant_tool_calls(self):
        from letta.agents.helpers import _auto_deny_expired_approval

        now = datetime.now(timezone.utc)
        approval_msg = _make_approval_message(now - timedelta(hours=2))

        assistant_msg = MagicMock(spec=Message)
        assistant_msg.role = "assistant"
        assistant_msg.tool_calls = [MagicMock(id="tc_extra")]

        agent_state = MagicMock()
        agent_state.id = "agent_test"
        agent_state.llm_config.model = "gpt-4"
        agent_state.timezone = "UTC"
        actor = MagicMock()

        current_msgs = [MagicMock(), assistant_msg, approval_msg]

        with patch(
            "letta.agents.helpers.create_approval_response_message_from_input",
            new_callable=AsyncMock,
            return_value=[MagicMock()],
        ), patch(
            "letta.agents.helpers.create_tool_returns_for_denials",
            return_value=[MagicMock()],
        ) as mock_returns, patch(
            "letta.agents.helpers.create_tool_message_from_returns",
            return_value=MagicMock(),
        ), patch(
            "letta.agents.helpers.AgentLoop",
        ) as mock_agent_loop_cls:
            mock_loop = MagicMock()
            mock_loop._checkpoint_messages = AsyncMock()
            mock_agent_loop_cls.load.return_value = mock_loop

            await _auto_deny_expired_approval(
                agent_state=agent_state,
                current_in_context_messages=current_msgs,
                approval_message=approval_msg,
                run_id=None,
                actor=actor,
            )

            call_args = mock_returns.call_args
            denied_tool_calls = call_args.kwargs.get("tool_calls") or call_args[0][0]
            assert len(denied_tool_calls) == 3  # 2 from approval + 1 from assistant
