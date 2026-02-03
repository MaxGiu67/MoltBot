"""Tests for LLM router and providers."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from moltbot.llm.base import (
    LLMResponse,
    Message,
    MessageRole,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from moltbot.llm.router import LLMRouter, create_provider


class TestLLMRouter:
    """Tests for LLMRouter."""

    def test_simple_chat_without_tools(self, mock_llm_provider):
        """Test simple chat without tool use."""
        router = LLMRouter(
            provider=mock_llm_provider,
            system_prompt="You are a helpful assistant.",
        )

        response, history = router.chat("Hello!")

        assert response == "Mock response"
        assert len(history) >= 2  # System + user + assistant

    def test_chat_with_tool_call(self, mock_llm_with_responses):
        """Test chat that includes tool calls."""
        # First response: tool call
        # Second response: final answer
        responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="get_feed",
                        arguments={"sort": "hot"},
                    )
                ],
            ),
            LLMResponse(
                content="Here are the top posts from the hot feed.",
                tool_calls=[],
            ),
        ]

        provider = mock_llm_with_responses(responses)

        # Mock tool executor
        def mock_executor(name: str, args: dict) -> str:
            return json.dumps({"posts": [{"title": "Test Post"}]})

        router = LLMRouter(
            provider=provider,
            tools=[
                ToolDefinition(
                    name="get_feed",
                    description="Get the feed",
                    parameters={"type": "object", "properties": {}},
                )
            ],
            tool_executor=mock_executor,
        )

        response, history = router.chat("Show me the hot feed")

        assert "top posts" in response.lower() or "hot feed" in response.lower()
        # Should have: system (optional) + user + assistant(tool) + tool_result + assistant(final)
        assert len(history) >= 3

    def test_max_iterations_limit(self, mock_llm_with_responses):
        """Test that router respects max iterations."""
        # Always return tool calls to trigger iteration limit
        responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(id=f"call_{i}", name="some_tool", arguments={})
                ],
            )
            for i in range(15)  # More than max_iterations
        ]

        provider = mock_llm_with_responses(responses)

        def mock_executor(name: str, args: dict) -> str:
            return json.dumps({"result": "ok"})

        router = LLMRouter(
            provider=provider,
            tools=[
                ToolDefinition(
                    name="some_tool",
                    description="A tool",
                    parameters={"type": "object", "properties": {}},
                )
            ],
            tool_executor=mock_executor,
            max_iterations=3,
        )

        response, _ = router.chat("Do something")

        assert "maximum" in response.lower()

    def test_tool_executor_error_handling(self, mock_llm_with_responses):
        """Test that tool execution errors are handled."""
        responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="call_1", name="failing_tool", arguments={})
                ],
            ),
            LLMResponse(
                content="I encountered an error.",
                tool_calls=[],
            ),
        ]

        provider = mock_llm_with_responses(responses)

        def failing_executor(name: str, args: dict) -> str:
            raise ValueError("Tool execution failed!")

        router = LLMRouter(
            provider=provider,
            tools=[
                ToolDefinition(
                    name="failing_tool",
                    description="A tool that fails",
                    parameters={"type": "object", "properties": {}},
                )
            ],
            tool_executor=failing_executor,
        )

        # Should not raise, error is handled
        response, _ = router.chat("Use the failing tool")
        assert response  # Should have some response

    def test_single_response_without_tools(self, mock_llm_provider):
        """Test single_response method."""
        router = LLMRouter(
            provider=mock_llm_provider,
            system_prompt="Default system prompt",
        )

        response = router.single_response("Hello!")

        assert response == "Mock response"

    def test_single_response_with_override(self, mock_llm_provider):
        """Test single_response with system prompt override."""
        router = LLMRouter(
            provider=mock_llm_provider,
            system_prompt="Default system prompt",
        )

        response = router.single_response(
            "Hello!",
            system_override="Custom system prompt",
        )

        assert response == "Mock response"
        # Check that custom system was used
        last_call = mock_llm_provider._calls[-1]
        messages = last_call["messages"]
        assert any(
            m.role == MessageRole.SYSTEM and m.content == "Custom system prompt"
            for m in messages
        )


class TestCreateProvider:
    """Tests for provider factory."""

    def test_create_anthropic_provider(self):
        """Test creating Anthropic provider."""
        with patch("moltbot.llm.anthropic.anthropic.Anthropic"):
            provider = create_provider(
                provider_name="anthropic",
                api_key="test_key",
            )

            assert provider.name == "anthropic"
            assert "claude" in provider.model.lower()

    def test_create_openai_provider(self):
        """Test creating OpenAI provider."""
        with patch("moltbot.llm.openai.openai.OpenAI"):
            provider = create_provider(
                provider_name="openai",
                api_key="test_key",
            )

            assert provider.name == "openai"
            assert "gpt" in provider.model.lower()

    def test_create_with_custom_model(self):
        """Test creating provider with custom model."""
        with patch("moltbot.llm.anthropic.anthropic.Anthropic"):
            provider = create_provider(
                provider_name="anthropic",
                api_key="test_key",
                model="claude-opus-4-5-20250514",
            )

            assert provider.model == "claude-opus-4-5-20250514"

    def test_unsupported_provider(self):
        """Test error on unsupported provider."""
        with pytest.raises(ValueError) as exc_info:
            create_provider(
                provider_name="unsupported",
                api_key="test_key",
            )

        assert "unsupported" in str(exc_info.value).lower()


class TestMessageConversion:
    """Tests for message handling."""

    def test_message_to_dict(self):
        """Test Message to dict conversion."""
        msg = Message(
            role=MessageRole.USER,
            content="Hello!",
        )

        d = msg.to_dict()

        assert d["role"] == "user"
        assert d["content"] == "Hello!"

    def test_message_with_tool_calls(self):
        """Test Message with tool calls."""
        msg = Message(
            role=MessageRole.ASSISTANT,
            content="Let me help.",
            tool_calls=[
                ToolCall(id="1", name="test", arguments={"x": 1}),
            ],
        )

        d = msg.to_dict()

        assert d["role"] == "assistant"
        assert len(d["tool_calls"]) == 1
        assert d["tool_calls"][0]["name"] == "test"

    def test_llm_response_has_tool_calls(self):
        """Test LLMResponse tool call detection."""
        response_without = LLMResponse(content="Hello")
        assert response_without.has_tool_calls is False

        response_with = LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="1", name="test", arguments={})],
        )
        assert response_with.has_tool_calls is True
