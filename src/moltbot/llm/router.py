"""LLM Router - Provider factory and tool-use loop."""

from __future__ import annotations

import logging
from typing import Any, Callable

from moltbot.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    MessageRole,
    ToolCall,
    ToolDefinition,
    ToolResult,
)

logger = logging.getLogger(__name__)


def create_provider(
    provider_name: str,
    api_key: str,
    model: str | None = None,
) -> LLMProvider:
    """
    Factory function to create an LLM provider.

    Args:
        provider_name: Provider name ("anthropic" or "openai")
        api_key: API key for the provider
        model: Optional model override

    Returns:
        LLM provider instance

    Raises:
        ValueError: If provider is not supported
    """
    if provider_name == "anthropic":
        from moltbot.llm.anthropic import AnthropicProvider

        return AnthropicProvider(
            api_key=api_key,
            model=model or "claude-sonnet-4-5-20250514",
        )
    elif provider_name == "openai":
        from moltbot.llm.openai import OpenAIProvider

        return OpenAIProvider(
            api_key=api_key,
            model=model or "gpt-4-turbo",
        )
    else:
        raise ValueError(f"Unsupported provider: {provider_name}")


# Type alias for tool executor functions
ToolExecutor = Callable[[str, dict[str, Any]], str]


class LLMRouter:
    """
    LLM Router with tool-use loop.

    Handles the conversation flow:
    Prompt + Tools → LLM → Tool Call → Execute → Result → LLM → Final Response
    """

    def __init__(
        self,
        provider: LLMProvider,
        tools: list[ToolDefinition] | None = None,
        tool_executor: ToolExecutor | None = None,
        max_iterations: int = 10,
        system_prompt: str | None = None,
    ):
        """
        Initialize the router.

        Args:
            provider: LLM provider to use
            tools: Available tool definitions
            tool_executor: Function to execute tool calls
            max_iterations: Maximum tool-use iterations
            system_prompt: System prompt for conversations
        """
        self.provider = provider
        self.tools = tools or []
        self.tool_executor = tool_executor
        self.max_iterations = max_iterations
        self.system_prompt = system_prompt

    def _execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """Execute a single tool call."""
        if not self.tool_executor:
            return ToolResult(
                tool_call_id=tool_call.id,
                content=f"Error: No tool executor configured for '{tool_call.name}'",
                is_error=True,
            )

        try:
            result = self.tool_executor(tool_call.name, tool_call.arguments)
            return ToolResult(
                tool_call_id=tool_call.id,
                content=result,
                is_error=False,
            )
        except Exception as e:
            logger.error(f"Tool execution error for '{tool_call.name}': {e}")
            return ToolResult(
                tool_call_id=tool_call.id,
                content=f"Error executing tool: {e}",
                is_error=True,
            )

    def chat(
        self,
        user_message: str,
        conversation_history: list[Message] | None = None,
    ) -> tuple[str, list[Message]]:
        """
        Process a user message through the tool-use loop.

        Args:
            user_message: User's input message
            conversation_history: Optional existing conversation history

        Returns:
            Tuple of (final_response, updated_conversation_history)
        """
        # Build message history
        messages: list[Message] = []

        # Add system prompt if configured
        if self.system_prompt:
            messages.append(Message(role=MessageRole.SYSTEM, content=self.system_prompt))

        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history)

        # Add user message
        messages.append(Message(role=MessageRole.USER, content=user_message))

        # Tool-use loop
        for iteration in range(self.max_iterations):
            logger.debug(f"Tool-use iteration {iteration + 1}/{self.max_iterations}")

            # Get LLM response
            response = self.provider.chat(
                messages=messages,
                tools=self.tools if self.tools else None,
            )

            # If no tool calls, we're done
            if not response.has_tool_calls:
                # Add final assistant message
                messages.append(
                    Message(role=MessageRole.ASSISTANT, content=response.content)
                )
                return response.content or "", messages

            # Add assistant message with tool calls
            messages.append(
                Message(
                    role=MessageRole.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            # Execute tool calls
            tool_results: list[ToolResult] = []
            for tool_call in response.tool_calls:
                logger.info(f"Executing tool: {tool_call.name}")
                result = self._execute_tool(tool_call)
                tool_results.append(result)

            # Add tool results message
            messages.append(
                Message(role=MessageRole.TOOL, tool_results=tool_results)
            )

        # Max iterations reached
        logger.warning(f"Max iterations ({self.max_iterations}) reached")
        final_message = (
            "I've reached the maximum number of tool-use iterations. "
            "Please try rephrasing your request or breaking it into smaller steps."
        )
        messages.append(Message(role=MessageRole.ASSISTANT, content=final_message))
        return final_message, messages

    def single_response(
        self,
        user_message: str,
        system_override: str | None = None,
    ) -> str:
        """
        Get a single response without tool use.

        Args:
            user_message: User's input
            system_override: Override system prompt for this request

        Returns:
            LLM response text
        """
        messages: list[Message] = []

        system = system_override or self.system_prompt
        if system:
            messages.append(Message(role=MessageRole.SYSTEM, content=system))

        messages.append(Message(role=MessageRole.USER, content=user_message))

        response = self.provider.chat(messages=messages, tools=None)
        return response.content or ""
