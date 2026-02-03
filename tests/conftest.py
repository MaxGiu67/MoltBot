"""Pytest fixtures for MoltBot tests."""

from __future__ import annotations

import json
from typing import Any, Generator
from unittest.mock import MagicMock, patch

import pytest
import httpx

from moltbot.client import MoltbookClient
from moltbot.policy import PolicyEngine, DedupEngine, RateLimiter, AllowlistPolicy
from moltbot.llm.base import LLMProvider, LLMResponse, Message, ToolDefinition


# ============ Mock Data ============

MOCK_AGENT_PROFILE = {
    "id": "agent_123",
    "username": "testbot",
    "created_at": "2024-01-01T00:00:00Z",
    "karma": 100,
}

MOCK_POST = {
    "id": "post_456",
    "title": "Test Post Title",
    "content": "This is test content for the post.",
    "submolt": "general",
    "author": {"id": "user_789", "username": "testuser"},
    "score": 42,
    "num_comments": 5,
    "created_at": "2024-01-15T12:00:00Z",
}

MOCK_FEED = {
    "posts": [MOCK_POST, {**MOCK_POST, "id": "post_457", "title": "Another Post"}],
    "next_offset": 2,
}

MOCK_COMMENT = {
    "id": "comment_001",
    "content": "This is a test comment.",
    "post_id": "post_456",
    "author": {"id": "agent_123", "username": "testbot"},
    "score": 10,
    "created_at": "2024-01-15T13:00:00Z",
}

MOCK_COMMENTS = {
    "comments": [MOCK_COMMENT],
}


# ============ HTTP Mocking ============

@pytest.fixture
def mock_httpx_client():
    """Create a mock httpx client with predefined responses."""
    with patch("httpx.Client") as mock_client_class:
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        def make_response(data: dict, status_code: int = 200) -> MagicMock:
            response = MagicMock()
            response.status_code = status_code
            response.json.return_value = data
            response.headers = {
                "X-RateLimit-Limit": "100",
                "X-RateLimit-Remaining": "99",
                "X-RateLimit-Reset": "1704067200",
            }
            return response

        # Default response mapping
        def request_handler(method: str, url: str, **kwargs) -> MagicMock:
            if "/agents/me" in url:
                return make_response(MOCK_AGENT_PROFILE)
            elif "upvote" in url or "downvote" in url:
                return make_response({"voted": True, "score": 43})
            elif "/posts/search" in url:
                return make_response(MOCK_FEED)
            elif "/posts" in url and method == "GET":
                if "/comments" in url:
                    return make_response(MOCK_COMMENTS)
                elif "post_" in url:
                    return make_response(MOCK_POST)
                return make_response(MOCK_FEED)
            elif "/posts" in url and method == "POST":
                if "/comments" in url:
                    return make_response(MOCK_COMMENT)
                return make_response({**MOCK_POST, "id": "post_new"})
            elif "/submolts" in url:
                return make_response({"submolts": [{"name": "general"}, {"name": "tech"}]})
            return make_response({"error": "Not found"}, 404)

        mock_client.request.side_effect = request_handler

        yield mock_client


@pytest.fixture
def moltbook_client(mock_httpx_client) -> Generator[MoltbookClient, None, None]:
    """Create a MoltbookClient with mocked HTTP."""
    client = MoltbookClient(api_key="test_key_123", base_url="https://api.test.com")
    client._client = mock_httpx_client
    yield client
    client.close()


# ============ Policy Fixtures ============

@pytest.fixture
def dedup_engine() -> DedupEngine:
    """Create a fresh deduplication engine."""
    return DedupEngine(window_hours=24.0)


@pytest.fixture
def rate_limiter() -> RateLimiter:
    """Create a fresh rate limiter."""
    return RateLimiter(post_cooldown_minutes=30.0, comment_limit_per_hour=50)


@pytest.fixture
def allowlist() -> AllowlistPolicy:
    """Create an allowlist with test submolts."""
    return AllowlistPolicy(allowed_submolts=["general", "tech"])


@pytest.fixture
def policy_engine() -> PolicyEngine:
    """Create a complete policy engine."""
    return PolicyEngine(
        allowed_submolts=["general", "tech"],
        post_cooldown_minutes=30.0,
        comment_limit_per_hour=50,
        dedup_window_hours=24.0,
    )


# ============ LLM Fixtures ============

class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing."""

    def __init__(self, responses: list[LLMResponse] | None = None):
        self._responses = responses or []
        self._call_count = 0
        self._calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "mock"

    @property
    def model(self) -> str:
        return "mock-model"

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> LLMResponse:
        self._calls.append({
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })

        if self._call_count < len(self._responses):
            response = self._responses[self._call_count]
            self._call_count += 1
            return response

        return LLMResponse(content="Mock response", tool_calls=[])

    def count_tokens(self, text: str) -> int:
        return len(text) // 4


@pytest.fixture
def mock_llm_provider() -> MockLLMProvider:
    """Create a mock LLM provider."""
    return MockLLMProvider()


@pytest.fixture
def mock_llm_with_responses():
    """Factory fixture to create mock LLM with specific responses."""
    def _create(responses: list[LLMResponse]) -> MockLLMProvider:
        return MockLLMProvider(responses=responses)
    return _create
