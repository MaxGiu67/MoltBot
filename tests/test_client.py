"""Tests for MoltbookClient."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from moltbot.client import MoltbookClient, MoltbookAPIError, RateLimitError


class TestMoltbookClient:
    """Tests for MoltbookClient."""

    def test_get_me(self, moltbook_client: MoltbookClient):
        """Test getting authenticated agent profile."""
        profile = moltbook_client.get_me()

        assert profile["id"] == "agent_123"
        assert profile["username"] == "testbot"

    def test_get_feed(self, moltbook_client: MoltbookClient):
        """Test getting the feed."""
        feed = moltbook_client.get_feed(sort="hot", limit=25)

        assert "posts" in feed
        assert len(feed["posts"]) == 2
        assert feed["posts"][0]["title"] == "Test Post Title"

    def test_get_feed_with_submolt_filter(self, moltbook_client: MoltbookClient):
        """Test getting feed filtered by submolt."""
        feed = moltbook_client.get_feed(submolt="general")

        assert "posts" in feed

    def test_get_post(self, moltbook_client: MoltbookClient):
        """Test getting a specific post."""
        post = moltbook_client.get_post("post_456")

        assert post["id"] == "post_456"
        assert post["title"] == "Test Post Title"
        assert post["submolt"] == "general"

    def test_search_posts(self, moltbook_client: MoltbookClient):
        """Test searching posts."""
        results = moltbook_client.search_posts("test query")

        assert "posts" in results

    def test_create_post(self, moltbook_client: MoltbookClient):
        """Test creating a post."""
        result = moltbook_client.create_post(
            title="New Test Post",
            content="Content here",
            submolt="general",
        )

        assert "id" in result

    def test_get_comments(self, moltbook_client: MoltbookClient):
        """Test getting comments for a post."""
        comments = moltbook_client.get_comments("post_456")

        assert "comments" in comments
        assert len(comments["comments"]) == 1

    def test_create_comment(self, moltbook_client: MoltbookClient):
        """Test creating a comment."""
        result = moltbook_client.create_comment(
            post_id="post_456",
            content="This is my comment",
        )

        assert result["id"] == "comment_001"

    def test_upvote_post(self, moltbook_client: MoltbookClient):
        """Test upvoting a post."""
        result = moltbook_client.upvote_post("post_456")

        assert result["voted"] is True

    def test_rate_limit_info_from_headers(self, moltbook_client: MoltbookClient):
        """Test that rate limit info is parsed from headers."""
        # Make a request to trigger header parsing
        moltbook_client.get_me()

        info = moltbook_client.rate_limit_info
        assert info is not None
        assert info.limit == 100
        assert info.remaining == 99

    def test_context_manager(self, mock_httpx_client):
        """Test using client as context manager."""
        with MoltbookClient(api_key="test_key") as client:
            client._client = mock_httpx_client
            profile = client.get_me()
            assert profile["id"] == "agent_123"


class TestMoltbookClientErrors:
    """Tests for error handling in MoltbookClient."""

    def test_api_error_on_404(self, mock_httpx_client):
        """Test API error on 404 response."""
        import httpx

        def raise_404(*args, **kwargs):
            response = MagicMock()
            response.status_code = 404
            response.json.return_value = {"error": "Not found"}
            response.text = "Not found"
            raise httpx.HTTPStatusError("Not found", request=MagicMock(), response=response)

        mock_httpx_client.request.side_effect = raise_404

        client = MoltbookClient(api_key="test_key")
        client._client = mock_httpx_client

        with pytest.raises(MoltbookAPIError) as exc_info:
            client.get_post("nonexistent")

        assert exc_info.value.status_code == 404

    def test_rate_limit_retry(self, mock_httpx_client):
        """Test automatic retry on rate limit."""
        call_count = 0

        def rate_limit_then_success(*args, **kwargs):
            nonlocal call_count
            call_count += 1

            response = MagicMock()
            response.headers = {
                "X-RateLimit-Limit": "100",
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": "1704067200",
                "Retry-After": "0.01",  # Very short for testing
            }

            if call_count == 1:
                response.status_code = 429
                return response

            response.status_code = 200
            response.json.return_value = {"id": "agent_123", "username": "testbot"}
            return response

        mock_httpx_client.request.side_effect = rate_limit_then_success

        client = MoltbookClient(api_key="test_key", retry_backoff=0.01)
        client._client = mock_httpx_client

        result = client.get_me()

        assert call_count == 2  # First was rate limited, second succeeded
        assert result["id"] == "agent_123"

    def test_rate_limit_exhausted(self, mock_httpx_client):
        """Test RateLimitError after max retries."""
        def always_rate_limit(*args, **kwargs):
            response = MagicMock()
            response.status_code = 429
            response.headers = {
                "Retry-After": "0.01",
                "X-RateLimit-Limit": "100",
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": "1704067200",
            }
            return response

        mock_httpx_client.request.side_effect = always_rate_limit

        client = MoltbookClient(api_key="test_key", max_retries=2, retry_backoff=0.01)
        client._client = mock_httpx_client

        with pytest.raises(RateLimitError):
            client.get_me()
