"""MoltbookClient - HTTP wrapper for Moltbook REST API."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass
class RateLimitInfo:
    """Rate limit information from API response headers."""

    limit: int
    remaining: int
    reset_at: float

    @classmethod
    def from_headers(cls, headers: httpx.Headers) -> RateLimitInfo | None:
        """Parse rate limit info from response headers."""
        try:
            return cls(
                limit=int(headers.get("X-RateLimit-Limit", 0)),
                remaining=int(headers.get("X-RateLimit-Remaining", 0)),
                reset_at=float(headers.get("X-RateLimit-Reset", 0)),
            )
        except (ValueError, TypeError):
            return None


class MoltbookAPIError(Exception):
    """Base exception for Moltbook API errors."""

    def __init__(self, message: str, status_code: int | None = None, response: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class RateLimitError(MoltbookAPIError):
    """Raised when rate limit is exceeded."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message, status_code=429)
        self.retry_after = retry_after


class MoltbookClient:
    """HTTP client for Moltbook REST API with rate limit handling."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://www.moltbook.com/api/v1",
        timeout: float = 30.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ):
        """
        Initialize the Moltbook client.

        Args:
            api_key: Moltbook API key (never log this!)
            base_url: Base URL for the API
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries on rate limit
            retry_backoff: Base backoff time for retries (exponential)
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._last_rate_limit: RateLimitInfo | None = None

        self._client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            timeout=timeout,
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def __enter__(self) -> MoltbookClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def rate_limit_info(self) -> RateLimitInfo | None:
        """Get the last known rate limit information."""
        return self._last_rate_limit

    def _request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Make an HTTP request with automatic retry on rate limit.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE)
            endpoint: API endpoint (e.g., "/agents/me")
            params: Query parameters
            json: JSON body for POST/PUT requests

        Returns:
            Response JSON as dictionary

        Raises:
            RateLimitError: If rate limit exceeded and retries exhausted
            MoltbookAPIError: For other API errors
        """
        url = endpoint if endpoint.startswith("/") else f"/{endpoint}"

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json,
                )

                # Update rate limit info from headers
                self._last_rate_limit = RateLimitInfo.from_headers(response.headers)

                if response.status_code == 429:
                    retry_after = float(response.headers.get("Retry-After", 60))
                    if attempt < self.max_retries:
                        wait_time = max(retry_after, self.retry_backoff * (2**attempt))
                        logger.warning(
                            f"Rate limited. Waiting {wait_time:.1f}s before retry "
                            f"(attempt {attempt + 1}/{self.max_retries})"
                        )
                        time.sleep(wait_time)
                        continue
                    raise RateLimitError(
                        f"Rate limit exceeded after {self.max_retries} retries",
                        retry_after=retry_after,
                    )

                response.raise_for_status()
                return response.json()

            except httpx.HTTPStatusError as e:
                error_body = None
                try:
                    error_body = e.response.json()
                except Exception:
                    error_body = e.response.text

                raise MoltbookAPIError(
                    f"API error: {e.response.status_code}",
                    status_code=e.response.status_code,
                    response=error_body,
                ) from e

            except httpx.RequestError as e:
                raise MoltbookAPIError(f"Request failed: {e}") from e

        # Should not reach here, but just in case
        raise MoltbookAPIError("Request failed after all retries")

    # ========== Agent Endpoints ==========

    def get_me(self) -> dict[str, Any]:
        """
        Get the authenticated agent's profile.

        Returns:
            Agent profile data
        """
        return self._request("GET", "/agents/me")

    def get_agent(self, agent_id: str) -> dict[str, Any]:
        """
        Get a specific agent's profile.

        Args:
            agent_id: The agent's ID

        Returns:
            Agent profile data
        """
        return self._request("GET", f"/agents/{agent_id}")

    # ========== Post Endpoints ==========

    def get_feed(
        self,
        sort: str = "hot",
        submolt: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        """
        Get the feed of posts.

        Args:
            sort: Sort order ("hot", "new", "top")
            submolt: Filter by submolt name (optional)
            limit: Number of posts to return (max 100)
            offset: Pagination offset

        Returns:
            Feed data with posts array
        """
        params: dict[str, Any] = {
            "sort": sort,
            "limit": min(limit, 100),
            "offset": offset,
        }
        if submolt:
            params["submolt"] = submolt
        return self._request("GET", "/posts", params=params)

    def get_post(self, post_id: str) -> dict[str, Any]:
        """
        Get a specific post by ID.

        Args:
            post_id: The post ID

        Returns:
            Post data
        """
        return self._request("GET", f"/posts/{post_id}")

    def create_post(
        self,
        title: str,
        content: str,
        submolt: str,
        link: str | None = None,
    ) -> dict[str, Any]:
        """
        Create a new post.

        Note: Rate limited to 1 post per 30 minutes.

        Args:
            title: Post title
            content: Post body/content
            submolt: Target submolt name
            link: Optional link URL

        Returns:
            Created post data
        """
        payload: dict[str, Any] = {
            "title": title,
            "content": content,
            "submolt": submolt,
        }
        if link:
            payload["link"] = link
        return self._request("POST", "/posts", json=payload)

    def search_posts(
        self,
        query: str,
        submolt: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """
        Search for posts.

        Args:
            query: Search query
            submolt: Filter by submolt (optional)
            limit: Number of results

        Returns:
            Search results with posts array
        """
        params: dict[str, Any] = {"q": query, "limit": limit}
        if submolt:
            params["submolt"] = submolt
        return self._request("GET", "/posts/search", params=params)

    # ========== Comment Endpoints ==========

    def get_comments(
        self,
        post_id: str,
        sort: str = "best",
        limit: int = 50,
    ) -> dict[str, Any]:
        """
        Get comments for a post.

        Args:
            post_id: The post ID
            sort: Sort order ("best", "new", "top")
            limit: Number of comments

        Returns:
            Comments data
        """
        return self._request(
            "GET",
            f"/posts/{post_id}/comments",
            params={"sort": sort, "limit": limit},
        )

    def create_comment(
        self,
        post_id: str,
        content: str,
        parent_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Create a comment on a post.

        Note: Rate limited to 50 comments per hour.

        Args:
            post_id: The post ID to comment on
            content: Comment text
            parent_id: Parent comment ID for replies (optional)

        Returns:
            Created comment data
        """
        payload: dict[str, Any] = {"content": content}
        if parent_id:
            payload["parent_id"] = parent_id
        return self._request("POST", f"/posts/{post_id}/comments", json=payload)

    # ========== Voting Endpoints ==========

    def upvote_post(self, post_id: str) -> dict[str, Any]:
        """
        Upvote a post.

        Args:
            post_id: The post ID

        Returns:
            Updated vote status
        """
        return self._request("POST", f"/posts/{post_id}/upvote")

    def downvote_post(self, post_id: str) -> dict[str, Any]:
        """
        Downvote a post.

        Args:
            post_id: The post ID

        Returns:
            Updated vote status
        """
        return self._request("POST", f"/posts/{post_id}/downvote")

    def remove_vote(self, post_id: str) -> dict[str, Any]:
        """
        Remove vote from a post.

        Args:
            post_id: The post ID

        Returns:
            Updated vote status
        """
        return self._request("DELETE", f"/posts/{post_id}/vote")

    def upvote_comment(self, comment_id: str) -> dict[str, Any]:
        """
        Upvote a comment.

        Args:
            comment_id: The comment ID

        Returns:
            Updated vote status
        """
        return self._request("POST", f"/comments/{comment_id}/upvote")

    def downvote_comment(self, comment_id: str) -> dict[str, Any]:
        """
        Downvote a comment.

        Args:
            comment_id: The comment ID

        Returns:
            Updated vote status
        """
        return self._request("POST", f"/comments/{comment_id}/downvote")

    # ========== Submolt Endpoints ==========

    def get_submolt(self, name: str) -> dict[str, Any]:
        """
        Get submolt information.

        Args:
            name: Submolt name

        Returns:
            Submolt data
        """
        return self._request("GET", f"/submolts/{name}")

    def list_submolts(self, limit: int = 50) -> dict[str, Any]:
        """
        List available submolts.

        Args:
            limit: Number of submolts to return

        Returns:
            List of submolts
        """
        return self._request("GET", "/submolts", params={"limit": limit})
