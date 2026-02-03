"""Policy engine for anti-spam guardrails: deduplication, rate limiting, allowlist."""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class DedupEntry:
    """Entry in the deduplication cache."""

    content_hash: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


class DedupEngine:
    """
    Deduplication engine to prevent duplicate posts.

    Hashes title+submolt and rejects duplicates within a configurable window.
    """

    def __init__(self, window_hours: float = 24.0):
        """
        Initialize the deduplication engine.

        Args:
            window_hours: Time window in hours to consider duplicates
        """
        self.window_seconds = window_hours * 3600
        self._cache: dict[str, DedupEntry] = {}

    def _hash_content(self, title: str, submolt: str) -> str:
        """Create a hash of the content for deduplication."""
        content = f"{title.lower().strip()}|{submolt.lower().strip()}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _cleanup_expired(self) -> None:
        """Remove expired entries from the cache."""
        now = time.time()
        expired = [
            h for h, entry in self._cache.items()
            if now - entry.timestamp > self.window_seconds
        ]
        for h in expired:
            del self._cache[h]

    def is_duplicate(self, title: str, submolt: str) -> bool:
        """
        Check if content is a duplicate.

        Args:
            title: Post title
            submolt: Target submolt

        Returns:
            True if this is a duplicate within the window
        """
        self._cleanup_expired()
        content_hash = self._hash_content(title, submolt)
        return content_hash in self._cache

    def record(self, title: str, submolt: str, metadata: dict[str, Any] | None = None) -> str:
        """
        Record content in the deduplication cache.

        Args:
            title: Post title
            submolt: Target submolt
            metadata: Optional metadata to store with the entry

        Returns:
            The content hash
        """
        content_hash = self._hash_content(title, submolt)
        self._cache[content_hash] = DedupEntry(
            content_hash=content_hash,
            timestamp=time.time(),
            metadata=metadata or {},
        )
        return content_hash

    def check_and_record(
        self, title: str, submolt: str, metadata: dict[str, Any] | None = None
    ) -> tuple[bool, str]:
        """
        Check if content is a duplicate and record it if not.

        Args:
            title: Post title
            submolt: Target submolt
            metadata: Optional metadata

        Returns:
            Tuple of (is_allowed, content_hash)
            is_allowed is True if content is not a duplicate
        """
        if self.is_duplicate(title, submolt):
            return False, self._hash_content(title, submolt)
        content_hash = self.record(title, submolt, metadata)
        return True, content_hash

    def clear(self) -> None:
        """Clear all entries from the cache."""
        self._cache.clear()

    def get_cache_size(self) -> int:
        """Get the number of entries in the cache."""
        self._cleanup_expired()
        return len(self._cache)


@dataclass
class RateLimitBucket:
    """A token bucket for rate limiting."""

    max_tokens: int
    refill_seconds: float
    tokens: float = field(default=0.0)
    last_refill: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.tokens == 0.0:
            self.tokens = float(self.max_tokens)

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_refill
        tokens_to_add = elapsed / self.refill_seconds
        self.tokens = min(self.max_tokens, self.tokens + tokens_to_add)
        self.last_refill = now

    def can_consume(self, tokens: int = 1) -> bool:
        """Check if tokens can be consumed without actually consuming."""
        self._refill()
        return self.tokens >= tokens

    def try_consume(self, tokens: int = 1) -> bool:
        """Try to consume tokens. Returns True if successful."""
        self._refill()
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    def time_until_available(self, tokens: int = 1) -> float:
        """Get seconds until the requested tokens will be available."""
        self._refill()
        if self.tokens >= tokens:
            return 0.0
        needed = tokens - self.tokens
        return needed * self.refill_seconds


class RateLimiter:
    """
    Rate limiter enforcing Moltbook's rate limits.

    - Posts: 1 per 30 minutes
    - Comments: 50 per hour
    - General API: 100 per minute (handled by client)
    """

    def __init__(
        self,
        post_cooldown_minutes: float = 30.0,
        comment_limit_per_hour: int = 50,
    ):
        """
        Initialize the rate limiter.

        Args:
            post_cooldown_minutes: Minutes between posts
            comment_limit_per_hour: Max comments per hour
        """
        # Post bucket: 1 token, refills every post_cooldown_minutes
        self._post_bucket = RateLimitBucket(
            max_tokens=1,
            refill_seconds=post_cooldown_minutes * 60,
        )

        # Comment bucket: comment_limit_per_hour tokens, refills hourly
        self._comment_bucket = RateLimitBucket(
            max_tokens=comment_limit_per_hour,
            refill_seconds=3600 / comment_limit_per_hour,  # Smooth refill
        )

    def can_post(self) -> bool:
        """Check if posting is allowed."""
        return self._post_bucket.can_consume()

    def try_post(self) -> bool:
        """Try to consume a post token. Returns True if allowed."""
        return self._post_bucket.try_consume()

    def time_until_post_allowed(self) -> float:
        """Get seconds until posting is allowed."""
        return self._post_bucket.time_until_available()

    def can_comment(self) -> bool:
        """Check if commenting is allowed."""
        return self._comment_bucket.can_consume()

    def try_comment(self) -> bool:
        """Try to consume a comment token. Returns True if allowed."""
        return self._comment_bucket.try_consume()

    def time_until_comment_allowed(self) -> float:
        """Get seconds until commenting is allowed."""
        return self._comment_bucket.time_until_available()

    def get_status(self) -> dict[str, Any]:
        """Get current rate limit status."""
        return {
            "post": {
                "can_post": self.can_post(),
                "seconds_until_available": self.time_until_post_allowed(),
            },
            "comment": {
                "can_comment": self.can_comment(),
                "seconds_until_available": self.time_until_comment_allowed(),
            },
        }


class AllowlistPolicy:
    """
    Allowlist policy to restrict which submolts the bot can interact with.

    Helps prevent accidental spam in inappropriate communities.
    """

    def __init__(self, allowed_submolts: list[str] | None = None):
        """
        Initialize the allowlist.

        Args:
            allowed_submolts: List of allowed submolt names (case-insensitive)
        """
        self._allowed: set[str] = set()
        if allowed_submolts:
            for s in allowed_submolts:
                self._allowed.add(s.lower().strip())

    def is_allowed(self, submolt: str) -> bool:
        """
        Check if a submolt is in the allowlist.

        Args:
            submolt: Submolt name to check

        Returns:
            True if allowed (or if allowlist is empty = all allowed)
        """
        if not self._allowed:
            return True  # Empty allowlist = all allowed
        return submolt.lower().strip() in self._allowed

    def add(self, submolt: str) -> None:
        """Add a submolt to the allowlist."""
        self._allowed.add(submolt.lower().strip())

    def remove(self, submolt: str) -> None:
        """Remove a submolt from the allowlist."""
        self._allowed.discard(submolt.lower().strip())

    def get_allowed(self) -> list[str]:
        """Get the list of allowed submolts."""
        return sorted(self._allowed)

    def clear(self) -> None:
        """Clear the allowlist (allows all submolts)."""
        self._allowed.clear()


class PolicyEngine:
    """
    Combined policy engine with all guardrails.

    Integrates deduplication, rate limiting, and allowlist checking.
    """

    def __init__(
        self,
        allowed_submolts: list[str] | None = None,
        post_cooldown_minutes: float = 30.0,
        comment_limit_per_hour: int = 50,
        dedup_window_hours: float = 24.0,
    ):
        """
        Initialize the policy engine.

        Args:
            allowed_submolts: List of allowed submolt names
            post_cooldown_minutes: Minutes between posts
            comment_limit_per_hour: Max comments per hour
            dedup_window_hours: Hours to consider duplicates
        """
        self.allowlist = AllowlistPolicy(allowed_submolts)
        self.rate_limiter = RateLimiter(post_cooldown_minutes, comment_limit_per_hour)
        self.dedup = DedupEngine(dedup_window_hours)

    def check_post(self, title: str, submolt: str) -> tuple[bool, str]:
        """
        Check if a post is allowed by all policies.

        Args:
            title: Post title
            submolt: Target submolt

        Returns:
            Tuple of (is_allowed, reason_if_denied)
        """
        # Check allowlist
        if not self.allowlist.is_allowed(submolt):
            return False, f"Submolt '{submolt}' is not in the allowlist"

        # Check rate limit
        if not self.rate_limiter.can_post():
            wait_time = self.rate_limiter.time_until_post_allowed()
            return False, f"Post rate limit exceeded. Wait {wait_time:.0f} seconds"

        # Check deduplication
        if self.dedup.is_duplicate(title, submolt):
            return False, f"Duplicate post detected (title+submolt within window)"

        return True, "OK"

    def record_post(self, title: str, submolt: str) -> bool:
        """
        Record a post after it's been made.

        Args:
            title: Post title
            submolt: Target submolt

        Returns:
            True if recorded successfully
        """
        self.rate_limiter.try_post()
        self.dedup.record(title, submolt)
        return True

    def check_comment(self, submolt: str | None = None) -> tuple[bool, str]:
        """
        Check if commenting is allowed.

        Args:
            submolt: Target submolt (optional for allowlist check)

        Returns:
            Tuple of (is_allowed, reason_if_denied)
        """
        # Check allowlist if submolt provided
        if submolt and not self.allowlist.is_allowed(submolt):
            return False, f"Submolt '{submolt}' is not in the allowlist"

        # Check rate limit
        if not self.rate_limiter.can_comment():
            wait_time = self.rate_limiter.time_until_comment_allowed()
            return False, f"Comment rate limit exceeded. Wait {wait_time:.0f} seconds"

        return True, "OK"

    def record_comment(self) -> bool:
        """Record a comment after it's been made."""
        return self.rate_limiter.try_comment()

    def get_status(self) -> dict[str, Any]:
        """Get full policy status."""
        return {
            "rate_limits": self.rate_limiter.get_status(),
            "allowed_submolts": self.allowlist.get_allowed(),
            "dedup_cache_size": self.dedup.get_cache_size(),
        }
