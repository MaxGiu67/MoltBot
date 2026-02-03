"""Tests for policy engine components."""

from __future__ import annotations

import time

import pytest

from moltbot.policy import (
    DedupEngine,
    RateLimiter,
    AllowlistPolicy,
    PolicyEngine,
)


class TestDedupEngine:
    """Tests for DedupEngine."""

    def test_not_duplicate_initially(self, dedup_engine: DedupEngine):
        """Test that new content is not considered duplicate."""
        assert not dedup_engine.is_duplicate("Test Title", "general")

    def test_duplicate_after_record(self, dedup_engine: DedupEngine):
        """Test that content is duplicate after recording."""
        dedup_engine.record("Test Title", "general")

        assert dedup_engine.is_duplicate("Test Title", "general")

    def test_case_insensitive(self, dedup_engine: DedupEngine):
        """Test that deduplication is case-insensitive."""
        dedup_engine.record("Test Title", "general")

        assert dedup_engine.is_duplicate("test title", "GENERAL")

    def test_different_submolt_not_duplicate(self, dedup_engine: DedupEngine):
        """Test that same title in different submolt is not duplicate."""
        dedup_engine.record("Test Title", "general")

        assert not dedup_engine.is_duplicate("Test Title", "tech")

    def test_check_and_record(self, dedup_engine: DedupEngine):
        """Test check_and_record method."""
        # First call should succeed
        allowed, hash1 = dedup_engine.check_and_record("Test Title", "general")
        assert allowed is True

        # Second call should fail
        allowed, hash2 = dedup_engine.check_and_record("Test Title", "general")
        assert allowed is False
        assert hash1 == hash2

    def test_cache_size(self, dedup_engine: DedupEngine):
        """Test cache size tracking."""
        assert dedup_engine.get_cache_size() == 0

        dedup_engine.record("Title 1", "general")
        dedup_engine.record("Title 2", "general")

        assert dedup_engine.get_cache_size() == 2

    def test_clear(self, dedup_engine: DedupEngine):
        """Test clearing the cache."""
        dedup_engine.record("Test Title", "general")
        assert dedup_engine.get_cache_size() == 1

        dedup_engine.clear()
        assert dedup_engine.get_cache_size() == 0
        assert not dedup_engine.is_duplicate("Test Title", "general")


class TestRateLimiter:
    """Tests for RateLimiter."""

    def test_initial_post_allowed(self, rate_limiter: RateLimiter):
        """Test that initial post is allowed."""
        assert rate_limiter.can_post() is True

    def test_post_consumed(self, rate_limiter: RateLimiter):
        """Test that posting consumes the token."""
        assert rate_limiter.try_post() is True
        assert rate_limiter.can_post() is False

    def test_initial_comment_allowed(self, rate_limiter: RateLimiter):
        """Test that initial comments are allowed."""
        assert rate_limiter.can_comment() is True

    def test_comment_rate_limit(self):
        """Test comment rate limiting with small bucket."""
        # Create limiter with only 2 comments allowed
        limiter = RateLimiter(post_cooldown_minutes=30, comment_limit_per_hour=2)

        assert limiter.try_comment() is True
        assert limiter.try_comment() is True
        assert limiter.can_comment() is False

    def test_time_until_available(self, rate_limiter: RateLimiter):
        """Test time estimation for next available action."""
        rate_limiter.try_post()

        time_until = rate_limiter.time_until_post_allowed()
        # Should be close to 30 minutes (in seconds)
        assert 1700 < time_until < 1900  # Roughly 30 minutes

    def test_get_status(self, rate_limiter: RateLimiter):
        """Test status reporting."""
        status = rate_limiter.get_status()

        assert "post" in status
        assert "comment" in status
        assert "can_post" in status["post"]
        assert "can_comment" in status["comment"]


class TestAllowlistPolicy:
    """Tests for AllowlistPolicy."""

    def test_allowed_submolt(self, allowlist: AllowlistPolicy):
        """Test that allowed submolts pass."""
        assert allowlist.is_allowed("general") is True
        assert allowlist.is_allowed("tech") is True

    def test_disallowed_submolt(self, allowlist: AllowlistPolicy):
        """Test that non-allowed submolts fail."""
        assert allowlist.is_allowed("random") is False

    def test_case_insensitive(self, allowlist: AllowlistPolicy):
        """Test case insensitivity."""
        assert allowlist.is_allowed("GENERAL") is True
        assert allowlist.is_allowed("Tech") is True

    def test_empty_allowlist_allows_all(self):
        """Test that empty allowlist allows all submolts."""
        policy = AllowlistPolicy(allowed_submolts=None)

        assert policy.is_allowed("anything") is True
        assert policy.is_allowed("random") is True

    def test_add_submolt(self, allowlist: AllowlistPolicy):
        """Test adding to allowlist."""
        assert allowlist.is_allowed("newsubmolt") is False

        allowlist.add("newsubmolt")

        assert allowlist.is_allowed("newsubmolt") is True

    def test_remove_submolt(self, allowlist: AllowlistPolicy):
        """Test removing from allowlist."""
        assert allowlist.is_allowed("general") is True

        allowlist.remove("general")

        assert allowlist.is_allowed("general") is False

    def test_get_allowed(self, allowlist: AllowlistPolicy):
        """Test getting list of allowed submolts."""
        allowed = allowlist.get_allowed()

        assert "general" in allowed
        assert "tech" in allowed
        assert len(allowed) == 2


class TestPolicyEngine:
    """Tests for integrated PolicyEngine."""

    def test_check_post_success(self, policy_engine: PolicyEngine):
        """Test successful post check."""
        allowed, reason = policy_engine.check_post("New Title", "general")

        assert allowed is True
        assert reason == "OK"

    def test_check_post_submolt_not_allowed(self, policy_engine: PolicyEngine):
        """Test post blocked by allowlist."""
        allowed, reason = policy_engine.check_post("Title", "notallowed")

        assert allowed is False
        assert "allowlist" in reason.lower()

    def test_check_post_rate_limited(self, policy_engine: PolicyEngine):
        """Test post blocked by rate limit."""
        # Consume the post token
        policy_engine.rate_limiter.try_post()

        allowed, reason = policy_engine.check_post("Title", "general")

        assert allowed is False
        assert "rate limit" in reason.lower()

    def test_check_post_duplicate(self, policy_engine: PolicyEngine):
        """Test post blocked by deduplication."""
        policy_engine.dedup.record("Same Title", "general")

        allowed, reason = policy_engine.check_post("Same Title", "general")

        assert allowed is False
        assert "duplicate" in reason.lower()

    def test_record_post(self, policy_engine: PolicyEngine):
        """Test recording a post."""
        result = policy_engine.record_post("Title", "general")

        assert result is True
        # Should now be a duplicate
        assert policy_engine.dedup.is_duplicate("Title", "general")
        # Should have consumed rate limit token
        assert policy_engine.rate_limiter.can_post() is False

    def test_check_comment_success(self, policy_engine: PolicyEngine):
        """Test successful comment check."""
        allowed, reason = policy_engine.check_comment()

        assert allowed is True

    def test_check_comment_with_submolt(self, policy_engine: PolicyEngine):
        """Test comment check with submolt validation."""
        allowed, reason = policy_engine.check_comment(submolt="general")
        assert allowed is True

        allowed, reason = policy_engine.check_comment(submolt="notallowed")
        assert allowed is False
        assert "allowlist" in reason.lower()

    def test_get_status(self, policy_engine: PolicyEngine):
        """Test status reporting."""
        status = policy_engine.get_status()

        assert "rate_limits" in status
        assert "allowed_submolts" in status
        assert "dedup_cache_size" in status
