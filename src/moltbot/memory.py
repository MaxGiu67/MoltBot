"""State persistence for MoltBot using JSON or SQLite backends."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StateBackend(ABC):
    """Abstract base class for state persistence backends."""

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """Get a value by key."""
        pass

    @abstractmethod
    def set(self, key: str, value: Any) -> None:
        """Set a value by key."""
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete a key."""
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if a key exists."""
        pass

    @abstractmethod
    def keys(self, pattern: str | None = None) -> list[str]:
        """List all keys, optionally filtered by pattern."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all state."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the backend."""
        pass


class JSONStateBackend(StateBackend):
    """JSON file-based state persistence."""

    def __init__(self, file_path: str | Path):
        """
        Initialize JSON backend.

        Args:
            file_path: Path to the JSON state file
        """
        self.file_path = Path(file_path).expanduser()
        self._data: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        """Load state from file."""
        if self.file_path.exists():
            try:
                with open(self.file_path) as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"Failed to load state from {self.file_path}: {e}")
                self._data = {}
        else:
            # Create parent directories if needed
            self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def _save(self) -> None:
        """Save state to file."""
        try:
            with open(self.file_path, "w") as f:
                json.dump(self._data, f, indent=2, default=str)
        except OSError as e:
            logger.error(f"Failed to save state to {self.file_path}: {e}")

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._save()

    def delete(self, key: str) -> None:
        if key in self._data:
            del self._data[key]
            self._save()

    def exists(self, key: str) -> bool:
        return key in self._data

    def keys(self, pattern: str | None = None) -> list[str]:
        if pattern is None:
            return list(self._data.keys())
        return [k for k in self._data.keys() if pattern in k]

    def clear(self) -> None:
        self._data.clear()
        self._save()

    def close(self) -> None:
        self._save()


class SQLiteStateBackend(StateBackend):
    """SQLite-based state persistence."""

    def __init__(self, db_path: str | Path):
        """
        Initialize SQLite backend.

        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
        """)
        self._conn.commit()

    def get(self, key: str, default: Any = None) -> Any:
        cursor = self._conn.execute(
            "SELECT value FROM state WHERE key = ?", (key,)
        )
        row = cursor.fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return row[0]

    def set(self, key: str, value: Any) -> None:
        value_json = json.dumps(value, default=str)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO state (key, value, updated_at)
            VALUES (?, ?, ?)
            """,
            (key, value_json, time.time()),
        )
        self._conn.commit()

    def delete(self, key: str) -> None:
        self._conn.execute("DELETE FROM state WHERE key = ?", (key,))
        self._conn.commit()

    def exists(self, key: str) -> bool:
        cursor = self._conn.execute(
            "SELECT 1 FROM state WHERE key = ?", (key,)
        )
        return cursor.fetchone() is not None

    def keys(self, pattern: str | None = None) -> list[str]:
        if pattern is None:
            cursor = self._conn.execute("SELECT key FROM state")
        else:
            cursor = self._conn.execute(
                "SELECT key FROM state WHERE key LIKE ?", (f"%{pattern}%",)
            )
        return [row[0] for row in cursor.fetchall()]

    def clear(self) -> None:
        self._conn.execute("DELETE FROM state")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class Memory:
    """
    High-level memory interface for MoltBot state management.

    Provides structured access to:
    - Post history and deduplication data
    - Rate limit state
    - Conversation history
    - Audit logs
    """

    def __init__(self, backend: StateBackend):
        """
        Initialize memory with a state backend.

        Args:
            backend: State persistence backend
        """
        self._backend = backend

    @classmethod
    def from_config(
        cls,
        backend_type: str = "json",
        file_path: str = "~/.moltbot/state.json",
    ) -> Memory:
        """
        Create Memory instance from configuration.

        Args:
            backend_type: "json" or "sqlite"
            file_path: Path to state file

        Returns:
            Memory instance
        """
        path = Path(file_path).expanduser()

        if backend_type == "sqlite":
            # Change extension for SQLite
            if path.suffix == ".json":
                path = path.with_suffix(".db")
            backend: StateBackend = SQLiteStateBackend(path)
        else:
            backend = JSONStateBackend(path)

        return cls(backend)

    def close(self) -> None:
        """Close the memory backend."""
        self._backend.close()

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ========== Post History ==========

    def record_post(
        self,
        post_id: str,
        title: str,
        submolt: str,
        content: str,
        timestamp: float | None = None,
    ) -> None:
        """Record a post in history."""
        posts = self._backend.get("posts", [])
        posts.append({
            "id": post_id,
            "title": title,
            "submolt": submolt,
            "content": content,
            "timestamp": timestamp or time.time(),
        })
        # Keep last 1000 posts
        self._backend.set("posts", posts[-1000:])

    def get_post_history(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent post history."""
        posts = self._backend.get("posts", [])
        return posts[-limit:]

    def get_last_post_time(self) -> float | None:
        """Get timestamp of last post."""
        posts = self._backend.get("posts", [])
        if posts:
            return posts[-1].get("timestamp")
        return None

    # ========== Comment History ==========

    def record_comment(
        self,
        comment_id: str,
        post_id: str,
        content: str,
        timestamp: float | None = None,
    ) -> None:
        """Record a comment in history."""
        comments = self._backend.get("comments", [])
        comments.append({
            "id": comment_id,
            "post_id": post_id,
            "content": content,
            "timestamp": timestamp or time.time(),
        })
        # Keep last 5000 comments
        self._backend.set("comments", comments[-5000:])

    def get_comment_history(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent comment history."""
        comments = self._backend.get("comments", [])
        return comments[-limit:]

    def get_comments_in_window(self, window_seconds: float = 3600) -> int:
        """Count comments made within a time window."""
        comments = self._backend.get("comments", [])
        cutoff = time.time() - window_seconds
        return sum(1 for c in comments if c.get("timestamp", 0) > cutoff)

    # ========== Dedup Cache ==========

    def get_dedup_cache(self) -> dict[str, float]:
        """Get deduplication cache (hash -> timestamp)."""
        return self._backend.get("dedup_cache", {})

    def set_dedup_cache(self, cache: dict[str, float]) -> None:
        """Set deduplication cache."""
        self._backend.set("dedup_cache", cache)

    # ========== Audit Log ==========

    def log_action(
        self,
        action: str,
        details: dict[str, Any] | None = None,
        success: bool = True,
    ) -> None:
        """Log an action to the audit log."""
        audit_log = self._backend.get("audit_log", [])
        audit_log.append({
            "action": action,
            "details": details or {},
            "success": success,
            "timestamp": time.time(),
        })
        # Keep last 10000 entries
        self._backend.set("audit_log", audit_log[-10000:])

    def get_audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent audit log entries."""
        audit_log = self._backend.get("audit_log", [])
        return audit_log[-limit:]

    # ========== Generic Key-Value ==========

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value by key."""
        return self._backend.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a value by key."""
        self._backend.set(key, value)
