"""Conversation memory with multiple strategies and optional persistence."""

from __future__ import annotations
import json
import sqlite3
from collections import deque
from typing import Optional


class MemoryStore:
    """Manages conversation history with configurable strategies.

    Args:
        strategy: Memory strategy ('sliding_window', 'fifo', 'full')
        max_messages: Maximum messages to retain (for sliding_window/fifo)
        persist_path: Optional SQLite path for persistence
    """

    def __init__(
        self,
        strategy: str = "sliding_window",
        max_messages: int = 50,
        persist_path: str | None = None,
    ):
        self.strategy = strategy
        self.max_messages = max_messages
        self._messages: list[dict] = []
        self._db_path = persist_path
        self._db: sqlite3.Connection | None = None

        if persist_path:
            self._db = sqlite3.connect(persist_path)
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL DEFAULT (strftime('%s','now'))
                )
            """)
            self._db.commit()
            self._load_from_db()

    def add(self, role: str, content: str):
        """Add a message to memory."""
        msg = {"role": role, "content": content}
        self._messages.append(msg)

        if self.strategy == "sliding_window" and len(self._messages) > self.max_messages:
            self._messages = self._messages[-self.max_messages:]
        elif self.strategy == "fifo" and len(self._messages) > self.max_messages:
            self._messages = self._messages[1:]

        if self._db:
            self._db.execute("INSERT INTO messages (role, content) VALUES (?, ?)", (role, content))
            self._db.commit()

    def get_messages(self) -> list[dict]:
        """Get all messages in current memory."""
        return list(self._messages)

    def get_last_n(self, n: int) -> list[dict]:
        """Get last N messages."""
        return self._messages[-n:]

    def clear(self):
        """Clear all messages."""
        self._messages.clear()
        if self._db:
            self._db.execute("DELETE FROM messages")
            self._db.commit()

    def summary(self) -> str:
        """Generate a summary of the conversation."""
        if not self._messages:
            return "No messages in memory."
        turns = len([m for m in self._messages if m["role"] == "user"])
        return f"Conversation with {turns} user turns, {len(self._messages)} total messages."

    def _load_from_db(self):
        """Load messages from SQLite on init."""
        if not self._db:
            return
        cursor = self._db.execute("SELECT role, content FROM messages ORDER BY id")
        self._messages = [{"role": r, "content": c} for r, c in cursor.fetchall()]
        if self.strategy == "sliding_window" and len(self._messages) > self.max_messages:
            self._messages = self._messages[-self.max_messages:]
