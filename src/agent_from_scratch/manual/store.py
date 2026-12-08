"""Part 12: memory that survives a restart.

Part 2 kept the messages and facts in Python lists, so they died with the process. A store
keeps them outside: load on start, append on every turn.

Two levels, two keys:
- short-term: a session's messages, keyed by session_id (and owned by one user);
- long-term: the user's facts, keyed by user_id, shared by all their sessions.

Every read filters by user_id: knowing a session id is not proof you own it (an IDOR). In
production user_id comes from the verified token, never from the conversation.
"""

import json
import sqlite3
from pathlib import Path
from typing import Protocol


class SessionOwnershipError(PermissionError):
    """The session exists, but belongs to another user. Says nothing about its contents."""


class Store(Protocol):
    def open_session(self, user_id: str, session_id: str) -> list[dict]:
        """The session's messages in order; creates it for this user if it's new."""
        ...

    def append(self, user_id: str, session_id: str, message: dict) -> None: ...

    def clear_session(self, user_id: str, session_id: str) -> None: ...

    def facts(self, user_id: str) -> list[str]: ...

    def remember(self, user_id: str, fact: str) -> None: ...

    def forget(self, user_id: str) -> None:
        """Delete everything about the user: facts, sessions, messages. Real deletes."""
        ...


class InMemoryStore:
    """Part 2's behavior: nothing survives the process. The default, so tests need no file."""

    def __init__(self):
        self._owner: dict[str, str] = {}
        self._messages: dict[str, list[dict]] = {}
        self._facts: dict[str, list[str]] = {}

    def open_session(self, user_id: str, session_id: str) -> list[dict]:
        owner = self._owner.setdefault(session_id, user_id)
        if owner != user_id:
            raise SessionOwnershipError(f"session {session_id!r} is not yours")
        return list(self._messages.setdefault(session_id, []))

    def append(self, user_id: str, session_id: str, message: dict) -> None:
        self.open_session(user_id, session_id)
        self._messages[session_id].append(dict(message))

    def clear_session(self, user_id: str, session_id: str) -> None:
        self.open_session(user_id, session_id)
        self._messages[session_id] = []

    def facts(self, user_id: str) -> list[str]:
        return list(self._facts.get(user_id, []))

    def remember(self, user_id: str, fact: str) -> None:
        facts = self._facts.setdefault(user_id, [])
        if fact not in facts:
            facts.append(fact)

    def forget(self, user_id: str) -> None:
        self._facts.pop(user_id, None)
        for session_id in [s for s, owner in self._owner.items() if owner == user_id]:
            del self._owner[session_id]
            self._messages.pop(session_id, None)


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    message    TEXT NOT NULL,          -- the whole message as JSON (role, content, tool_calls...)
    PRIMARY KEY (session_id, seq)
);
CREATE TABLE IF NOT EXISTS facts (
    user_id TEXT NOT NULL,
    fact    TEXT NOT NULL,
    PRIMARY KEY (user_id, fact)
);
"""


class SqliteStore:
    """One file on one machine: enough for one process. Production uses a shared store
    (GUIDE Part 12, "In production"), with the same methods and the same user filter."""

    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA foreign_keys = ON")  # off by default in SQLite: CASCADE needs it
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def open_session(self, user_id: str, session_id: str) -> list[dict]:
        with self._db:  # one transaction: commit on success, roll back on error
            row = self._db.execute(
                "SELECT user_id FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO sessions (session_id, user_id) VALUES (?, ?)",
                    (session_id, user_id),
                )
            elif row[0] != user_id:
                raise SessionOwnershipError(f"session {session_id!r} is not yours")
        rows = self._db.execute(
            # The join is the ownership check: no row unless THIS user owns the session.
            "SELECT m.message FROM messages m JOIN sessions s ON s.session_id = m.session_id "
            "WHERE m.session_id = ? AND s.user_id = ? ORDER BY m.seq",
            (session_id, user_id),
        ).fetchall()
        return [json.loads(message) for (message,) in rows]

    def append(self, user_id: str, session_id: str, message: dict) -> None:
        self._check_owner(user_id, session_id)
        with self._db:
            self._db.execute(
                "INSERT INTO messages (session_id, seq, message) VALUES "
                "(?, (SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?), ?)",
                (session_id, session_id, json.dumps(message, ensure_ascii=False)),
            )

    def clear_session(self, user_id: str, session_id: str) -> None:
        self._check_owner(user_id, session_id)
        with self._db:
            self._db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    def facts(self, user_id: str) -> list[str]:
        rows = self._db.execute(
            "SELECT fact FROM facts WHERE user_id = ? ORDER BY rowid", (user_id,)
        ).fetchall()
        return [fact for (fact,) in rows]

    def remember(self, user_id: str, fact: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO facts (user_id, fact) VALUES (?, ?)", (user_id, fact)
            )

    def forget(self, user_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
            # ON DELETE CASCADE removes each session's messages with it.
            self._db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def _check_owner(self, user_id: str, session_id: str) -> None:
        row = self._db.execute(
            "SELECT user_id FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None or row[0] != user_id:
            raise SessionOwnershipError(f"session {session_id!r} is not yours")
