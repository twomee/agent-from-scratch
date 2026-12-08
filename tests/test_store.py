"""Part 12: the store contract. Every test runs on BOTH stores, so they're interchangeable."""

import sqlite3

import pytest

from agent_from_scratch.manual.store import InMemoryStore, SessionOwnershipError, SqliteStore

MAYA, DANA = "u-maya", "u-dana"
HI = {"role": "user", "content": "My name is Maya."}
REPLY = {"role": "assistant", "content": "Nice to meet you, Maya!"}


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryStore()
        return
    s = SqliteStore(tmp_path / "memory.db")
    yield s
    s.close()


def test_a_new_session_is_empty_then_keeps_messages_in_order(store):
    assert store.open_session(MAYA, "s-1") == []
    store.append(MAYA, "s-1", HI)
    store.append(MAYA, "s-1", REPLY)

    assert store.open_session(MAYA, "s-1") == [HI, REPLY]


def test_facts_belong_to_the_user_and_are_shared_by_all_their_sessions(store):
    store.remember(MAYA, "Name: Maya")
    store.remember(MAYA, "Name: Maya")  # no duplicates

    assert store.facts(MAYA) == ["Name: Maya"]
    assert store.facts(DANA) == []


def test_another_user_cannot_open_read_or_write_my_session(store):
    store.open_session(MAYA, "s-1")
    store.append(MAYA, "s-1", HI)

    with pytest.raises(SessionOwnershipError):
        store.open_session(DANA, "s-1")  # even knowing the id
    with pytest.raises(SessionOwnershipError):
        store.append(DANA, "s-1", HI)
    with pytest.raises(SessionOwnershipError):
        store.clear_session(DANA, "s-1")
    assert store.open_session(MAYA, "s-1") == [HI]


def test_the_ownership_error_says_nothing_about_the_contents(store):
    store.open_session(MAYA, "s-1")
    store.append(MAYA, "s-1", HI)

    with pytest.raises(SessionOwnershipError) as error:
        store.open_session(DANA, "s-1")
    assert "Maya" not in str(error.value)


def test_clear_session_empties_it_and_keeps_the_facts(store):
    store.open_session(MAYA, "s-1")
    store.append(MAYA, "s-1", HI)
    store.remember(MAYA, "Name: Maya")

    store.clear_session(MAYA, "s-1")

    assert store.open_session(MAYA, "s-1") == []
    assert store.facts(MAYA) == ["Name: Maya"]


def test_forget_removes_the_user_and_only_the_user(store):
    for user, session in [(MAYA, "s-1"), (DANA, "s-2")]:
        store.open_session(user, session)
        store.append(user, session, HI)
        store.remember(user, "a fact")

    store.forget(MAYA)

    assert store.facts(MAYA) == []
    assert store.open_session(MAYA, "s-1") == []  # a new, empty session now
    assert store.open_session(DANA, "s-2") == [HI]
    assert store.facts(DANA) == ["a fact"]


# ---------------------------------------------------------------- SQLite only
def test_a_new_process_resumes_the_session(tmp_path):
    first = SqliteStore(tmp_path / "memory.db")
    first.open_session(MAYA, "s-1")
    first.append(MAYA, "s-1", HI)
    first.remember(MAYA, "Name: Maya")
    first.close()  # the program quits

    second = SqliteStore(tmp_path / "memory.db")  # and starts again

    assert second.open_session(MAYA, "s-1") == [HI]
    assert second.facts(MAYA) == ["Name: Maya"]
    second.close()


def test_forget_leaves_no_rows_behind(tmp_path):
    path = tmp_path / "memory.db"
    store = SqliteStore(path)
    store.open_session(MAYA, "s-1")
    store.append(MAYA, "s-1", HI)
    store.remember(MAYA, "Name: Maya")

    store.forget(MAYA)
    store.close()

    db = sqlite3.connect(path)
    counts = {
        "sessions": db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
        "messages": db.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
        "facts": db.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
    }
    db.close()
    assert counts == {"sessions": 0, "messages": 0, "facts": 0}


def test_messages_with_tool_calls_round_trip(tmp_path):
    store = SqliteStore(tmp_path / "memory.db")
    call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculate"}}]}
    store.open_session(MAYA, "s-1")
    store.append(MAYA, "s-1", call)

    assert store.open_session(MAYA, "s-1") == [call]
    store.close()
