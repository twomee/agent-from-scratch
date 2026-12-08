import pytest

from agent_from_scratch.manual import cli
from agent_from_scratch.manual.llm import LLMError


@pytest.fixture
def run(monkeypatch, capsys):
    """Run the REPL with scripted keyboard input and a fake model; return what it printed."""

    def _run(lines, chat, argv=()):
        keys = iter(lines)

        def fake_input(_prompt):
            try:
                return next(keys)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setenv("OLLAMA_URL", "http://ollama.test")
        monkeypatch.setenv("MODEL", "m")
        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setattr(cli, "chat", chat)
        cli.main(list(argv))
        return capsys.readouterr().out

    return _run


def answer(messages, settings, **options):
    return {
        "message": {"role": "assistant", "content": "hello"},
        "prompt_eval_count": 42,
        "eval_count": 3,
    }


def test_prints_the_reply_and_the_token_counts(run):
    out = run(["hi", "/quit"], answer)

    assert "model> hello" in out
    assert "turn 1: in=42 out=3" in out


def test_reset_and_blank_lines(run):
    out = run(["", "hi", "/reset", "hi"], answer)

    assert "(conversation forgotten, facts kept)" in out
    assert out.count("turn 1:") == 2  # the turn counter starts over after /reset


def test_a_model_error_is_shown_and_the_chat_continues(run):
    def broken(messages, settings, **options):
        raise LLMError("cannot reach http://ollama.test/api/chat")

    out = run(["hi", "/quit"], broken)

    assert "(error: cannot reach" in out


def test_remember_and_list_facts(run):
    out = run(["/facts", "/remember my name is Ido", "/facts", "/quit"], answer)

    assert "(no facts yet)" in out
    assert "(remembered)" in out
    assert "- my name is Ido" in out


def test_dropped_turns_are_announced_never_silent(run):
    long = "x" * 9000  # far over the 3,072-token budget on its own

    out = run(["hi", long, "/quit"], answer)

    assert "left out the 2 oldest messages" in out


# ---------------------------------------------------------------- Part 13: --user, --session
@pytest.fixture
def memory_db(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    monkeypatch.setattr(cli, "MEMORY_DB", path)
    return path


def session_id(out):
    return out.split("--session ")[1].split()[0]


def test_with_a_user_the_session_survives_a_restart(run, memory_db):
    first = run(["My name is Maya.", "/quit"], answer, ["--user", "maya"])
    sid = session_id(first)

    again = run(["/quit"], answer, ["--user", "maya", "--session", sid])

    assert f"session {sid} (2 messages, 0 facts loaded)" in again


def test_facts_reach_a_new_session(run, memory_db):
    run(["/remember Name: Maya", "/quit"], answer, ["--user", "maya"])

    out = run(["/facts", "/quit"], answer, ["--user", "maya"])

    assert "(0 messages, 1 facts loaded)" in out
    assert "- Name: Maya" in out


def test_another_user_cannot_open_my_session(run, memory_db):
    sid = session_id(run(["secret", "/quit"], answer, ["--user", "maya"]))

    with pytest.raises(SystemExit, match="cannot open that session"):
        run(["/quit"], answer, ["--user", "dana", "--session", sid])


def test_forget_deletes_everything_about_the_user(run, memory_db):
    run(["/remember Name: Maya", "hi", "/forget", "/quit"], answer, ["--user", "maya"])

    out = run(["/facts", "/quit"], answer, ["--user", "maya"])

    assert "(0 messages, 0 facts loaded)" in out


def test_a_session_needs_a_user(run):
    with pytest.raises(SystemExit):
        run([], answer, ["--session", "s-1"])
