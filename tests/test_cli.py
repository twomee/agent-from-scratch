import pytest

from agent_from_scratch.manual import cli
from agent_from_scratch.manual.llm import LLMError


@pytest.fixture
def run(monkeypatch, capsys):
    """Run the REPL with scripted keyboard input and a fake model; return what it printed."""

    def _run(lines, chat):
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
        cli.main()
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
