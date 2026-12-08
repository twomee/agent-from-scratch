import pytest

from agent_from_scratch.manual.conversation import Conversation, estimate_tokens
from agent_from_scratch.manual.store import SessionOwnershipError, SqliteStore


class FakeModel:
    """Records every messages list it receives (as sent), answers 'reply N'."""

    def __init__(self):
        self.received = []

    def __call__(self, messages):
        self.received.append([dict(m) for m in messages])
        n = len(self.received)
        return {
            "message": {"role": "assistant", "content": f"reply {n}"},
            "prompt_eval_count": 100 * n,
            "eval_count": 10,
            "prompt_eval_cached_count": 0 if n == 1 else 90,
        }

    def contents(self, call=-1):
        return [m["content"] for m in self.received[call]]


# ---------------------------------------------------------------- short-term: the history
def test_each_turn_sends_the_whole_history():
    model = FakeModel()
    conversation = Conversation(model, system_prompt="be brief")

    conversation.send("hi")
    conversation.send("my name is Dana")
    conversation.send("what is my name?")

    # Turn 3 carries everything: system, 3 user messages, and the 2 earlier replies.
    assert model.contents() == [
        "be brief",
        "hi",
        "reply 1",
        "my name is Dana",
        "reply 2",
        "what is my name?",
    ]


def test_the_reply_is_kept_in_memory():
    conversation = Conversation(FakeModel())

    assert conversation.send("hi") == "reply 1"
    assert conversation.history[-1] == {"role": "assistant", "content": "reply 1"}


def test_usage_is_recorded_per_turn():
    conversation = Conversation(FakeModel())
    conversation.send("a")
    conversation.send("b")

    assert [(u.turn, u.input_tokens, u.cached_tokens) for u in conversation.usage] == [
        (1, 100, 0),
        (2, 200, 90),
    ]
    assert conversation.total_input_tokens == 300


def test_reset_forgets_the_history_but_keeps_the_system_prompt():
    model = FakeModel()
    conversation = Conversation(model, system_prompt="be brief")
    conversation.send("my name is Dana")

    conversation.reset()
    conversation.send("what is my name?")

    assert model.contents() == ["be brief", "what is my name?"]
    assert len(conversation.usage) == 1


def test_no_system_prompt_means_no_system_message():
    model = FakeModel()
    Conversation(model).send("hi")

    assert model.received[0] == [{"role": "user", "content": "hi"}]


# ---------------------------------------------------------------- the budget (option B)
LONG = "x" * 1000  # about 400 tokens by our estimate


def test_old_turns_are_dropped_on_purpose_to_fit_the_budget():
    model = FakeModel()
    conversation = Conversation(model, system_prompt="be brief", budget_tokens=1000)

    conversation.send("my name is Ido")
    for _ in range(3):
        conversation.send(LONG)

    sent = model.received[-1]
    assert sent[0] == {"role": "system", "content": "be brief"}  # never dropped
    assert "my name is Ido" not in [m["content"] for m in sent]  # dropped, by us
    assert estimate_tokens(sent) <= 1000
    assert conversation.usage[-1].dropped_messages > 0
    assert len(conversation.history) == 8  # dropped from the request, not from our history


def test_the_window_never_starts_with_a_reply_whose_question_was_dropped():
    model = FakeModel()
    conversation = Conversation(model, budget_tokens=500)

    conversation.send(LONG)
    conversation.send("short question")

    assert model.received[-1][0]["role"] == "user"


def test_the_latest_message_is_sent_even_if_it_alone_is_over_budget():
    model = FakeModel()
    conversation = Conversation(model, budget_tokens=10)

    conversation.send(LONG)

    assert model.contents() == [LONG]


def test_without_a_budget_nothing_is_dropped():
    conversation = Conversation(FakeModel())
    for _ in range(5):
        conversation.send(LONG)

    assert conversation.usage[-1].dropped_messages == 0


# ---------------------------------------------------------------- long-term: facts (option D)
def test_remembered_facts_survive_dropped_turns():
    model = FakeModel()
    conversation = Conversation(model, system_prompt="be brief", budget_tokens=1000)
    conversation.remember("The user's name is Ido")

    for _ in range(4):
        conversation.send(LONG)
    conversation.send("what is my name?")

    assert "Facts the user asked you to remember:\n- The user's name is Ido" in model.contents()


def test_facts_survive_reset_and_are_not_duplicated():
    model = FakeModel()
    conversation = Conversation(model)
    conversation.remember("likes tea")
    conversation.remember(" likes tea ")
    conversation.remember("   ")

    conversation.reset()
    conversation.send("hi")

    assert conversation.facts == ["likes tea"]
    assert model.contents()[0] == "Facts the user asked you to remember:\n- likes tea"


# ---------------------------------------------------------------- Part 12: a store on disk
def test_a_restart_resumes_the_session_and_the_model_sees_it(tmp_path):
    first = SqliteStore(tmp_path / "memory.db")
    chat = Conversation(FakeModel(), store=first, user_id="u-maya", session_id="s-1")
    chat.send("My name is Maya.")
    first.close()  # quit

    model = FakeModel()
    again = Conversation(
        model, store=SqliteStore(tmp_path / "memory.db"), user_id="u-maya", session_id="s-1"
    )
    again.send("What's my name?")

    assert model.contents() == ["My name is Maya.", "reply 1", "What's my name?"]


def test_a_new_session_starts_empty_but_knows_the_users_facts(tmp_path):
    store = SqliteStore(tmp_path / "memory.db")
    Conversation(FakeModel(), store=store, user_id="u-maya").remember("Name: Maya")

    fresh = Conversation(FakeModel(), store=store, user_id="u-maya")

    assert fresh.history == []
    assert fresh.facts == ["Name: Maya"]


def test_another_user_cannot_resume_my_session(tmp_path):
    store = SqliteStore(tmp_path / "memory.db")
    Conversation(FakeModel(), store=store, user_id="u-maya", session_id="s-1").send("secret")

    with pytest.raises(SessionOwnershipError):
        Conversation(FakeModel(), store=store, user_id="u-dana", session_id="s-1")
