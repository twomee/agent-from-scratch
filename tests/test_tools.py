from zoneinfo import ZoneInfoNotFoundError

import pytest

from agent_from_scratch.shared.tools import (
    MAX_MATCHES,
    build_registry,
    calculate,
    get_current_time,
    search_notes,
)


# ---------------------------------------------------------------- calculate
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("0.17 * 2340", "397.8"),
        ("-5 + 2", "-3"),
        ("2 ** 10", "1024"),
        ("10 % 3", "1"),
        ("1 / 4", "0.25"),
    ],
)
def test_calculate(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "attack",
    [
        "__import__('os').system('ls')",  # a function call
        "open('/etc/passwd').read()",
        "x + 1",  # a name
        "'a' * 10",  # a string
        "[1, 2]",
    ],
)
def test_calculate_refuses_anything_but_arithmetic(attack):
    with pytest.raises(ValueError, match="not allowed"):
        calculate(attack)


def test_calculate_refuses_huge_exponents():
    with pytest.raises(ValueError, match="too large"):
        calculate("9 ** 9 ** 9")


def test_calculate_rejects_garbage():
    with pytest.raises(SyntaxError):
        calculate("2 +")


# ---------------------------------------------------------------- get_current_time
def test_get_current_time_names_the_timezone():
    assert "(Asia/Tokyo, UTC+0900)" in get_current_time("Asia/Tokyo")


@pytest.mark.parametrize("bad", ["Mars/Olympus", "../../etc/passwd"])
def test_get_current_time_rejects_unknown_and_path_like_names(bad):
    with pytest.raises((ZoneInfoNotFoundError, ValueError)):
        get_current_time(bad)


# ---------------------------------------------------------------- search_notes
@pytest.fixture
def notes(tmp_path):
    (tmp_path / "work.md").write_text("Standup at 10\nDeploy on Friday\n", encoding="utf-8")
    (tmp_path / "home.md").write_text("Buy milk\nDEPLOY the shelf\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("deploy key: not a note\n", encoding="utf-8")
    return tmp_path


def test_search_notes_is_case_insensitive_and_names_the_file(notes):
    result = search_notes("deploy", notes)

    assert result.splitlines() == ["home.md: DEPLOY the shelf", "work.md: Deploy on Friday"]


def test_search_notes_reads_only_markdown_notes(notes):
    assert "secret" not in search_notes("deploy", notes)


def test_search_notes_says_when_nothing_matches(notes):
    assert search_notes("vacation", notes) == "no notes match 'vacation'"


def test_search_notes_caps_the_result(tmp_path):
    (tmp_path / "big.md").write_text("match\n" * 500, encoding="utf-8")

    assert len(search_notes("match", tmp_path).splitlines()) == MAX_MATCHES


def test_search_notes_refuses_an_empty_query(notes):
    with pytest.raises(ValueError, match="empty"):
        search_notes("  ", notes)


def test_search_notes_matches_any_word_of_a_natural_query(notes):
    """The Part 8 bug: the whole query was one string, so this found nothing."""
    assert search_notes("dentist appointment", _dentist(notes)) == (
        "home.md: Dentist on the 14th at 09:00"
    )


def test_search_notes_ranks_lines_with_more_query_words_first(tmp_path):
    (tmp_path / "travel.md").write_text(
        "Flight to Berlin on March 3\nHotel in Berlin: Hotel Adler\n", encoding="utf-8"
    )

    lines = search_notes("hotel Berlin", tmp_path).splitlines()

    assert lines == [
        "travel.md: Hotel in Berlin: Hotel Adler",
        "travel.md: Flight to Berlin on March 3",
    ]


def test_search_notes_ignores_common_words(notes):
    # "what", "the", "notes" would match lines by accident
    assert search_notes("what is in the notes about vacation", notes) == (
        "no notes match 'what is in the notes about vacation'"
    )


def test_search_notes_refuses_a_query_of_only_common_words(notes):
    with pytest.raises(ValueError, match="no searchable words"):
        search_notes("what is the", notes)


def _dentist(folder):
    (folder / "home.md").write_text("Buy milk\nDentist on the 14th at 09:00\n", encoding="utf-8")
    return folder


# ---------------------------------------------------------------- the registry
def test_registry_names_match_their_schemas(notes):
    registry = build_registry(notes)

    for name, tool in registry.items():
        assert tool.schema["function"]["name"] == name
        assert tool.schema["function"]["parameters"]["required"]


def test_registry_search_notes_is_bound_to_the_folder(notes):
    assert "work.md" in build_registry(notes)["search_notes"].fn(query="standup")
