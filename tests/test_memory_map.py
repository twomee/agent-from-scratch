"""The memory map script: it builds, stays small, and is reproducible."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "make_memory_map", ROOT / "scripts" / "make_memory_map.py"
)
memory_map = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(memory_map)

REPO_LIMIT_BYTES = 500 * 1024  # .pre-commit-config.yaml: check-added-large-files


@pytest.fixture
def built(tmp_path):
    out = tmp_path / "map.pdf"
    try:
        memory_map.build(out)
    except memory_map.MissingFontError as error:
        pytest.skip(str(error))
    return out


def test_every_diagram_source_exists():
    for name in memory_map.REPO_DIAGRAMS.values():
        assert (memory_map.DIAGRAM_DIR / name).is_file(), name


def test_it_builds_a_pdf_under_the_repo_size_limit(built):
    data = built.read_bytes()

    assert data.startswith(b"%PDF")
    assert len(data) < REPO_LIMIT_BYTES


def test_the_same_input_builds_a_byte_identical_pdf(built, tmp_path):
    again = tmp_path / "again.pdf"
    memory_map.build(again)

    assert again.read_bytes() == built.read_bytes()


def test_a_missing_font_fails_with_a_clear_message(monkeypatch):
    monkeypatch.setitem(memory_map.FONTS, "DejaVu", "/nowhere/DejaVuSans.ttf")

    with pytest.raises(memory_map.MissingFontError, match="/nowhere/DejaVuSans.ttf"):
        memory_map.register_fonts()
