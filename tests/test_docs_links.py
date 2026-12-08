"""The docs can't silently go stale: excerpts match the code, links and anchors resolve."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md", "GUIDE.md", "RUNBOOK.md", "CODE_TOUR.md"]
LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE_LINK = re.compile(r"\]\((src/[^)#\s]+)#L(\d+)(?:-L(\d+))?\)")
BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lowercase, punctuation dropped, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # '#' in code isn't a heading
    return {slug(m) for m in re.findall(r"^#{1,6} (.+)$", text, flags=re.MULTILINE)}


def excerpts():
    """(link, block) pairs from CODE_TOUR.md: each code block belongs to the next unused link."""
    text = (ROOT / "CODE_TOUR.md").read_text(encoding="utf-8")
    events = [(m.start(), "link", m) for m in CODE_LINK.finditer(text)]
    events += [(m.start(), "block", m) for m in BLOCK.finditer(text)]
    pending, pairs = [], []
    for _, kind, match in sorted(events, key=lambda e: e[0]):
        if kind == "link":
            pending.append(match)
        else:
            assert pending, f"a code block has no link before it: {match.group(1)[:60]!r}"
            pairs.append((pending.pop(0), match.group(1)))
    assert not pending, f"links without an excerpt: {[m.group(0) for m in pending]}"
    return pairs


PAIRS = excerpts()


@pytest.mark.parametrize(
    ("link", "block"), PAIRS, ids=[f"{m.group(1)}#L{m.group(2)}" for m, _ in PAIRS]
)
def test_every_excerpt_matches_its_lines(link, block):
    path, start = ROOT / link.group(1), int(link.group(2))
    end = int(link.group(3) or start)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert end <= len(lines), f"{link.group(0)} is past the end of the file"
    source = iter(line.strip() for line in lines[start - 1 : end])
    for line in block.splitlines():
        wanted = line.strip()
        if not wanted or wanted == "...":
            continue
        # In order: each excerpt line must appear later in the range than the previous one.
        assert any(have == wanted for have in source), (
            f"{link.group(0)}: not found in order in the linked lines: {wanted!r}"
        )


@pytest.mark.parametrize("doc", DOCS)
def test_every_relative_link_and_anchor_resolves(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # code isn't markdown links
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        file_part, _, anchor = target.partition("#")
        path = (ROOT / file_part) if file_part else ROOT / doc
        assert path.exists(), f"{doc}: broken link {target}"
        if anchor and path.suffix == ".md":
            assert anchor in anchors(path), f"{doc}: no heading for #{anchor} in {path.name}"


NOT_BUILT = "Not built yet."


def test_every_guide_part_links_its_lab_and_code():
    """Parts 1-14 (15 is the map, with no lab). A part marked "Not built yet" is exempt; once
    the note is removed, the part must link its RUNBOOK lab and its CODE_TOUR section, so the
    three docs stay in sync."""
    guide = (ROOT / "GUIDE.md").read_text(encoding="utf-8")
    for part in range(1, 15):
        section = guide.split(f"## Part {part}:", 1)[1].split("\n## ", 1)[0]
        if NOT_BUILT in section:
            continue
        assert "](RUNBOOK.md#" in section, f"Part {part} has no RUNBOOK link"
        assert "](CODE_TOUR.md#" in section, f"Part {part} has no CODE_TOUR link"
