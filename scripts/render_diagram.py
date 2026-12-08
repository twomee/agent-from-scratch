"""Renders .excalidraw diagrams to PNG for GUIDE.md, with the same converter as the memory map.

    uv run python scripts/render_diagram.py docs/diagrams/part-14-langgraph-graph.excalidraw ...

Each X.excalidraw becomes X.png next to it, 1800 px wide like the other diagrams. Edit the
.excalidraw file (in Excalidraw, or as JSON), then re-run this. Needs pdftoppm (poppler-utils).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from make_memory_map import excalidraw_drawing, register_fonts
from reportlab.graphics import renderPDF

WIDTH_PX = 1800


def render(source: Path) -> Path:
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is None:
        raise SystemExit("pdftoppm not found (Debian/Ubuntu: sudo apt install poppler-utils)")
    target = source.with_suffix(".png")
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "diagram.pdf"
        renderPDF.drawToFile(excalidraw_drawing(source), str(pdf))
        subprocess.run(  # noqa: S603 - fixed binary and arguments, no shell
            [
                pdftoppm,
                "-png",
                "-singlefile",
                "-scale-to-x",
                str(WIDTH_PX),
                "-scale-to-y",
                "-1",
                str(pdf),
                str(target.with_suffix("")),
            ],
            check=True,
        )
    return target


def main() -> None:
    register_fonts()
    for arg in sys.argv[1:]:
        print(f"wrote {render(Path(arg))}")


if __name__ == "__main__":
    main()
