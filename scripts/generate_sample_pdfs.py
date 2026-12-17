"""Generate realistic sample PDF files into docs/samples/ for manual or demo ingestion."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pdf_builder import write_sample_pdfs


def main() -> None:
    target_dir = PROJECT_ROOT / "docs" / "samples"
    paths = write_sample_pdfs(target_dir)
    for path in paths:
        print(f"Generated sample PDF: {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
