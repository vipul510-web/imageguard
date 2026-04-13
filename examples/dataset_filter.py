"""Dataset filtering example for imageguard.

Walks a directory of images, validates each one, and writes two CSV files:
  - passed.csv  – images that are ready for AI processing
  - rejected.csv – images with their rejection reason

Run:
    python examples/dataset_filter.py /path/to/image/folder
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from imageguard import validate

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def filter_dataset(folder: str) -> None:
    root = Path(folder)
    if not root.is_dir():
        print(f"Error: '{folder}' is not a directory.")
        sys.exit(1)

    image_files = [
        p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not image_files:
        print("No supported image files found.")
        return

    print(f"Found {len(image_files)} images. Validating…\n")

    passed = []
    rejected = []

    for path in image_files:
        try:
            result = validate(path)
            row = {
                "path": str(path),
                "score": f"{result.score:.3f}",
                "issues": "; ".join(result.issues),
                "reason": result.reason,
            }
            if result.ok:
                passed.append(row)
            else:
                rejected.append(row)
        except Exception as exc:
            rejected.append(
                {
                    "path": str(path),
                    "score": "0.000",
                    "issues": "load_error",
                    "reason": str(exc),
                }
            )

    _write_csv(root / "passed.csv", passed)
    _write_csv(root / "rejected.csv", rejected)

    total = len(image_files)
    print(f"Results:")
    print(f"  Passed  : {len(passed):>4} / {total}  → {root / 'passed.csv'}")
    print(f"  Rejected: {len(rejected):>4} / {total}  → {root / 'rejected.csv'}")

    if rejected:
        print("\nTop rejection reasons:")
        reasons: dict[str, int] = {}
        for row in rejected:
            reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason:<25} {count}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "score", "issues", "reason"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python dataset_filter.py <folder>")
        sys.exit(1)
    filter_dataset(sys.argv[1])
