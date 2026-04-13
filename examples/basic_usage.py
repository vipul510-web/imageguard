"""Basic usage example for imageguard.

Run:
    python examples/basic_usage.py path/to/image.jpg
"""

from __future__ import annotations

import sys

from imageguard import validate


def main(image_path: str) -> None:
    print(f"Validating: {image_path}\n")

    result = validate(image_path)

    # ── Simple pass/fail ──────────────────────────────────────────────────
    if result.ok:
        print(f"✓  Image passed  (score: {result.score:.2f})")
    else:
        print(f"✗  Image rejected  (score: {result.score:.2f})")
        print(f"   Primary reason : {result.reason}")
        print(f"   All issues     : {', '.join(result.issues)}")

    # ── Custom thresholds ─────────────────────────────────────────────────
    # Tighten the blur threshold for an OCR pipeline that needs crisp text.
    strict_result = validate(image_path, thresholds={"blur_score": 60.0})
    print(f"\nStrict OCR check: {'PASS' if strict_result.ok else 'FAIL'}")

    # ── URL input ─────────────────────────────────────────────────────────
    # url_result = validate("https://example.com/photo.jpg")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python basic_usage.py <image_path>")
        sys.exit(1)
    main(sys.argv[1])
