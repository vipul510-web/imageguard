"""Data models for imageguard validation results."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ValidationResult:
    """Result of an image quality validation check.

    Attributes:
        ok: True if the image passes all quality checks.
        reason: Primary reason for rejection (empty string if ok=True).
        issues: List of all detected quality issues.
        score: Overall quality score from 0.0 (worst) to 1.0 (best).
    """

    ok: bool
    reason: str
    issues: List[str]
    score: float

    def __repr__(self) -> str:
        status = "PASS" if self.ok else f"FAIL ({self.reason})"
        return f"ValidationResult(status={status}, score={self.score:.2f}, issues={self.issues})"
