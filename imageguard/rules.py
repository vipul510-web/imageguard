"""Decision layer: converts raw metric dictionaries into ValidationResult objects.

This module owns the single source of truth for quality thresholds and the
logic that maps numeric scores to human-readable issues and a pass/fail verdict.
All thresholds are tuned to production image-processing pipelines (OCR, AI
background removal, upscaling, etc.) and can be overridden at call time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .models import ValidationResult

# ── Default thresholds ────────────────────────────────────────────────────────
# Each value represents the *minimum acceptable* score (0–100) for that signal.
# Drop a threshold to become more permissive; raise it to be stricter.

DEFAULT_THRESHOLDS: Dict[str, float] = {
    # A score below this is considered blurry / out of focus
    "blur_score": 40.0,
    # A score below this indicates too much visible noise
    "noise_score": 30.0,
    # A score below this indicates JPEG/block artefacts
    "compression_score": 50.0,
    # A score below this indicates pixelation
    "pixelation_score": 50.0,
    # A score below this indicates bad lighting / exposure
    "exposure_score": 40.0,
    # A score below this indicates the image is too small to be useful
    "resolution_score": 60.0,
    # Images with an overall_score below this always fail
    "overall_score": 40.0,
}

# Human-readable label for each metric key
_METRIC_LABELS: Dict[str, str] = {
    "blur_score": "blurry",
    "noise_score": "noisy",
    "compression_score": "compressed",
    "pixelation_score": "pixelated",
    "exposure_score": "bad_exposure",
    "resolution_score": "low_resolution",
}

# Map core issue tokens (from detect_image_quality) to friendly labels
_ISSUE_LABELS: Dict[str, str] = {
    "blur": "blurry",
    "noise": "noisy",
    "pixelation": "pixelated",
    "underexposed": "underexposed",
    "overexposed": "overexposed",
    "clipped": "clipped",
    "low_resolution": "low_resolution",
    "compression_artifacts": "compressed",
    "analysis_failed": "analysis_failed",
}

# Priority order used to pick the single "primary reason"
_ISSUE_PRIORITY: List[str] = [
    "analysis_failed",
    "low_resolution",
    "blurry",
    "pixelated",
    "compressed",
    "underexposed",
    "overexposed",
    "clipped",
    "noisy",
    "bad_exposure",
]


def apply_rules(
    metrics: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None,
) -> ValidationResult:
    """Convert a metrics dictionary into a ValidationResult.

    The function merges the raw issue tokens from the core detector with
    threshold-based checks on individual scores, then computes a normalised
    quality score and a primary failure reason.

    Args:
        metrics: Dictionary returned by :func:`imageguard.core.detect_image_quality`.
        thresholds: Optional override dict for any subset of
                    :data:`DEFAULT_THRESHOLDS`. Missing keys fall back to defaults.

    Returns:
        A :class:`~imageguard.models.ValidationResult` instance.
    """
    effective = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    issues: List[str] = []

    # ── Translate raw issue tokens from the core detector ────────────────────
    for raw_issue in metrics.get("issues", []):
        label = _ISSUE_LABELS.get(raw_issue, raw_issue)
        if label not in issues:
            issues.append(label)

    # ── Threshold-based secondary checks ─────────────────────────────────────
    # These catch borderline cases that core heuristics might have missed.
    for metric_key, label in _METRIC_LABELS.items():
        score = metrics.get(metric_key, 0.0)
        min_score = effective.get(metric_key, 0.0)
        if score < min_score and label not in issues:
            issues.append(label)

    # ── Overall score gate ────────────────────────────────────────────────────
    overall_raw = metrics.get("overall_score", 0.0)
    overall_normalised = _normalise(overall_raw)

    if overall_raw < effective["overall_score"] and not issues:
        issues.append("low_quality")

    ok = len(issues) == 0
    reason = _primary_reason(issues) if not ok else ""
    score = _compute_score(metrics, issues)

    return ValidationResult(ok=ok, reason=reason, issues=issues, score=score)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _normalise(score_0_to_100: float) -> float:
    """Scale a 0–100 score to a 0–1 float, clamped."""
    return max(0.0, min(1.0, score_0_to_100 / 100.0))


def _primary_reason(issues: List[str]) -> str:
    """Return the highest-priority issue as the primary failure reason."""
    for label in _ISSUE_PRIORITY:
        if label in issues:
            return label
    return issues[0] if issues else ""


def _compute_score(metrics: Dict[str, Any], issues: List[str]) -> float:
    """Compute a final 0–1 quality score with per-issue penalties.

    Starts from the weighted overall_score produced by the core, normalises
    it, then subtracts a small penalty for each detected issue to push
    multi-problem images noticeably lower.
    """
    base = _normalise(metrics.get("overall_score", 0.0))

    # Each extra issue beyond the first costs an additional 0.05 penalty
    penalty = min(0.30, len(issues) * 0.05)
    return round(max(0.0, base - penalty), 3)
