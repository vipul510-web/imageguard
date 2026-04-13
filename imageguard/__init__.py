"""imageguard — validate images before AI pipelines.

Quick-start::

    from imageguard import validate

    result = validate("photo.jpg")

    if not result.ok:
        print("Reject:", result.reason)

The :func:`validate` function accepts a file path, a URL, or a numpy array
and returns a :class:`~imageguard.models.ValidationResult` with four fields:

* ``ok``     – bool: True if the image passes all quality checks
* ``reason`` – str: primary reason for rejection (empty when ok=True)
* ``issues`` – list[str]: every detected quality issue
* ``score``  – float: overall quality score from 0.0 (worst) to 1.0 (best)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from .core import detect_image_quality
from .io import ImageInput, load_image
from .models import ValidationResult
from .rules import DEFAULT_THRESHOLDS, apply_rules

__version__ = "0.1.0"
__all__ = ["validate", "ValidationResult", "DEFAULT_THRESHOLDS"]


def validate(
    input_image: ImageInput,
    thresholds: Optional[Dict[str, float]] = None,
) -> ValidationResult:
    """Validate an image for use in AI pipelines.

    Loads the image, runs quality analysis, and returns a structured decision
    object. No image-processing knowledge is required on the caller side.

    Args:
        input_image: One of:

            * A local file path as a ``str`` or :class:`pathlib.Path`.
            * An HTTP/HTTPS URL string (requires the ``requests`` package).
            * A numpy array in RGB or grayscale format.

        thresholds: Optional dictionary of threshold overrides.  Any key from
            :data:`imageguard.DEFAULT_THRESHOLDS` can be overridden.
            Example::

                result = validate("img.jpg", thresholds={"blur_score": 50.0})

    Returns:
        A :class:`~imageguard.models.ValidationResult`.

    Raises:
        FileNotFoundError: If the path does not exist on disk.
        ValueError: If the image cannot be decoded.
        ImportError: If a URL is given but ``requests`` is not installed.

    Examples:
        >>> from imageguard import validate
        >>> result = validate("photo.jpg")
        >>> result.ok
        True
        >>> result.score
        0.87
    """
    image_array = load_image(input_image)
    metrics = detect_image_quality(image_array)
    return apply_rules(metrics, thresholds=thresholds)
