"""Image loading utilities for imageguard.

Supports local file paths, numpy arrays, and URLs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np


ImageInput = Union[str, Path, np.ndarray]


def load_image(input_image: ImageInput) -> np.ndarray:
    """Load an image from a file path, URL, or numpy array.

    Args:
        input_image: A local file path (str or Path), an HTTP/HTTPS URL,
                     or a numpy array in RGB format.

    Returns:
        A numpy array in RGB format with dtype uint8.

    Raises:
        ValueError: If the input cannot be decoded as an image.
        ImportError: If a URL is provided but `requests` is not installed.
        FileNotFoundError: If the local file path does not exist.
    """
    if isinstance(input_image, np.ndarray):
        return _normalize_array(input_image)

    if isinstance(input_image, Path) or (
        isinstance(input_image, str) and not _is_url(input_image)
    ):
        return _load_from_path(Path(input_image))

    if isinstance(input_image, str) and _is_url(input_image):
        return _load_from_url(input_image)

    raise ValueError(
        f"Unsupported input type: {type(input_image)}. "
        "Provide a file path, URL, or numpy array."
    )


def _is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def _load_from_path(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image at path: {path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_from_url(url: str) -> np.ndarray:
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "The `requests` package is required to load images from URLs. "
            "Install it with: pip install requests"
        ) from exc

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    data = np.frombuffer(response.content, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image from URL: {url}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    """Ensure the array is uint8 RGB."""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        # Grayscale → RGB
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        # RGBA → RGB
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"Unsupported array shape: {arr.shape}. Expected (H, W), (H, W, 3), or (H, W, 4)."
        )

    return arr
