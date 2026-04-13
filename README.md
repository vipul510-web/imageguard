# imageguard

**Validate images before AI pipelines.**

imageguard is a lightweight Python library that checks whether an image is good enough to feed into an AI pipeline — OCR, background removal, upscaling, dataset training, or any model that is sensitive to image quality.

It does **not** expose raw image-processing metrics. Instead it returns a simple decision object: pass or fail, with a plain-English reason and a quality score.

---

## Install

```bash
pip install imageguard
```

For URL support:

```bash
pip install "imageguard[url]"
```

---

## Quickstart

```python
from imageguard import validate

result = validate("photo.jpg")

if not result.ok:
    print("Reject:", result.reason)   # e.g. "blurry"
else:
    print("Accept (score:", result.score, ")")
```

The `validate()` function accepts a **file path**, a **URL**, or a **numpy array**:

```python
import numpy as np
from imageguard import validate

# numpy array (RGB, uint8)
arr = np.zeros((480, 640, 3), dtype=np.uint8)
result = validate(arr)

# URL
result = validate("https://example.com/product.jpg")
```

---

## The result object

```python
result.ok        # bool   – True if the image passes all checks
result.reason    # str    – primary issue (empty when ok=True)
result.issues    # list   – every detected issue
result.score     # float  – 0.0 (worst) → 1.0 (best)
```

Possible values for `reason` / `issues`:

| Value | Meaning |
|---|---|
| `blurry` | Image is out of focus |
| `low_resolution` | Too few pixels for reliable processing |
| `noisy` | Excessive visual noise |
| `pixelated` | Block artefacts / heavy upscaling |
| `compressed` | Severe JPEG compression artefacts |
| `underexposed` | Image is too dark |
| `overexposed` | Image is too bright / washed out |
| `clipped` | Large portions are pure black or white |
| `bad_exposure` | General lighting issue |
| `analysis_failed` | Could not analyse the image |

---

## Use cases

### 1. OCR pre-check

Reject blurry or low-resolution documents before sending them to a text-extraction model:

```python
from imageguard import validate

result = validate("scan.png", thresholds={"blur_score": 60.0, "resolution_score": 70.0})

if not result.ok:
    raise ValueError(f"Document quality too low for OCR: {result.reason}")
```

### 2. Dataset cleaning

Filter thousands of training images automatically:

```python
from pathlib import Path
from imageguard import validate

image_dir = Path("raw_dataset/")
accepted = []
rejected = []

for img_path in image_dir.glob("**/*.jpg"):
    result = validate(img_path)
    (accepted if result.ok else rejected).append(img_path)

print(f"Accepted {len(accepted)}, rejected {len(rejected)}")
```

### 3. E-commerce product photo gate

Block low-quality product images before they reach an AI background-removal or upscaling service:

```python
from imageguard import validate

def before_ai_processing(image_path: str) -> None:
    result = validate(image_path)
    if result.score < 0.6:
        raise ValueError(
            f"Image quality too low (score {result.score:.2f}): {result.issues}"
        )
    # proceed to AI service …
```

---

## Custom thresholds

Every quality threshold can be overridden for your specific use case:

```python
from imageguard import validate, DEFAULT_THRESHOLDS

print(DEFAULT_THRESHOLDS)
# {'blur_score': 40.0, 'noise_score': 30.0, ...}

result = validate("img.jpg", thresholds={
    "blur_score": 55.0,      # stricter blur check
    "resolution_score": 40.0 # more lenient on resolution
})
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Image loading and signal computation |
| `numpy` | Array maths |
| `scikit-image` | SSIM calculation |
| `requests` *(optional)* | URL image loading |

---

## License

MIT
