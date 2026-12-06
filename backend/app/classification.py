"""Research-only inference for separately trained 2D MRI classifier."""
import os
from pathlib import Path
from io import BytesIO
from threading import RLock

_model_lock = RLock()
_cached = None

CLASSES = ("glioma", "meningioma", "no_tumor", "pituitary")


def configured_classifier():
    raw = os.environ.get("NEUROSCOPE_CLASSIFIER_PATH", "").strip()
    return Path(raw) if raw else None


def _load_model(path, device):
    global _cached
    import torch
    from torch import nn
    from torchvision import models
    path = path.resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, str(device))
    if _cached is not None and _cached[0] == key:
        return _cached[1]
    _cached = None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("task") != "mri_2d_four_class" or tuple(checkpoint.get("classes", [])) != CLASSES:
        raise ValueError("Incompatible classifier checkpoint")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    _cached = (key, model)
    return model


def classify_image(payload: bytes):
    import torch
    from torch import nn
    from torchvision import models, transforms
    from PIL import Image, UnidentifiedImageError
    import numpy as np
    from app.input_quality import validate_pixels

    path = configured_classifier()
    if path is None or not path.is_file():
        raise RuntimeError("Classifier checkpoint not configured")
    if not payload or len(payload) > 10 * 1024 * 1024:
        raise ValueError("Expected image of at most 10 MiB")
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format not in ("PNG", "JPEG") or image.width * image.height > 16_000_000:
                raise ValueError("Expected PNG or JPEG MRI image within pixel limit")
            if image.width < 32 or image.height < 32:
                raise ValueError("Image dimensions too small")
            image = image.convert("RGB")
            validate_pixels(np.asarray(image.convert("L")))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unreadable or unsafe image") from exc
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    requested = os.environ.get("NEUROSCOPE_CLASSIFIER_DEVICE", "cpu").lower()
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError("Invalid classifier device")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Classifier CUDA requested but unavailable")
    device = torch.device("cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu")
    with _model_lock, torch.inference_mode():
        model = _load_model(path, device)
        scores = model(transform(image).unsqueeze(0).to(device)).softmax(1)[0].cpu()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Nonfinite model output")
    index = int(scores.argmax())
    return {
        "task": "mri_2d_four_class",
        "predicted_class": CLASSES[index],
        "class_scores": {label: float(scores[i]) for i, label in enumerate(CLASSES)},
        "score_calibrated": False,
        "clinical_status": "not_established",
        "research_only": True,
        "notice": "Uncalibrated image-level model prediction. Not a patient diagnosis; no_tumor does not exclude disease. Requires verified MRI input and independent validation.",
    }
