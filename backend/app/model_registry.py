"""Local model inventory; file presence is not proof of model validity."""
from app.classification import configured_classifier
from app.inference import configured_checkpoint


def inventory():
    import os
    entries = [
        ("segmentation", "3D U-Net", "binary_whole_tumor", configured_checkpoint(), os.environ.get("NEUROSCOPE_SEGMENTATION_DEVICE", "auto"), ["FLAIR NIfTI"]),
        ("classification", "EfficientNet-B0", "mri_2d_four_class", configured_classifier(), None, ["PNG", "JPEG"]),
    ]
    result = []
    for key, architecture, task, path, device, formats in entries:
        try:
            present = bool(path and path.is_file())
            size = path.stat().st_size if present else None
        except OSError:
            present, size = False, None
        result.append({
            "id": key, "architecture": architecture, "task": task,
            "checkpoint_present": present, "checkpoint_bytes": size,
            "status": "checkpoint_present_unverified" if present else "checkpoint_missing",
            "requested_device": device or os.environ.get("NEUROSCOPE_CLASSIFIER_DEVICE", "cpu"),
            "input_formats": formats, "clinical_validated": False,
            "research_only": True,
        })
    return {"models": result, "research_only": True}
