"""Technical input checks, not MRI modality or diagnostic quality certification."""
import numpy as np


def validate_pixels(pixels):
    values = np.asarray(pixels)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Image is empty or contains nonfinite values")
    if float(values.max()) == float(values.min()):
        raise ValueError("Image has no intensity variation")


def validate_volume(volume):
    values = np.asarray(volume)
    if values.ndim != 3 or min(values.shape) < 2:
        raise ValueError("Expected a nondegenerate 3D MRI volume")
    validate_pixels(values)
    foreground = values[values != 0]
    if foreground.size < 2 or float(foreground.max()) == float(foreground.min()):
        raise ValueError("MRI foreground has insufficient intensity variation")
