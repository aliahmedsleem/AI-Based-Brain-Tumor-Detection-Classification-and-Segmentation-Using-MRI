"""Research findings policy; never establishes clinical patient status."""
from math import isfinite

TUMOR_CLASSES = {"glioma", "meningioma", "pituitary"}


def summarize_findings(segmented_voxels, predicted_class=None, *, same_study_verified=False):
    if segmented_voxels is not None and (
        not isinstance(segmented_voxels, int) or segmented_voxels < 0
    ):
        raise ValueError("Invalid segmented voxel count")
    if predicted_class is not None and predicted_class not in TUMOR_CLASSES | {"no_tumor"}:
        raise ValueError("Unknown classification")
    detected = segmented_voxels is not None and segmented_voxels > 0
    result = {
        "status": "suspected_tumor_region" if detected else "no_region_detected" if segmented_voxels is not None else "not_assessed",
        "summary": "Suspected tumor region detected by segmentation." if detected else "No tumor region detected by this model." if segmented_voxels is not None else "Segmentation not performed.",
        "tumor_type": "Undetermined" if detected else "Not assessed",
        "classification_available": False,
        "interpretation": "Tumor type requires a separately trained and validated classifier." if detected else "An empty mask does not establish a healthy brain or exclude a tumor." if segmented_voxels is not None else "No segmentation result available.",
        "clinical_status": "not_established",
        "research_only": True,
    }
    if predicted_class is None:
        return result
    if segmented_voxels is not None and not same_study_verified:
        result["interpretation"] += " Independent image classification not merged: study linkage unverified."
        return result
    result["classification_available"] = True
    result["predicted_image_class"] = predicted_class
    if segmented_voxels is not None and detected != (predicted_class in TUMOR_CLASSES):
        result.update(status="inconclusive", summary="Classification and segmentation disagree.",
                      tumor_type="Undetermined", interpretation="Conflicting research outputs require specialist review.")
    elif predicted_class in TUMOR_CLASSES:
        result.update(status="suspected_tumor_class", summary="Image classifier predicts a suspected tumor class.",
                      tumor_type=predicted_class, interpretation="Image-level prediction only; tumor type is not clinically established.")
    else:
        result.update(status="no_tumor_predicted", summary="Image classifier predicts the no-tumor class.",
                      tumor_type="Not assessed", interpretation="This prediction does not exclude disease or establish a healthy brain.")
    return result
