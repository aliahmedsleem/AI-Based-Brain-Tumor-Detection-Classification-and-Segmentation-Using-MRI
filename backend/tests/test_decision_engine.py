import pytest
from app.decision_engine import summarize_findings


def test_empty_mask_not_healthy():
    result = summarize_findings(0)
    assert result["status"] == "no_region_detected"
    assert result["clinical_status"] == "not_established"


def test_positive_mask_no_type():
    assert summarize_findings(100)["tumor_type"] == "Undetermined"


@pytest.mark.parametrize("label", ["glioma", "meningioma", "pituitary"])
def test_classification_only(label):
    assert summarize_findings(None, label)["tumor_type"] == label


def test_no_tumor_prediction():
    assert summarize_findings(None, "no_tumor")["status"] == "no_tumor_predicted"


def test_unverified_linkage():
    result = summarize_findings(100, "glioma")
    assert not result["classification_available"]
    assert result["tumor_type"] == "Undetermined"


@pytest.mark.parametrize("voxels,label", [(0, "glioma"), (100, "no_tumor")])
def test_conflict(voxels, label):
    assert summarize_findings(voxels, label, same_study_verified=True)["status"] == "inconclusive"


def test_invalid_inputs():
    with pytest.raises(ValueError):
        summarize_findings(-1)
    with pytest.raises(ValueError):
        summarize_findings(1, "unknown")
