import csv
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("prepare_classifier_manifest", Path(__file__).resolve().parents[1] / "training" / "prepare_classifier_manifest.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_metadata(tmp_path):
    source = tmp_path / "metadata.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "patient_id", "label"])
        for label in module.CLASSES:
            for i in range(5):
                patient = f"{label}-{i}"
                for j in range(2):
                    image = tmp_path / f"{patient}-{j}.png"
                    image.write_bytes(image.name.encode())
                    writer.writerow([image.name, patient, label])
    return source


def test_patient_disjoint(tmp_path):
    source = make_metadata(tmp_path)
    output = tmp_path / "manifest.csv"
    module.prepare(source, output)
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 40
    for patient in {r["patient_id"] for r in rows}:
        assert len({r["split"] for r in rows if r["patient_id"] == patient}) == 1
    for split in ("train", "validation", "test"):
        assert {r["label"] for r in rows if r["split"] == split} == set(module.CLASSES)


def test_duplicate_rejected(tmp_path):
    source = make_metadata(tmp_path)
    images = sorted(tmp_path.glob("*.png"))
    images[1].write_bytes(images[0].read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        module.prepare(source, tmp_path / "manifest.csv")
