"""Create a patient-disjoint manifest from verified image metadata."""
import argparse
import csv
import hashlib
from pathlib import Path
import random
from collections import defaultdict

CLASSES = ("glioma", "meningioma", "no_tumor", "pituitary")


def prepare(source, output, seed=42):
    source, output = Path(source), Path(output)
    patients = defaultdict(list)
    hashes = set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            patient = row["patient_id"].strip()
            label = row["label"].strip()
            path = (source.parent / row["path"]).resolve()
            if not patient or label not in CLASSES or not path.is_file():
                raise ValueError(f"Invalid metadata row: {row}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate image content: {path}")
            hashes.add(digest)
            patients[patient].append((path, label))
    by_class = defaultdict(list)
    for patient, rows in patients.items():
        labels = {label for _, label in rows}
        if len(labels) != 1:
            raise ValueError(f"Conflicting labels for patient {patient}")
        by_class[rows[0][1]].append(patient)
    rng = random.Random(seed)
    assignments = {}
    for label in CLASSES:
        ids = sorted(by_class[label])
        if len(ids) < 3:
            raise ValueError(f"At least three distinct patients required for {label}")
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * .15))
        n_val = max(1, round(len(ids) * .15))
        for i, patient in enumerate(ids):
            assignments[patient] = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "patient_id", "label", "split"])
        for patient in sorted(patients):
            for path, label in patients[patient]:
                writer.writerow([str(path), patient, label, assignments[patient]])
    for split in ("train", "validation", "test"):
        ids = [p for p in assignments if assignments[p] == split]
        print(split, "patients:", len(ids), "images:", sum(len(patients[p]) for p in ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.metadata, args.output, args.seed)
