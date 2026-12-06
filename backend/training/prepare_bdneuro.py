"""Import published BDNeuro v7 image splits; no patient IDs are inferred."""
import argparse
import csv
import hashlib
from pathlib import Path
from PIL import Image

CLASSES = ("glioma", "meningioma", "no_tumor", "pituitary")
SPLITS = {"train": "train", "val": "validation", "test": "test"}


def prepare(root, output):
    root, output = Path(root).resolve(), Path(output)
    seen = set()
    rows = []
    for folder, split in SPLITS.items():
        for label in CLASSES:
            directory = root / folder / label
            paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if not paths:
                raise ValueError(f"Missing images: {directory}")
            for path in paths:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen:
                    raise ValueError(f"Duplicate image: {path}")
                seen.add(digest)
                with Image.open(path) as image:
                    image.verify()
                rows.append((str(path), "", label, split))
            print(split, label, len(paths))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "patient_id", "label", "split"])
        writer.writerows(rows)
    print("Images:", len(rows), "| Patient independence unknown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.root, args.output)
