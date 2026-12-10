"""Train a research-only 2D MRI classifier from a patient-level CSV manifest."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

CLASSES = ("glioma", "meningioma", "no_tumor", "pituitary")
SPLITS = ("train", "validation", "test")


def read_manifest(path, image_level=False):
    path = Path(path)
    groups = {s: [] for s in SPLITS}
    patients = {}
    files = set()
    for row in csv.DictReader(path.open(encoding="utf-8-sig", newline="")):
        patient = row["patient_id"].strip()
        split = row["split"].strip()
        label = row["label"].strip()
        image = (path.parent / row["path"]).resolve()
        if (not patient and not image_level) or split not in SPLITS or label not in CLASSES:
            raise ValueError("Invalid patient, split or class")
        if patient and patient in patients and patients[patient] != split:
            raise ValueError("Patient leakage across splits")
        if image in files or not image.is_file():
            raise ValueError(f"Duplicate or missing image: {image}")
        if patient:
            patients[patient] = split
        files.add(image)
        groups[split].append((image, CLASSES.index(label)))
    for split, rows in groups.items():
        if set(y for _, y in rows) != set(range(len(CLASSES))):
            raise ValueError(f"All four classes required in {split}")
    return groups


def transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class MRIImages(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def build_model(pretrained=False):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model


def evaluate(model, loader, device):
    matrix = torch.zeros(4, 4, dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu()
            matrix += torch.bincount(labels * 4 + predictions, minlength=16).reshape(4, 4)
    tp = matrix.diag().float()
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return float(f1.mean()), matrix.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--image-level", action="store_true", help="Explicit exploratory mode without verified patient IDs")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.cpu_threads < 1 or (args.freeze_backbone and not args.pretrained):
        parser.error("Positive CPU threads and pretrained weights required for frozen backbone")
    torch.set_num_threads(args.cpu_threads)
    random.seed(42)
    torch.manual_seed(42)
    groups = read_manifest(args.manifest, image_level=args.image_level)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {s: DataLoader(MRIImages(rows), batch_size=args.batch_size, shuffle=s == "train") for s, rows in groups.items()}
    model = build_model(args.pretrained).to(device)
    if args.freeze_backbone:
        model.features.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    counts = torch.bincount(torch.tensor([y for _, y in groups["train"]]), minlength=4).float()
    criterion = nn.CrossEntropyLoss(weight=(counts.sum() / (4 * counts)).to(device))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Checkpoint already exists: {output}')
    history = []
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_backbone:
            model.features.eval()
        loss_sum = 0.0
        sample_count = 0
        for step, (images, labels) in enumerate(loaders["train"], 1):
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            sample_count += len(labels)
            if step % 50 == 0 or step == len(loaders["train"]):
                print(f"Epoch {epoch+1}/{args.epochs} | Batch {step}/{len(loaders['train'])} | Loss {loss_sum/sample_count:.4f}", flush=True)
        score, matrix = evaluate(model, loaders["validation"], device)
        print(f"Epoch {epoch+1}: validation macro F1={score:.4f}", flush=True)
        history.append({'epoch': epoch + 1, 'train_batch_weighted_loss': loss_sum / sample_count, 'validation_macro_f1': score, 'validation_confusion_matrix': matrix})
        output.with_suffix('.history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        if score > best:
            best = score
            torch.save({"task": "mri_2d_four_class", "classes": list(CLASSES),
                        "state_dict": model.state_dict(), "validation_macro_f1": best, "evaluation_scope": "image_level_unverified_patients" if args.image_level else "patient_disjoint_image_metrics"}, output)
    checkpoint = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    score, matrix = evaluate(model, loaders["test"], device)
    m = torch.tensor(matrix, dtype=torch.float64)
    tp = m.diag()
    precision = tp / m.sum(0).clamp_min(1)
    recall = tp / m.sum(1).clamp_min(1)
    f1 = 2 * tp / (m.sum(0) + m.sum(1)).clamp_min(1)
    report = {
        "evaluation_scope": checkpoint["evaluation_scope"],
        "clinical_validated": False,
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "classes": list(CLASSES),
        "split_image_counts": {s: len(rows) for s, rows in groups.items()},
        "test_accuracy": float(tp.sum() / m.sum()),
        "test_macro_f1": score,
        "confusion_matrix": matrix,
        "matrix_orientation": "rows=true, columns=predicted",
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(m.sum(1)[i])} for i, label in enumerate(CLASSES)},
        "best_validation_macro_f1": best,
        "epochs": args.epochs, "batch_size": args.batch_size, "pretrained": args.pretrained,
        "seed": 42, "freeze_backbone": args.freeze_backbone, "cpu_threads": args.cpu_threads,
    }
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
