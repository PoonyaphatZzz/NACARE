"""Train an 8-class custard apple disease & health classifier on Dataset_Clean."""

import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Dataset_Clean"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


class ImageListDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_splits(data_dir: Path):
    classes = sorted(
        d.name for d in data_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    rng = random.Random(SEED)
    train_s, val_s, test_s = [], [], []
    class_counts = {}

    for idx, cls in enumerate(classes):
        files = sorted(
            p for p in (data_dir / cls).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        rng.shuffle(files)
        n = len(files)
        n_train = int(n * 0.75)
        n_val = int(n * 0.15)
        train_s.extend((p, idx) for p in files[:n_train])
        val_s.extend((p, idx) for p in files[n_train : n_train + n_val])
        test_s.extend((p, idx) for p in files[n_train + n_val :])
        class_counts[cls] = n_train

    return classes, train_s, val_s, test_s, class_counts


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int):
    model.eval()
    correct = 0
    total = 0
    per_cls_correct = defaultdict(int)
    per_cls_total = defaultdict(int)

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            for p, t in zip(preds.tolist(), y.tolist()):
                per_cls_total[t] += 1
                if p == t:
                    per_cls_correct[t] += 1

    acc = correct / max(total, 1)
    per_class = {
        i: (per_cls_correct[i] / per_cls_total[i] if per_cls_total[i] else 0.0)
        for i in range(num_classes)
    }
    return acc, per_class


def main():
    torch.manual_seed(SEED)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    classes, train_s, val_s, test_s, class_counts = build_splits(DATA_DIR)
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Splits: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    weights_list = [1.0 / max(class_counts[c], 1) for c in classes]
    mean_w = sum(weights_list) / len(weights_list)
    class_weights = torch.tensor([w / mean_w for w in weights_list], dtype=torch.float32, device=device)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(ImageListDataset(train_s, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(ImageListDataset(val_s, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(ImageListDataset(test_s, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = -1.0
    best_path = WEIGHTS_DIR / "nacare_cls.pt"
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
        scheduler.step()

        train_loss = running_loss / len(train_s)
        val_acc, _ = evaluate(model, val_loader, device, len(classes))
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "arch": "mobilenet_v3_large",
                    "image_size": IMAGE_SIZE,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test_acc, per_cls = evaluate(model, test_loader, device, len(classes))
    elapsed = time.time() - t0

    per_class_named = {classes[i]: round(per_cls[i], 4) for i in range(len(classes))}
    print(f"\nBest val_acc={best_val_acc:.4f} | Held-out test_acc={test_acc:.4f} ({elapsed:.1f}s)")
    print("Per-class test accuracy:", json.dumps(per_class_named, indent=2))

    (WEIGHTS_DIR / "class_names.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2))
    (WEIGHTS_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "arch": "mobilenet_v3_large",
                "train_count": len(train_s),
                "val_count": len(val_s),
                "test_count": len(test_s),
                "best_val_acc": round(best_val_acc, 4),
                "test_acc": round(test_acc, 4),
                "per_class_test_acc": per_class_named,
                "elapsed_sec": round(elapsed, 1),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
