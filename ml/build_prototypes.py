"""Compute normalized penultimate feature prototypes for OOD (non-custard-apple) rejection."""

import glob
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Dataset_Clean"
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "nacare_cls.pt"
PROTO_PATH = Path(__file__).resolve().parent / "weights" / "prototypes.pt"

EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def extract_embedding(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    feats = model.features(x)
    pooled = model.avgpool(feats).flatten(1)
    return F.normalize(pooled, dim=1)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]

    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    centroids = []
    all_sims = []

    with torch.no_grad():
        for cls in classes:
            embs = []
            files = sorted((DATA_DIR / cls).iterdir())
            batch = []
            for p in files:
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                with Image.open(p) as im:
                    batch.append(EVAL_TF(im.convert("RGB")))
                if len(batch) == 64:
                    x = torch.stack(batch).to(device)
                    embs.append(extract_embedding(model, x).cpu())
                    batch.clear()
            if batch:
                x = torch.stack(batch).to(device)
                embs.append(extract_embedding(model, x).cpu())

            cls_embs = torch.cat(embs, dim=0)
            centroid = F.normalize(cls_embs.mean(dim=0, keepdim=True), dim=1)
            centroids.append(centroid)
            sims = (cls_embs @ centroid.T).squeeze(1)
            all_sims.extend(sims.tolist())
            print(f"{cls:20s}: n={len(cls_embs):3d}, min_sim={sims.min():.3f}, p05={sims.quantile(0.05):.3f}, mean={sims.mean():.3f}")

    proto_matrix = torch.cat(centroids, dim=0)  # (8, 960)
    all_t = torch.tensor(all_sims)
    p01 = float(all_t.quantile(0.01))
    print(f"Overall in-distribution similarity: p01={p01:.3f}, p05={float(all_t.quantile(0.05)):.3f}")

    # Test against non-custard images (solid colors + user uploaded screenshots if present)
    ood_paths = glob.glob("/Users/pnyaphatnantachittanont/.gemini/antigravity/brain/27210ccc-cf19-4962-bebf-b234338aa048/.user_uploaded/*")
    with torch.no_grad():
        for p in ood_paths:
            try:
                with Image.open(p) as im:
                    x = EVAL_TF(im.convert("RGB")).unsqueeze(0).to(device)
                emb = extract_embedding(model, x).cpu()
                max_sim = float((emb @ proto_matrix.T).max())
                print(f"OOD sample {Path(p).name}: max_sim={max_sim:.3f}")
            except Exception:
                pass
        # Synthetic blank image
        blank = Image.new("RGB", (224, 224), (200, 200, 200))
        x = EVAL_TF(blank).unsqueeze(0).to(device)
        emb = extract_embedding(model, x).cpu()
        print(f"OOD blank gray: max_sim={float((emb @ proto_matrix.T).max()):.3f}")

    torch.save({"classes": classes, "prototypes": proto_matrix, "threshold": 0.58}, PROTO_PATH)
    print(f"Saved prototypes to {PROTO_PATH}")


if __name__ == "__main__":
    main()
