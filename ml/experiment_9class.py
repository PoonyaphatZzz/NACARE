"""โมเดลทดลอง 9 คลาส (8 คลาสเดิม + Not_Custard_Apple) ไม่เขียนทับ ml/weights

  cv OUT.npz    5-fold: ภาพถ่ายต่อเนื่องอยู่ฝั่งเดียวกัน และแต่ละ fold กันแหล่ง "ไม่ใช่น้อยหน่า" ไว้ทั้งแหล่ง
                เทียบ 3 แบบ: base8 = 8 คลาสเดิม, neg9 = 9 คลาส, neg9aug = 9 คลาส + augmentation แรงขึ้น
  final ARM     เทรนด้วยภาพทั้งหมด -> ml/weights_9class/
"""
import re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
NEW = ROOT / "Dataset_New"
NEG_SOURCES = ["Zenodo_FieldVitis", "Zenodo_GuavaPsyllid", "Mendeley_SoursopBD", "Mendeley_Soil", "Kaggle_IntelScenes"]
NEG, EPOCHS, BATCH, BLOCKS, GAP, DUP = 8, 10, 32, 20, 3, 0.90
EXT = {".jpg", ".jpeg", ".png", ".webp"}
dev = "mps" if torch.backends.mps.is_available() else "cpu"
MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)


def natural(p):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", re.sub(r"_jpg\.rf\..*", "", p.name))]


def images(d):
    return sorted((p for p in d.iterdir() if p.suffix.lower() in EXT), key=natural)


def load(paths):
    def one(p):
        with Image.open(p) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((256, 256), Image.BILINEAR))
    with ThreadPoolExecutor(8) as e:
        return torch.from_numpy(np.stack(list(e.map(one, paths)))).permute(0, 3, 1, 2)


def augment(x, strong):
    """RandomResizedCrop + flip + rotation + color jitter แยกรายภาพ ทำบน GPU"""
    n = len(x); u = lambda a, b: torch.rand(n, device=dev) * (b - a) + a
    s = u(.35 if strong else .75, 1).sqrt(); r = u(-.14, .14).exp() if strong else torch.ones(n, device=dev)
    sx, sy = (s * r).clamp(max=1), (s / r).clamp(max=1); t = u(-15, 15) * torch.pi / 180; f = torch.where(u(0, 1) < .5, -1., 1.)
    th = torch.stack([torch.stack([f * sx * t.cos(), -sy * t.sin(), u(-1, 1) * (1 - sx)], 1), torch.stack([f * sx * t.sin(), sy * t.cos(), u(-1, 1) * (1 - sy)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, (n, 3, 224, 224), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    v = lambda a: u(-a, a).view(-1, 1, 1, 1); b, c, q = (.4, .4, .4) if strong else (.2, .2, .15)
    x = (x * (1 + v(b))).clamp(0, 1); m = x.mean((1, 2, 3), keepdim=True); x = (m + (x - m) * (1 + v(c))).clamp(0, 1)
    g = x.mean(1, keepdim=True); x = (g + (x - g) * (1 + v(q))).clamp(0, 1)
    if strong: x = (x * (1 + torch.rand(n, 3, 1, 1, device=dev) * .3 - .15)).clamp(0, 1)
    return x


def forward(m, x):
    e = m.avgpool(m.features((x - MEAN) / STD)).flatten(1)
    return m.classifier(e), F.normalize(e, dim=1)


def train(X, y, k, strong=False, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, k); m.to(dev)
    w = 1 / np.bincount(y, minlength=k); crit = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for _ in range(EPOCHS):
        m.train(); p = np.random.permutation(len(y))
        for i in range(0, len(p) - 1, BATCH):
            b = p[i:i + BATCH]; opt.zero_grad()
            crit(forward(m, augment(X[b].to(dev).float() / 255, strong))[0], torch.as_tensor(y[b], device=dev)).backward(); opt.step()
        sch.step()
    return m.eval()


@torch.no_grad()
def predict(m, X):
    o = [forward(m, F.interpolate(X[i:i + 64].to(dev).float() / 255, 224, mode="bilinear")) for i in range(0, len(X), 64)]
    return torch.cat([a.softmax(1).cpu() for a, _ in o]).numpy(), torch.cat([b.cpu() for _, b in o]).numpy()


def centroids(e, y):
    c = np.stack([e[y == i].mean(0) for i in range(8)]); return c / np.linalg.norm(c, axis=1, keepdims=True)


def thumbs(X):
    a = F.interpolate(X.float().mean(1, keepdim=True), 24, mode="area").flatten(1); a -= a.mean(1, keepdim=True); return F.normalize(a, dim=1).numpy()


def dataset():
    classes = sorted(d.name for d in (ROOT / "Dataset_Clean").iterdir() if d.is_dir()); fs, y, fold, pos = [], [], [], []
    for i, c in enumerate(classes):
        f = images(ROOT / "Dataset_Clean" / c); n = len(f); o = np.random.RandomState(42 + i).permutation(BLOCKS)
        fs += f; y += [i] * n; fold += [int(o[b * BLOCKS // n] % 5) for b in range(n)]; pos += range(n)
    neg = [images(NEW / s / "Not_Custard_Apple") for s in NEG_SOURCES]
    return classes, load(fs), np.array(y), np.array(fold), np.array(pos), load(sum(neg, [])), np.repeat(range(5), [len(v) for v in neg])


def train_mask(y, fold, pos, T, f):
    """ตัดภาพเทรนที่อยู่ติดขอบช่วง (GAP ภาพ) หรือหน้าตาแทบเหมือนภาพทดสอบ"""
    te = fold == f; tr = ~te
    for c in range(8):
        a = np.where((y == c) & te)[0]; b = np.where((y == c) & tr)[0]
        tr[b[np.abs(pos[b][:, None] - pos[a][None]).min(1) <= GAP]] = False
    tr[tr] = (T[tr] @ T[te].T).max(1) < DUP
    return tr


def cv(out):
    classes, X, y, fold, pos, N, src = dataset(); T = thumbs(X)
    ext = {"kolhar_healthy": load(images(NEW / "Figshare_Kolhar_2025/Healthy_Leaves")), "soursop_fruit": load(images(NEW / "Roboflow_Soursop/Not_Custard_Apple"))}
    res = {"classes": classes, "y": y, "fold": fold, "src": src, "neg_sources": NEG_SOURCES}
    for f in range(5):
        tr = train_mask(y, fold, pos, T, f); te = fold == f; nt = src != f
        assert not (tr & te).any() and tr.sum() > 1500 and len(set(y[tr])) == 8
        print(f"fold {f}: train {tr.sum()} (purged {(~te).sum() - tr.sum()}) test {te.sum()} neg-train {nt.sum()} neg-test {NEG_SOURCES[f]} {(~nt).sum()}", flush=True)
        for arm in ("base8", "neg9", "neg9aug"):
            t = time.time(); k = 8 if arm == "base8" else 9
            Xa, ya = (X[tr], y[tr]) if k == 8 else (torch.cat([X[tr], N[nt]]), np.r_[y[tr], np.full(nt.sum(), NEG)])
            m = train(Xa, ya, k, arm == "neg9aug"); C = centroids(predict(m, X[tr])[1], y[tr])
            for name, S in {"test": X[te], "neg": N[~nt], **ext}.items():
                p, e = predict(m, S); res[f"{arm}/{f}/{name}/p"] = p; res[f"{arm}/{f}/{name}/sim"] = (e @ C.T).max(1)
            np.savez_compressed(out, **res)
            print(f"  {arm:8s} acc {(res[f'{arm}/{f}/test/p'].argmax(1) == y[te]).mean():.4f}  {time.time() - t:.0f}s", flush=True)
            if len(sys.argv) > 3: return


def final(arm):
    import json; sys.path.insert(0, str(Path(__file__).parent)); from export_onnx import NacareOnnxWrapper
    classes, X, y, _, _, N, _ = dataset(); W = ROOT / "ml/weights_9class"; W.mkdir(exist_ok=True); names = classes + ["Not_Custard_Apple"]
    m = train(torch.cat([X, N]), np.r_[y, np.full(len(N), NEG)], 9, arm == "neg9aug"); C = centroids(predict(m, X)[1], y); m.cpu()
    torch.save({"arch": "mobilenet_v3_large", "image_size": 224, "classes": names, "state_dict": m.state_dict()}, W / "nacare_cls.pt")
    torch.onnx.export(NacareOnnxWrapper(m).eval(), torch.randn(1, 3, 224, 224), str(W / "nacare_cls.onnx"), input_names=["image"], output_names=["logits", "embedding"], dynamic_axes={"image": {0: "batch"}}, opset_version=17, dynamo=False)
    (W / "class_names.json").write_text(json.dumps(names, ensure_ascii=False, indent=2))
    (W / "prototypes.json").write_text(json.dumps({"classes": classes, "threshold": 0.52, "prototypes": C.tolist()})); print("saved", W)


if __name__ == "__main__":
    cv(sys.argv[2]) if sys.argv[1] == "cv" else final(sys.argv[2])
