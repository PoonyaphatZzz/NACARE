"""โมเดลทดลอง 9 คลาส (8 คลาสเดิม + Not_Custard_Apple) ไม่เขียนทับ ml/weights

  cv ARM [SEED]   5-fold -> ml/results/cv_ARM_sSEED.npz บันทึกทุก fold และรันต่อจากที่ค้างได้
                  ภาพถ่ายต่อเนื่องอยู่ฝั่งเดียวกัน และแต่ละ fold กันแหล่ง "ไม่ใช่น้อยหน่า" ไว้ทั้งแหล่ง
  final ARM       เทรนด้วยภาพทั้งหมด -> ml/weights_ARM/
"""
import csv, json, os, re, sys, time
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
ARMS = {"base8": {"k": 8}, "neg9": {}, "neg9aug": {"strong": True}, "res320": {"size": 320}, "effb0": {"arch": "efficientnet_b0"}, "bgswap": {"bg": True},
        "data2": {"new2": True}, "data2_res320": {"new2": True, "size": 320}, "data2_bgswap": {"new2": True, "bg": True}, "data2_effb0": {"new2": True, "arch": "efficientnet_b0"},
        "clean_base8": {"k": 8, "clean": True}, "clean_neg9": {"clean": True}, "clean_data2": {"new2": True, "clean": True},
        "clean_data4": {"new2": True, "clean": True, "new4": True}}
EXT = {".jpg", ".jpeg", ".png", ".webp"}
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)


def natural(p):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", re.sub(r"_jpg\.rf\..*", "", p.name))]


def images(d):
    return sorted((p for p in d.iterdir() if p.suffix.lower() in EXT), key=natural)


def load(paths, side=256):
    def one(p):
        with Image.open(p) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((side, side), Image.BILINEAR))
    with ThreadPoolExecutor(8) as e:
        return torch.from_numpy(np.stack(list(e.map(one, paths)))).permute(0, 3, 1, 2)


def augment(x, strong, size):
    """RandomResizedCrop + flip + rotation + color jitter แยกรายภาพ ทำบน GPU"""
    n = len(x); u = lambda a, b: torch.rand(n, device=dev) * (b - a) + a
    s = u(.35 if strong else .75, 1).sqrt(); r = u(-.14, .14).exp() if strong else torch.ones(n, device=dev)
    sx, sy = (s * r).clamp(max=1), (s / r).clamp(max=1); t = u(-15, 15) * torch.pi / 180; f = torch.where(u(0, 1) < .5, -1., 1.)
    th = torch.stack([torch.stack([f * sx * t.cos(), -sy * t.sin(), u(-1, 1) * (1 - sx)], 1), torch.stack([f * sx * t.sin(), sy * t.cos(), u(-1, 1) * (1 - sy)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, (n, 3, size, size), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    v = lambda a: u(-a, a).view(-1, 1, 1, 1); b, c, q = (.4, .4, .4) if strong else (.2, .2, .15)
    x = (x * (1 + v(b))).clamp(0, 1); m = x.mean((1, 2, 3), keepdim=True); x = (m + (x - m) * (1 + v(c))).clamp(0, 1)
    g = x.mean(1, keepdim=True); x = (g + (x - g) * (1 + v(q))).clamp(0, 1)
    if strong: x = (x * (1 + torch.rand(n, 3, 1, 1, device=dev) * .3 - .15)).clamp(0, 1)
    return x


def forward(m, x):
    e = m.avgpool(m.features((x - MEAN) / STD)).flatten(1)
    return m.classifier(e), F.normalize(e, dim=1)


def swap_background(x, masks, bank):
    """ครึ่งหนึ่งของภาพน้อยหน่าได้ฉากหลังจากภาพ "ไม่ใช่น้อยหน่า" ฝั่งเทรน; mask ว่าง = ไม่เปลี่ยน"""
    m = masks.to(dev).float() / 255; use = (m.mean((1, 2, 3)) > 0) & (torch.rand(len(x), device=dev) < .5)
    bg = bank[torch.randint(len(bank), (len(x),))].to(dev).float() / 255
    return torch.where(use.view(-1, 1, 1, 1), x * m + bg * (1 - m), x)


def train(X, y, k=9, strong=False, size=224, arch="mobilenet_v3_large", bg=None, seed=42):
    """bg = (masks ของทุกภาพใน X, ภาพฉากหลัง)"""
    torch.manual_seed(seed); np.random.seed(seed)
    m = models.get_model(arch, weights="DEFAULT")
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, k); m.to(dev)
    w = 1 / np.bincount(y, minlength=k); crit = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for _ in range(EPOCHS):
        m.train(); p = np.random.permutation(len(y))
        for i in range(0, len(p) - 1, BATCH):
            b = p[i:i + BATCH]; opt.zero_grad(); x = X[b].to(dev).float() / 255
            if bg: x = swap_background(x, bg[0][b], bg[1])
            crit(forward(m, augment(x, strong, size))[0], torch.as_tensor(y[b], device=dev)).backward(); opt.step()
        sch.step()
    return m.eval()


@torch.no_grad()
def predict(m, X, size=224):
    o = [forward(m, F.interpolate(X[i:i + 64].to(dev).float() / 255, size, mode="bilinear")) for i in range(0, len(X), 64)]
    return torch.cat([a.softmax(1).cpu() for a, _ in o]).numpy(), torch.cat([b.cpu() for _, b in o]).numpy()


def centroids(e, y):
    c = np.stack([e[y == i].mean(0) for i in range(8)]); return c / np.linalg.norm(c, axis=1, keepdims=True)


def thumbs(X):
    a = F.interpolate(X.float().mean(1, keepdim=True), 24, mode="area").flatten(1); a -= a.mean(1, keepdim=True); return F.normalize(a, dim=1).numpy()


def clean(classes, fs, y, fold, pos):
    """ml/clean_use.csv: ตัดภาพ drop, เพิ่มภาพ Dataset_New3 และให้ภาพจากรูปหรือผู้ถ่ายเดียวกัน (group) อยู่ fold เดียว"""
    with open(ROOT / "ml/clean_use.csv", encoding="utf-8") as h: use = {ROOT / r["path"]: r for r in csv.DictReader(h)}
    new = [p for p, r in use.items() if "Dataset_New3" in p.parts and r["use"] == "keep"]; first = {}
    rows = [r for r in zip(fs, y, fold, pos) if use.get(r[0], {"use": "keep"})["use"] == "keep"]
    order = {g: i for i, g in enumerate(dict.fromkeys(use[p]["group"] or p.name for p in new))}
    rows += [(p, classes.index("Healthy_Fruit"), order[use[p]["group"] or p.name] % 5, 10_000 + 10 * i) for i, p in enumerate(new)]
    return zip(*[(p, c, first.setdefault(use[p]["group"], f) if p in use and use[p]["group"] else f, q) for p, c, f, q in rows])


def dataset(side=256, cleaned=False):
    classes = sorted(d.name for d in (ROOT / "Dataset_Clean").iterdir() if d.is_dir()); fs, y, fold, pos = [], [], [], []
    for i, c in enumerate(classes):
        f = images(ROOT / "Dataset_Clean" / c); n = len(f); o = np.random.RandomState(42 + i).permutation(BLOCKS)
        fs += f; y += [i] * n; fold += [int(o[b * BLOCKS // n] % 5) for b in range(n)]; pos += range(n)
    if cleaned: fs, y, fold, pos = clean(classes, fs, y, fold, pos)
    neg = [images(NEW / s / "Not_Custard_Apple") for s in NEG_SOURCES]
    return classes, fs, load(fs, side), np.array(y), np.array(fold), np.array(pos), load(sum(neg, []), side), np.repeat(range(5), [len(v) for v in neg])


def train_mask(y, fold, pos, T, f):
    """ตัดภาพเทรนที่อยู่ติดขอบช่วง (GAP ภาพ) หรือหน้าตาแทบเหมือนภาพทดสอบ"""
    te = fold == f; tr = ~te
    for c in range(8):
        a = np.where((y == c) & te)[0]; b = np.where((y == c) & tr)[0]
        tr[b[np.abs(pos[b][:, None] - pos[a][None]).min(1) <= GAP]] = False
    tr[tr] = (T[tr] @ T[te].T).max(1) < DUP
    return tr


def new2(role):
    """ภาพจาก Dataset_New2 ที่คัดด้วยตาแล้ว (ml/new2_use.csv): (ไฟล์, fold ที่ต้องกันไว้)"""
    rows = [l.split(",") for l in (ROOT / "ml/new2_use.csv").read_text().splitlines()[1:]]
    rows = [x for x in rows if x[1] == role]; return [ROOT / "Dataset_New2" / x[0] for x in rows], np.array([int(x[2]) for x in rows])


def new4():
    """พุ่มใบน้อยหน่าบนต้นที่คัดแล้ว (ml/new4_use.csv): (ไฟล์, fold ที่ต้องกันไว้) ภาพที่ซ้ำกับชุด lock ถูกตัดออกแล้ว"""
    with open(ROOT / "ml/new4_use.csv", encoding="utf-8") as h: rows = [r for r in csv.DictReader(h) if r["use"] == "keep"]
    return [ROOT / "Dataset_New4" / r["path"] for r in rows], np.array([int(r["fold"]) for r in rows])


def load_masks(fs):
    """ml/.masks/<คลาส>/<ชื่อไฟล์>.png จาก ml/foreground_mask.swift; ภาพที่ไม่มี mask ได้ mask ว่าง"""
    def one(p):
        q = ROOT / "ml/.masks" / p.parent.name / (p.name + ".png")
        return np.asarray(Image.open(q).convert("L").resize((256, 256), Image.BILINEAR)) if q.exists() else np.zeros((256, 256), np.uint8)
    return torch.from_numpy(np.stack([one(p) for p in fs]))[:, None]


def setup(arm):
    cfg = dict(ARMS[arm]); size = cfg.get("size", 224); bg = cfg.pop("bg", False); cfg["new2"] = cfg.get("new2", False); cfg["clean"] = cfg.get("clean", False); cfg["new4"] = cfg.get("new4", False); side = size * 256 // 224
    return cfg, size, side, bg


def cv(arm, seed=42):
    cfg, size, side, bg = setup(arm); extra = cfg.pop("new2"); cleaned = cfg.pop("clean"); wide = cfg.pop("new4"); out = ROOT / f"ml/results/cv_{arm}_s{seed}.npz"
    classes, fs, X, y, fold, pos, N, src = dataset(side, cleaned); T = thumbs(X if side == 256 else load(fs)); M = load_masks(fs) if bg else None
    (nf, nfold), (lf, _) = new2("neg"), new2("leaf"); N2, L2 = load(nf, side), load(lf, side)
    W4, wfold = (load(new4()[0], side), new4()[1]) if cleaned else (X[:0], np.array([]))
    ext = {"kolhar_healthy": load(images(NEW / "Figshare_Kolhar_2025/Healthy_Leaves"), side), "soursop_fruit": load(images(NEW / "Roboflow_Soursop/Not_Custard_Apple"), side)}
    res = dict(np.load(out)) if out.exists() else {"classes": classes, "files": [f"{p.parent.name}/{p.name}" for p in fs], "y": y, "fold": fold, "src": src, "neg_sources": NEG_SOURCES}
    for f in range(5):
        if f"{f}/test/p" in res: continue
        t = time.time(); tr = train_mask(y, fold, pos, T, f); te = fold == f; nt = src != f; k = cfg.get("k", 9)
        assert not (tr & te).any() and tr.sum() > 1500 and len(set(y[tr])) == 8
        Xa, ya = (X[tr], y[tr]) if k == 8 else (torch.cat([X[tr], N[nt]]), np.r_[y[tr], np.full(nt.sum(), NEG)])
        if extra: Xa, ya = torch.cat([Xa, N2[nfold != f], L2]), np.r_[ya, np.full((nfold != f).sum(), NEG), np.full(len(L2), 4)]  # 4 = Healthy_Leaves
        if wide: Xa, ya = torch.cat([Xa, W4[wfold != f]]), np.r_[ya, np.full((wfold != f).sum(), 4)]
        m = train(Xa, ya, **cfg, seed=seed, bg=(torch.cat([M[tr], torch.zeros(len(ya) - tr.sum(), 1, 256, 256, dtype=torch.uint8)]), N[nt]) if bg else None)
        C = centroids(predict(m, X[tr], size)[1], y[tr])
        for name, S in {"test": X[te], "neg": N[~nt], "neg2": N2[nfold == f], "wide": W4[wfold == f], **ext}.items():
            if not len(S): continue
            p, e = predict(m, S, size); res[f"{f}/{name}/p"] = p; res[f"{f}/{name}/sim"] = (e @ C.T).max(1)
        (ROOT / "ml/.models").mkdir(exist_ok=True); torch.save({"state_dict": m.state_dict(), "centroids": C}, ROOT / f"ml/.models/{arm}_s{seed}_f{f}.pt")
        tmp = out.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **res); os.replace(tmp, out)  # Colab หลุดกลางการเขียนแล้วไฟล์เดิมไม่พัง
        print(f"{arm} s{seed} fold {f}: train {tr.sum()} test {te.sum()} acc {(res[f'{f}/test/p'].argmax(1) == y[te]).mean():.4f} {time.time() - t:.0f}s", flush=True)


def final(arm):
    sys.path.insert(0, str(Path(__file__).parent)); from export_onnx import NacareOnnxWrapper
    cfg, size, side, bg = setup(arm); extra = cfg.pop("new2"); wide = cfg.pop("new4"); classes, fs, X, y, _, _, N, _ = dataset(side, cfg.pop("clean")); neg = cfg.get("k", 9) == 9; names = classes + ["Not_Custard_Apple"] * neg
    W = ROOT / f"ml/weights_{arm}"; W.mkdir(exist_ok=True)
    Xa, ya = (torch.cat([X, N]), np.r_[y, np.full(len(N), NEG)]) if neg else (X, y)
    if extra: N2, L2 = load(new2("neg")[0], side), load(new2("leaf")[0], side); Xa, ya = torch.cat([Xa, N2, L2]), np.r_[ya, np.full(len(N2), NEG), np.full(len(L2), 4)]
    if wide: W4 = load(new4()[0], side); Xa, ya = torch.cat([Xa, W4]), np.r_[ya, np.full(len(W4), 4)]
    m = train(Xa, ya, **cfg, bg=(torch.cat([load_masks(fs), torch.zeros(len(ya) - len(y), 1, 256, 256, dtype=torch.uint8)]), N) if bg else None)
    C = centroids(predict(m, X, size)[1], y); m.cpu()
    torch.save({"arch": cfg.get("arch", "mobilenet_v3_large"), "image_size": size, "classes": names, "state_dict": m.state_dict()}, W / "nacare_cls.pt")
    torch.onnx.export(NacareOnnxWrapper(m).eval(), torch.randn(1, 3, size, size), str(W / "nacare_cls.onnx"), input_names=["image"], output_names=["logits", "embedding", "cams"], dynamic_axes={"image": {0: "batch"}}, opset_version=17, dynamo=False)
    (W / "class_names.json").write_text(json.dumps(names, ensure_ascii=False, indent=2))
    (W / "prototypes.json").write_text(json.dumps({"classes": classes, "threshold": 0.52, "prototypes": C.tolist()})); print("saved", W)


if __name__ == "__main__":
    cv(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 42) if sys.argv[1] == "cv" else final(sys.argv[2])
