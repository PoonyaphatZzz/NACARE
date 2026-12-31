"""python ml/heatmap_samples.py  ภาพ Grad-CAM ของโมเดลในแอป จากภาพชุดทดสอบ -> report/heatmap/ (ไม่เข้า git)"""
import numpy as np
import torch
from onnx.reference import ReferenceEvaluator
from PIL import Image, ImageDraw
from torchvision import models

from train_classifier import DATA_DIR, ROOT, WEIGHTS_DIR, build_splits

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def to_input(img):
    a = (np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR), np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1)[None].copy())


def gradcam(model, x):
    feats = model.features(x)
    logits = model.classifier(model.avgpool(feats).flatten(1))
    k = int(logits.argmax())
    grad, = torch.autograd.grad(logits[0, k], feats)
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * feats).sum(1))[0]
    return logits.detach(), k, (cam / cam.max().clamp(min=1e-8)).detach().numpy()


def overlay(img, cam):
    v = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.Resampling.BICUBIC), np.float32) / 255
    color = np.stack([np.clip(1.5 - np.abs(4 * v - c), 0, 1) for c in (3, 2, 1)], -1) * 255
    a = (0.65 * v)[..., None]
    return Image.fromarray((np.asarray(img, np.float32) * (1 - a) + color * a).astype(np.uint8))


def main():
    ckpt = torch.load(WEIGHTS_DIR / "nacare_cls.pt", map_location="cpu", weights_only=True)
    model = models.mobilenet_v3_large()
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    sess = ReferenceEvaluator(str(WEIGHTS_DIR / "nacare_cls.onnx"))

    classes, _, _, test, _ = build_splits(DATA_DIR)
    assert classes == ckpt["classes"]
    results, first, wrong = [], {}, []
    for path, y in test:
        img = Image.open(path).convert("RGB")
        x = to_input(img)
        logits, k, cam = gradcam(model, x)
        # ต้องเป็นโมเดลเดียวกับที่แอปใช้จริง (ตัวรันนี้ช้า จึงเทียบแค่ 3 ภาพแรก)
        if len(results) < 3:
            assert np.allclose(sess.run(["logits"], {"image": x.numpy()})[0], logits.numpy(), atol=1e-3), path
        item = (path, y, k, float(logits.softmax(1)[0, k]), img, cam)
        results.append(item)
        first.setdefault(y, item)
        if k != y:
            wrong.append(item)
    print(f"test {len(results)} ถูก {len(results) - len(wrong)} ผิด {len(wrong)}")

    out = ROOT / "report" / "heatmap"
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("correct", list(first.values())), ("wrong", wrong[:8])):
        if not items:
            continue
        w, h, pad = 360, 360, 34
        sheet = Image.new("RGB", (4 * w, ((len(items) + 1) // 2) * (h + pad)), "white")
        for i, (path, y, k, p, img, cam) in enumerate(items):
            left, top = (i % 2) * 2 * w, (i // 2) * (h + pad)
            small = img.resize((w, h), Image.Resampling.BILINEAR)
            sheet.paste(small, (left, top + pad))
            sheet.paste(overlay(small, cam), (left + w, top + pad))
            ImageDraw.Draw(sheet).text((left + 8, top + 8), f"true: {classes[y]}   AI: {classes[k]} {p:.0%}", fill="black", font_size=18)
        sheet.save(out / f"{name}.jpg", quality=88)
        print(out / f"{name}.jpg")


if __name__ == "__main__":
    main()
