"""Export NACARE 8-class MobileNetV3-Large + normalized embedding extractor to ONNX."""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
CKPT_PATH = WEIGHTS_DIR / "nacare_cls.pt"
PROTO_PATH = WEIGHTS_DIR / "prototypes.pt"
ONNX_PATH = WEIGHTS_DIR / "nacare_cls.onnx"
PROTO_JSON_PATH = WEIGHTS_DIR / "prototypes.json"


class NacareOnnxWrapper(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier

    def forward(self, x: torch.Tensor):
        feats = self.features(x)
        pooled = self.avgpool(feats).flatten(1)
        logits = self.classifier(pooled)
        emb = F.normalize(pooled, dim=1)
        # Grad-CAM ของทุกคลาส: เขียนอนุพันธ์ของ Linear-Hardswish-Linear ตรงๆ เพราะ ONNX Runtime ไม่มี autograd
        fc1, fc2 = self.classifier[0], self.classifier[3]
        h = fc1(pooled)
        slope = torch.where(h <= -3, 0.0, torch.where(h >= 3, 1.0, h / 3 + 0.5))
        grads = (fc2.weight * slope.unsqueeze(1)) @ fc1.weight
        cams = torch.relu((grads @ feats.flatten(2)).reshape(feats.shape[0], -1, feats.shape[2], feats.shape[3]))
        return logits, emb, cams


def main():
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    base = models.mobilenet_v3_large(weights=None)
    base.classifier[3] = nn.Linear(base.classifier[3].in_features, len(classes))
    base.load_state_dict(ckpt["state_dict"])
    base.eval()

    wrapper = NacareOnnxWrapper(base).eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        wrapper,
        dummy,
        str(ONNX_PATH),
        input_names=["image"],
        output_names=["logits", "embedding", "cams"],
        dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}},  # ภาพความร้อนใช้ภาพ 448 อีกรอบ
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported ONNX to {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.2f} MB)")

    if PROTO_PATH.exists():
        p_ckpt = torch.load(PROTO_PATH, map_location="cpu", weights_only=True)
        PROTO_JSON_PATH.write_text(
            json.dumps(
                {
                    "classes": p_ckpt["classes"],
                    "threshold": 0.52,
                    "prototypes": p_ckpt["prototypes"].tolist(),
                }
            ),
            encoding="utf-8",
        )
        print(f"Exported prototypes JSON to {PROTO_JSON_PATH}")


if __name__ == "__main__":
    main()
