"""python ml/stress_test.py ARM [SEED]  ทดสอบโมเดลของแต่ละ fold กับภาพที่ fold นั้นไม่เคยเห็น หลังดัดแปลงภาพ -> ml/results/stress_ARM_sSEED.json
ตอบสองคำถาม: โมเดลดูแผลหรือฉากหลัง และภาพไกล เบลอ มืดแค่ไหนจึงเริ่มพลาด"""
import json, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
import experiment_9class as E
from analyze_cv import SICK

arm, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 42
cfg, size, side, _ = E.setup(arm); cfg.pop("new2"); cleaned = cfg.pop("clean"); cfg.pop("new4"); assert side == 256, "mask เตรียมไว้ที่ 256"
classes, fs, X, y, fold, _, N, src = E.dataset(side, cleaned); M = E.load_masks(fs); has = (M.flatten(1).float().mean(1) > 0).numpy()
gauss = lambda x, s: F.conv2d(F.pad(x, (3 * s,) * 4, mode="reflect").flatten(0, 1)[:, None], k(s)).view(x.shape)
def k(s): g = torch.exp(-torch.arange(-3 * s, 3 * s + 1).float() ** 2 / (2 * s * s)); g /= g.sum(); return (g[:, None] * g)[None, None]
def far(x, n): return F.interpolate(F.interpolate(x, n, mode="area"), side, mode="bilinear")
CASES = {
    "ภาพเดิม": lambda x, m, b: x,
    "เปลี่ยนฉากหลังเป็นสีเทา": lambda x, m, b: x * m + .5 * (1 - m),
    "เปลี่ยนฉากหลังเป็นภาพอื่น": lambda x, m, b: x * m + b * (1 - m),
    "ลบน้อยหน่า เหลือแต่ฉากหลัง": lambda x, m, b: x * (1 - m) + .5 * m,
    **{f"รายละเอียดเหลือ {n} พิกเซล": (lambda x, m, b, n=n: far(x, n)) for n in (112, 56, 28, 14)},
    **{f"เบลอ sigma {s}": (lambda x, m, b, s=s: gauss(x, s)) for s in (1, 2, 4)},
    **{f"ความสว่าง {int(v * 100)}%": (lambda x, m, b, v=v: x * v) for v in (.6, .35, .2)},
}
rng = np.random.default_rng(0); hit = {c: np.zeros((8, 2)) for c in CASES}; rejected = dict.fromkeys(CASES, 0)
for f in range(5):
    m = models.get_model(cfg.get("arch", "mobilenet_v3_large")); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 9)
    m.load_state_dict(torch.load(E.ROOT / f"ml/.models/{arm}_s{seed}_f{f}.pt", map_location="cpu", weights_only=False)["state_dict"]); m.to(E.dev).eval()
    i = np.where((fold == f) & has)[0]; x, mk = X[i].float() / 255, M[i].float() / 255; b = N[rng.choice(np.where(src == f)[0], len(i))].float() / 255
    for c, fn in CASES.items():
        q = E.predict(m, (fn(x, mk, b).clamp(0, 1) * 255).round().byte(), size)[0].argmax(1); rejected[c] += int((q == 8).sum())
        for j in range(8): hit[c][j] += (q[y[i] == j] == j).sum(), (y[i] == j).sum()
n = sum(v[1] for v in hit["ภาพเดิม"]); out = {c: {"recall6": float((h[SICK, 0] / h[SICK, 1]).mean()), "rejected": rejected[c] / n, "recall": dict(zip(classes, (h[:, 0] / h[:, 1]).round(3).tolist()))} for c, h in hit.items()}
(E.ROOT / f"ml/results/stress_{arm}_s{seed}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for c, o in out.items(): print(f"{o['recall6']:.3f} คัดออก {o['rejected']:.3f} {c}  {list(o['recall'].values())}")
