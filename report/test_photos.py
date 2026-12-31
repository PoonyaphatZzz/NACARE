"""ทดสอบโมเดลกับรูปใหม่ (ไม่ส่งรูปออกนอกเครื่อง ไม่เรียก Gemini)
วิธีใช้:  uv run --no-project --python 3.12 --with onnxruntime,numpy,pillow report/test_photos.py โฟลเดอร์รูป
รูปที่ไม่ใช่น้อยหน่า  -> ดูบรรทัด "ปฏิเสธได้" ;  รูปน้อยหน่า -> แยกโฟลเดอร์ย่อยตามชื่อคลาส จะนับที่ทายถูกให้"""
import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image, ImageOps

W = Path(__file__).resolve().parent.parent / "ml/weights"
if not W.exists(): W = Path.home() / "NACARE/ml/weights"
P = json.loads((W / "prototypes.json").read_text()); C = json.loads((W / "class_names.json").read_text())
proto, thr = np.array(P["prototypes"], np.float32), P["threshold"]
net = ort.InferenceSession(str(W / "nacare_cls.onnx"), providers=["CPUExecutionProvider"])
M, S = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
n = rejected = known = correct = 0
for p in sorted(Path(sys.argv[1]).rglob("*")):
    if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"): continue
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    x = ((np.asarray(im, np.float32) / 255 - M) / S).transpose(2, 0, 1)[None]
    logit, emb = net.run(["logits", "embedding"], {"image": x})
    q = np.exp(logit[0] - logit[0].max()); q /= q.sum(); sim = float((emb @ proto.T).max()); name = C[int(q.argmax())]
    ok = sim >= thr; n += 1; rejected += not ok
    if p.parent.name in C: known += 1; correct += ok and name == p.parent.name
    print(f"{p.name}: {'น้อยหน่า' if ok else 'ไม่ใช่น้อยหน่า'}  sim={sim:.2f}  {name} {q.max()*100:.1f}%")
print(f"\nทั้งหมด {n} | ปฏิเสธได้ {rejected} ({100*rejected/max(n,1):.1f}%)" + (f" | ทายคลาสถูก {correct}/{known}" if known else ""))
