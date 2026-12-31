"""ตรวจโมเดล 3 ตัวช่วยกัน (เฉลี่ยความน่าจะเป็น) ด้วยวิธีเตรียมภาพเดียวกับแอป รันบน Colab
  mem    แรมและเวลาของแอปเมื่อโหลด 3 โมเดล (ใช้โมเดลในแอป 3 ชุดแทน)
  lock   ทดสอบชุด lock_* ครั้งเดียว -> ml/results/lock_ensemble.json (มีไฟล์แล้วจะไม่รันซ้ำ)
"""
import json, random, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "ml")]
import main as app

ARMS = ["clean_base8", "clean_neg9", "clean_data2"]
SICK = (0, 1, 2, 5, 6, 7)
OUT = ROOT / "ml/results/lock_ensemble.json"


def session(path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def rss():
    return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) / 1024


def mem():
    from google import genai  # แอปโหลดตัวนี้ตอนถาม Gemini
    from io import BytesIO
    b = BytesIO(); Image.fromarray(np.random.default_rng(0).integers(0, 255, (3000, 4000, 3), dtype=np.uint8)).save(b, "JPEG")
    app.predict_local(b.getvalue()); one = rss()
    more = [session(app.ONNX_PATH) for _ in range(2)]; x = app.preprocess_rgb(Image.new("RGB", (224, 224)))
    for m in more: m.run(None, {"image": x})
    t = time.time(); [m.run(None, {"image": x}) for m in more for _ in range(20)]
    app.predict_local(b.getvalue()); three = rss()
    print(f"แรม 1 โมเดล {one:.0f} MB, 3 โมเดล {three:.0f} MB, เวลาเพิ่ม {(time.time() - t) / 20 * 1000:.0f} ms ต่อภาพบนเครื่องนี้")
    assert three < 450, "แรมเกิน 450 MB เสี่ยงล่มบน Render ฟรี (512 MB)"


def rule(p, sim):
    """คำตอบที่ผู้ใช้เห็น ตามเกณฑ์ของแอป: other = ไม่ใช่น้อยหน่า, unsure = ไม่มั่นใจ, นอกนั้นเลขคลาส"""
    return "other" if sim < app.OOD_THRESH or p.argmax() == 8 else "unsure" if p.max() < .65 else int(p.argmax())


def ensemble():
    M = [session(ROOT / f"ml/weights_{a}/nacare_cls.onnx") for a in ARMS]
    C = np.array(json.loads((ROOT / "ml/weights_clean_data2/prototypes.json").read_text())["prototypes"], dtype=np.float32)
    def one(path):
        with Image.open(path) as im: x = app.preprocess_rgb(ImageOps.exif_transpose(im).convert("RGB"))
        o = [m.run(["logits", "embedding"], {"image": x}) for m in M]
        p = np.mean([np.pad(app.softmax_np(l[0]), (0, 9 - l.shape[1])) for l, _ in o], axis=0)
        return p, float((o[2][1] @ C.T).max())  # ค่าความคล้ายใช้ของ data2 เหมือนตอนวัดใน combine_cv.py
    return one


def current(path):
    r = app.predict_local(Path(path).read_bytes())
    return "other" if not r["is_custard_apple"] else "unsure" if r["low_confidence"] else app.CLASS_NAMES.index(r["disease_id"])


def lock():
    import experiment_9class as E  # โหลดตรงนี้เพราะดึง torch ซึ่งแอปจริงไม่ใช้ จะทำให้วัดแรมใน mem ผิด
    assert not OUT.exists(), "ชุดล็อกใช้ไปแล้ว ห้ามรันซ้ำ"
    new = ensemble(); names = app.CLASS_NAMES
    # ภาพที่เคยเทรนต้องตอบถูกก่อน ไม่งั้นแปลว่าโค้ดพัง ไม่ใช่โมเดลแย่ และจะเสียชุดล็อกฟรี
    train = [(p, i) for i, c in enumerate(names) for p in random.Random(0).sample(E.images(ROOT / "Dataset_Clean" / c), 20)]
    ok = np.mean([new(p)[0].argmax() == i for p, i in train]); print(f"ภาพที่เคยเทรน ถูก {ok:.3f}"); assert ok >= .9, "โมเดลหรือโค้ดผิดปกติ หยุดก่อนใช้ชุดล็อก"
    (cf, cg), (nf, _) = E.new2("lock_custard"), E.new2("lock_neg")
    res = {str(p.relative_to(ROOT)): {"set": s, "new": rule(*new(p)), "old": current(p)} for p, s in [(p, "fruit" if g == 1 else "plant") for p, g in zip(cf, cg)] + [(p, "citrus") for p in nf]}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=0))
    n = lambda s, who, f: sum(f(r[who]) for r in res.values() if r["set"] == s); N = lambda s: sum(r["set"] == s for r in res.values())
    other, unsure, shown = lambda a: a == "other", lambda a: a == "unsure", lambda a: not isinstance(a, str)
    sick = lambda a: shown(a) and a in SICK
    for s in ("fruit", "plant", "citrus"):
        for who in ("old", "new"): print(f"{s:7s} {who}: ทั้งหมด {N(s)}  ไม่ใช่น้อยหน่า {n(s, who, other)}  ไม่มั่นใจ {n(s, who, unsure)}  ให้คำตอบ {n(s, who, shown)} (เป็นโรค {n(s, who, sick)})")
    c = {"1 ส้มหลุดไม่มากกว่าเดิมและไม่เกิน 1/3": n("citrus", "new", shown) <= min(n("citrus", "old", shown), N("citrus") / 3),
         "2 ผลน้อยหน่าถูกปัดทิ้งไม่เกิน 20%": n("fruit", "new", other) <= .2 * N("fruit"),
         "3 ใบ/ทั้งต้นถูกปัดทิ้งไม่เกิน 1/3": n("plant", "new", other) <= N("plant") / 3}
    for k, v in c.items(): print("ผ่าน" if v else "ไม่ผ่าน", k)
    print("สรุป:", "ผ่าน" if all(c.values()) else "ไม่ผ่าน ใช้โมเดลเดิม")


if __name__ == "__main__":
    {"mem": mem, "lock": lock}[sys.argv[1]]()
