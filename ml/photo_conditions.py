"""python ml/photo_conditions.py  ภาพสภาพแย่ทำให้คำตอบเปลี่ยนไหม เทียบกับคำตอบของภาพเดิม (ไม่เรียก Gemini)
วัดความคงที่ของคำตอบ ไม่ใช่ความแม่น เพราะโมเดลในแอปเคยเห็นภาพส่วนใหญ่ตอนเทรน"""
import csv, io, random, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import main


def jpeg(im, side=None, q=90):
    im = im.copy()
    if side: im.thumbnail((side, side))
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return b.getvalue()


def far(im, k):  # ตัวแบบเล็กลง: ย่อแล้ววางบนพื้นที่เบลอจากภาพเดียวกัน
    bg = im.filter(ImageFilter.GaussianBlur(max(im.size) / 12)); s = im.resize((int(im.width * k), int(im.height * k)))
    bg.paste(s, ((im.width - s.width) // 2, (im.height - s.height) // 2)); return bg


COND = {
    "ย่อ 1024 q85": lambda i: jpeg(i, 1024, 85), "ย่อ 768 q80": lambda i: jpeg(i, 768, 80), "ย่อ 480 q70": lambda i: jpeg(i, 480, 70), "บีบแรง q25": lambda i: jpeg(i, 768, 25),
    "สว่าง 60%": lambda i: jpeg(ImageEnhance.Brightness(i).enhance(.6)), "สว่าง 35%": lambda i: jpeg(ImageEnhance.Brightness(i).enhance(.35)), "สว่าง 20%": lambda i: jpeg(ImageEnhance.Brightness(i).enhance(.2)),
    "แสงจ้า 160%": lambda i: jpeg(ImageEnhance.Brightness(i).enhance(1.6)), "แสงจ้า 220%": lambda i: jpeg(ImageEnhance.Brightness(i).enhance(2.2)),
    "เบลอน้อย": lambda i: jpeg(i.filter(ImageFilter.GaussianBlur(max(i.size) / 300))), "เบลอกลาง": lambda i: jpeg(i.filter(ImageFilter.GaussianBlur(max(i.size) / 130))), "เบลอมาก": lambda i: jpeg(i.filter(ImageFilter.GaussianBlur(max(i.size) / 60))),
    "เอียง 20°": lambda i: jpeg(i.rotate(20, Image.BICUBIC, fillcolor=(110, 110, 110))), "เอียง 90°": lambda i: jpeg(i.rotate(90, expand=True)), "กลับหัว": lambda i: jpeg(i.rotate(180)),
    "ไกล 1/2": lambda i: jpeg(far(i, .5)), "ไกล 1/4": lambda i: jpeg(far(i, .25)), "ซูม 2 เท่า": lambda i: jpeg(i.crop((i.width // 4, i.height // 4, i.width * 3 // 4, i.height * 3 // 4))),
}


def photos(n=10):
    sc = {}
    for r in csv.DictReader(open(ROOT / "ml/scenes.csv", encoding="utf-8")):
        if (ROOT / "Dataset_Clean" / r["file"]).exists(): sc.setdefault((r["file"].split("/")[0], r["scene"]), []).append(r["file"])
    rng = random.Random(21); out = []
    for c in main.CLASS_NAMES:
        ks = [k for k in sc if k[0] == c]; rng.shuffle(ks); out += [rng.choice(sc[k]) for k in ks[:n]]
    return out


def look(data):
    r = main.predict_local(data); ok = r["is_custard_apple"] and not r["low_confidence"]
    return r["disease_id"] if ok else "?", main.confidence_level(r["disease_id"], r["confidence_pct"]) if ok else "unsure", r["photo_issue"]


def one(f):
    im = ImageOps.exif_transpose(Image.open(ROOT / "Dataset_Clean" / f)).convert("RGB"); im.thumbnail((1600, 1600))
    return look(jpeg(im, q=95)), {n: look(g(im)) for n, g in COND.items()}


if __name__ == "__main__":
    fs = photos()
    with ThreadPoolExecutor(3) as e: R = [r for r in e.map(one, fs) if r[0][0] != "?"]
    print(f"{len(R)} ภาพที่ภาพเดิมได้คำตอบ (จาก {len(fs)})\n{'สภาพ':16s} เหมือนเดิม | เปลี่ยนโรค (ในนั้นขึ้นมั่นใจ) | ไม่แน่ใจ/ปัดทิ้ง | แอปเตือนภาพ | เปลี่ยนโรคโดยไม่เตือน")
    for n in COND:
        c = Counter()
        for (d, _, _), r in R:
            x, lvl, iss = r[n]; c["same"] += x == d; c["un"] += x == "?"; bad = x not in ("?", d); c["bad"] += bad; c["badhigh"] += bad and lvl == "high"; c["warn"] += bool(iss); c["badsilent"] += bad and not iss
        print(f"{n:16s} {c['same']:3d} | {c['bad']:3d} ({c['badhigh']}) | {c['un']:3d} | {c['warn']:3d} | {c['badsilent']}")
