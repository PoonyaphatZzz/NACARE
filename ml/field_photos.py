"""python ml/field_photos.py Dataset_Field1   จัดรูปจากสวนจริง แล้วกันชุดทดสอบไว้ก่อนใช้รูปทำอย่างอื่น (ไม่แก้ ไม่ย้าย ไม่ลบรูป)
python ml/field_photos.py --check         ตรวจตัวสคริปต์เองด้วยรูปที่สร้างขึ้น

ต้องมี Dataset_Field1/trees.csv ที่พิมพ์ตามใบลงสวน หนึ่งแถวต่อหนึ่งช่วงรูป:
  tree,first,last,part,label,confirmed_by
  5,DSC_0123,DSC_0128,ใบ,Leaf spot on Leaves,เจ้าของสวน
รูปหน้าจอ iPad ที่เขียนเลขต้นไม่ต้องใส่ รูปทั้งต้นแยกบรรทัดและเว้น label
ไม่รู้ชื่อโรคให้เว้น label ยังไม่มีคนยืนยันให้เว้น confirmed_by ห้ามเดา
ได้ photos.csv: split = test (ห้ามใช้เทรนหรือเลือกวิธี) | other | wait (ยังไม่มีชื่อโรคที่ยืนยัน)"""
import csv, hashlib, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"Anthracnose", "Blank Canker", "Diplodia Rot", "Healthy_Fruit", "Healthy_Leaves", "Leaf spot on Leaves", "Leaf spot on fruit", "Mealy Bug", "Other"}
PHOTO, RAW = {".jpg", ".jpeg", ".png"}, {".nef", ".cr2", ".cr3", ".arw", ".raf", ".dng", ".orf", ".rw2", ".heic"}
NEAR = 6  # shortcut: รูปซ้ำวัดจากลายหยาบ 64 จุดเท่านั้น รูปต้นเดียวกันคนละมุมจะไม่ถูกจับ จึงต้องพึ่งเลขต้น


def number(name):
    """DSC_0123 -> ("DSC_", 123) ใช้เลขชุดท้ายของชื่อไฟล์"""
    m = re.fullmatch(r"(.*?)(\d+)\D*", Path(name.strip()).stem)
    return (m[1].upper(), int(m[2])) if m else (name.strip().upper(), 0)


def read_trees(path):
    rows = []
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8-sig")), 2):
        r = {k: (v or "").strip() for k, v in r.items() if k}; a = number(r["first"]); b = number(r["last"] or r["first"])
        if not r["tree"]: sys.exit(f"trees.csv บรรทัด {i}: ไม่มีเลขต้น")
        if a[0] != b[0] or a[1] > b[1]: sys.exit(f"trees.csv บรรทัด {i}: ช่วงไฟล์ {r['first']} ถึง {r['last']} ไม่เรียงกัน ถ้ากล้องนับวนใหม่ให้แยกเป็นสองบรรทัด")
        if r["label"] and r["label"] not in LABELS: sys.exit(f"trees.csv บรรทัด {i}: ไม่รู้จัก {r['label']} ใช้ได้เฉพาะ {', '.join(sorted(LABELS))}")
        rows.append({**r, "pre": a[0], "a": a[1], "b": b[1]})
    return rows


def look(path, issue):
    with Image.open(path) as im:
        size, taken = im.size, im.getexif().get(306, ""); im.draft("RGB", (1024, 1024)); im.thumbnail((1600, 1600)); rgb = ImageOps.exif_transpose(im).convert("RGB")
    g = np.asarray(rgb.convert("L").resize((9, 8)), int)
    return {"width": size[0], "height": size[1], "taken": taken, "issue": issue(rgb) or "", "bits": (g[:, 1:] > g[:, :-1]).ravel()}


def split(photos, old):
    """แบ่งทั้งต้น ไม่แบ่งทีละรูป และต้นที่มีรูปซ้ำกันไปด้วยกัน; อย่างน้อยครึ่งหนึ่งของต้นในแต่ละโรคเป็นชุดทดสอบ ต้นที่แบ่งไปแล้วไม่ย้ายฝั่ง"""
    up = {p["tree"]: p["tree"] for p in photos}
    def top(t):
        while up[t] != t: t = up[t]
        return t
    for p in photos:
        if p["same_as"]: up[top(p["tree"])] = top(p["same_tree"])
    of = defaultdict(set)
    for p in photos:
        if p["tree"] and p["label"] and p["confirmed_by"]: of[p["label"]].add(top(p["tree"]))
    side = {}
    for t, s in old.items():
        if t in up and (s == "test" or top(t) not in side): side[top(t)] = s
    for _, trees in sorted(of.items(), key=lambda x: (len(x[1]), x[0])):  # โรคที่มีน้อยเลือกก่อน
        need = (len(trees) + 1) // 2 - sum(side.get(t) == "test" for t in trees)
        for t in sorted((t for t in trees if t not in side), key=lambda t: hashlib.sha1(t.encode()).hexdigest()):
            side[t] = "test" if need > 0 else "other"; need -= 1
    for p in photos: p["split"] = side.get(top(p["tree"]), "wait") if p["tree"] and p["label"] and p["confirmed_by"] else "wait"


def run(folder, issue):
    folder = Path(folder); out = folder / "photos.csv"; trees = read_trees(folder / "trees.csv"); photos, bad, old = [], [], {}
    if out.exists(): old = {r["tree"]: r["split"] for r in csv.DictReader(open(out, encoding="utf-8-sig")) if r["split"] != "wait"}
    files = sorted(f for f in folder.rglob("*") if f.is_file() and not f.name.startswith("."))
    for f in files:
        if f.suffix.lower() not in PHOTO: continue
        pre, n = number(f.name); hit = [r for r in trees if r["pre"] == pre and r["a"] <= n <= r["b"]]
        if len({r["tree"] for r in hit}) > 1: sys.exit(f"{f.name} อยู่ในช่วงของหลายต้น: {', '.join(r['tree'] for r in hit)}")
        r = hit[0] if hit else {}
        try: seen = look(f, issue)
        except (UnidentifiedImageError, OSError): bad.append(f.name); continue
        p = {"file": str(f.relative_to(folder)), **{k: r.get(k, "") for k in ("tree", "part", "label", "confirmed_by")}, **seen}
        twin = next((q for q in photos if (q["bits"] != p["bits"]).sum() <= NEAR), None)
        photos.append({**p, "same_as": twin["file"] if twin else "", "same_tree": twin["tree"] if twin else ""})
    split(photos, old)
    cols = ["file", "tree", "part", "label", "confirmed_by", "split", "issue", "same_as", "taken", "width", "height"]
    with open(out, "w", newline="", encoding="utf-8-sig") as h: w = csv.DictWriter(h, cols, extrasaction="ignore"); w.writeheader(); w.writerows(photos)
    return photos, bad, [f.name for f in files if f.suffix.lower() in RAW]


def report(photos, bad, raw):
    print(f"รูปที่อ่านได้ {len(photos)} | ยังไม่มีเลขต้น {sum(not p['tree'] for p in photos)} | เบลอหรือมืด {sum(bool(p['issue']) for p in photos)} | คล้ายรูปก่อนหน้า {sum(bool(p['same_as']) for p in photos)}")
    if bad: print("เปิดไม่ได้:", ", ".join(bad))
    if raw: print(f"ไฟล์ RAW หรือ HEIC {len(raw)} ไฟล์ยังไม่ได้อ่าน ถ้าไม่มี JPG คู่กัน ให้แปลงก่อน")
    print(f"{'โรค':24s} ต้นทดสอบ / ต้นอื่น / รูปทดสอบ")
    for l in sorted({p["label"] for p in photos if p["split"] != "wait"}):
        t = lambda s: len({p["tree"] for p in photos if p["label"] == l and p["split"] == s}); print(f"{l:24s} {t('test'):3d} / {t('other'):3d} / {sum(p['label'] == l and p['split'] == 'test' for p in photos):3d}")
    print("รอชื่อโรคที่ยืนยัน:", sum(p["split"] == "wait" for p in photos), "รูป")


def check():
    import tempfile
    rng = np.random.default_rng(1); d = Path(tempfile.mkdtemp())
    def save(name, seed=None): Image.fromarray((np.random.default_rng(seed) if seed is not None else rng).integers(0, 255, (8, 9, 3), np.uint8)).resize((900, 800), Image.Resampling.BICUBIC).save(d / name)
    for i in range(1, 21): save(f"DSC_{i:04d}.JPG")
    save("DSC_0030.JPG", 7); save("IMG_0001.jpg", 7); (d / "DSC_0099.JPG").write_bytes(b"x"); (d / "DSC_0001.NEF").write_bytes(b"x")
    head = "tree,first,last,part,label,confirmed_by\n"; rows = [f"{t},DSC_{2 * t - 1:04d},DSC_{2 * t:04d},ใบ,{'Leaf spot on Leaves' if t < 6 else 'Healthy_Leaves'},{'' if t == 9 else 'x'}\n" for t in range(1, 10)]
    rows += ["10,DSC_0030,,ผล,Mealy Bug,x\n", "11,IMG_0001,,ผล,Mealy Bug,x\n"]; (d / "trees.csv").write_text(head + "".join(rows), encoding="utf-8")
    ps, bad, raw = run(d, lambda _: None); of = defaultdict(set)
    for p in ps: of[p["tree"]].add(p["split"])
    assert bad == ["DSC_0099.JPG"] and raw == ["DSC_0001.NEF"] and len(ps) == 22
    assert all(len(s) == 1 for s in of.values()), "ต้นเดียวกันต้องอยู่ฝั่งเดียว"
    assert of["10"] == of["11"] == {"test"} and of["9"] == of[""] == {"wait"}, of  # รูปซ้ำไปด้วยกัน, ไม่ยืนยันหรือไม่มีเลขต้นต้องรอ
    n = lambda l: Counter(next(iter(of[str(t)])) for t in l); assert n(range(1, 6)) == {"test": 3, "other": 2} and n(range(6, 9)) == {"test": 2, "other": 1}
    (d / "trees.csv").write_text(head + "".join(rows) + "12,DSC_0019,DSC_0020,ใบ,Leaf spot on Leaves,x\n", encoding="utf-8"); again = {p["tree"]: p["split"] for p in run(d, lambda _: None)[0]}
    assert all(again[t] == next(iter(s)) for t, s in of.items() if t), "เพิ่มต้นใหม่แล้วต้นเดิมต้องไม่ย้ายฝั่ง"
    for wrong in ("1,DSC_0005,DSC_0002,ใบ,,\n", "1,DSC_0001,,ใบ,ใบจุด,\n"):
        (d / "trees.csv").write_text(head + wrong, encoding="utf-8")
        try: run(d, lambda _: None)
        except SystemExit: continue
        raise AssertionError(wrong)
    print("ผ่าน")


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    if sys.argv[1] == "--check": check()
    else:
        sys.path.insert(0, str(ROOT / "backend")); import main
        report(*run(sys.argv[1], main.photo_issue))
