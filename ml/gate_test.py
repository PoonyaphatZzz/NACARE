"""ทดลองด่าน Gemini กันภาพที่ไม่ใช่น้อยหน่า (เกณฑ์อยู่ใน ml/results/README.md) ไม่ใช้ชุด lock_*
  pick        เลือกภาพที่โมเดลในแอปปล่อยผ่านด้วยความมั่นใจ >= 65% -> ml/gate_photos.csv
  dev | test  ส่งให้ Gemini ด้วยฟังก์ชันเดียวกับแอป -> ml/results/gate_<ชุด>.csv (ทำต่อจากที่ค้างได้ หยุดเมื่อโควตาหมด)
"""
import csv, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import main

EXT = {".jpg", ".jpeg", ".png", ".webp"}
PHOTOS = ROOT / "ml/gate_photos.csv"
rows = lambda p: list(csv.DictReader(open(ROOT / p, encoding="utf-8")))
files = lambda d: sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / d).rglob("*") if p.suffix.lower() in EXT)


NEW3 = {f.split("/")[-1]: f for f in files("Dataset_New3")}
path = lambda f: f"Dataset_Clean/{f}" if (ROOT / "Dataset_Clean" / f).exists() else NEW3[f.split("/")[-1]]


def pools():
    """กลุ่ม -> (ต้องผ่าน/ต้องกัน/รายงานแยก, จำนวนที่ต้องการ, ไฟล์)"""
    scene = {}
    for r in rows("ml/scenes.csv"): scene.setdefault((r["file"].split("/")[0], r["scene"]), []).append(r["file"])
    rng = random.Random(7)
    for c in main.CLASS_NAMES:  # หนึ่งภาพต่อฉาก
        yield c, "pass", 5, [path(rng.choice(v)) for (k, _), v in sorted(scene.items()) if k == c]
    yield "on_tree", "pass", 10, ["Dataset_New4/" + r["path"] for r in rows("ml/new4_use.csv") if r["use"] == "keep"]
    yield "atemoya", "pass", 6, files("Dataset_New2/iNaturalist_Atemoya")
    neg = [r["filename"] for r in rows("ml/new2_use.csv") if r["role"] == "neg"]
    for k, n in (("Guava", 10), ("Mango", 10), ("Soursop", 7)):
        yield k.lower(), "block", n, ["Dataset_New2/" + f for f in neg if f.startswith(f"GBIF_{k}/")]
    for k, n in (("Zenodo_FieldVitis", 7), ("Zenodo_GuavaPsyllid", 5), ("Mendeley_SoursopBD", 6), ("Mendeley_Soil", 2), ("Kaggle_IntelScenes", 3)):
        yield k, "block", n, files(f"Dataset_New/{k}/Not_Custard_Apple")
    yield "cherimoya", "separate", 4, files("Dataset_New2/GBIF_Cherimoya")


def pick():
    out = []
    for name, want, n, fs in pools():
        random.Random(11).shuffle(fs); seen = ok = 0
        for f in fs:
            if ok == n: break
            seen += 1; r = main.predict_local((ROOT / f).read_bytes())
            if r["is_custard_apple"] and not r["low_confidence"]:
                out.append({"file": f, "group": name, "want": want, "set": "dev" if ok < max(1, n // 5) else "test", "local": r["disease_id"], "conf": r["confidence_pct"]}); ok += 1
        print(f"{name:22s} {want:8s} มี {len(fs):4d} ดู {seen:3d} ผ่านแอป {ok}")
    with open(PHOTOS, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, out[0]); w.writeheader(); w.writerows(out)
    print({s: sum(r["set"] == s for r in out) for s in ("dev", "test")})


def ask(part):
    out = ROOT / f"ml/results/gate_{part}.csv"
    done = {r["file"]: r for r in rows(out)} if out.exists() else {}
    todo = [r for r in rows(PHOTOS) if r["set"] == part and r["file"] not in done]
    quota, lock = threading.Event(), threading.Lock()

    def log(msg, **_):  # โควตาหมดเป็นผลจากการยิงทดสอบ ไม่ใช่ผลของด่าน จึงหยุดและไม่บันทึก
        if "429" in msg: quota.set()
        print(msg[:90], re.findall(r"quota(?:Id|Value).: .([\w-]+)|retryDelay.: .(\w+)", msg), flush=True)
    main.print = log

    def one(k):
        i, r = k; time.sleep(i * 4.5)  # โควตาราว 15 ครั้งต่อนาที และใช้คีย์เดียวกับเว็บจริง
        if quota.is_set(): return
        data = (ROOT / r["file"]).read_bytes(); t = time.perf_counter()
        ans = main.gemini_plant_check(data); sec = time.perf_counter() - t
        if ans is None and quota.is_set(): return
        with lock:
            done[r["file"]] = {**r, "answer": ans or "", "seconds": round(sec, 2)}
            with open(out, "w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, next(iter(done.values()))); w.writeheader(); w.writerows(done.values())
    with ThreadPoolExecutor(len(todo) or 1) as e: list(e.map(one, enumerate(todo)))
    if quota.is_set(): print("หยุด: โควตาหมด รันคำสั่งเดิมเพื่อทำต่อ")
    order = {r["file"]: i for i, r in enumerate(rows(PHOTOS))}
    report(sorted(done.values(), key=lambda r: order[r["file"]]))


def report(d):
    for g in dict.fromkeys(r["group"] for r in d):
        x = [r["answer"] or "ไม่ตอบ" for r in d if r["group"] == g]
        print(f"{g:22s} {next(r['want'] for r in d if r['group'] == g):8s}", {a: x.count(a) for a in sorted(set(x))})
    n = lambda want, ans=None: sum(r["want"] == want and ans in (None, r["answer"]) for r in d)
    s = sorted(float(r["seconds"]) for r in d)
    print(f"น้อยหน่าถูกปัดทิ้ง {n('pass', 'no')}/{n('pass')} | พืช/สิ่งอื่นกันได้ {n('block', 'no')}/{n('block')} | เวลากลาง {s[len(s) // 2]} s, p90 {s[int(len(s) * .9)]} s | ไม่ตอบ {sum(not r['answer'] for r in d)}/{len(d)}")
    print("ปัดผิด/หลุด:", [r["file"] for r in d if (r["want"], r["answer"]) == ("pass", "no") or (r["want"] == "block" and r["answer"] != "no")])


if __name__ == "__main__":
    pick() if sys.argv[1] == "pick" else ask(sys.argv[1])
