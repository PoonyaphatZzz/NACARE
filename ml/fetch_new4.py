"""python ml/fetch_new4.py  โหลดภาพพุ่มใบที่คัดแล้ว (ml/new4_use.csv) จาก iNaturalist ลง Dataset_New4/ เพราะ repo ไม่เก็บภาพ"""
import csv, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    with open(ROOT / "ml/new4_use.csv", encoding="utf-8") as h: keep = [r["path"] for r in csv.DictReader(h) if r["use"] == "keep"]
    for f in keep:
        out = ROOT / "Dataset_New4" / f; photo = out.stem.split("_")[-1]; out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists(): continue
        for ext in ("jpg", "jpeg", "png"):
            try: out.write_bytes(urllib.request.urlopen(f"https://inaturalist-open-data.s3.amazonaws.com/photos/{photo}/medium.{ext}", timeout=30).read()); break
            except urllib.error.HTTPError: continue
        time.sleep(.2)
    miss = [f for f in keep if not (ROOT / "Dataset_New4" / f).exists()]; assert not miss, f"โหลดไม่ได้ {miss}"
    print("ภาพพุ่มใบครบ", len(keep))
