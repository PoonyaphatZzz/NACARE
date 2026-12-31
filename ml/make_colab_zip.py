"""รวมภาพย่อ (ด้านยาวไม่เกิน 1024) และ mask -> ~/Downloads/nacare_colab_data.zip"""
import csv
import zipfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

import experiment_9class as E

OUT = Path.home() / "Downloads/nacare_colab_data.zip"


def shrink(p):
    with Image.open(p) as im:
        if max(im.size) <= 1024: return p, p.read_bytes()
        fmt = im.format; im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((1024, 1024), Image.LANCZOS)
        b = BytesIO(); im.save(b, fmt, **({"quality": 95} if fmt == "JPEG" else {})); return p, b.getvalue()


dirs = [d for d in (E.ROOT / "Dataset_Clean").iterdir() if d.is_dir()] + [E.NEW / s / "Not_Custard_Apple" for s in E.NEG_SOURCES + ["Roboflow_Soursop"]] + [E.NEW / "Figshare_Kolhar_2025/Healthy_Leaves"]
files = [p for d in dirs for p in E.images(d)] + [p for role in ("neg", "leaf", "lock_neg", "lock_custard") for p in E.new2(role)[0]]
with open(E.ROOT / "ml/clean_use.csv", encoding="utf-8") as h: files += [E.ROOT / r["path"] for r in csv.DictReader(h) if r["path"].startswith("Dataset_New3/") and r["use"] == "keep"]
assert len(files) == len(set(files))
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z, ThreadPoolExecutor(4) as ex:
    for i in range(0, len(files), 200):
        for p, b in ex.map(shrink, files[i:i + 200]): z.writestr(str(p.relative_to(E.ROOT)), b)
    for p in sorted((E.ROOT / "ml/.masks").rglob("*.png")): z.write(p, p.relative_to(E.ROOT))
print(OUT, len(files), f"{OUT.stat().st_size / 1e6:.0f} MB")
