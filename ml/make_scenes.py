"""python ml/make_scenes.py  แบ่งภาพในแต่ละคลาสเป็น "ฉาก" -> ml/scenes.csv
ภาพที่ชื่อเรียงติดกันและหน้าตาคล้ายกันนับเป็นฉากเดียว เพื่อไม่ให้ภาพถ่ายรัวชุดเดียวดึงคะแนนทั้งโรค"""
import csv
import torch
from torchvision import models
import experiment_9class as E

# shortcut: ดูแค่ภาพที่ติดกัน 3 ภาพ ฉากเดิมที่ถ่ายห่างกันจะนับเป็นคนละฉาก, เปลี่ยนเมื่อมีข้อมูลต้นหรือเวลาถ่ายจริง
SIM, LOOK = .80, 3

if __name__ == "__main__":
    classes, fs, X, y, *_ = E.dataset(256, True); m = models.mobilenet_v3_large(weights="DEFAULT").eval().to(E.dev)
    e = torch.from_numpy(E.predict(m, X)[1]).numpy(); scene, n = [0] * len(fs), -1
    for i in range(len(fs)):
        near = [j for j in range(max(0, i - LOOK), i) if y[j] == y[i] and e[i] @ e[j] >= SIM]
        if near: scene[i] = scene[near[-1]]
        else: n += 1; scene[i] = n
    with open(E.ROOT / "ml/scenes.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h); w.writerow(["file", "scene"]); w.writerows((f"{p.parent.name}/{p.name}", s) for p, s in zip(fs, scene))
    for c, name in enumerate(classes): print(name, "ภาพ", int((y == c).sum()), "ฉาก", len({s for s, k in zip(scene, y) if k == c}))
