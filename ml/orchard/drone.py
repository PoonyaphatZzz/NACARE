"""โดรนรอบ 1 ในสวนจำลอง: บินสูงไปกลับเหนือแปลง หาต้นจากภาพที่ถ่ายได้ แล้วใส่เลขแถว-ต้นให้ตรงกับผังในมือถือ
ตัวหาต้นอ่านแค่ภาพกับ poses.json (ตำแหน่งกล้องและขอบแปลงที่ผู้ใช้กำหนด) ไม่รู้จำนวนต้นและตำแหน่งที่ปลูก คำเฉลยใช้เฉพาะตอนให้คะแนน
ข้อจำกัด: ตำแหน่งโดรนในสวนจำลองแม่นเป๊ะ ไม่มีลม และแถวต้องขนานกับแนวบิน
ทดสอบ: python ml/orchard/drone.py        หาต้นจากภาพ: python ml/orchard/drone.py โฟลเดอร์ภาพ [--rows 6 --cols 8 ... ค่าเดียวกับ scene.py]"""
import argparse
import json
from pathlib import Path

import numpy as np

HEIGHT, LENS, PHOTO = 16.0, 24.0, (1600, 1200)  # สูงจากดินเฉลี่ย (ม.), เลนส์ (มม. เทียบฟูลเฟรม), ขนาดภาพ
CROWN, EDGE = 1.6, 2.0  # ความสูงของพุ่มที่ใช้แปลงพิกเซลเป็นเมตร และระยะเผื่อนอกต้นริมสุดของขอบแปลง
CELL = 0.08  # ม. ต่อช่องตอนหาต้น


def waypoints(bound, overlap=0.6):
    """จุดถ่ายภาพแบบบินไปกลับ เริ่มมุมซ้ายบน; ภาพซ้อนกัน overlap เพื่อให้ทุกต้นอยู่ใกล้กลางภาพอย่างน้อยหนึ่งภาพ"""
    foot = (HEIGHT - CROWN) * 36 / LENS * np.array([1, PHOTO[1] / PHOTO[0]]); n = np.maximum(np.ceil(2 * np.array(bound) / (foot * (1 - overlap))).astype(int), 1)
    x, y = (b * (2 * (np.arange(k) + 0.5) / k - 1) for b, k in zip(bound, n))
    return np.array([(px, py) for i, py in enumerate(y[::-1]) for px in (x if i % 2 == 0 else x[::-1])])


# ---------- หาต้นจากภาพ
def ground_xy(shape, at, lens, depth):
    """พิกัดพื้น (x, y) ของทุกพิกเซลในภาพที่ถ่ายดิ่งลงจากจุด at"""
    h, w = shape; k = 36 / lens * depth / w
    return at[0] + (np.arange(w) + 0.5 - w / 2) * k, at[1] - (np.arange(h) + 0.5 - h / 2) * k


def blur(a, sigma):
    r = int(3 * sigma + 1); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    for axis in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, "edge"), k, "valid"), axis, a)
    return a


def leafy(rgb):
    """พุ่มใบเขียวกว่าหญ้าปนฟางและดินแดง: ความเขียวเกินเทียบกับความสว่าง"""
    c = np.asarray(rgb, float) / 255; return np.clip((2 * c[..., 1] - c[..., 0] - c[..., 2]) / (c.sum(-1) + 0.15), 0, 0.6)


def peaks(score, radius, floor):
    r = int(radius); p = np.pad(score, r, constant_values=-1); w = np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1, axis=0).max(-1); w = np.lib.stride_tricks.sliding_window_view(w, 2 * r + 1, axis=1).max(-1)
    return np.argwhere((score == w) & (score > floor))


def find_trees(photos, poses):
    """ตำแหน่งต้นทุกต้น (ม.) จากภาพทุกใบ และลำดับภาพที่เจอ"""
    from PIL import Image
    shots = np.array([p["at"] for p in poses["photos"]]); bound = np.array(poses["bound"]); depth = poses["height"] - CROWN; maps = []
    for p, f in zip(poses["photos"], photos):
        im = Image.open(f).convert("RGB"); k = 36 / poses["lens"] * depth / CELL; im = im.resize((round(k), round(k * im.height / im.width)), Image.BOX); g = leafy(im)
        maps.append((blur(g, 0.55 / CELL) - blur(g, 1.7 / CELL), *ground_xy(g.shape, p["at"], poses["lens"], depth)))
    found = []
    for i, (s, x, y) in enumerate(maps):
        for r, c in peaks(s, 1.0 / CELL, 0.0):
            q = np.array([x[c], y[r]]); d = np.hypot(*(shots - q).T)
            if (np.abs(q) < bound).all() and d[i] < d.min() + 1.0:  # เชื่อภาพที่ต้นอยู่ใกล้กลางภาพที่สุด เพราะขอบภาพเอียงตามความสูงดิน
                found.append((*q, s[r, c], d[i], i))
    found = np.array(sorted(found, key=lambda a: a[3])); keep = []
    for a in found:
        if all(np.hypot(*(a[:2] - b[:2])) > 1.5 for b in keep):
            keep.append(a)
    keep = np.array(keep); cut = split(keep[:, 2]); return keep[keep[:, 2] > cut][:, :2], keep[keep[:, 2] > cut][:, 4].astype(int), keep


def split(v):
    """เส้นแบ่งต้นไม้กับหย่อมหญ้า: ครึ่งหนึ่งของคะแนนพุ่มที่เด่นๆ ในสวนเดียวกัน จึงไม่ตัดต้นทิ้งเมื่อทุกพุ่มเด่นพอกัน"""
    return 0.5 * np.median(np.sort(v)[-max(len(v) // 3, 1):])


# ---------- ใส่เลข
def number(xy):
    """แถว (บนลงล่าง) และต้น (ซ้ายไปขวา) เริ่มที่ 0; ใช้ระยะปลูกที่วัดจากผังเอง ต้นที่หายจึงเว้นเลขไว้ ไม่เลื่อนต้นถัดไป"""
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + 1e9 * np.eye(len(xy)); near = np.median(d.min(1)); o = np.argsort(-xy[:, 1]); line = np.empty(len(xy), int); line[o] = np.r_[0, np.cumsum(-np.diff(xy[o, 1]) > 0.35 * near)]
    mid = np.array([xy[line == k, 1].mean() for k in range(line.max() + 1)]); gap = np.median(-np.diff(mid)) if len(mid) > 1 else 1.0; row = np.round((mid[0] - mid) / gap).astype(int)[line]
    step = np.median(np.concatenate([np.diff(np.sort(xy[line == k, 0])) for k in range(len(mid))])); turn = lambda x: step / (2 * np.pi) * np.angle(np.exp(2j * np.pi * x / step).sum())
    fit = np.empty(len(xy))
    for k in range(len(mid)):  # แต่ละแถวเยื้องได้ (สลับฟันปลา) จึงหาจุดเริ่มของแถวเอง แล้วนับช่องจากซ้ายสุดของทั้งแปลง
        x = xy[line == k, 0]; fit[line == k] = turn(x) + step * np.round((x - turn(x)) / step)
    return row, np.floor((fit - fit.min()) / step + 0.3).astype(int)


def grade(xy, row, col, field):
    """เทียบกับต้นที่ปลูกจริงในสวนจำลอง: จับคู่ใกล้สุดไม่เกิน 1.5 ม."""
    d = np.hypot(*(field.xy[:, None] - xy[None]).transpose(2, 0, 1)); pair = []
    while d.size and d.min() < 1.5:
        i, j = np.unravel_index(d.argmin(), d.shape); pair.append((i, j, d[i, j])); d[i], d[:, j] = np.inf, np.inf
    right = sum(row[j] == field.r[i] and col[j] == field.c[i] for i, j, _ in pair); e = [p[2] for p in pair]
    return {"ต้นจริง": len(field.xy), "เจอ": len(pair), "พลาด": len(field.xy) - len(pair), "นับเกิน": len(xy) - len(pair), "เลขถูก": int(right), "คลาดเคลื่อนเฉลี่ย_ม": round(float(np.mean(e)), 2) if e else None, "คลาดเคลื่อนมากสุด_ม": round(float(max(e)), 2) if e else None}


# ---------- โดรน และทางเดินกล้องของคลิป
def rounded(at, size, p, col, rough):
    from tree import cube_sphere
    d, f = cube_sphere(8); v = d / (np.abs(d) ** p).sum(1, keepdims=True) ** (1 / p) * np.array(size) / 2 + at; return {"v": v, "f": f, "c": np.tile([*col, rough], (len(v), 1))}


def body():
    """โดรนสี่ใบพัดขนาดราว 35 ซม. หัวไปทาง +x; คืน (ตัวเครื่อง, จานใบพัดที่หมุนจนเบลอ)"""
    import tree
    from orchard import join
    rng = np.random.default_rng(0); shell, dark = (0.42, 0.43, 0.44), (0.025, 0.025, 0.03); parts = [rounded((0, 0, 0), (0.2, 0.09, 0.062), 4, shell, 0.38), rounded((0.01, 0, 0.026), (0.13, 0.066, 0.034), 4, dark, 0.3), rounded((0.108, 0, -0.022), (0.036, 0.042, 0.04), 5, dark, 0.3), rounded((0.127, 0, -0.022), (0.014, 0.026, 0.026), 2.4, (0.01, 0.01, 0.015), 0.08)]; discs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            hub = np.array([0.125 * sx + 0.005, 0.135 * sy, 0.022 if sx < 0 else 0.008]); arm = tree.tubes([(np.array([[0.06 * sx, 0.03 * sy, 0.004], [0.095 * sx, 0.09 * sy, 0.01], hub]), np.array([0.013, 0.01, 0.009]), 4)], rng, 10); arm["c"] = np.tile([*shell, 0.4], (len(arm["v"]), 1)); parts.append(arm)
            parts.append(rounded(hub + [0, 0, 0.006], (0.03, 0.03, 0.034), 4, dark, 0.35)); parts.append(rounded(hub - [0, 0, 0.033], (0.012, 0.012, 0.05), 4, dark, 0.5)); a, r = np.meshgrid(np.linspace(0, 2 * np.pi, 49), [0.008, 0.06, 0.118], indexing="ij"); i, j = np.meshgrid(np.arange(48), np.arange(2), indexing="ij"); q = (i * 3 + j).ravel()
            discs.append({"v": np.c_[(hub[0] + r * np.cos(a)).ravel(), (hub[1] + r * np.sin(a)).ravel(), np.full(a.size, hub[2] + 0.026)], "f": np.c_[q, q + 3, q + 4, q + 1], "c": np.tile([0.03, 0.03, 0.035, 0.5], (a.size, 1))})
    return join(*parts), join(*discs)


def walk(field, n=96, speed=0.9 / 24):
    """เดินเข้าไปในช่องแถวกลาง ระดับสายตา"""
    lane = 0.0 if field.rows % 2 == 0 else field.gap[1] / 2; x = -field.half[0] - 1.5 + speed * np.arange(n); s = np.linspace(-1, 1, 9); z = field.ground(x[:, None] + s, 0 * x[:, None] + lane + 0.3 + 0.1 * s)["z"].mean(1); end = float(field.ground(np.array([field.half[0]]), np.array([lane]))["z"][0]) + 1.35
    return [((a, lane + 0.3, b + 1.72), (field.half[0], lane, end)) for a, b in zip(x, z)], 24


def rise(field, n=132):
    """ลอยขึ้นจากข้างต้นริมแปลงจนเห็นทั้งสวน จบที่มุมเดียวกับภาพ 1_drone"""
    hx, hy = field.half; far = max(hx, hy); z = lambda x, y: float(field.ground(np.array([x]), np.array([y]))["z"][0]); a = np.array([-hx - 3.4, -0.6, 0]); b = np.array([-hx - 0.85 * far - 7, -0.25 * hy - 0.2 * far, 0]); a[2], b[2] = z(*a[:2]) + 1.5, z(*b[:2]) + 7 + 0.5 * far
    t = np.clip(np.arange(n) / (n - 1) * 1.06 - 0.03, 0, 1)[:, None]; t = t * t * (3 - 2 * t); look = np.array([0.99, 0.12, -0.02]) * (1 - t) + np.array([0.943, 0.253, -0.216]) * t; eye = a + (b - a) * np.c_[t ** 1.25, t, t]
    return list(zip(eye, eye + look)), 26


def chase(field, n=96, speed=2.6 / 24):
    """บินตามหลังโดรนขณะถ่ายภาพผ่านแปลง; คืนทางเดินกล้อง เลนส์ และตำแหน่งโดรนทุกเฟรม"""
    y = -0.35 * field.half[1]; z = float(field.z.mean()) + HEIGHT; x = -field.half[0] - 1 + speed * np.arange(n); t = np.arange(n) / 24; at = np.c_[x, y + 0.05 * np.sin(1.3 * t), z + 0.03 * np.sin(2.1 * t)]
    return [(p + [-1.25 + 0.1 * k, -0.42 - 0.05 * k, 0.5], p + [1.6, 0.25, -0.42]) for p, k in zip(at, t)], 26, at


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from orchard import Field
    ap = argparse.ArgumentParser(); ap.add_argument("photos", type=Path, nargs="?"); ap.add_argument("--rows", type=int, default=6); ap.add_argument("--cols", type=int, default=8); ap.add_argument("--gap", type=float, nargs=2, default=[4.0, 4.0]); ap.add_argument("--pattern", default="grid"); ap.add_argument("--missing", type=float, default=0.0); ap.add_argument("--seed", type=int, default=1); a = ap.parse_args()
    if a.photos:
        poses = json.loads((a.photos / "poses.json").read_text()); xy, shot, seen = find_trees([a.photos / p["file"] for p in poses["photos"]], poses); row, col = number(xy)
        score = grade(xy, row, col, Field(a.rows, a.cols, a.gap, a.pattern, missing=a.missing, seed=a.seed)); (a.photos / "trees.json").write_text(json.dumps({"xy": xy.tolist(), "row": row.tolist(), "col": col.tolist(), "shot": shot.tolist(), "score": score}, ensure_ascii=False)); print("คะแนนที่จุดเขียว", np.sort(seen[:, 2]).round(3)); print(json.dumps(score, ensure_ascii=False)); raise SystemExit
    rng = np.random.default_rng(0)
    for kw in ({}, {"missing": 0.25, "seed": 4}, {"pattern": "stagger", "missing": 0.1}, {"rows": 20, "cols": 25, "gap": (3, 3)}, {"rows": 3, "cols": 5, "gap": (3, 5)}):  # เลขต้องไม่เลื่อนเมื่อต้นหาย แม้ตำแหน่งคลาด
        F = Field(**kw); o = rng.permutation(len(F.xy)); xy = F.xy[o] + rng.normal(0, 0.12, F.xy.shape); s = grade(xy, *number(xy), F); assert s["เลขถูก"] == s["เจอ"] == len(F.xy), (kw, s)
    F = Field(); W = waypoints(F.half + EDGE); foot = (HEIGHT - CROWN) * 36 / LENS / 2 * np.array([1, 0.75]); gap = np.abs(F.xy[:, None] - W[None]); assert (gap < 0.6 * foot).all(2).any(1).all() and len(W) < 40
    import tempfile
    from PIL import Image
    for patchy in (0.7, 2.0):  # ภาพสมมุติ: พื้นฟาง มีหรือไม่มีหย่อมหญ้า และพุ่มเขียวที่ตำแหน่งจริง ต้องเจอครบทั้งสายภาพ -> พิกัด -> เลข
        tmp = tempfile.mkdtemp(); F = Field(missing=0.15, seed=2); poses = {"height": HEIGHT, "lens": LENS, "bound": (F.half + EDGE).tolist(), "photos": []}
        for i, at in enumerate(W):
            x, y = np.meshgrid(*ground_xy((300, 400), at, LENS, HEIGHT - CROWN)); im = np.full((300, 400, 3), (150, 130, 90.0)) + rng.normal(0, 12, (300, 400, 3)); im[(np.sin(x) * np.sin(1.3 * y)) > patchy] = (120, 130, 70); im[F.near(x, y) < 1.3] = (60, 110, 40); Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(f"{tmp}/{i}.png"); poses["photos"].append({"file": f"{i}.png", "at": at.tolist()})
        xy, _, _ = find_trees([f"{tmp}/{p['file']}" for p in poses["photos"]], poses); s = grade(xy, *number(xy), F); assert s["เลขถูก"] == len(F.xy) and s["นับเกิน"] == 0, s
    for m in body():
        assert np.isfinite(m["v"]).all() and m["f"].max() == len(m["v"]) - 1 and np.ptp(m["v"], 0).max() < 0.6
    assert len(walk(F)[0]) == 96 and len(chase(F)[2]) == 96 and all(e[2] > F.ground(*np.array(e[:2])[:, None])["z"][0] + 1.3 for e, _ in rise(F)[0]); print("ผ่าน | จุดถ่ายภาพ", len(W), "|", json.dumps(s, ensure_ascii=False))
