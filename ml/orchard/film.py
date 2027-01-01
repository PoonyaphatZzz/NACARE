"""ตัดคลิปสวนจำลอง: โชว์รายละเอียด -> โดรนรอบ 1 -> รอบ 2 -> วิธีทำคร่าวๆ มีป้าย "สวนจำลอง" ทุกเฟรม ตัวเลขผลมาจาก trees.json และ visit.json เท่านั้น
python ml/orchard/film.py OUT SKIN FONT คลิป.mp4 [--also SURVEY2 SURVEY3] [--stills โฟลเดอร์]   OUT มี rise/ walk/ chase/ survey/ visit/ low/ zoom/ และภาพนิ่งจาก scene.py กับ render.py
--also = โฟลเดอร์ survey ของสวนอื่นที่เอาผลรอบ 2 มาแสดงด้วย
--stills = เก็บภาพกลางของทุกช่วงไว้ตรวจ"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, FADE = 1920, 1080, 24, 9
BADGE = "สวนจำลอง ไม่ใช่ภาพถ่ายจริง"
SPOT = (0.49, 0.43)  # จุดที่ซูมเข้าไปดูใบจุดในภาพของโดรน (0-1)
INK, GREEN, PAPER, RED, BROWN, GREY = (18, 34, 23), (46, 125, 50), (246, 244, 236), (190, 40, 30), (150, 74, 20), (80, 92, 82)


def font(size):
    return ImageFont.truetype(FONT, size)


def ease(t):
    return t * t * (3 - 2 * t)


def view(im, cx, cy, zoom):
    """ครอปภาพให้เต็มจอแบบละเอียดกว่าพิกเซล ภาพจึงเลื่อนลื่นไม่กระตุก; cx, cy = จุดกลาง 0-1, zoom 1 = พอดีจอ"""
    k = min(im.width / W, im.height / H) / zoom; w, h = W * k, H * k; x = np.clip(cx * im.width - w / 2, 0, im.width - w); y = np.clip(cy * im.height - h / 2, 0, im.height - h)
    return im.transform((W, H), Image.AFFINE, (k, 0, x, 0, k, y), Image.BICUBIC)


def caption(im, head, line=""):
    d = ImageDraw.Draw(im, "RGBA"); big, small = font(54), font(34); wide = max(d.textlength(head, big), d.textlength(line, small)); top = H - (190 if line else 140)
    d.rounded_rectangle((60, top, 60 + wide + 64, H - 50), 14, fill=(*INK, 215)); d.text((92, top + 62), head, font=big, fill="white", anchor="ls")
    if line:
        d.text((92, top + 114), line, font=small, fill=(214, 226, 208), anchor="ls")
    return im


def badge(im):
    d = ImageDraw.Draw(im, "RGBA"); f = font(28); w = d.textlength(BADGE, f); d.rounded_rectangle((W - w - 72, 30, W - 32, 84), 10, fill=(*INK, 215)); d.text((W - w - 52, 66), BADGE, font=f, fill="white", anchor="ls"); return im


def still(path, sec, a, b, head, line=""):
    im = Image.open(path).convert("RGB"); n = round(sec * FPS)
    for i in range(n):
        t = ease(i / (n - 1)); yield caption(view(im, *(p + (q - p) * t for p, q in zip(a, b))), head, line)


def moving(folder, head, line=""):
    for f in sorted(folder.glob("[0-9]*.png")):
        yield caption(Image.open(f).convert("RGB"), head, line)


# ---------- แผนที่จากภาพโดรน
class Map:
    """ต่อภาพที่โดรนถ่ายเป็นผืนเดียว แต่ละจุดบนพื้นใช้ภาพที่ถ่ายใกล้กลางที่สุด"""

    def __init__(self, folder):
        from drone import CROWN
        p = json.loads((folder / "poses.json").read_text()); self.trees = json.loads((folder / "trees.json").read_text()); self.shots = np.array([q["at"] for q in p["photos"]]); self.photos = [Image.open(folder / q["file"]).convert("RGB") for q in p["photos"]]
        self.half = np.array(p["bound"]) + [2.5, 1.5]; self.px = min(1240 / (2 * self.half[0]), 940 / (2 * self.half[1])); self.at = np.array([50, 92]); w, h = (2 * self.half * self.px).astype(int); self.size = (w, h)
        x, y = np.meshgrid((np.arange(w) + 0.5) / self.px - self.half[0], self.half[1] - (np.arange(h) + 0.5) / self.px); self.near = np.argmin([(x - a) ** 2 + (y - b) ** 2 for a, b in self.shots], 0); self.full = np.zeros((h, w, 3), np.uint8); self.foot = 36 / p["lens"] * (p["height"] - CROWN)
        for k, (im, (a, b)) in enumerate(zip(self.photos, self.shots)):
            s = im.width / self.foot; part = im.transform((w, h), Image.AFFINE, (s / self.px, 0, im.width / 2 - (self.half[0] + a) * s, 0, s / self.px, im.height / 2 - (self.half[1] - b) * s), Image.BICUBIC); self.full[self.near == k] = np.asarray(part)[self.near == k]

    def to(self, p):
        return tuple(self.at + [(p[0] + self.half[0]) * self.px, (self.half[1] - p[1]) * self.px])

    def frame(self, taken, pos, pins, now=None, head="", lines=(), plain=False, route=None, gaze=None, tone=None):
        """taken = ถ่ายไปแล้วกี่ภาพ, pos = ตำแหน่งโดรน, pins = ใส่เลขแล้วกี่ต้น (เรียงแถวบนลงล่าง), now = ภาพด้านขวา; รอบ 2: route = เส้นทาง, gaze = ต้นที่กำลังถ่าย, tone = สีป้ายของต้น k"""
        im = Image.new("RGB", (W, H), PAPER); m = np.where((self.near < taken)[..., None], self.full, np.array([214, 211, 198], np.uint8)); im.paste(Image.fromarray(m.astype(np.uint8)), tuple(self.at)); d = ImageDraw.Draw(im, "RGBA")
        if not plain:
            way = [self.to(q) for q in (self.shots if route is None else route)]; d.line(way, fill=(255, 255, 255, 90 if pins and route is None else 170), width=3)
            for k, q in enumerate(way if route is None else ()):
                d.ellipse((q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6), fill=(255, 255, 255, 255 if k < taken and not pins else 110))
        t = self.trees; f = font(19)
        for k in np.lexsort((t["col"], t["row"]))[:pins]:
            x, y = self.to(t["xy"][k]); d.rounded_rectangle((x - 29, y - 17, x + 29, y + 17), 9, fill=(*GREEN, 235) if tone is None else tone(k), outline="white", width=2); d.text((x, y + 1), f"{t['row'][k] + 1}-{t['col'][k] + 1}", font=f, fill="white", anchor="mm")
        if pos is not None:
            x, y = self.to(pos); w = self.foot * self.px / 2; h = w * 0.75
            if gaze is not None:
                a, b = self.to(gaze); r = 1.7 * self.px; d.line((x, y, a, b + r), fill=(255, 214, 64, 230), width=4); d.ellipse((a - r, b - r, a + r, b + r), outline=(255, 214, 64), width=5)
            else:
                d.rectangle((max(x - w, 50), max(y - h, 92), min(x + w, 50 + self.size[0]), min(y + h, 92 + self.size[1])), outline=(255, 214, 64, 230), width=4)
            for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                d.line((x, y, x + 17 * a, y + 17 * b), fill=(20, 20, 20), width=6); d.ellipse((x + 17 * a - 10, y + 17 * b - 10, x + 17 * a + 10, y + 17 * b + 10), outline=(20, 20, 20), width=4, fill=(255, 255, 255, 200))
            d.rounded_rectangle((x - 9, y - 9, x + 9, y + 9), 4, fill=(255, 214, 64), outline=(20, 20, 20), width=2)
        left = 50 + self.size[0] + 48; d.text((left, 190), head, font=font(50), fill=INK, anchor="ls"); y = 215
        if now is not None:
            p = now; w = W - left - 50; p = p.resize((w, w * p.height // p.width), Image.LANCZOS); im.paste(p, (left, 225)); d.rectangle((left, 225, left + w, 225 + p.height), outline=INK, width=3); y = 225 + p.height + 10
        for text, size, col in lines:
            y += round(size * 1.6); d.text((left, y), text, font=font(size), fill=col, anchor="ls")
        return im


def survey(m, per=12):
    """โดรนบินถ่ายทีละภาพ แล้วใส่เลขทีละต้น จบด้วยผลที่วัดได้จริง"""
    n, T, s = len(m.shots), len(m.trees["xy"]), m.trees["score"]
    for i in range(n * per):
        k, u = divmod(i, per); go = m.shots[k] if k == n - 1 else m.shots[k] + (m.shots[k + 1] - m.shots[k]) * ease(max(u - per * 0.4, 0) / (per * 0.6)); yield m.frame(k + 1, go, 0, m.photos[k], "รอบ 1 บินสูงเก็บผัง", [(f"ภาพที่ {k + 1} จาก {n}", 36, INK), ("ภาพนี้คือภาพที่กล้องโดรนเห็น", 30, (80, 92, 82))])
    for i in range(round(3.6 * FPS)):
        k = min(round((i + 1) / (3.0 * FPS) * T), T); yield m.frame(n, None, k, None, "หาต้นจากภาพ", [("โปรแกรมหาพุ่มใบจากภาพ", 34, INK), ("แล้วใส่เลข แถว-ต้น เอง", 34, INK), ("", 20, INK), (f"{k} ต้น", 96, GREEN)])
    last = m.frame(n, None, T, None, "ผลรอบ 1", [(f"เจอ {s['เจอ']} จาก {s['ต้นจริง']} ต้น", 50, GREEN), (f"เลขถูก {s['เลขถูก']} ต้น  นับเกิน {s['นับเกิน']} ต้น", 34, INK), (f"ตำแหน่งคลาดเฉลี่ย {s['คลาดเคลื่อนเฉลี่ย_ม']:.2f} ม.", 34, INK), ("", 20, INK), ("วัดในสวนจำลองเท่านั้น", 32, (150, 74, 20)), ("สวนจริงมีลม และตำแหน่งโดรน", 30, (80, 92, 82)), ("คลาดเคลื่อน ผลจะไม่เท่านี้", 30, (80, 92, 82))])
    for _ in range(round(4.2 * FPS)):
        yield last.copy()


def visit(m, folder, plan, others):
    """แวะทีละต้นตามผัง (6 ต้นแรกช้า ที่เหลือเร่ง) แล้วขึ้นสีต้นที่ทีมใส่ใบจุดไว้เอง จบด้วยผลที่วัดได้จริงของทุกสวน"""
    t, order = m.trees, plan["order"]; at, n, T = np.array(plan["at"])[:, :2], len(order), len(t["xy"]); tag = [f"{r + 1}-{c + 1}" for r, c in zip(t["row"], t["col"])]; sick = json.loads((folder / "sick.json").read_text()); photos = [Image.open(folder / f"{k:03d}.png").convert("RGB") for k in range(n)]; seen = set()
    wait = lambda k: (*GREEN, 235) if k in seen else (*INK, 130)
    for i, k in enumerate(order):
        seen.add(k); per = 9 if i < 6 else 3
        for u in range(per):
            go = at[i] if i == n - 1 else at[i] + (at[i + 1] - at[i]) * ease(max(u - per * 0.5, 0) / (per * 0.5)); yield m.frame(len(m.shots), go, T, photos[i], "รอบ 2 บินต่ำตามผัง", [(f"แถว {t['row'][k] + 1} ต้น {t['col'][k] + 1}", 54, GREEN), (f"ภาพที่ {i + 1} จาก {n}", 34, INK), ("ภาพติดเลขต้นตามผังให้เอง", 30, GREY)], route=at, gaze=t["xy"][k], tone=wait)
    note = [("ตัวอย่างการแสดงผล", 46, BROWN), (f"ทีมใส่ใบจุดให้ {len(sick)} ต้นนี้เอง", 32, INK), ("ไม่ใช่ผลคัดกรองของ AI", 32, INK), ("เจ้าของสวนเดินไปดูต้นนั้นได้เลย", 28, GREY)]; near = photos[order.index(tag.index(sick[0]))]
    for i in range(round(3.8 * FPS)):
        on = sick[:round(i / FPS / 0.3)]; yield m.frame(len(m.shots), None, T, near, "ขึ้นสีบนผัง", note, route=at[:1], tone=lambda k: (*RED, 255) if tag[k] in on else (*GREEN, 120))
    full = lambda p: f"{p['score']['ต้นที่ได้ภาพเต็มพุ่มและเลขถูก']} จาก {p['score']['ต้นจริง']} ต้น"; s, far = plan["score"], plan["ระยะ_ม"]
    last = m.frame(len(m.shots), None, T, None, "ผลรอบ 2", [("ได้ภาพเต็มพุ่มและเลขถูก", 34, INK), (full(plan), 56, GREEN), *((f"{'สวนแบบอื่น' if i == 0 else 'และ'} {full(p)}", 32, INK) for i, p in enumerate(others)), ("", 14, INK), (f"บินตามผัง {far['รอบ 2']} ม.", 34, INK), (f"กวาดทั้งแปลงโดยไม่มีผัง {far['กวาดทั้งแปลง']} ม.", 34, INK), (f"ครั้งแรกบวกบินเก็บผังอีก {far['รอบ 1']} ม.", 30, GREY), ("", 14, INK), ("วัดในสวนจำลองเท่านั้น", 32, BROWN), (f"ถ้าจอดคลาดทิศละราว 1 ม. เหลือ {plan['จอดคลาด']['1.0']['ใช้ได้']:.0%}", 30, BROWN)], route=at, tone=lambda k: (*GREEN, 235))
    for _ in range(round(5 * FPS)):
        yield last.copy()


def scenes(out, skin, also):
    m = Map(out / "survey"); flat = out / "_map.png"; m.frame(len(m.shots), None, len(m.trees["xy"]), plain=True).crop((50, 92, 50 + m.size[0], 92 + m.size[1])).resize((m.size[0] * 2, m.size[1] * 2), Image.LANCZOS).save(flat)
    yield "ทั้งสวน", moving(out / "rise", "สวนน้อยหน่าจำลอง 48 ต้น", "สร้างด้วยคอมพิวเตอร์ทั้งหมดใน Blender")
    yield "เดิน", moving(out / "walk", "เดินเข้าไปในแถว")
    yield "ใบ", still(out / "tree1_2_leaf.png", 3.4, (0.5, 0.5, 1.0), (0.5, 0.48, 1.35), "ใบ", "มีเส้นใบนูน ความมัน และสีต่างกันแต่ละใบ")
    yield "ย้อนแสง", still(out / "tree1_3_backlit.png", 3.0, (0.5, 0.48, 1.35), (0.5, 0.5, 1.05), "แสงแดดลอดผ่านใบ")
    yield "ผล", still(out / "tree1_4_fruit.png", 3.4, (0.5, 0.5, 1.0), (0.5, 0.5, 1.35), "ผล", "ตาผลปั้นเป็นผิวนูนจริง ไม่ใช่ภาพแปะ")
    yield "พื้น", still(out / "5_ground.png", 3.4, (0.4, 0.6, 1.25), (0.6, 0.55, 1.1), "พื้นสวน", "ดินเป็นเนิน มีหญ้า ฟาง และใบแห้ง")
    yield "โดรน", moving(out / "chase", "โดรนรอบ 1", "บินสูงราว 16 เมตร ถ่ายภาพมองลงมา")
    yield "ผัง", survey(m)
    plan = [json.loads((p / "visit.json").read_text()) for p in (out / "survey", *also)]; near = next((out / "zoom").glob("[0-9]*.png")); k = plan[0]["order"][int(near.stem)]
    yield "บินต่ำ", moving(out / "low", "โดรนรอบ 2", "บินต่ำราว 5 เมตร จอดถ่ายทีละต้นตามผังรอบ 1")
    yield "ใบจุด", still(near, 4.0, (0.5, 0.5, 1.0), (*SPOT, 2.8), f"ภาพจากโดรน แถว {m.trees['row'][k] + 1} ต้น {m.trees['col'][k] + 1}", "ใบจุดนี้ทีมใส่ไว้เองเพื่อทดลอง ไม่ใช่ผลจาก AI")
    yield "แวะ", visit(m, out / "visit", plan[0], plan[1:])
    yield "วิธี1", still(skin / "leaf_front.png", 2.8, (0.5, 0.24, 1.0), (0.5, 0.3, 1.0), "วิธีทำ 1  ปั้นใบ", "เขียนโค้ดวาดเส้นใบและผิวใบ 8 แบบ โดยดูภาพใบจริงเทียบ")
    yield "วิธี2", still(out / "tree1_1_whole.png", 3.0, (0.5, 0.5, 1.0), (0.5, 0.47, 1.12), "วิธีทำ 2  ประกอบเป็นต้น", "แตกกิ่งแบบสุ่ม แล้วใส่ใบกับผลตามกิ่ง")
    yield "วิธี3", still(out / "4_low.png", 3.0, (0.5, 0.5, 1.12), (0.5, 0.5, 1.0), "วิธีทำ 3  ปลูกทั้งสวน", "6 แถว แถวละ 8 ต้น ปรับจำนวนและระยะปลูกได้")
    yield "วิธี4", still(flat, 3.2, (0.5, 0.35, 1.0), (0.5, 0.65, 1.0), "วิธีทำ 4  ให้โดรนทำผัง", "ต่อภาพถ่าย หาต้นจากสีและขนาดพุ่ม แล้วใส่เลข")
    yield "ต่อไป", still(out / "3_top.png", 3.6, (0.35, 0.5, 1.5), (0.6, 0.5, 1.5), "ขั้นต่อไป (แผน)", "ลองสวนขนาดอื่น ตอนนี้ยังไม่ได้ทดลองกับโดรนจริง")


def main():
    global FONT
    ap = argparse.ArgumentParser(); ap.add_argument("out", type=Path); ap.add_argument("skin", type=Path); ap.add_argument("font"); ap.add_argument("movie", type=Path); ap.add_argument("--also", type=Path, nargs="*", default=[]); ap.add_argument("--stills", type=Path); a = ap.parse_args(); FONT = a.font
    if a.stills:
        a.stills.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-maxrate", "12M", "-bufsize", "24M", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.movie)], stdin=subprocess.PIPE); last, total = Image.new("RGB", (W, H)), 0
    for name, part in scenes(a.out, a.skin, a.also):
        before, n = last, 0
        for n, im in enumerate(part, 1):
            im = badge(im); last = im
            if n <= FADE:  # ภาพเดิมจางเข้าภาพใหม่
                im = Image.blend(before, im, n / (FADE + 1))
            pipe.stdin.write(im.tobytes())
            if a.stills and n in (1 + FADE, 40):
                im.save(a.stills / f"{total:05d}_{name}_{n}.jpg", quality=88)
        assert n > FADE, f"ช่วง {name} ไม่มีเฟรม"; total += n; print(f"[{name}] {n / FPS:.1f} วินาที รวม {total / FPS:.1f}", flush=True)
    pipe.stdin.close(); assert pipe.wait() == 0; print(f"[คลิป] {a.movie} {total / FPS:.0f} วินาที {a.movie.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
