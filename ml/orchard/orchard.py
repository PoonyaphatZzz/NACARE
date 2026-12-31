"""สวนน้อยหน่าจำลอง: ผังต้น เนินดิน สีดิน หญ้า และของรอบสวน คำนวณด้วย numpy ล้วน หน่วยเมตร แกน z ชี้ขึ้น

+y คือด้านบนของผัง แถว 1 อยู่บนสุด ต้น 1 อยู่ซ้ายสุด ตรงกับผังสวนในมือถือ
ระยะปลูก 4x4 ม. และหญ้าที่ตัดเป็นประจำ: https://www.khaosod.co.th/sentangsedtee/?p=29431
หน้าตาพื้นยึดจากรูปสวนจริงแถวปากช่อง: หญ้าเตี้ยปนฟาง ดินแดงโผล่เป็นหย่อม รอยล้อระหว่างแถว กิ่งที่ตัดทิ้งบนพื้น
ทดสอบ: python ml/orchard/orchard.py [ภาพผัง.png]"""
import sys

import numpy as np

import tree
from tree import GOLDEN, UP, unit

SUN = unit(np.array([0.62, -0.50, 0.62]))  # ทิศไปหาดวงอาทิตย์: แดดสายจากตะวันออกเฉียงใต้ สูงราว 38 องศา
KINDS = ((1, 2.6, 3.0), (2, 2.3, 2.7), (3, 2.8, 3.2), (4, 2.5, 3.1), (5, 2.2, 2.6), (6, 2.7, 2.9))  # (เมล็ดสุ่ม, สูง, พุ่ม) ของต้นแม่แบบ


PLOT, ROW = (96.0, 62.0), 1.2  # แปลงไร่รอบนอก กว้าง x ยาว และระยะแถวพืชไร่ (ม.)


def ramp(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * np.asarray(t)[..., None]


def noise(x, y, seed):
    """ค่าสุ่มที่ต่อเนื่องกัน (Perlin) ราว -1 ถึง 1 คลื่นละ 1 หน่วย"""
    a = np.random.default_rng(seed).uniform(0, 2 * np.pi, (256, 256)); gx, gy = np.cos(a), np.sin(a)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int); u, v = x - i, y - j; su, sv = (t * t * t * (t * (t * 6 - 15) + 10) for t in (u, v))
    g = lambda p, q: gx[(i + p) & 255, (j + q) & 255] * (u - p) + gy[(i + p) & 255, (j + q) & 255] * (v - q)
    return 1.5 * ((g(0, 0) * (1 - su) + g(1, 0) * su) * (1 - sv) + (g(0, 1) * (1 - su) + g(1, 1) * su) * sv)


def fbm(x, y, seed, octaves=4):
    total, amp = 0.0, 1.0
    for k in range(octaves):
        total = total + amp * noise(x, y, seed * 31 + k); amp /= 2; x, y = 1.9 * (0.8 * x - 0.6 * y) + 17.3, 1.9 * (0.6 * x + 0.8 * y) - 9.1
    return total


def to_plot(x, y):
    """พิกัดบนพื้น -> พิกัดแปลงไร่ เอียงและโค้งเล็กน้อยให้ไม่เป็นตารางหมากรุก"""
    return 0.88 * x + 0.47 * y + 8 * np.sin(y / 83 + 1), 0.88 * y - 0.47 * x + 8 * np.sin(x / 97 + 2)


def from_plot(a, b):
    x, y = 0.88 * a - 0.47 * b, 0.47 * a + 0.88 * b
    for _ in range(12):
        u, v = a - 8 * np.sin(y / 83 + 1), b - 8 * np.sin(x / 97 + 2); x, y = (0.88 * u - 0.47 * v) / 0.9953, (0.47 * u + 0.88 * v) / 0.9953
    return x, y


def cell(a, b):
    """แปลงไร่ที่พิกัดแปลง (a, b): ชนิด 0 มันสำปะหลัง 1 อ้อย 2 ไถใหม่ 3 ตอซัง 4 หญ้ารก 5 สวนมะม่วง, ระยะถึงขอบแปลง (ม.), ทิศแถว 0/1
    kit.farmland ใช้สูตรเดียวกันในวัสดุ ถ้าแก้ต้องแก้คู่กัน"""
    i = np.floor(a / PLOT[0]); t = b / PLOT[1] + 0.37 * i; j = np.floor(t); u, v = a / PLOT[0] - i, t - j
    return (i * 7 + j * 13 + i * j % 5) % 6, np.minimum(np.minimum(u, 1 - u) * PLOT[0], np.minimum(v, 1 - v) * PLOT[1]), (i + j) % 2


class Field:
    """gap = (ระยะระหว่างต้น, ระยะระหว่างแถว), pattern: grid แถวตรง / stagger สลับฟันปลา / scatter ไม่เป็นแถว, relief = ดินสูงต่ำต่างกันกี่เมตรในแปลง"""

    def __init__(self, rows=6, cols=8, gap=(4.0, 4.0), pattern="grid", jitter=0.12, missing=0.0, relief=3.0, seed=1):
        assert pattern in ("grid", "stagger", "scatter") and rows > 0 and cols > 0 and min(gap) >= 2 and 0 <= missing < 1
        rng = np.random.default_rng(seed); gap = np.array(gap, float); self.rows, self.cols, self.gap, self.pattern, self.seed = rows, cols, gap, pattern, seed
        self.half = np.array([cols - 1, rows - 1]) / 2 * gap; r, c = (a.ravel() for a in np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"))
        home = np.c_[c * gap[0] - self.half[0], self.half[1] - r * gap[1]]
        if pattern == "stagger":
            home[:, 0] += np.where(r % 2, 0.25, -0.25) * gap[0]
        xy = home + np.clip(rng.normal(0, jitter, home.shape), -2.5 * jitter, 2.5 * jitter)
        if pattern == "scatter":
            xy = home.copy()
            for i in rng.permutation(len(xy)):
                for _ in range(300):
                    p = home[i] + rng.uniform(-0.45, 0.45, 2) * gap
                    if len(xy) == 1 or np.hypot(*(np.delete(xy, i, 0) - p).T).min() > 0.6 * gap.min():
                        xy[i] = p; break
        keep = np.sort(rng.permutation(len(xy))[round(missing * len(xy)):]); n = len(xy)
        self.r, self.c, self.xy, self.yaw, self.scale, self.kind = (a[keep] for a in (r, c, xy, rng.uniform(0, 2 * np.pi, n), np.clip(rng.normal(1.0, 0.07, n), 0.82, 1.14), rng.integers(len(KINDS), size=n)))
        g = np.meshgrid(*(np.linspace(-1, 1, 70) * max(h + 1, 11) for h in self.half)); z = self.roll(*g, 1.0); self.k = relief / np.ptp(z); self.z0 = z.mean() * self.k
        self.z = self.ground(*self.xy.T)["z"]

    def roll(self, x, y, k):
        s = self.seed * 100
        return k * (noise(x / 27 + 0.31, y / 27 + 0.17, s) + 0.36 * noise(x / 12, y / 12, s + 1) + 0.07 * noise(x / 5, y / 5, s + 2))

    def near(self, x, y):
        d = np.full(np.shape(x), 1e6)
        for px, py in self.xy:
            np.minimum(d, (x - px) ** 2 + (y - py) ** 2, out=d)
        return np.sqrt(d)

    def road(self, y):
        """ทางดินแดงข้างแปลง คดเล็กน้อย"""
        return -(self.half[0] + 5.6) + 1.4 * noise(y / 24, 0.5 + 0 * y, self.seed * 100 + 20)

    def hills(self, x, y):
        """เขาป่าเตี้ยใกล้ๆ ทางเหนือ และทิวเขาไกล"""
        r = np.hypot(x, y); s = self.seed * 100; ridge = lambda q, k: 1 - np.abs(fbm(x / q, y / q, s + k, 4)); face = 0.25 + 0.75 * ramp(np.cos(np.arctan2(y, x) - 1.35), -0.35, 0.75)
        close = 150 * ramp(r, 420, 980) * ramp(-r, -2600, -1500) * face * np.clip(1.5 * ridge(620.0, 40) - 0.55, 0, 1.2) + 9 * fbm(x / 95, y / 95, s + 41, 3) * ramp(r, 500, 800)
        return np.maximum(close, 0) + 430 * ramp(r, 3000, 4700) * (0.45 + 0.55 * face) * np.clip(1.35 * ridge(1900.0, 42) - 0.3, 0.05, 1.2)

    def ground(self, x, y):
        """ทุกอย่างของดินที่จุด (x, y): z ความสูง, cover หญ้าคลุม 0-1, dry หญ้าแห้ง 0-1, bare ร่องล้อหรือถนน 0-1, c สีดิน (แสงสะท้อนเชิงเส้น), zone 0 ในสวน 1 ไร่ 2 ป่าเขา"""
        x, y = np.asarray(x, float), np.asarray(y, float); s = self.seed * 100; near = self.near(x, y)
        out = np.hypot(*(np.maximum(np.abs(a) - h, 0) for a, h in zip((x, y), self.half))); far = np.hypot(x, y); lane = np.zeros(x.shape); rim = lane
        if self.pattern != "scatter":  # ร่องล้อคู่กลางทุกช่องแถว
            q = y / self.gap[1] + self.rows / 2; k = np.clip(np.round(q), 0, self.rows); e = np.abs((q - k) * self.gap[1] - 0.16 * noise(x / 6 + 7 * k, k + 0.5, s + 3)); live = ramp(-np.abs(x), -self.half[0] - 5.5, -self.half[0] - 2.5) * (0.62 + 0.55 * noise(x / 2.6, k * 3.1 + 0.5, s + 4))
            lane = np.exp(-((e - 0.72) / 0.17) ** 2) * np.clip(live, 0, 1); rim = np.exp(-((e - 1.02) / 0.12) ** 2) * np.clip(live, 0, 1)
        e = np.abs(x - self.road(y)); live = ramp(-np.abs(y), -260, -160); track = ramp(-e, -1.75, -1.25) * live; wheel = np.exp(-((e - 0.8) / 0.26) ** 2) * live; bare = np.clip(np.maximum(lane, track * (0.72 + 0.28 * wheel)), 0, 1)
        patch = ramp(noise(x / 2.4, y / 2.4, s + 5) + 0.45 * noise(x / 0.8, y / 0.8, s + 6), 0.3, 0.72); trunk = np.exp(-((near + 0.25 * noise(x / 0.6, y / 0.6, s + 7)) / 0.95) ** 2)
        cover = (0.5 + 0.5 * ramp(fbm(x / 4.5, y / 4.5, s + 8, 3), -0.6, 0.45)) * (1 - 0.92 * patch * ramp(-out, -9, -2)) * (1 - 0.86 * trunk) * (1 - 0.95 * bare)
        dry = np.clip(0.42 + 0.55 * fbm(x / 8, y / 8, s + 9, 3) + 0.25 * noise(x / 1.4, y / 1.4, s + 10), 0, 1)
        lump = fbm(x / 0.5, y / 0.5, s + 11, 3) * ramp(-far, -90, -40)
        z = self.roll(x, y, self.k) * (1 - 0.8 * ramp(out, 14, 70)) - self.z0 + 6 * noise(x / 230 + 0.3, y / 230 + 0.7, s + 19) * ramp(out, 25, 170) + self.hills(x, y) + 0.12 * np.exp(-(near / 0.8) ** 2) * (1 + 0.35 * noise(x / 0.7, y / 0.7, s + 12)) - 0.05 * lane + 0.016 * rim - 0.07 * track - 0.045 * wheel + lump * (0.022 - 0.012 * cover) * (1 - 0.6 * bare)
        damp = ramp(fbm(x / 1.7, y / 1.7, s + 13, 4), -0.7, 0.8); soil = mix([0.35, 0.172, 0.098], [0.205, 0.092, 0.052], damp); soil = mix(soil, [0.33, 0.135, 0.07], 0.6 * track)
        c = mix(soil, mix([0.115, 0.118, 0.045], [0.33, 0.265, 0.145], dry), 0.86 * cover); c = mix(c, [0.155, 0.1, 0.06], 0.5 * np.exp(-(near / 1.15) ** 2))
        farm = ramp(out + 4 * noise(x / 38, y / 38, s + 14), 31, 33) * (1 - track); wood = ramp(self.hills(x, y), 6, 22)
        c = mix(mix(c, [0.1, 0.11, 0.045], farm), np.array([0.03, 0.05, 0.016]) * (1 + 0.5 * fbm(x / 22, y / 22, s + 17, 4))[..., None], wood)
        return {"z": z, "cover": cover, "dry": dry, "bare": bare, "near": near, "out": out, "wood": wood, "zone": farm + wood, "c": np.clip(c * (1 + 0.12 * noise(x / 0.23, y / 0.23, s + 18) * ramp(-far, -60, -25))[..., None], 0.004, 0.9)}


# ---------- แผ่นดิน
def sheet(x, y, z, c, zone=1.0):
    n, m = x.shape; i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"); q = (i * m + j).ravel()
    return {"v": np.c_[x.ravel(), y.ravel(), z.ravel()], "f": np.c_[q, q + m, q + m + 1, q + 1], "c": np.c_[c.reshape(-1, 3), np.ravel(zone * np.ones(x.shape))]}


def land(field, step):
    """แผ่นใกล้ ละเอียดในแปลง แล้วช่องค่อยๆ ห่างออกไปจนถึง 170 ม.; แผ่นไกลเป็นวงถึง 7.5 กม. จมใต้แผ่นใกล้ตรงรอยต่อ"""
    def line(h):
        inner = np.arange(0, h + 9, step); outer = [inner[-1]]
        while outer[-1] < 170:
            outer.append(outer[-1] + max(step, (outer[-1] - inner[-1]) * 0.045))
        a = np.r_[inner, outer[1:]]; return np.r_[-a[:0:-1], a]
    x, y = np.meshgrid(line(field.half[0]), line(field.half[1]), indexing="ij"); g = field.ground(x, y); near = sheet(x, y, g["z"], g["c"], g["zone"])
    n = 1080 if step < 0.1 else 540; a = np.linspace(0, 2 * np.pi, n + 1); r = np.geomspace(125, 7500, 150 if step < 0.1 else 90)
    r, a = np.meshgrid(r, a, indexing="ij"); x, y = r * np.cos(a), r * np.sin(a); g = field.ground(x, y); return near, sheet(x, y, g["z"] - 0.8 * ramp(-r, -190, -150), g["c"], g["zone"])


# ---------- พืชคลุมดินและเศษบนพื้น
def join(*ms):
    off = np.cumsum([0] + [len(m["v"]) for m in ms]); keys = set.intersection(*(set(m) for m in ms))
    return {k: np.concatenate([m[k] + (o if k == "f" else 0) for m, o in zip(ms, off)]) for k in keys}


def strips(base, az, length, width, lean, bend, col, rows=5, blunt=0.1, oval=False, fold=0.0, grad=(0.7, 1.2)):
    """แถบใบโค้งหลายใบพร้อมกัน: lean = เอนจากแนวดิ่งที่โคน, bend = งอเพิ่มจนถึงปลาย (เรเดียน)"""
    n = len(base); t = np.linspace(0, 1, rows); th = lean[:, None] + bend[:, None] * t; mid = (th[:, 1:] + th[:, :-1]) / 2; ds = (length / (rows - 1))[:, None]; run = lambda v: np.c_[np.zeros(n), np.cumsum(v * ds, 1)]
    way = np.c_[np.cos(az), np.sin(az), 0 * az]; side = np.c_[-np.sin(az), np.cos(az), 0 * az]; K = 3 if fold else 2; w = width[:, None] / 2 * (np.sin(np.pi * (0.06 + 0.92 * t)) ** 0.8 if oval else 1 - (1 - blunt) * t ** 1.5)
    p = base[:, None] + way[:, None] * run(np.sin(mid))[..., None] + UP * run(np.cos(mid))[..., None]; nor = -way[:, None] * np.cos(th)[..., None] + UP * np.sin(th)[..., None]
    cols = [p + side[:, None] * (w * k)[..., None] + nor * (fold * w * abs(k))[..., None] for k in ((-1, 0, 1) if fold else (-1, 1))]; v = np.stack(cols, 2).reshape(-1, 3)
    i, k = np.meshgrid(np.arange(rows - 1), np.arange(K - 1), indexing="ij"); q = (i * K + k).ravel(); f = (np.c_[q, q + 1, q + K + 1, q + K][None] + (np.arange(n) * rows * K)[:, None, None]).reshape(-1, 4)
    shade = col[:, None, None] * (grad[0] + (grad[1] - grad[0]) * t)[None, :, None, None]; return {"v": v, "f": f, "c": np.c_[np.broadcast_to(shade, (n, rows, K, 3)).reshape(-1, 3), np.ones(n * rows * K)]}


GREEN, OLIVE, STRAW = np.array([0.075, 0.135, 0.026]), np.array([0.13, 0.155, 0.045]), np.array([0.44, 0.35, 0.18])


def tuft(seed, n, radius, tall, width, dry, rows=5, blunt=0.5, lie=0.0):
    """กอหญ้า n ใบ; dry = สัดส่วนใบแห้ง; lie = 1 คือฟางนอนราบกับพื้น"""
    rng = np.random.default_rng(seed); a, r = rng.uniform(0, 2 * np.pi, n), radius * rng.uniform(0, 1, n) ** 0.5; old = rng.random(n) < dry
    col = np.where(old[:, None], STRAW * rng.uniform(0.55, 1.1, (n, 1)), mix(GREEN, OLIVE, rng.uniform(0, 1, n)) * rng.uniform(0.75, 1.25, (n, 1))); lean = np.where(rng.random(n) < lie, rng.normal(1.5, 0.12, n), np.abs(rng.normal(0.25, 0.22, n)) + 0.35 * r / radius + 0.35 * old)
    return strips(np.c_[r * np.cos(a), r * np.sin(a), rng.uniform(-0.012, 0.0, n) + 0.018 * rng.random(n) * (lie > 0)], a + rng.normal(0, 3.0 if lie else 0.8, n), tall * rng.uniform(0.55, 1.15, n), width * rng.uniform(0.7, 1.3, n), lean, rng.uniform(0.05, 1.0, n) * (1 - 0.9 * (lean > 1.2)), col, rows, blunt)


def weed(seed, rows=6):
    """วัชพืชใบกว้าง บางแบบมีดอกขาวเกสรเหลืองแบบตีนตุ๊กแก"""
    rng = np.random.default_rng(seed); parts = []
    for _ in range(rng.integers(3, 6)):
        p = np.r_[rng.normal(0, 0.035, 2), 0.0]; n = int(rng.integers(7, 13)); az = np.arange(n) * GOLDEN + rng.uniform(0, 6); up = np.linspace(0.005, rng.uniform(0.03, 0.12), n)
        parts.append(strips(p + np.c_[0 * up, 0 * up, up], az, rng.uniform(0.03, 0.06, n), rng.uniform(0.014, 0.026, n), rng.uniform(0.75, 1.3, n), rng.uniform(0.1, 0.7, n), GREEN * rng.uniform(0.8, 1.5, (n, 1)) * [1.0, 1.05, 1.1], rows, oval=True, fold=0.35, grad=(0.85, 1.1)))
        if seed % 2:
            top = p + np.r_[rng.normal(0, 0.02, 2), rng.uniform(0.12, 0.2)]; one = np.ones(1); parts.append(strips(p[None], np.zeros(1), one * top[2], one * 0.002, one * 0.02, one * 0.05, GREEN[None] * 1.2, 4, 1.0)); top = parts[-1]["v"][-1]
            k = 6; parts.append(strips(np.repeat(top[None], k, 0), np.arange(k) * 2 * np.pi / k, np.full(k, 0.0065), np.full(k, 0.0045), np.full(k, 1.35), np.zeros(k), np.tile([0.75, 0.74, 0.66], (k, 1)), 3, 0.7, grad=(1, 1)))
            parts.append(strips(np.repeat(top[None] + [0, 0, 0.0012], k, 0), np.arange(k) * 2 * np.pi / k + 0.5, np.full(k, 0.003), np.full(k, 0.003), np.full(k, 1.3), np.zeros(k), np.tile([0.62, 0.36, 0.03], (k, 1)), 2, 0.8, grad=(1, 1)))
    return join(*parts)


def litter(seed, lod=2):
    """ใบน้อยหน่าแห้งม้วนงอนอนบนพื้น ใช้ลายใบแก่ช่องที่ 6 ของ leaf.py"""
    rng = np.random.default_rng(seed); n = 3; az = rng.uniform(0, 6.28, n); f = np.c_[np.cos(az), np.sin(az), rng.uniform(-0.05, 0.2, n)]; f = unit(f); up = unit(UP + rng.normal(0, 0.3, (n, 3))); nor = unit(up - f * (up * f).sum(1, keepdims=True))
    m = tree.leaves({"base": np.c_[rng.uniform(-0.12, 0.12, (n, 2)), np.full(n, 0.014)], "f": f, "n": nor, "size": rng.uniform(0.085, 0.13, n), "young": np.zeros(n)}, rng, lod)
    m["uv"] = (m["uv"] * [4, 2] % 1 + [2, 1]) / [4, 2]; m["v"][:, 2] = np.maximum(m["v"][:, 2], 0.003) + rng.uniform(0, 0.004); m["c"][:, :3] = np.repeat(np.array([[0.62, 0.5, 0.95], [0.4, 0.26, 0.62], [0.34, 0.24, 0.66], [0.52, 0.42, 1.3], [0.24, 0.17, 0.5]])[rng.permutation(5)[:n]] * rng.uniform(0.6, 1.1, (n, 1)) * (1 + rng.normal(0, 0.08, (n, 3))), len(m["v"]) // n, 0); m.pop("torn"); return m


def clod(seed, res=6):
    """ก้อนดินหรือหินก้อนเล็ก รัศมีราว 1 หน่วย"""
    rng = np.random.default_rng(seed); d, f = tree.cube_sphere(res); q = unit(rng.normal(0, 1, (9, 3))); r = 0.9 + 0.07 * np.sin(3 * d @ q[:3].T + rng.uniform(0, 6, 3)).sum(1) + 0.035 * np.sin(7 * d @ q[3:6].T + rng.uniform(0, 6, 3)).sum(1) - 0.3 * np.clip(d @ q[6:].T - 0.72, 0, 1).sum(1)
    return {"v": d * r[:, None] * [1.0, rng.uniform(0.7, 1.0), rng.uniform(0.55, 0.8)], "f": f, "c": np.ones((len(d), 4))}


def stick(seed, sides=6):
    """กิ่งที่ตัดแต่งทิ้งไว้บนพื้น"""
    rng = np.random.default_rng(seed); L = rng.uniform(0.18, 0.5); p, r = tree.grow(rng, [-L / 2, 0, 0.006], unit(np.array([1.0, rng.normal(0, 0.1), 0.03])), L, rng.uniform(0.003, 0.006), 0.002, wobble=0.12, step=0.05); p[:, 2] = 0.006 + 0.5 * np.abs(p[:, 2] - 0.006); parts = [(p, r, 4)]
    for i in rng.integers(1, len(p) - 1, 2):
        q, w = tree.grow(rng, p[i], unit(np.array([0.7, rng.choice([-1, 1]) * 0.7, 0.15])), L * rng.uniform(0.2, 0.4), r[i] * 0.7, 0.0012, wobble=0.1, step=0.04); q[:, 2] = np.maximum(q[:, 2], 0.004); parts.append((q, w, 4))
    m = tree.tubes(parts, rng, sides); m["c"][:, :3] = np.array([0.24, 0.19, 0.15]) * rng.uniform(0.6, 1.3); return m


def cassava(seed, leaves=60, lobes=5):
    """ต้นมันสำปะหลังสูงราวเมตรครึ่ง ใบแฉกรวมกันด้านบน"""
    rng = np.random.default_rng(seed); r = 0.52 * rng.uniform(0.02, 1, leaves) ** 0.5; w = np.arange(leaves) * GOLDEN + rng.normal(0, 0.3, leaves); tip = np.c_[r * np.cos(w), r * np.sin(w), 1.5 - 2.0 * r ** 2 - rng.uniform(0, 0.5, leaves)]; k = np.repeat(np.arange(leaves), lobes); n = len(k)
    leaf = strips(tip[k], w[k] + np.tile(np.linspace(-1.3, 1.3, lobes) if lobes > 1 else [0.0], leaves), rng.uniform(0.13, 0.2, leaves)[k] * (1 if lobes > 1 else 1.9), np.full(n, 0.042 if lobes > 1 else 0.24), rng.uniform(1.0, 1.5, leaves)[k], rng.uniform(0.2, 0.8, leaves)[k], np.array([0.085, 0.14, 0.034]) * rng.uniform(0.7, 1.35, (leaves, 1))[k], 3, oval=True)
    stem = tree.tubes([(np.array([[0, 0, -0.05], [q[0] * 0.4, q[1] * 0.4, 0.5], [q[0], q[1], 1.15]]), np.array([0.016, 0.013, 0.009]), 4) for q in rng.uniform(-0.3, 0.3, (3, 2))], rng, 5); stem["c"][:, :3] = [0.2, 0.13, 0.09]; return join(leaf, stem)


def cane(seed, n=48, width=0.045, rows=5):
    """กออ้อยสูงราวสองเมตรครึ่ง ใบยาวโค้ง ใบล่างแห้ง"""
    rng = np.random.default_rng(seed); w = rng.uniform(0, 2 * np.pi, n); z = np.sort(rng.uniform(0.1, 1.8, n)); r = 0.22 * rng.uniform(0, 1, n) ** 0.5; col = mix(STRAW * 0.8, [0.15, 0.2, 0.05], ramp(z + rng.normal(0, 0.15, n), 0.35, 0.8)) * rng.uniform(0.75, 1.25, (n, 1))
    return strips(np.c_[r * np.cos(w), r * np.sin(w), z - 0.1], w + rng.normal(0, 0.5, n), rng.uniform(0.9, 1.4, n), width * rng.uniform(0.8, 1.2, n), rng.uniform(0.1, 0.45, n), rng.uniform(0.7, 2.0, n), col, rows, 0.15)


def shed(field):
    """เพิงพักคนสวนหลังคาสังกะสี แคร่ไม้ ตะกร้าผลไม้ และถังน้ำ มุมตะวันออกเฉียงเหนือ; ช่องที่ 4 ของสีคือความด้านของผิว"""
    rng = np.random.default_rng(field.seed); parts = []; wood = lambda: np.array([0.2, 0.135, 0.085]) * rng.uniform(0.7, 1.25)
    def box(c, s, col, rough=0.85):
        q = np.array([[x, y, z] for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) / 2 * s + c; f = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
        parts.append({"v": q[f.ravel()], "f": np.arange(24).reshape(6, 4), "c": np.tile([*col, rough], (24, 1))})
    for x in (-2.0, 0, 2.0):
        for y in (-1.35, 1.35):
            box((x, y, 1.05), (0.1, 0.1, 2.9), wood())
    for y in np.arange(-1.3, 1.31, 0.2):
        box((0, y, 0.55), (4.3, 0.175, 0.035), wood())
    for z in np.arange(0.72, 1.5, 0.21):
        box((0, 1.38, z), (4.2, 0.025, 0.19), wood())
    for k, col in enumerate(([0.45, 0.03, 0.02], [0.03, 0.12, 0.4], [0.45, 0.03, 0.02], [0.05, 0.25, 0.07])):
        box((-1.3 + 0.62 * k, 0.75 - 0.1 * (k % 2), 0.73), (0.52, 0.36, 0.3), col, 0.5)
    x = np.linspace(-2.6, 2.6, 281)  # สังกะสีลูกฟูก
    for sg in (-1, 1):
        u, v = np.meshgrid(x, np.linspace(0, 1, 9), indexing="ij"); rust = ramp(fbm(u / 1.1 + 5 * sg, v * 1.6, 7, 4) + 0.35 * v, 0.15, 0.7); m = sheet(u, sg * (2.0 * v), 2.95 - 0.62 * v + 0.011 * np.sin(2 * np.pi * u / 0.076), mix([0.42, 0.43, 0.43], [0.24, 0.115, 0.06], rust), 0.38 + 0.4 * rust); parts.append(m)
    tank = tree.tubes([(np.array([[3.7, 0.2, z] for z in (0.45, 0.46, 1.7, 1.86, 1.95, 1.96)]), np.array([0.02, 0.56, 0.56, 0.45, 0.2, 0.01]), 4)], rng, 32); tank["c"] = np.tile([0.03, 0.13, 0.36, 0.4], (len(tank["v"]), 1)); box((3.7, 0.2, 0.17), (1.3, 1.3, 0.6), [0.33, 0.32, 0.3], 0.9)
    m = join(*parts, tank); w, at = -0.45, field.half + [7.5, 7.0]; rot = np.array([[np.cos(w), np.sin(w), 0], [-np.sin(w), np.cos(w), 0], [0, 0, 1]]); m["v"] = m["v"] @ rot + [*at, float(field.ground(*(at[:, None] + 1.5 * np.array([[-1, 1, 0], [0, 0, 1]])))["z"].min())]; return m


# ---------- ต้นไม้รอบสวน เขา และนก
def big_tree(seed, shape, cards):
    """ต้นไม้ฉากหลัง: พุ่มใบเป็นก้อนซ้อนกัน ใบเป็นแผ่นสี่เหลี่ยมข้าวหลามตัด; shape: dome พุ่มกว้าง / tall สูงชะลูด / bush ไม้พุ่ม; cards = 0 คือพุ่มผิวเดียวปูดตามก้อนใบ สำหรับต้นไกลในรุ่นเบา"""
    rng = np.random.default_rng(seed); R, top, low = {"dome": (3.7, 7.6, 2.0), "tall": (2.0, 11.5, 3.2), "bush": (1.3, 2.3, 0.1)}[shape]; R, top = R * rng.uniform(0.85, 1.15), top * rng.uniform(0.85, 1.15); half = np.array([R, R, (top - low) / 2]); mid = np.array([0, 0, (top + low) / 2])
    n = int(rng.integers(12, 18)); zn = np.linspace(-0.82, 0.8, n) + rng.normal(0, 0.06, n); w = rng.uniform(0, 2 * np.pi, n); far = np.sqrt(np.clip(1 - zn ** 2, 0.05, 1)) * rng.uniform(0.2, 0.72, n); cen = mid + half * np.c_[far * np.cos(w), far * np.sin(w), zn]; rad = R * rng.uniform(0.3, 0.5, n) * (1 - 0.3 * np.abs(zn))
    if cards:
        q = n * 14; i = np.arange(q) % n; d = unit(rng.normal(0, 1, (q, 3)) + UP * 0.3); sub = cen[i] + d * (rad[i] * rng.uniform(0.6, 1.0, q))[:, None]; size = rad[i] * rng.uniform(0.24, 0.5, q); hue = (rng.uniform(0.75, 1.25, (n, 1))[i] * rng.uniform(0.8, 1.2, (q, 1))) * (1 + rng.normal(0, 0.06, (q, 3)))  # ช่อใบเล็กเกาะรอบก้อนใหญ่ ขอบพุ่มจึงหยักไม่กลม
        k = rng.choice(q, cards * 3, p=size ** 2 / (size ** 2).sum()); e = unit(rng.normal(0, 1, (len(k), 3))); p = sub[k] + e * [1, 1, 0.7] * (size[k] * rng.uniform(0.3, 1.1, len(k)))[:, None]; inside = (np.linalg.norm(p[:, None] - cen, axis=2) / rad).min(1); ok = np.flatnonzero((inside > 0.62) & (p[:, 2] > low * 0.7))[:cards]; k, e, p = k[ok], e[ok], p[ok]; m = len(p)
        nor = unit(0.5 * d[k] + 0.5 * e + 0.45 * UP + rng.normal(0, 0.45, (m, 3))); f = unit(np.cross(nor, rng.normal(0, 1, (m, 3)))); f = unit(f - UP * 0.35); s = np.cross(f, nor); L = ((4 * np.pi * R * half[2] * 2.6 / m) ** 0.5 * rng.uniform(0.7, 1.3, m) * (1.0 if shape != "bush" else 0.8))[:, None]
        v = np.stack([p - f * L / 2, p + s * L * 0.3 - nor * L * 0.06, p + f * L / 2 - nor * L * 0.12, p - s * L * 0.3 - nor * L * 0.06], 1).reshape(-1, 3); col = np.array([0.046, 0.085, 0.02]) * hue[k] * rng.uniform(0.7, 1.35, (m, 1)) * (1.35 if shape == "bush" else 1.0)
        leaf = {"v": v, "f": np.arange(m * 4).reshape(-1, 4), "c": np.c_[np.repeat(col, 4, 0), np.ones(m * 4)]}
    else:
        d, f = tree.cube_sphere(5); o = cen - mid; b = d @ o.T; hit = b + np.sqrt(np.maximum(b ** 2 - (o ** 2).sum(1) + (1.15 * rad) ** 2, 0)) * (b ** 2 - (o ** 2).sum(1) + (1.15 * rad) ** 2 > 0); full = 1 / np.sqrt(((d / half) ** 2).sum(1)); t = np.maximum(hit.max(1), 0.62 * full)
        col = np.array([0.046, 0.085, 0.02]) * rng.uniform(0.75, 1.25, n)[hit.argmax(1), None] * (0.45 + 0.75 * ramp(t / full, 0.62, 1.05) * (0.55 + 0.45 * ramp(d[:, 2], -0.7, 0.4)))[:, None] * (1.35 if shape == "bush" else 1.0); leaf = {"v": mid + d * t[:, None], "f": f, "c": np.c_[col, np.ones(len(d))]}
    trunk = [] if shape == "bush" else [(*tree.grow(rng, [0, 0, -0.3], UP + rng.normal(0, 0.05, 3), mid[2], 0.045 * R + 0.06, 0.03 * R + 0.03, wobble=0.03, step=0.5 if cards else 1.6), 4)]
    for c, w in zip(cen, rad) if trunk and cards else ():
        a = trunk[0][0][rng.integers(len(trunk[0][0]) // 2, len(trunk[0][0]))]; t = np.linspace(0, 1, 6)[:, None]; trunk.append((a * (1 - t) + c * t + UP * (0.25 * np.linalg.norm(c - a) * np.sin(np.pi * t) * 0.4), np.linspace(0.02 * R + 0.02, 0.012, 6), 4))
    if not trunk:
        return leaf, None
    bark = tree.tubes(trunk, rng, 6 if cards else 5); bark["c"][:, :3] = np.array([0.15, 0.115, 0.085]) * rng.uniform(0.7, 1.2); return leaf, bark


def fronds(seed, banana, pairs):
    """ต้นมะพร้าวหรือกล้วย: ทางใบโค้ง มีใบย่อยสองข้าง (กล้วย = ใบย่อยกว้างติดกันแบบใบแตก)"""
    rng = np.random.default_rng(seed); H, n, L, leaf_l, leaf_w = (rng.uniform(1.9, 2.6), 9, 1.75, 0.27, 1.5 / pairs) if banana else (rng.uniform(6.5, 9.5), 26, 4.1, 0.85, 2.6 / pairs); stem = tree.grow(rng, [0, 0, -0.3], UP + np.r_[rng.normal(0, 0.12, 2), 0], H + 0.3, 0.12 if banana else 0.17, 0.07 if banana else 0.1, up=0.03, wobble=0.01, step=0.3); parts, ribs = [], [(*stem, 4)]
    for k in range(n):
        az = k * GOLDEN + rng.normal(0, 0.15); q = (k + 0.5) / n; lean = 0.15 + 1.25 * q; bend = rng.uniform(0.9, 1.35) if banana else rng.uniform(0.9, 1.3); t = np.linspace(0, 1, 13); th = lean + bend * t; ds = L * rng.uniform(0.85, 1.1) / 12
        run = np.r_[0, np.cumsum(np.sin((th[1:] + th[:-1]) / 2) * ds)]; up = np.r_[0, np.cumsum(np.cos((th[1:] + th[:-1]) / 2) * ds)]; way = np.array([np.cos(az), np.sin(az), 0]); side = np.array([-way[1], way[0], 0]); rib = stem[0][-1] + way * run[:, None] + UP * up[:, None]; ribs.append((rib, np.linspace(0.022, 0.004, 13), 4))
        s = np.linspace(0.14, 0.99, pairs); at = np.stack([np.interp(s, t, rib[:, j]) for j in range(3)], 1); tan = unit(np.stack([np.interp(s, t, np.gradient(rib[:, j])) for j in range(3)], 1)); size = np.sin(np.pi * np.clip(s * 0.9 + 0.08, 0, 1)) ** 0.6
        for sg in (-1, 1):
            out = unit(sg * side + tan * (0.12 if banana else 0.75) - UP * (0.25 if banana else 0.35) + rng.normal(0, 0.06, (pairs, 3))); l = (leaf_l * size * rng.uniform(0.85, 1.1, pairs))[:, None]; w = tan * leaf_w * (0.5 if banana else 0.32); tip = at + out * l - UP * l * (0.12 if banana else 0.3); col = np.tile(np.array([0.1, 0.17, 0.035] if banana else [0.06, 0.1, 0.022]) * rng.uniform(0.75, 1.25) + 0.12 * (q > 0.86) * np.array([1.0, 0.6, 0.25]), (pairs * 4, 1))
            parts.append({"v": np.stack([at - w, at + w, tip + w * (0.85 if banana else 0.15), tip - w * (0.85 if banana else 0.15)], 1).reshape(-1, 3), "f": np.arange(pairs * 4).reshape(-1, 4), "c": np.c_[col, np.ones(pairs * 4)]})
    bark = tree.tubes(ribs, rng, 7); bark["c"][:, :3] = [0.13, 0.15, 0.06] if banana else [0.2, 0.17, 0.13]; return join(*parts), bark


def egret(flap):
    """นกยางขาวกำลังบิน หันหน้าไป +x ปีกกว้างราว 0.95 ม.; flap = มุมยกปีก (เรเดียน)"""
    rng = np.random.default_rng(0); line = lambda pts, rad: (np.array(pts, float), np.array(rad, float), 4)
    body = tree.tubes([line([[-0.17, 0, 0.0], [-0.12, 0, 0], [-0.04, 0, -0.005], [0.05, 0, 0], [0.11, 0, 0.012], [0.15, 0, 0.03], [0.165, 0, 0.055], [0.19, 0, 0.066], [0.215, 0, 0.062]], [0.008, 0.03, 0.05, 0.05, 0.036, 0.022, 0.02, 0.019, 0.009])], rng, 8); body["c"][:, :3] = 0.82
    bill = tree.tubes([line([[0.212, 0, 0.062], [0.24, 0, 0.058], [0.268, 0, 0.053]], [0.008, 0.005, 0.001])], rng, 6); bill["c"][:, :3] = [0.7, 0.42, 0.04]; legs = tree.tubes([line([[-0.13, y, -0.012], [-0.24, y, -0.02], [-0.33, y, -0.012]], [0.006, 0.004, 0.003]) for y in (-0.012, 0.012)], rng, 5); legs["c"][:, :3] = [0.05, 0.05, 0.035]; wings = []
    for sg in (-1, 1):
        s = np.array([0, 0.08, 0.17, 0.25, 0.33, 0.41, 0.475]); ang = flap * np.where(s < 0.2, 1.0, 0.45); y = 0.035 + np.r_[0, np.cumsum(np.diff(s) * np.cos(ang[1:]))]; z = 0.03 + np.r_[0, np.cumsum(np.diff(s) * np.sin(ang[1:]))]; lead = np.array([0.075, 0.095, 0.105, 0.09, 0.06, 0.01, -0.07]); chord = np.array([0.17, 0.185, 0.18, 0.165, 0.145, 0.11, 0.02])
        g = np.stack([np.stack([lead - chord * u, sg * y, z + 0.022 * np.sin(np.pi * u) - 0.012 * u], 1) for u in (0, 0.33, 0.66, 1.0)], 1); m = sheet(g[..., 0], g[..., 1], g[..., 2], np.full((7, 4, 3), 0.85)); wings.append(m)
    return join(body, bill, legs, *wings)


# ---------- การโปรยของลงบนพื้น
def scatter(field, seed, density, chance, kinds, size, box=None, tilt=0.0, shade=None):
    """โปรย density ชิ้นต่อ ตร.ม. เก็บไว้ตามโอกาส chance(g) คืนตำแหน่ง มุมหมุน ขนาด แบบ และสีคูณ"""
    rng = np.random.default_rng([field.seed, seed]); hx, hy = field.half + 5 if box is None else box; n = rng.poisson(density * 4 * hx * hy); xy = rng.uniform(-1, 1, (n, 2)) * [hx, hy]; g = field.ground(*xy.T); ok = rng.random(n) < chance(g, xy); g = {k: v[ok] for k, v in g.items()}; xy = xy[ok]; n = len(xy)
    col = np.ones((n, 3)) * rng.uniform(0.8, 1.2, (n, 1)); col = col * shade(g) if shade else col
    return {"p": np.c_[xy, g["z"]], "rot": np.c_[rng.normal(0, tilt, (n, 2)), rng.uniform(0, 2 * np.pi, n)], "size": size(rng, n), "kind": rng.integers(kinds, size=n), "shade": np.c_[np.clip(col, 0, 4), np.ones(n)]}


def cover_crop(field, amount=1.0):
    """รายการของบนพื้น: ชื่อ -> จุดที่โปรย; amount < 1 คือรุ่นเบาสำหรับเปิดหมุนดู"""
    turn = lambda g: 1 + ramp(g["dry"], 0.25, 0.95)[:, None] * np.array([1.9, 0.85, 1.9]); wide = lambda lo, hi: lambda rng, n: rng.uniform(lo, hi, n) * (1 + 0.55 * (1 - amount)); soil = lambda g: field_soil(g) * 1.05; edge = lambda g: ramp(g["out"], 1.8, 4.5)
    field_soil = lambda g: g["c"] * (1 - 0.35 * g["cover"])[:, None]; rock = lambda rng, n: np.minimum(0.0055 * rng.uniform(1e-3, 1, n) ** -0.42, 0.05); hx, hy = field.half
    return {"หญ้าเตี้ย": scatter(field, 1, 120 * amount, lambda g, _: g["cover"] ** 1.3, 6, wide(0.7, 1.35), shade=turn),
            "หญ้ากลาง": scatter(field, 2, 16 * amount, lambda g, _: g["cover"] * (0.3 + 0.7 * edge(g)) * (1 - 0.6 * ramp(-g["near"], -0.7, -0.3)), 4, wide(0.6, 1.2), shade=turn),
            "หญ้าสูงรอบแปลง": scatter(field, 3, 5 * amount, lambda g, _: edge(g) * (g["cover"] > 0.45), 4, wide(0.6, 1.25), box=(hx + 26, hy + 26), shade=turn),
            "หญ้านอกแปลง": scatter(field, 4, 22 * amount, lambda g, _: ramp(g["out"], 4, 6) * g["cover"] * ramp(-g["out"], -30, -8), 6, wide(1.3, 2.4), box=(hx + 28, hy + 28), shade=turn),
            "ฟาง": scatter(field, 5, 20 * amount, lambda g, _: (0.25 + 0.75 * g["dry"]) * (1 - 0.6 * g["bare"]), 4, wide(0.7, 1.4)),
            "วัชพืช": scatter(field, 6, 5 * amount ** 0.5, lambda g, _: (0.15 + 0.85 * g["cover"]) * (1 - g["bare"]) * (1 - 0.7 * g["dry"]), 6, wide(0.7, 1.4)),
            "ใบแห้ง": scatter(field, 7, 34 * amount ** 0.7, lambda g, _: np.exp(-(g["near"] / 1.25) ** 2) + 0.012, 6, wide(0.8, 1.2), tilt=0.08),
            "ก้อนดิน": scatter(field, 8, 95 * amount, lambda g, _: (1 - g["cover"]) ** 1.4 * (1 - 0.45 * g["bare"]), 6, rock, tilt=0.5, shade=soil),
            "กิ่งตัดทิ้ง": scatter(field, 9, 2.6 * amount ** 0.5, lambda g, _: 0.25 + 0.75 * ramp(g["near"], 0.8, 1.8) * (g["out"] < 2), 5, wide(0.7, 1.3), tilt=0.03)}


def rows(field, kind, gap, lo, hi, rng, shake=0.08):
    """ต้นพืชที่ปลูกเป็นแถวในแปลงไร่ชนิด kind ห่างจากสวน lo-hi ม.; gap = (ระหว่างแถว, ระหว่างต้น)"""
    R = hi + np.hypot(*field.half) + 10; u, v = (a.ravel() for a in np.meshgrid(*(np.arange(-(R // g), R // g + 1) * g for g in gap))); P = []
    for turn, (a, b) in enumerate(((v, u), (u, v))):
        k, d, t = cell(a, b); ok = (k == kind) & (t == turn) & (d > 2.4); P.append(np.stack(from_plot(a[ok], b[ok]), 1))
    p = np.vstack(P); p += rng.normal(0, shake, p.shape); out = np.hypot(*np.maximum(np.abs(p) - field.half, 0).T); return p[(out > lo) & (out < hi) & (np.abs(p[:, 0] - field.road(p[:, 1])) > 3.5)]


def standing(field, rng, P, K, S):
    """รวมกลุ่มต้นไม้ (ตำแหน่ง แบบ ขนาด) เป็นรายการโปรยพร้อมความสูงดินและสีที่ต่างกันเล็กน้อย"""
    xy = np.vstack(P); n = len(xy); z = field.ground(*xy.T)["z"]
    return {"p": np.c_[xy, z - 0.1], "rot": np.c_[np.zeros((n, 2)), rng.uniform(0, 2 * np.pi, n)], "size": np.concatenate(S), "kind": np.concatenate(K), "shade": np.c_[np.tile(rng.uniform(0.72, 1.3, (n, 1)), 3) * (1 + rng.normal(0, 0.06, (n, 3))), np.ones(n)]}


def crops(field, light=False):
    """พืชไร่เป็นแถวในแปลงใกล้สวน แบบ 0-2 มันสำปะหลัง 3-5 อ้อย ไกลกว่านี้เห็นแค่ลายแถวในวัสดุ"""
    rng = np.random.default_rng([field.seed, 70]); w = 1 + light; P = [rows(field, k, (ROW * w, gap * w), 35, 190, rng) for k, gap in ((0, 1.0), (1, 0.85))]
    return standing(field, rng, P, [rng.integers(3 * k, 3 * k + 3, len(p)) for k, p in enumerate(P)], [rng.uniform(0.8, 1.2, len(p)) * (1 + 0.45 * light) for p in P])


def surround(field, light=False):
    """ต้นไม้รอบสวน แบบ 0-3 พุ่มกว้าง 4-6 สูงชะลูด 7-9 ไม้พุ่ม 10-11 มะพร้าว 12-13 กล้วย; คืน (แนวรอบแปลง, แนวขอบไร่ สวนมะม่วง และป่าบนเขา)"""
    rng = np.random.default_rng([field.seed, 50]); hx, hy = field.half; P, K, S = [], [], []
    def put(xy, kinds, lo, hi):
        P.append(xy); K.append(rng.choice(kinds, len(xy))); S.append(rng.uniform(lo, hi, len(xy)))
    a, b = hx + 44, hy + 17  # แนวกันลมด้านเหนือหนาแน่น ด้านตะวันออกโปร่งกว่า ด้านใต้และตะวันตกเปิดโล่งให้กล้องโดรน
    x = np.arange(-a, a, 2.7); put(np.c_[x + rng.normal(0, 0.9, len(x)), b + 5 * fbm(x / 30, 0 * x, 3, 2) + rng.normal(0, 1.3, len(x))], [0, 1, 2, 3, 4, 5, 6, 0, 1], 0.55, 1.05)
    x = np.arange(-a, a, 1.5); put(np.c_[x + rng.normal(0, 0.6, len(x)), b - 3 + 5 * fbm(x / 30, 0 * x, 3, 2) + rng.normal(0, 0.9, len(x))], [7, 8, 9], 0.6, 1.5)
    y = np.arange(-hy - 6, b, 5.5); put(np.c_[hx + 21 + rng.normal(0, 2.2, len(y)), y + rng.normal(0, 1.5, len(y))], [0, 1, 2, 4, 5, 7, 8, 9], 0.5, 0.95)
    y = np.arange(-hy - 4, b, 4.5); put(np.c_[-hx - 17 + rng.normal(0, 2.5, len(y)), y + rng.normal(0, 2.5, len(y))], [7, 8, 9], 0.35, 0.8)
    put(np.array([[hx + 15, hy + 11], [hx + 17.5, hy + 12.5], [-hx - 13, hy + 12], [hx + 27, hy + 4]]), [10, 11], 0.8, 1.05); put(np.array([[-hx - 11.5, hy + 8], [-hx - 13, hy + 9.4], [-hx - 12.6, hy + 7], [hx + 14, hy + 8.6], [hx + 15.4, hy + 7.8]]), [12, 13], 0.8, 1.2); near = standing(field, rng, P, K, S); P, K, S = [], [], []
    def zone(n, lo, hi, chance, *how):
        r, w = np.sqrt(rng.uniform(lo ** 2, hi ** 2, n)), rng.uniform(0, 2 * np.pi, n); xy = np.c_[r * np.cos(w), r * np.sin(w)]; g = field.ground(*xy.T); put(xy[rng.random(n) < chance(g, xy)], *how)
    clump = lambda xy: ramp(fbm(xy[:, 0] / 60, xy[:, 1] / 60, 77, 3), -0.25, 0.4); hedge = lambda xy: ramp(-cell(*to_plot(*xy.T))[1], -4.5, -1); m = 0.12 if light else 1.0
    zone(int(90000 * m), 45, 800, lambda g, xy: (g["zone"] > 0.9) * (1 - g["wood"]) * (0.006 + 0.8 * hedge(xy) * clump(xy)), [0, 1, 2, 3, 4, 5, 7, 8, 9, 8, 10], 0.5, 1.1)
    zone(int(52000 * m * (0.75 if light else 1)), 420, 1150, lambda g, xy: 0.95 * g["wood"], [0, 1, 2, 3], *((1.7, 3.2) if light else (0.9, 1.6))); zone(int(40000 * m * (0.75 if light else 1)), 1150, 2200, lambda g, xy: 0.85 * g["wood"], [0, 1, 2, 3], *((2.0, 3.8) if light else (1.1, 2.0)))
    put(rows(field, 5, (7.2, 7.2), 34, 200 if light else 420, rng, 0.35), [0, 1, 2, 3], 0.42, 0.62); return near, standing(field, rng, P, K, S)


def pipes(field, sides=8):
    """ท่อ PVC สีฟ้าหัวแปลง ท่อ PE ดำตามแถว และหัวมินิสปริงเกลอร์ข้างต้น"""
    rng = np.random.default_rng([field.seed, 60]); hx, hy = field.half; blue, black, z = [], [], lambda p, up: np.c_[p, field.ground(*p.T)["z"] + up]; y = np.arange(-hy - 1.5, hy + 1.5, 0.25); blue.append((z(np.c_[-hx - 2.7 + 0.05 * noise(y / 3, 0 * y, 5), y], 0.02), np.full(len(y), 0.028), 4))
    for r in range(field.rows if field.pattern != "scatter" else 0):
        at = hy - r * field.gap[1] - 0.42; x = np.arange(-hx - 2.7, hx + 0.8, 0.2); black.append((z(np.c_[x, at + 0.12 * noise(x / 2.2, 0 * x + r, 6)], 0.008), np.full(len(x), 0.0095), 4)); q = black[-1][0][0]; blue.append((q + np.array([[0, 0, 0], [0, 0, 0.32], [0.03, 0, 0.35], [0.22, 0, 0.35], [0.25, 0, 0.32], [0.25, 0, 0.0]]), np.full(6, 0.015), 4))
        for t in np.flatnonzero(field.r == r):
            q = black[-1 - 0][0]; i = np.abs(q[:, 0] - field.xy[t, 0] - 0.35).argmin(); lean = rng.normal(0, 0.03, 2); black.append((q[i] + np.array([[0, 0, 0], [*lean, 0.3], [*lean, 0.315], [*lean, 0.34]]), np.array([0.003, 0.003, 0.009, 0.006]), 4)); black.insert(0, black.pop())
    out = [tree.tubes(p, rng, sides) if p else None for p in (blue, black)]
    for m, c in zip(out, ([0.05, 0.3, 0.52], [0.018, 0.018, 0.02])):
        if m:
            m["c"][:] = [*c, 0.42]
    return [m for m in out if m]


def sketch(field, path, px=26):
    """ผังมุมบนแบบเร็ว ไม่ใช่ภาพเรนเดอร์: สีดิน เงาเนิน วงพุ่ม และเลขแถว-ต้น"""
    from PIL import Image, ImageDraw
    hx, hy = field.half + 9; x, y = np.meshgrid(np.arange(-hx, hx, 1 / px), np.arange(hy, -hy, -1 / px)); g = field.ground(x, y); zy, zx = np.gradient(g["z"] * px); sun = np.clip((0.55 * zx - 0.35 * zy + 0.76) / np.sqrt(1 + zx ** 2 + zy ** 2), 0.05, 1.4) / 0.76
    im = Image.fromarray((np.clip(g["c"] * sun[..., None] * 1.9, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for r, c, (px0, py0), k, s in zip(field.r, field.c, field.xy, field.kind, field.scale):
        q = np.array([px0 + hx, hy - py0]) * px; w = KINDS[k][2] / 2 * s * px; d.ellipse((*(q - w), *(q + w)), outline=(20, 70, 25), width=3); d.text(tuple(q - 9), f"{r + 1}-{c + 1}", fill="white")
    im.save(path)


if __name__ == "__main__":
    F = Field(); assert len(F.xy) == 48 and F.xy[0, 0] < -13 and F.xy[0, 1] > 9 and (F.r[0], F.c[0], F.r[-1], F.c[-1]) == (0, 0, 5, 7)
    for kw, n in (({}, 48), ({"pattern": "stagger"}, 48), ({"pattern": "scatter", "seed": 3}, 48), ({"missing": 0.25}, 36), ({"rows": 20, "cols": 25, "gap": (3, 3)}, 500), ({"rows": 1, "cols": 1}, 1)):
        q = Field(**kw); d = np.hypot(*(q.xy[:, None] - q.xy[None]).transpose(2, 0, 1)) + 99 * np.eye(len(q.xy)); assert len(q.xy) == n and d.min() > 0.55 * q.gap.min(), (kw, d.min())
        assert len(set(zip(q.r, q.c))) == n; ex = np.array([[0.075, 0], [-0.075, 0], [0, 0.075], [0, -0.075]]); low = q.ground(*(q.xy[:, None] + ex).reshape(-1, 2).T)["z"].reshape(-1, 4).min(1); assert (q.z - low < 0.05).all()  # โคนต้นฝังดิน 6 ซม. จึงไม่ลอยแม้อยู่บนเนิน
    g = F.ground(*np.meshgrid(np.linspace(-14, 14, 300), np.linspace(-10, 10, 200))); assert 2.4 < np.ptp(g["z"]) < 4.0 and 0 <= g["cover"].min() and g["cover"].max() <= 1 and g["cover"][g["bare"] > 0.7].mean() < 0.35 < g["cover"][g["bare"] < 0.05].mean()
    for m in (*land(F, 0.4), tuft(1, 40, 0.05, 0.06, 0.003, 0.3), tuft(2, 40, 0.1, 0.15, 0.003, 1, lie=1), weed(1), weed(2), litter(1), clod(1), stick(1), cassava(1), cassava(2, 14, 1), cane(1), shed(F), *big_tree(1, "dome", 3000), *big_tree(2, "tall", 3000), big_tree(3, "bush", 900)[0], *big_tree(1, "dome", 0), big_tree(7, "bush", 0)[0], *fronds(1, True, 12), *fronds(2, False, 20), egret(0.6), egret(-0.4), *pipes(F)):
        assert np.isfinite(m["v"]).all() and m["f"].min() == 0 and m["f"].max() == len(m["v"]) - 1 and len(m["c"]) == len(m["v"]) and (m["c"] >= 0).all()
    a, b = np.random.default_rng(0).uniform(-300, 300, (2, 500)); assert np.abs(np.array(to_plot(*from_plot(a, b))) - [a, b]).max() < 1e-4
    near, far = surround(F, True)
    for name, s in {**cover_crop(F, 0.1), "รอบแปลง": near, "ไกล": far, "พืชไร่": crops(F, True)}.items():
        assert len(s["p"]) == len(s["rot"]) == len(s["size"]) == len(s["kind"]) == len(s["shade"]) > 50 and np.isfinite(s["p"]).all() and (s["size"] > 0).all(), name
    full = cover_crop(F); print("ผ่าน | ของบนพื้น", {k: len(v["p"]) for k, v in full.items()}, "| ต้นไม้รอบสวน", [len(s["p"]) for s in surround(F)], "| พืชไร่", len(crops(F)["p"]), "| ดินสูงต่ำ", round(float(np.ptp(g["z"])), 2), "ม.")
    if len(sys.argv) > 1:
        sketch(F, sys.argv[1])
