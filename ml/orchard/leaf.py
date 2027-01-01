"""ผิวใบน้อยหน่า 8 แบบ คำนวณเองทั้งหมดในหน่วยมิลลิเมตร ไม่ได้ใช้ภาพถ่าย
เส้นแขนงข้างละ 8-15 เส้น https://plantbiodiversity.myspecies.info/taxonomy/term/26/descriptions
แบบ 0-4 ใบปกติ, 5 ขอบเริ่มเหลือง, 6 ใบแก่เหลือง, 7 มีรอยแมลงกัด
python ml/orchard/leaf.py โฟลเดอร์ [ความกว้างต่อใบเป็นพิกเซล] [sick]   (ใช้ numpy, scipy, Pillow) sick = ใบชุดเดิมแต่ใส่อาการใบจุด"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree

L, HALF = 120.0, 24.0  # ยาว 12 ซม. กว้าง 4.8 ซม.
H_MIN, H_MAX = -0.7, 0.7  # ช่วงความสูงผิว มม. ต้องตรงกับ render.py
COLS, ROWS = 4, 2
CORES = -1  # -1 = ทุกคอร์


def half_width(t):
    t = np.clip(t, 0, 1); return HALF * np.maximum(t ** 0.6 * (1 - t) ** 0.78 / 0.3892, 0.02)


def step(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def noise(rng, shape, mm, octaves=1, keep=0.5):
    """ลายสุ่มนุ่มๆ ขนาดก้อน mm ค่าเฉลี่ย 0 ส่วนเบี่ยงเบน 1"""
    out = np.zeros(shape); amp = 1.0
    for _ in range(octaves):
        n = (int(np.ceil(L / mm)) + 4, int(np.ceil(2 * HALF / mm)) + 4); g = rng.normal(size=n)
        z = zoom(g, (shape[0] / (n[0] - 3), shape[1] / (n[1] - 3)), order=3)[:shape[0], :shape[1]]
        out += amp * z; amp *= keep; mm /= 2
    return (out - out.mean()) / out.std()


def secondary_veins(rng):
    """เส้นแขนงงอกจากเส้นกลางทำมุมกว้าง โค้งขึ้นแล้วบางลงจนหายก่อนถึงขอบ มีเส้นสั้นแทรกบางช่วง คืนจุดกับครึ่งความหนา"""
    pts, wid = [], []
    for side in (-1, 1):
        n = int(rng.integers(8, 12)); at = np.linspace(0.04, 0.87, n) ** 0.95 + rng.normal(0, 0.012, n) + (0.02 if side > 0 else 0)
        short = [(q, True) for q in (at[:-1] + at[1:]) / 2 if rng.random() < 0.28]
        for t0, weak in [(q, False) for q in at] + short:
            x, y, ds, s = 0.0, t0 * L, 0.06, 0.0; ang = np.radians(rng.normal(63, 4) - 14 * t0); path = []
            thick = (0.065 if weak else 0.21) * (1 - 0.45 * t0) * rng.uniform(0.85, 1.1); wig = rng.uniform(0, 6.28, 3)
            stop = rng.uniform(0.35, 0.6) if weak else rng.uniform(0.85, 0.94); curl = rng.uniform(0.35, 0.5)
            while y < 0.985 * L and s < 70:
                t = y / L; w = half_width(t); r = x / w
                if r > stop:
                    break
                edge = np.arctan2(half_width(t + 0.01) - half_width(t - 0.01), 0.02 * L)  # ทิศของขอบใบ
                k = 0.85 * step(0.25, 1.05, r); h = ang * (1 - k) + (edge + curl) * k + 0.06 * np.sin(s / 2.9 + wig[0]) + 0.05 * np.sin(s / 1.3 + wig[1]) + 0.04 * np.sin(s / 0.6 + wig[2])
                x += ds * np.sin(h); y += ds * np.cos(h); s += ds; path.append((side * x, y))
            if len(path) > 20:
                f = np.linspace(0, 1, len(path)); pts.append(np.array(path)); wid.append((thick * (1 - f) ** 0.6 + 0.025) * (1 + 0.8 * np.exp(-np.arange(len(path)) * ds / 0.8)))  # โคนเส้นผายตรงรอยต่อ
    return np.vstack(pts), np.concatenate(wid)


def cells(rng, P, size):
    """ระยะถึงเส้นแบ่งช่อง (มม.) ของตาข่ายเส้นใบที่ช่องกว้างราว size มม."""
    lo = P.min(0) - 3 * size; nx, ny = ((P.max(0) + 3 * size - lo) / size).astype(int)
    g = np.stack(np.meshgrid(np.arange(nx) * 1.0, np.arange(ny) * 1.0), -1).reshape(-1, 2); g[:, 0] += 0.5 * (g[:, 1] % 2)
    seed = lo + (g + rng.uniform(-0.45, 0.45, g.shape)) * size
    d, i = cKDTree(seed).query(P, k=5, workers=CORES)  # ดูเพื่อนบ้าน 4 ช่อง ไม่งั้นค่ากระโดดตรงมุมช่อง
    edge = [(d[:, j] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(seed[i[:, 0]] - seed[i[:, j]], axis=1)) for j in range(1, 5)]
    return np.min(edge, axis=0).astype(np.float32), i[:, 0]


def tile(kind, w, h, sick=False):
    rng = np.random.default_rng(100 + kind); shape = (h, w); lerp = lambda A, B, m: A + (np.asarray(B) - A) * np.clip(m, 0, 1)[..., None]
    t = np.linspace(0, 1, h)[:, None] * np.ones((1, w)); c = np.linspace(-1, 1, w)[None] * np.ones((h, 1)); W = half_width(t); x, y = c * W, t * L
    P = np.c_[x.ravel(), y.ravel()]; rim = (1 - np.abs(c)) * W  # ระยะถึงขอบ มม.
    warp = np.dstack([noise(rng, shape, 5, 2), noise(rng, shape, 5, 2)]).reshape(-1, 2)

    mid_x = 0.22 * np.sin(y / 9 + kind) * step(0.1, 0.5, t); wm = 0.55 * (1 - t) ** 0.85 + 0.08; dm = np.abs(x - mid_x)
    mid = 1 - step(0.72, 1.12, dm / wm)
    V, vw = secondary_veins(rng); ds, i = cKDTree(V).query(P, workers=CORES); ds = ds.reshape(shape); vw = vw[i].reshape(shape)
    sec = 1 - step(0.6, 1.35, ds / vw)
    a = np.radians(52); q = np.c_[np.abs(P[:, 0]), P[:, 1] + 2 * L * (P[:, 0] > 0)] + 0.45 * warp  # แต่ละซีกวางตาข่ายตามทิศเส้นแขนงของตัวเอง
    along, across = q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a), q[:, 1] * np.sin(a) - q[:, 0] * np.cos(a)
    d1, own = cells(rng, np.c_[along, across * 0.66], 2.5); d2, _ = cells(rng, P + 0.16 * warp, 0.95); d3, own3 = cells(rng, P, 0.42)
    d1, d2, d3 = (d.reshape(shape) for d in (d1, d2, d3))
    fade = 0.55 + 0.45 * step(-1.2, 1.0, noise(rng, shape, 9, 2))
    n1 = (1 - step(0.02, 0.11, d1)) * fade; n2 = (1 - step(0.01, 0.07, d2)) * fade; n3 = 1 - step(0.0, 0.05, d3)
    veins = np.maximum(mid, sec)

    # ความสูงผิวด้านบน มม.: เส้นเป็นร่อง เนื้อใบโป่งระหว่างเส้น (หลังใบกลับด้านใน render.py)
    swell = gaussian_filter(np.minimum(1 - np.exp(-ds / 2.6), 1 - np.exp(-dm / 2.4)), h / L * 0.9, mode="nearest")  # เกลี่ยสันตรงกึ่งกลางระหว่างเส้น
    rub = noise(rng, shape, 7, 3)
    height = 0.34 * swell + 0.045 * (1 - np.exp(-d1 / 0.5)) + 0.016 * (1 - np.exp(-d2 / 0.2)) + 0.007 * step(0, 0.16, d3) + 0.045 * rub
    height -= 0.42 * np.exp(-((dm / (wm * 1.25)) ** 2)) + 0.13 * np.minimum(vw / 0.14, 1) * np.exp(-((ds / (vw * 1.7)) ** 2)) - 0.16 * np.exp(-((rim / 0.35) ** 2))

    # สี: ค่าสะท้อนแสงแบบเชิงเส้น ไม่ใช่สีบนจอ
    big, small = noise(rng, shape, 22, 3), noise(rng, shape, 2.2, 4, 0.6); cell = rng.normal(0, 1, own3.max() + 1)[own3].reshape(shape)
    patch = rng.normal(0, 1, own.max() + 1)[own].reshape(shape)
    shade = 1 + 0.07 * big + 0.035 * small + 0.025 * cell + 0.03 * patch
    front = np.ones((*shape, 3)) * [0.041, 0.120, 0.033] * shade[..., None]
    front = lerp(front, [0.066, 0.158, 0.040], 0.55 * np.exp(-dm / 2.2) + 0.4 * np.exp(-ds / 0.9))  # เนื้อใบใกล้เส้นซีดกว่า
    front = lerp(front, [0.105, 0.21, 0.058], 0.27 * n1 + 0.12 * n2); front = lerp(front, [0.17, 0.29, 0.075], 0.75 * sec)
    front = lerp(front, [0.27, 0.38, 0.115], 0.92 * mid); front = lerp(front, [0.27, 0.32, 0.075], 0.75 * np.exp(-((rim / 0.22) ** 2)))
    back = np.ones((*shape, 3)) * [0.155, 0.255, 0.148] * (1 + 0.04 * big + 0.03 * small + 0.03 * cell)[..., None]
    back = lerp(back, [0.075, 0.145, 0.062], 0.42 * n1 + 0.46 * n2); back = lerp(back, [0.37, 0.47, 0.30], 0.85 * sec)
    back = lerp(back, [0.43, 0.52, 0.32], 0.95 * mid); back = lerp(back, [0.27, 0.33, 0.13], 0.6 * np.exp(-((rim / 0.22) ** 2)))
    thru = np.ones((*shape, 3)) * [0.092, 0.205, 0.010] * (1 + 0.09 * big + 0.05 * small + 0.06 * cell)[..., None]
    thru = lerp(thru, [0.17, 0.29, 0.02], 0.5 * n1 + 0.3 * n2); thru = lerp(thru, [0.13, 0.19, 0.018], 0.75 * sec); thru = lerp(thru, [0.045, 0.06, 0.008], 0.9 * mid)
    cover = np.ones(shape); rough = 0.43 + 0.035 * rub + 0.03 * small + 0.1 * veins + 0.03 * n1

    def stain(mask, f, b, th):
        nonlocal front, back, thru
        front, back, thru = lerp(front, f, mask), lerp(back, b, mask), lerp(thru, th, mask)
    if kind in (5, 6):  # เหลืองไล่จากขอบและระหว่างเส้น เส้นใบเขียวทีหลังสุด
        far = 1.1 - 0.75 * np.exp(-np.minimum(ds, dm) / 3.0); spread = np.exp(-rim / (5 if kind == 5 else 40)) * far + 0.16 * big + 0.05 * small
        yellow = step(0.42, 0.85, spread) if kind == 5 else step(-0.05, 0.45, spread)
        stain(0.92 * yellow, [0.43, 0.29, 0.03], [0.44, 0.35, 0.12], [0.48, 0.28, 0.006]); burn = step(0.86, 1.15, np.exp(-rim / 2.5) + 0.22 * big) * (1 if kind == 6 else 0.7)
        stain(burn, [0.15, 0.075, 0.03], [0.2, 0.12, 0.06], [0.09, 0.035, 0.006]); rough += 0.22 * burn
    aged = kind >= 5
    for _ in range((2, 0, 1, 0, 2, 5, 14, 3)[kind]):  # ใบปกติมีแค่จุดฝุ่นเล็กๆ ไม่ให้ดูเหมือนใบเป็นโรค
        q = rng.uniform(0.08, 0.92); px, py = rng.uniform(-0.85, 0.85) * half_width(q), q * L; r = rng.lognormal(-1.0, 0.45) if aged else rng.uniform(0.12, 0.24)
        d = np.hypot(x - px, y - py) / r + 0.16 * small; core = 1 - step(0.7, 1.0, d)
        stain(0.5 * aged * (1 - step(0.9, 1.9, d)), [0.24, 0.24, 0.04], [0.27, 0.28, 0.12], [0.27, 0.24, 0.01]); stain(core, [0.10, 0.052, 0.026], [0.14, 0.08, 0.045], [0.03, 0.012, 0.004]); height -= 0.05 * core; rough += 0.2 * core
    if kind == 7:  # รอยกัด: ขอบแหว่งเป็นโค้งกับรูในเนื้อใบ มีแผลเป็นน้ำตาลรอบๆ
        d = np.full(shape, 9.0)
        for q, a, r in ((0.34, 1.0, 5.2), (0.40, 1.02, 4.4), (0.71, -1.0, 3.6), (0.56, 0.42, 2.0), (0.29, -0.55, 1.4), (0.60, -0.38, 1.0)):
            d = np.minimum(d, np.hypot(x - a * half_width(q), y - q * L) - r * (1 + 0.1 * small))
        d = np.where(dm < wm * 1.6, 9.0, d); cover = step(-0.03, 0.03, d)
        stain(np.exp(-np.clip(d, 0, None) / 0.35), [0.16, 0.09, 0.04], [0.2, 0.13, 0.07], [0.08, 0.035, 0.006]); stain(0.5 * np.exp(-np.clip(d, 0, None) / 1.3), [0.22, 0.24, 0.05], [0.25, 0.27, 0.12], [0.25, 0.23, 0.01])
    if sick:  # ใบจุด: แผลน้ำตาลอมม่วงขอบหยักลามจากขอบหรือปลายใบ มีจุดกระจาย และเนื้อใบรอบแผลเหลือง
        rng = np.random.default_rng(500 + kind); wide, tip, spots, pale = ((3, 0, 16, 0.1), (8, 0, 9, 0.2), (4, 0.24, 8, 0.3), (3, 0, 30, 0.6), (11, 0.3, 10, 0.5), (5, 0, 14, 0), (7, 0.2, 12, 0), (5, 0, 12, 0.2))[kind]
        s = np.maximum(wide * (0.35 + 0.8 * noise(rng, shape, 24, 2)) - rim, (t - 1 + tip) * L - 0.12 * np.abs(x) if tip else -99)
        for _ in range(spots):
            q = rng.uniform(0.1, 0.95); s = np.maximum(s, rng.lognormal(0.45, 0.5) - np.hypot(x - rng.uniform(-0.9, 0.9) * half_width(q), y - q * L))
        s += 1.2 * noise(rng, shape, 6, 5, 0.62) - 0.7 * sec; bare = 1 - 0.8 * mid; lesion = step(-0.2, 0.4, s) * bare; age = noise(rng, shape, 5, 4)
        stain(np.clip(0.8 * step(-6, 0.5, s) + pale * (1 - np.exp(-np.minimum(ds, dm) / 2.5)), 0, 0.9) * bare, [0.30, 0.285, 0.035], [0.34, 0.345, 0.11], [0.40, 0.31, 0.008]); stain(lesion, [0.062, 0.031, 0.031], [0.13, 0.082, 0.075], [0.022, 0.007, 0.004])
        stain(0.6 * lesion * step(0.2, 1.6, age) * step(1, 4, s), [0.19, 0.125, 0.11], [0.22, 0.155, 0.14], [0.03, 0.01, 0.006]); height -= 0.05 * lesion; rough += 0.22 * lesion
    return front, back, thru, height, cover, np.clip(rough, 0.2, 0.95)


def srgb(a):
    a = np.clip(a, 0, 1); return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def main(out, w=768, sick=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); h = w * 8 // 3
    tiles = [tile(k, w, h, sick) for k in range(COLS * ROWS)]
    atlas = lambda i: np.vstack([np.hstack([tiles[r * COLS + k][i] for k in range(COLS)]) for r in range(ROWS)])[::-1]  # แถวแรกของภาพคือปลายบนของ UV
    byte = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    for i, name in enumerate(("front", "back", "through")):
        Image.fromarray(byte(srgb(atlas(i)))).save(out / f"leaf_{name}.png")
    H = np.clip(atlas(3), H_MIN, H_MAX)
    Image.fromarray(((H - H_MIN) / (H_MAX - H_MIN) * 65535 + 0.5).astype(np.uint16)).save(out / "leaf_height.png")  # 16 บิต กันผิวเป็นขั้นบันได
    cover, rough = atlas(4), atlas(5); Image.fromarray(byte(np.dstack([cover, rough, np.zeros_like(rough)]))).save(out / "leaf_mask.png")
    print(f"[ผิวใบ] {COLS * ROWS} แบบ ภาพ {COLS * w}x{ROWS * h} พิกเซล")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 768, "sick" in sys.argv[3:])
