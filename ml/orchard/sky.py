"""เมฆของสวนจำลอง: ปั้นก้อนเมฆสามมิติ แล้วไล่แสงแดดผ่านเมฆตามแนวสายตา ไม่ใช้ภาพถ่าย
python ml/orchard/sky.py OUTDIR -> cloud.png ครึ่งฟ้าบน แกนนอน = มุมรอบตัว แกนตั้ง = รากที่สองของมุมเงย (ใกล้ขอบฟ้าได้ความละเอียดมากกว่า)
RGB = สีเมฆเทียบกับเมฆขาวกลางแดด, A = ความทึบ"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from orchard import SUN, ramp

BASE, TOP, CELL, N = 900.0, 2300.0, (50.0, 50.0, 40.0), (416, 416, 35)  # ฐานเมฆ ยอดเมฆ ขนาดช่อง (ม.) และจำนวนช่อง


def field(rng, shape, cell, wave, slope):
    """สนามสุ่มที่ต่อขอบกันได้ คลื่นใหญ่สุดราว wave เมตร คลื่นเล็กอ่อนลงตาม slope"""
    k = np.sqrt(sum(f ** 2 for f in np.meshgrid(*(np.fft.fftfreq(n, d) for n, d in zip(shape[:-1], cell)), np.fft.rfftfreq(shape[-1], cell[-1]), indexing="ij"))) * wave
    amp = np.where(k > 0, (np.minimum(k, 1) ** 2) / np.maximum(k, 1) ** slope, 0); f = np.fft.irfftn(np.fft.rfftn(rng.normal(0, 1, shape)) * amp, shape, axes=(0, 1, 2)); return (f / f.std()).astype(np.float32)


def clouds(seed, cover):
    rng = np.random.default_rng(seed); h = ((np.arange(N[2]) + 0.5) / N[2])[None, None]
    shape = 0.75 * field(rng, N, CELL, 1900.0, 2.6) + 0.55 * field(rng, (*N[:2], 1), (*CELL[:2], 1.0), 5200.0, 2.0)
    puff = 1 - np.abs(field(rng, N, CELL, 620.0, 1.7)); level = np.quantile(shape, 1 - cover)  # สันนูนแบบดอกกะหล่ำ
    d = shape - level + 0.42 * puff - 0.25 - 1.5 * h ** 1.4; d = np.clip(d * 1.6, 0, 1) * ramp(h, 0.0, 0.05); d = np.pad(d, ((0, 0), (0, 0), (0, 1))).astype(np.float32)
    grid = np.stack(np.meshgrid(*(np.arange(n, dtype=np.float32) for n in d.shape), indexing="ij")); depth = np.zeros_like(d)  # ความหนาเมฆที่แดดต้องผ่าน
    for k in range(14):
        at = grid + (SUN / CELL * 75.0 * (k + 0.5)).astype(np.float32)[:, None, None, None]; depth += np.where(at[2] < d.shape[2] - 1, map_coordinates(d, at, order=1, mode="grid-wrap"), 0) * 75.0
    return d, depth, field(rng, (96, 96, 96), (9.0, 9.0, 9.0), 230.0, 1.3)


def panorama(seed=12, cover=0.3, size=(4096, 1024), steps=96):
    d, depth, fine = clouds(seed, cover); rng = np.random.default_rng(0); w, h = size; az = (np.arange(w) + 0.5) / w * 2 * np.pi; el = ((np.arange(h) + 0.5) / h) ** 2 * np.pi / 2; out = np.zeros((h, w, 4), np.float32)
    rows = np.arange(h)[np.sin(el) > TOP / 90000.0]
    for part in np.array_split(rows, 24):
        E, A = np.meshgrid(el[part], az, indexing="ij"); way = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)]).astype(np.float32); t0, t1 = BASE / way[2], TOP / way[2]; dt = (t1 - t0) / steps; T, L, far = np.ones_like(E, np.float32), np.zeros((3, *E.shape), np.float32), np.zeros_like(E, np.float32)
        mu = np.tensordot(SUN, way, 1); hg = lambda g: (1 - g * g) / (1 + g * g - 2 * g * mu) ** 1.5; phase = [0.72 * hg(0.62 * q) + 0.28 * hg(-0.3 * q) for q in (1, 0.5, 0.25)]; jit = rng.random(E.shape, np.float32)
        for k in range(steps):
            t = t0 + (k + jit) * dt; p = way * t; at = np.stack([p[0] / CELL[0], p[1] / CELL[1], (p[2] - BASE) / CELL[2] - 0.5]); at[2] = np.clip(at[2], 0, d.shape[2] - 1); s = map_coordinates(d, at, order=1, mode="grid-wrap"); on = (s > 0.002) & (T > 0.01)
            if not on.any():
                continue
            q = p[:, on]; s = s[on]; s = np.clip(s - 0.3 * np.clip(0.55 + 0.45 * map_coordinates(fine, q / 9.0, order=1, mode="grid-wrap"), 0, 1.4) * (1 - s), 0, 1); tau = map_coordinates(depth, at[:, on], order=1, mode="grid-wrap") * 0.024; up = (q[2] - BASE) / (TOP - BASE)
            sun = sum(0.55 ** i * np.exp(-tau * 0.42 ** i) * phase[i][on] for i in range(3)); light = np.stack([sun * 0.62 * c + a + b * up for c, a, b in ((1.0, 0.27, 0.12), (0.97, 0.3, 0.15), (0.92, 0.35, 0.2))]); step = np.exp(-s * 0.03 * np.minimum(dt[on], 160)); gain = T[on] * (1 - step)
            L[:, on] += light * gain; far[on] += t[on] * gain; T[on] *= step
        a = 1 - T; seen = np.maximum(a, 1e-4); far = far / seen; out[part, :, :3] = np.moveaxis(L / seen, 0, -1); out[part, :, 3] = a * np.exp(-((far / 17000.0) ** 1.5))
    soft = gaussian_filter(np.dstack([out[..., :3] * out[..., 3:], out[..., 3]]), (0.6, 0.6, 0), mode=("nearest", "wrap", "nearest")); return np.dstack([soft[..., :3] / np.maximum(soft[..., 3:], 1e-4), soft[..., 3]])


if __name__ == "__main__":
    dst = Path(sys.argv[1]); dst.mkdir(parents=True, exist_ok=True); im = panorama(); h, w = im.shape[:2]; sun = im[int((np.arcsin(SUN[2]) / (np.pi / 2)) ** 0.5 * h), int(np.arctan2(SUN[1], SUN[0]) / (2 * np.pi) % 1 * w), 3]
    assert np.isfinite(im).all() and sun < 0.05 and 0.15 < (im[..., 3] > 0.5).mean() < 0.7 and 0.5 < np.percentile(im[im[..., 3] > 0.8][:, 1], 95) < 1.6
    rgb = np.clip(im[..., :3] / 1.4, 0, 1); srgb = np.where(rgb < 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)  # เก็บหาร 1.4 ไว้เผื่อขอบเมฆที่สว่างจ้า
    Image.fromarray((np.dstack([srgb, im[..., 3]])[::-1] * 255 + 0.5).astype(np.uint8), "RGBA").save(dst / "cloud.png"); print(f"[เมฆ] {im.shape[1]}x{im.shape[0]} พิกเซล เมฆคลุม {(im[..., 3] > 0.5).mean():.0%}")
