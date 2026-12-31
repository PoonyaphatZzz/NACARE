"""รูปทรงต้นน้อยหน่า คำนวณด้วย numpy ล้วน (ไม่ใช้ Blender) หน่วยเป็นเมตร แกน z ชี้ขึ้น

โครงต้นตามวิธีตัดแต่งในสวนปากช่อง: ตัดยอดที่สูงราว 30 ซม. เหลือกิ่งหลัก 2-3 กิ่ง แล้วตัดซ้ำให้แตกแขนง
https://www.khaosod.co.th/sentangsedtee/?p=29431
ใบยาว 5-17 ซม. กว้าง 2-6 ซม. เรียงสลับสองแถว https://apps.lucidcentral.org/rainforest/text/entities/Annona_squamosa.htm
ทดสอบ: python ml/orchard/tree.py [ภาพร่าง.png]"""
import math
import sys

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
GOLDEN = np.pi * (3 - 5 ** 0.5)
LEAF_T = np.r_[0, 0.012, 0.035, 0.07, np.linspace(0.115, 0.9, 17), 0.94, 0.968, 0.988, 1.0]  # แถวตามยาวใบ 25 แถว
LEAF_C = np.array([-1, -0.72, -0.42, -0.14, 0, 0.14, 0.42, 0.72, 1.0])
KIND_P = np.array([0.18, 0.18, 0.18, 0.18, 0.175, 0.045, 0.015, 0.045])  # สัดส่วนผิวใบ 8 แบบจาก leaf.py


def unit(v):
    if v.ndim == 1:  # เวกเตอร์เดี่ยวถูกเรียกหลายแสนครั้ง
        return v / max(math.sqrt(v @ v), 1e-9)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def side_axes(t):
    x, y, z = t.tolist(); p, q, r = (y, -x, 0.0) if abs(z) < 0.9 else (0.0, z, -y); k = max(math.sqrt(p * p + q * q + r * r), 1e-9); p, q, r = p / k, q / k, r / k
    return np.array([p, q, r]), np.array([y * r - z * q, z * p - x * r, x * q - y * p])


def grow(rng, p, d, length, r0, r1, up=0.0, droop=0.0, wobble=0.07, step=0.04):
    n = max(4, int(length / step))
    pts = [np.asarray(p, float)]
    for i in range(n):
        d = unit(d + rng.normal(0, wobble, 3) + UP * (up - droop * (i + 1) / n))
        pts.append(pts[-1] + d * length / n)
    return np.array(pts), np.linspace(r0, r1, n + 1)


def twig(rng, p, d, length, r0, r1, up=0.0, droop=0.0):
    """ยอดที่มีใบ หักซิกแซกทีละข้อ ทุกจุดที่ 3 คือข้อซึ่งป่องกว่าปล้อง"""
    n = max(4, int(length / rng.uniform(0.026, 0.033))); side = rng.choice([-1, 1]); pts, rad = [np.asarray(p, float)], [r0 * 1.25]
    for i in range(n):
        d = unit(d + rng.normal(0, 0.035, 3) + UP * (up - droop * (i + 1) / n)); side = -side
        h = unit(d + side * rng.uniform(0.08, 0.17) * side_axes(d)[0]); s = length / n * (1.18 - 0.36 * i / n); R = r0 + (r1 - r0) * (i + 1) / n; q = pts[-1]
        pts += [q + h * s * 0.18, q + h * s * 0.82, q + h * s]; rad += [R * 1.02, R, R * 1.28]
    return np.array(pts), np.array(rad)


def turn(t, angle, az):
    a, b = side_axes(t)
    return unit(np.cos(angle) * t + np.sin(angle) * (np.cos(az) * a + np.sin(az) * b))


def skeleton(rng):
    """รายการ (จุด, รัศมี, ระดับ): 0 ลำต้น 1-3 กิ่ง 4 ยอดที่มีใบ 5 ตอที่ถูกตัด"""
    out = []
    p, r = grow(rng, [0, 0, -0.06], unit(np.array([*rng.normal(0, 0.12, 2), 1])), rng.uniform(0.32, 0.42), 0.056, 0.047, wobble=0.04)
    r[:3] *= (1.35, 1.15, 1.05)
    out.append((p, r, 0))
    tips, az0 = [(p, 0.047)], rng.uniform(0, 2 * np.pi)
    plan = ((1, (3, 3), (0.75, 0.95), (0.34, 0.5), 0.72, 0.0), (2, (2, 3), (0.42, 0.72), (0.38, 0.58), 0.74, 0.02), (3, (2, 3), (0.35, 0.75), (0.45, 0.75), 0.6, 0.035))
    for level, count, angle, length, taper, up in plan:
        new = []
        for q, rad in tips:
            t = unit(q[-1] - q[-2]); n = rng.integers(count[0], count[1] + 1)
            out.append((*grow(rng, q[-1] - t * 0.01, t, rng.uniform(0.02, 0.05), rad * 0.9, rad * 0.8, wobble=0.02, step=0.01), 5))
            for k in range(n):
                d = turn(t, rng.uniform(*angle), az0 + 2 * np.pi * k / n + rng.normal(0, 0.25))
                outward = unit(q[-1] * [1, 1, 0]) if level > 1 else np.zeros(3)
                d = unit(d + 0.28 * outward + UP * 0.12)
                r0 = rad * taper * rng.uniform(0.85, 1.1)
                b = grow(rng, q[-1] - t * 0.015, d, rng.uniform(*length), r0, r0 * 0.72, up=up, wobble=0.09)
                out.append((*b, level)); new.append((b[0], r0 * 0.72))
            az0 += 1.1
        tips = new
    for q, r, level in [b for b in out if 1 <= b[2] <= 3]:
        gap, skip = {1: (0.2, 0.2), 2: (0.1, 0.12), 3: (0.055, 0.04)}[level]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        az = rng.uniform(0, 6.28)
        for at in np.arange(skip, s[-1], gap):
            at = min(at + rng.uniform(0, gap * 0.6), s[-1]); i = min(np.searchsorted(s, at), len(q) - 1); i = max(i, 1)
            az += GOLDEN + rng.normal(0, 0.3); t = unit(q[i] - q[i - 1])
            d = unit(turn(t, rng.uniform(0.7, 1.2), az) + UP * 0.25 + 0.3 * unit(q[i] * [1, 1, 0]))
            length = rng.uniform(0.2, 0.42) if level < 3 else rng.uniform(0.26, 0.62)
            out.append((*twig(rng, q[i], d, length, 0.0029, 0.0012, droop=rng.uniform(0.04, 0.2)), 4))
        if level == 3:  # ปลายกิ่งยืดเป็นยอดตั้ง
            out.append((*twig(rng, q[-1], unit(q[-1] - q[-2]), rng.uniform(0.45, 0.85), min(r[-1], 0.006), 0.0013, up=0.05, droop=0.09), 4))
    return out


def tubes(branches, rng, sides=None):
    """sides = จำนวนเหลี่ยมของท่อ ไม่ใส่ = ละเอียดตามขนาดกิ่ง ต่ำกว่า 6 = รุ่นเบา ลดจุดตามยาวเหลือหนึ่งในสามด้วย"""
    V, F, C, off = [], [], [], 0
    for p, r, level in branches:
        if sides and sides < 6:
            pick = np.r_[0:len(p) - 1:3, len(p) - 1]; p, r = p[pick], r[pick]
        n = 3 if sides and sides < 6 and level == 4 else sides or {0: 28, 1: 20, 2: 16, 3: 12, 5: 16}.get(level, 10)
        if level == 5:  # หน้าตัดเรียบของตอ
            p, r = np.vstack([p, p[-1:] + 1e-4]), np.r_[r, r[-1] * 0.05]
        t = unit(np.gradient(p[:, :], axis=0)); a, _ = side_axes(t[0]); ring = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rows = []
        phase = rng.uniform(0, 6.28, 3)
        for i in range(len(p)):
            a = unit(a - t[i] * (a @ t[i])); b = np.cross(t[i], a)
            bump = 1 + (0.07 * np.sin(2 * ring + phase[0] + i * 0.5) + 0.05 * np.sin(3 * ring + phase[1] - i * 0.8)) * (level < 3)
            rows.append(p[i] + (r[i] * bump)[:, None] * (np.cos(ring)[:, None] * a + np.sin(ring)[:, None] * b))
        V.append(np.vstack(rows)); k = np.arange(n); k2 = (k + 1) % n
        for i in range(len(p) - 1):
            F.append(np.c_[k, k2, k2 + n, k + n] + off + i * n)
        old = np.clip((np.repeat(r, n) - 0.0016) / 0.006, 0, 1)[:, None]  # ยอดอ่อนน้ำตาลเขียว กิ่งแก่เทาอมน้ำตาล
        C.append(np.c_[(1 - old) * [0.12, 0.125, 0.045] + old * [0.25, 0.195, 0.145], np.ones(len(old))]); off += len(V[-1])
    return {"v": np.vstack(V), "f": np.vstack(F), "c": np.vstack(C)}


def leaf_frames(branches, rng, density):
    out = {k: [] for k in ("node", "bend", "base", "f", "n", "size", "young", "side")}
    for p, r, level in branches:
        if level != 4:
            continue
        m = len(p) - 1; roll = rng.normal(0, 0.3); spin = side_axes(unit(p[3] - p[0]))[0]
        for i in range(6, m + 1, 3):
            last = i == m; rel = i / m
            if not last and rng.random() > 0.95 * density:  # ใบร่วงไปบ้าง
                continue
            t = unit(p[min(i + 3, m)] - p[i - 3]); d = UP - t * t[2]; d = unit(d if np.linalg.norm(d) > 0.35 else spin - t * (spin @ t)); lat = np.cross(t, d)
            out_dir = lat if last else unit(p[i] - p[i - 1]) - unit(p[i + 1] - p[i]); side = 1.0 if out_dir @ lat > 0 else -1.0  # ใบออกด้านนอกของรอยหัก
            d, lat = np.cos(roll) * d + np.sin(roll) * lat, np.cos(roll) * lat - np.sin(roll) * d
            ang = 0.1 if last else rng.normal(1.12, 0.12) - 0.5 * rel
            f = unit(np.cos(ang) * t + np.sin(ang) * side * lat - UP * rng.uniform(0.02, 0.38) + rng.normal(0, 0.08, 3)); nn = d + rng.normal(0, 0.17, 3); nn = unit(nn - f * (nn @ f))
            L = np.clip(rng.normal(0.122, 0.012) * (0.62 + 0.5 * np.sin(np.pi * (0.12 + 0.6 * rel))) * (0.7 if last else 1), 0.05, 0.165)
            pl = L * rng.uniform(0.07, 0.125); start = t if last else unit(side * lat * 0.8 + t * 0.55 + d * 0.3); bend = p[i] + start * pl * 0.55
            for k, v in zip(out, (p[i], bend, bend + f * pl * 0.6, f, nn, L, np.clip((rel - 0.72) / 0.28, 0, 1) * rng.uniform(0.2, 1), side)):
                out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def leaves(fr, rng, lod=1):
    """แต่ละใบโค้ง บิด พับ และเป็นคลื่นไม่ซ้ำกัน สีใน c เป็นตัวคูณสีผิวใบ"""
    f, n, L, young = fr["f"], fr["n"], fr["size"], fr["young"]; N = len(L); T, C = LEAF_T[::lod], LEAF_C[::2 * lod if lod > 1 else 1]; R, K = len(T), len(C)
    ex = lambda x: x[:, None, None]; u = lambda a, b: ex(rng.uniform(a, b, N)); g = lambda m, sd, lo, hi: ex(np.clip(rng.normal(m, sd, N), lo, hi))
    t, c = T[None, :, None], C[None, None]; s = np.cross(f, n)
    a, b = g(0.6, 0.05, 0.48, 0.72), g(0.78, 0.07, 0.62, 0.95); tm = a / (a + b); W = ex(L) * g(0.2, 0.018, 0.155, 0.245)
    w = W * np.maximum(t ** a * (1 - t) ** b / (tm ** a * (1 - tm) ** b), 0.02)
    th = g(0.55, 0.38, -0.25, 1.6) * t ** 1.3 + g(0, 0.35, -0.7, 0.9) * np.clip((t - 0.7) / 0.3, 0, 1) ** 2  # มุมโค้งลงตามยาว ปลายงอได้อีก
    run = lambda y: np.concatenate([np.zeros((N, 1, 1)), np.cumsum((y[:, 1:] + y[:, :-1]) / 2 * np.diff(T)[None, :, None], 1)], 1) * ex(L)
    along, drop = run(np.cos(th)), run(np.sin(th)); sway = ex(L) * g(0, 0.09, -0.2, 0.2) * t ** 2
    ax = w * np.abs(c); fold = g(0.3, 0.17, -0.05, 0.8); soft = 0.1 * W
    h = np.tan(fold) * (np.sqrt(ax ** 2 + soft ** 2) - soft) - g(0.14, 0.12, -0.1, 0.45) * ax ** 2 / W
    ph = rng.uniform(0, 6.28, (N, 1, 2, 2)); sd = (C > 0).astype(int); wav = lambda k, q: np.sin(2 * np.pi * q * t + ph[:, :, k][..., sd])
    h = h + W * c ** 2 * np.minimum(w / W, 1) * (u(0.02, 0.11) * wav(0, u(1.4, 3.0)) + u(0.0, 0.045) * wav(1, u(3.5, 6.0)))
    x = w * c * np.cos(np.abs(fold) * 0.8); tw = g(0, 0.3, -0.8, 0.8) * t
    F, Nn, S = (v[:, None, None] for v in (f, n, s)); th, tw = th[..., None], tw[..., None]
    nt = np.cos(th) * Nn + np.sin(th) * F; st = np.cos(tw) * S + np.sin(tw) * nt; nt = np.cos(tw) * nt - np.sin(tw) * S
    v = fr["base"][:, None, None] + F * along[..., None] - Nn * drop[..., None] + S * sway[..., None] + st * x[..., None] + nt * h[..., None]
    i, k = np.meshgrid(np.arange(R - 1), np.arange(K - 1), indexing="ij"); q = (i * K + k).ravel()
    faces = (np.c_[q, q + 1, q + K + 1, q + K][None] + (np.arange(N) * R * K)[:, None, None]).reshape(-1, 4)
    kind = rng.choice(8, N, p=KIND_P / KIND_P.sum()); kind = np.where(young > 0.05, kind % 5, kind)
    tint = rng.uniform(0.76, 1.28, (N, 1)) * (1 + rng.normal(0, 0.05, (N, 3))); tint += (np.array([2.4, 1.95, 1.25]) - tint) * (0.8 * young)[:, None]
    uu = (ex(kind % 4) + 0.5 + 0.498 * c + 0 * t) / 4; vv = (ex(kind // 4) + 0.001 + 0.998 * t + 0 * c) / 2
    return {"v": v.reshape(-1, 3), "f": faces, "c": np.c_[np.repeat(np.clip(tint, 0.3, 3), R * K, 0), np.ones(N * R * K)], "uv": np.c_[uu.ravel(), vv.ravel()], "torn": np.repeat(kind == 7, (R - 1) * (K - 1))}


def petioles(fr, rng, sides=7, rings=7):
    """ก้านใบเป็นท่อโค้งจริง โคนป่อง"""
    q = np.linspace(0, 1, rings)[None, :, None]; A, B, E = (fr[k][:, None] for k in ("node", "bend", "base")); E = E + fr["f"][:, None] * 0.0015
    p = (1 - q) ** 2 * A + 2 * q * (1 - q) * B + q ** 2 * E; t = unit(2 * (1 - q) * (B - A) + 2 * q * (E - B)); a = unit(np.cross(t, fr["n"][:, None])); b = np.cross(t, a)
    r = (fr["size"] / 0.12)[:, None] * (0.00072 + 0.00045 * np.exp(-q[0, :, 0] / 0.13))[None]; w = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    v = p[:, :, None] + r[..., None, None] * (np.cos(w)[:, None] * a[:, :, None] + np.sin(w)[:, None] * b[:, :, None]); N, R = v.shape[:2]
    i, k = np.meshgrid(np.arange(R - 1), np.arange(sides), indexing="ij"); i, k = i.ravel(), k.ravel(); k2 = (k + 1) % sides
    f = (np.c_[i * sides + k, i * sides + k2, (i + 1) * sides + k2, (i + 1) * sides + k][None] + (np.arange(N) * R * sides)[:, None, None])[:, ::2 if sides == 2 else 1].reshape(-1, 4)  # 2 เหลี่ยม = แผ่นเดียว ใช้กับรุ่นเบา
    col = np.array([0.2, 0.25, 0.06]) * rng.uniform(0.75, 1.2, (N, 1)); return {"v": v.reshape(-1, 3), "f": f, "c": np.c_[np.repeat(col, R * sides, 0), np.ones(N * R * sides)]}


def cube_sphere(res):
    """ทรงกลมรัศมี 1 จากลูกบาศก์ ช่องสี่เหลี่ยมล้วนและขนาดใกล้กัน"""
    g = np.tan(np.linspace(-np.pi / 4, np.pi / 4, res + 1)); a, b = np.meshgrid(g, g, indexing="ij"); one = np.ones_like(a)
    faces6 = [np.dstack(x) for x in ((one, a, b), (-one, b, a), (b, one, a), (a, -one, b), (a, b, one), (b, a, -one))]
    d = unit(np.vstack([x.reshape(-1, 3) for x in faces6]))
    n1 = res + 1; i, k = np.meshgrid(np.arange(res), np.arange(res), indexing="ij"); q = (i * n1 + k).ravel()
    f = np.vstack([np.c_[q, q + n1, q + n1 + 1, q + 1] + m * n1 * n1 for m in range(6)])
    _, first, inv = np.unique(np.round(d, 6), axis=0, return_index=True, return_inverse=True)
    return d[first], inv.ravel()[f]


def fruit_mesh(seed, res=96):
    """ผลรัศมี 1 ห้อยลง ขั้วอยู่ที่ z = +1 ตาผลเป็นผิวจริง ไม่ใช่ลายหลอก"""
    rng = np.random.default_rng(seed); d, f = cube_sphere(res)
    N = int(rng.integers(84, 104)); z = 1 - 2 * (np.arange(N) + 0.5) / N; z = 0.55 * z + 0.45 * np.sin(np.pi / 2 * z); phi = np.arange(N) * GOLDEN; rr = np.sqrt(1 - z * z)
    cen = unit(np.c_[rr * np.cos(phi), rr * np.sin(phi), z] + rng.normal(0, 0.036, (N, 3)))
    bend = d + 0.035 * np.sin(5 * d[:, [1, 2, 0]] + rng.uniform(0, 6.28, 3)) + 0.018 * np.sin(13 * d[:, [2, 0, 1]] + rng.uniform(0, 6.28, 3))  # ให้ร่องคดเล็กน้อย
    dist = np.linalg.norm(bend[:, None] - cen[None], axis=2); near = np.argsort(dist, axis=1)[:, :6]; own = near[:, 0]; size = 1.9 / N ** 0.5; dn = np.take_along_axis(dist, near, 1); d1 = dn[:, 0]
    e = (dn[:, 1:] ** 2 - d1[:, None] ** 2) / (2 * np.linalg.norm(cen[near[:, 1:]] - cen[own][:, None], axis=2)); e = np.maximum(-np.log(np.exp(-e * 16 / size).sum(1)) * size / 16, 0)  # ระยะถึงร่อง รวมหลายร่องแบบนุ่ม มุมตาผลจึงมน
    dome = np.sqrt(np.clip(1 - (d1 / (1.2 * size)) ** 2, 0, 1)); lip = np.clip((cen[own, 2] - d[:, 2]) / size, -1, 1); edge = np.clip(e / (0.62 * size), 0, 1); groove = np.sqrt(1 - (1 - edge) ** 2)  # นูนโค้งจากร่องแบบหมอน
    r = 0.82 + 0.035 * groove + (0.14 + 0.025 * lip) * dome * groove * (1 + rng.normal(0, 0.14, N)[own])
    r += 0.03 * np.sin(2 * np.arctan2(d[:, 1], d[:, 0]) + rng.uniform(0, 6.28)) - 0.2 * np.exp(-(1 - d[:, 2]) / 0.045) 
    v = d * r[:, None] * [1, 1, 0.97]; v[:, :2] *= (1 + 0.09 * d[:, 2:3])
    mix = lambda A, B, m: A + (np.asarray(B) - A) * np.clip(m, 0, 1)[:, None]
    col = mix(np.tile([0.07, 0.09, 0.028], (len(d), 1)), [0.205, 0.275, 0.085], e / (0.3 * size)) * (1 + rng.normal(0, 0.08, N))[own][:, None]
    return {"v": v, "f": f, "c": np.c_[np.clip(col, 0.01, 1), np.clip(groove * (0.35 + 0.65 * dome), 0, 1)]}  # ช่องที่ 4 = ความนูนของตา ใช้วางนวล


def build(seed=1, height=2.6, crown=3.0, density=1.0, fruits=24, lod=1):
    """lod = 1 ละเอียด, 4 รุ่นเบาสำหรับเปิดหมุนดูทั้งสวน; คืน wood, leaves, petioles และ fruits = รายการ (ตำแหน่ง, แกน 3x3 คูณรัศมี, แบบผล 0-3)"""
    rng = np.random.default_rng(seed)
    best = (-1, None)
    for _ in range(60):  # สุ่มโครงหลายแบบ เลือกอันที่พุ่มแผ่รอบต้นเท่ากันที่สุด
        sk = skeleton(rng); xy = np.vstack([p for p, _, l in sk if l == 4])[:, :2]; far, way = np.linalg.norm(xy, axis=1), ((np.arctan2(xy[:, 1], xy[:, 0]) / np.pi + 1) * 4).astype(int) % 8
        rim = np.array([np.percentile(far[way == j], 95) if (way == j).sum() > 20 else 0 for j in range(8)]); even = rim.min() / rim.max() + np.bincount(way, minlength=8).min() / len(xy) * 4
        if even > best[0]:
            best = (even, sk)
    sk = best[1]; allp = np.vstack([p for p, _, _ in sk])
    k = np.r_[(crown - 0.16) / np.ptp(allp[:, :2], axis=0), (height - 0.05) / allp[:, 2].max()]  # เผื่อใบยื่น 8 ซม.
    sk = [(p * k, r, l) for p, r, l in sk]
    limbs = np.vstack([p for p, _, l in sk if l < 4]); hang = [(p, l) for p, _, l in sk if l in (2, 3)]
    placed, stalks = [], []
    for _ in range(fruits * 30):
        if len(placed) == fruits:
            break
        p, _ = hang[rng.integers(len(hang))]; q = p[rng.integers(2, len(p))]
        if q[2] < 0.45:
            continue
        R = np.clip(rng.normal(0.042, 0.005), 0.03, 0.053); az = rng.uniform(0, 6.28)
        d = unit(np.array([np.cos(az), np.sin(az), -0.5]) + 0.5 * unit(q * [1, 1, 0]))
        st = grow(rng, q, d, rng.uniform(0.05, 0.085), 0.0036, 0.0046, droop=0.55, wobble=0.05, step=0.012)
        axis = unit(-UP * 1.2 + unit(st[0][-1] - st[0][-2]) * 0.5 + rng.normal(0, 0.1, 3)); c = st[0][-1] + axis * R * 0.8
        if np.linalg.norm(limbs - c, axis=1).min() < R * 1.12 or any(np.linalg.norm(c - x[0]) < R + x[2] + 0.004 for x in placed):
            continue
        a, b = side_axes(-axis); roll = rng.uniform(0, 6.28); a, b = np.cos(roll) * a + np.sin(roll) * b, np.cos(roll) * b - np.sin(roll) * a
        if np.cross(a, b) @ -axis < 0:
            b = -b
        placed.append((c, np.c_[a, b, -axis] * R, R, int(rng.integers(4)))); stalks.append((*st, 3))
    fr = leaf_frames(sk, rng, density); mid = fr["base"] + fr["f"] * fr["size"][:, None] * 0.5; keep = fr["base"][:, 2] > 0.22  # ใบไม่ลากดิน
    if placed:  # ใบต้องไม่แทงทะลุผล
        cs, rs = np.array([x[0] for x in placed]), np.array([x[2] for x in placed])
        keep &= (np.minimum(np.linalg.norm(mid[:, None] - cs, axis=2), np.linalg.norm(fr["base"][:, None] - cs, axis=2)) > rs * 1.35).all(1)
    fr = {k: x[keep] for k, x in fr.items()}
    return {"wood": tubes(sk + stalks, rng, None if lod == 1 else 5), "leaves": leaves(fr, rng, lod), "petioles": petioles(fr, rng) if lod == 1 else petioles(fr, rng, 2, 2), "fruits": [(c, m, k) for c, m, _, k in placed], "frames": fr}


def sketch(tr, path, view=(1, -0.25), focus=None, span=3.4, size=900):
    """ภาพร่างหยาบไว้เช็กทรง ไม่ใช่ภาพเรนเดอร์"""
    from PIL import Image, ImageDraw
    parts = [tr["wood"], tr["petioles"], {**tr["leaves"], "c": tr["leaves"]["c"] * [0.046, 0.118, 0.03, 1]}]
    for c, m, k in tr["fruits"]:
        g = fruit_mesh(k, 72 if focus is not None else 24); parts.append({"v": g["v"] @ m.T + c, "f": g["f"], "c": g["c"] + g["c"][:, 3:] * [0.2, 0.26, 0.24, 0]})
    P = [m["v"][m["f"]] for m in parts]; C = np.vstack([m["c"][m["f"][:, 0], :3] for m in parts]); P = np.vstack(P)
    f = unit(np.array([0.0, view[0], view[1]])); right = np.array([1.0, 0, 0]); up = np.cross(right, f)
    o = np.array([0, 0, 1.3]) if focus is None else focus
    n = unit(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])); sh = 0.35 + 0.65 * np.abs(n @ unit(np.array([0.4, -0.5, 0.8])))
    depth = (P.mean(1) - o) @ f; xy = np.dstack([(P - o) @ right, -((P - o) @ up)]) * size / span + size / 2
    keep = (np.abs(xy - size / 2).min(1) < size / 2).all(1) & (depth > -(0.35 if focus is not None else 99)); im = Image.new("RGB", (size, size), (225, 230, 232)); dr = ImageDraw.Draw(im)
    rgb = (np.clip(C * sh[:, None] * 1.9, 0, 1) ** (1 / 2.2) * 255).astype(int)
    for j in np.argsort(-depth):
        if keep[j]:
            dr.polygon([tuple(x) for x in xy[j]], fill=tuple(rgb[j]))
    im.save(path)


def check(seed, H, W):
    tr = build(seed, H, W); m = tr["leaves"]; L = m["v"]; L4 = build(seed, H, W, lod=4)["leaves"]["v"]; n, width = len(tr["frames"]["size"]), np.ptp(L[:, :2], axis=0)
    assert np.allclose(L.reshape(n, 25, 9, 3)[:, ::4, ::8], L4.reshape(n, 7, 2, 3), atol=0.02)  # เมล็ดสุ่มเดิมได้ต้นเดิม
    assert abs(L[:, 2].max() - H) < 0.25 and L[:, 2].min() > 0 and (width < W + 0.15).all() and (width > W * 0.8).all(), (L[:, 2].min(), L[:, 2].max(), width)
    assert 0.05 <= tr["frames"]["size"].min() and tr["frames"]["size"].max() <= 0.17 and len(tr["fruits"]) == 24 and 0 <= m["uv"].min() and m["uv"].max() <= 1
    for x in (tr["wood"], m, tr["petioles"], fruit_mesh(seed)):
        assert np.isfinite(x["v"]).all() and x["f"].min() == 0 and x["f"].max() < len(x["v"]) and len(x["c"]) == len(x["v"])
    return f"แบบ {seed}: สูง {L[:, 2].max():.2f} กว้าง {width.round(2)} ม. ใบ {n} ผล {len(tr['fruits'])} หน้า {sum(len(tr[k]['f']) for k in ('wood', 'leaves', 'petioles')):,}"


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        print(*pool.map(check, (1, 2, 3), (2.6, 2.2, 3.0), (3.0, 2.6, 3.4)), sep="\n")
