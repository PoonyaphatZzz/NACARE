"""รูปทรงต้นน้อยหน่า คำนวณด้วย numpy ล้วน (ไม่ใช้ Blender) หน่วยเป็นเมตร แกน z ชี้ขึ้น

โครงต้นตามวิธีตัดแต่งในสวนปากช่อง: ตัดยอดที่สูงราว 30 ซม. เหลือกิ่งหลัก 2-3 กิ่ง แล้วตัดซ้ำให้แตกแขนง
https://www.khaosod.co.th/sentangsedtee/?p=29431
ใบยาว 5-17 ซม. กว้าง 2-6 ซม. เรียงสลับสองแถว https://apps.lucidcentral.org/rainforest/text/entities/Annona_squamosa.htm
ทดสอบ: python ml/orchard/tree.py [ภาพร่าง.png]"""
import sys

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
GOLDEN = np.pi * (3 - 5 ** 0.5)
LEAF_T = np.array([-0.09, 0.0, 0.035, 0.09, 0.18, 0.3, 0.43, 0.56, 0.69, 0.81, 0.91, 1.0])  # แถวแรกคือก้านใบ
LEAF_C = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def side_axes(t):
    a = unit(np.cross(t, UP if abs(t[2]) < 0.9 else np.array([1.0, 0, 0])))
    return a, np.cross(t, a)


def grow(rng, p, d, length, r0, r1, up=0.0, droop=0.0, wobble=0.07, step=0.04):
    n = max(4, int(length / step))
    pts = [np.asarray(p, float)]
    for i in range(n):
        d = unit(d + rng.normal(0, wobble, 3) + UP * (up - droop * (i + 1) / n))
        pts.append(pts[-1] + d * length / n)
    return np.array(pts), np.linspace(r0, r1, n + 1)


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
            out.append((*grow(rng, q[i], d, length, 0.0045, 0.0016, droop=rng.uniform(0.04, 0.2), wobble=0.045, step=0.03), 4))
        if level == 3:  # ปลายกิ่งยืดเป็นยอดตั้ง
            out.append((*grow(rng, q[-1], unit(q[-1] - q[-2]), rng.uniform(0.45, 0.85), r[-1], 0.0018, up=0.05, droop=0.09, wobble=0.05, step=0.03), 4))
    return out


def tubes(branches, rng):
    V, F, C, off = [], [], [], 0
    for p, r, level in branches:
        n = {0: 20, 1: 14, 2: 12, 3: 9, 5: 12}.get(level, 5)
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
        old = np.clip((np.repeat(r, n) - 0.002) / 0.012, 0, 1)[:, None]  # ยอดอ่อนน้ำตาลเขียว กิ่งแก่เทาอมน้ำตาล
        C.append(np.c_[(1 - old) * [0.13, 0.105, 0.05] + old * [0.27, 0.22, 0.165], np.ones(len(old))]); off += len(V[-1])
    return {"v": np.vstack(V), "f": np.vstack(F), "c": np.vstack(C)}


def leaf_frames(branches, rng, density):
    base, fwd, nor, size, young = [], [], [], [], []
    for p, r, level in branches:
        if level != 4:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        at = np.arange(0.05, s[-1], rng.uniform(0.024, 0.032) / density)
        side = rng.choice([-1, 1]); roll = rng.normal(0, 0.35); spin = side_axes(unit(p[1] - p[0]))[0]
        for j, a in enumerate(np.r_[at, s[-1]]):
            i = int(np.clip(np.searchsorted(s, a), 1, len(p) - 1)); last = j == len(at)
            q = p[i - 1] + (p[i] - p[i - 1]) * (a - s[i - 1]) / max(s[i] - s[i - 1], 1e-9); t = unit(p[i] - p[i - 1])
            d = UP - t * t[2]
            d = unit(d if np.linalg.norm(d) > 0.35 else spin - t * (spin @ t))
            lat = np.cross(t, d); d, lat = np.cos(roll) * d + np.sin(roll) * lat, np.cos(roll) * lat - np.sin(roll) * d
            side = -side; ang = 0.0 if last else rng.normal(0.95, 0.12) - 0.35 * a / s[-1]
            f = unit(np.cos(ang) * t + np.sin(ang) * side * lat - UP * rng.uniform(0.05, 0.4) + rng.normal(0, 0.07, 3))
            nn = d + rng.normal(0, 0.16, 3)
            rel = a / s[-1]
            base.append(q); fwd.append(f); nor.append(unit(nn - f * (nn @ f)))
            size.append(np.clip(rng.normal(0.122, 0.012) * (0.62 + 0.5 * np.sin(np.pi * (0.12 + 0.6 * rel))) * (0.72 if last else 1), 0.05, 0.165))
            young.append(np.clip((rel - 0.72) / 0.28, 0, 1) * rng.uniform(0.2, 1))
    return tuple(np.array(x) for x in (base, fwd, nor, size, young))


def leaves(frames, rng):
    base, f, n, L, young = frames
    N = len(L); s = np.cross(f, n); W = L * np.clip(rng.normal(0.2, 0.018, N), 0.15, 0.25)  # ครึ่งความกว้าง
    t, c = np.meshgrid(LEAF_T, LEAF_C, indexing="ij"); tt = np.clip(t, 0, 1)
    prof = tt ** 0.6 * (1 - tt) ** 0.78; prof = np.maximum(prof / 0.3892, 0.02)
    bend = np.maximum(rng.normal(0.55, 0.3, N), 0.05)[:, None, None]; fold = rng.normal(0.34, 0.12, N)[:, None, None]
    along = L[:, None, None] * np.sin(bend * t) / bend; drop = L[:, None, None] * (1 - np.cos(bend * t)) / bend
    x = W[:, None, None] * prof * c
    wave = 0.1 * W[:, None, None] * prof * np.abs(c) * np.sin(2 * np.pi * 2.4 * t + rng.uniform(0, 6.28, N)[:, None, None] + 1.7 * (c > 0))
    twist = rng.normal(0, 0.25, N)[:, None, None] * t
    h = np.abs(x) * np.tan(fold) + wave - drop + x * np.sin(twist); x = x * np.cos(fold)
    v = base[:, None, None] + f[:, None, None] * along[..., None] + s[:, None, None] * x[..., None] + n[:, None, None] * h[..., None]
    R, K = t.shape; i, k = np.meshgrid(np.arange(R - 1), np.arange(K - 1), indexing="ij"); q = (i * K + k).ravel()
    faces = (np.c_[q, q + 1, q + K + 1, q + K][None] + (np.arange(N) * R * K)[:, None, None]).reshape(-1, 4)
    green = np.array([0.045, 0.105, 0.022]); fresh = np.array([0.14, 0.25, 0.035]); yellow = np.array([0.45, 0.36, 0.04])
    col = green * rng.uniform(0.75, 1.35, (N, 1)) * (1 + rng.normal(0, 0.06, (N, 3)))
    col += (fresh - col) * (0.75 * young)[:, None]
    old = rng.random(N) < 0.012; col[old] = yellow * rng.uniform(0.6, 1.1, (old.sum(), 1))
    return {"v": v.reshape(-1, 3), "f": faces, "c": np.c_[np.repeat(np.clip(col, 0.01, 1), R * K, 0), np.ones(N * R * K)],
            "uv": np.tile(np.c_[(c.ravel() + 1) / 2, tt.ravel()], (N, 1))}


def leaf_texture(h=1024, w=512):
    """RGBA: R = เส้นใบ, G = ลายด่างบนแผ่นใบ, B = ความสูงผิว"""
    rng = np.random.default_rng(0)
    v, u = np.meshgrid(np.linspace(0, 1, h), np.linspace(-1, 1, w), indexing="ij"); a = np.abs(u)
    vein = np.exp(-((a / (0.05 * (1.15 - v))) ** 2))
    pos = (v - 0.17 * a ** 1.25) * 12 + 0.25 * (u > 0); d = np.abs(pos - np.round(pos))
    vein = np.maximum(vein, 0.7 * np.exp(-((d / 0.045) ** 2)) * np.clip(1.1 - a, 0, 1))
    mott = sum(np.sin(rng.uniform(4, 60) * u + rng.uniform(4, 90) * v + rng.uniform(0, 6.28)) for _ in range(24)) / 24
    net = np.abs(np.sin(95 * u + 40 * v)) * np.abs(np.sin(130 * v - 30 * u))
    return np.dstack([vein, np.clip(0.5 + mott, 0, 1), np.clip(0.55 + 0.12 * net - 0.45 * vein, 0, 1), np.ones_like(u)]).astype(np.float32)


def fruit_mesh(seed, res=64):
    """ผลรัศมี 1 ห้อยลง ขั้วอยู่ที่ z = +1 ตาผลเป็นผิวจริง ไม่ใช่ลายหลอก"""
    rng = np.random.default_rng(seed)
    g = np.tan(np.linspace(-np.pi / 4, np.pi / 4, res + 1)); a, b = np.meshgrid(g, g, indexing="ij"); one = np.ones_like(a)
    faces6 = [np.dstack(x) for x in ((one, a, b), (-one, b, a), (b, one, a), (a, -one, b), (a, b, one), (b, a, -one))]
    d = unit(np.vstack([x.reshape(-1, 3) for x in faces6]))
    n1 = res + 1; i, k = np.meshgrid(np.arange(res), np.arange(res), indexing="ij"); q = (i * n1 + k).ravel()
    f = np.vstack([np.c_[q, q + n1, q + n1 + 1, q + 1] + m * n1 * n1 for m in range(6)])
    _, first, inv = np.unique(np.round(d, 6), axis=0, return_index=True, return_inverse=True); d = d[first]; f = inv.ravel()[f]
    N = int(rng.integers(46, 62)); z = 1 - 2 * (np.arange(N) + 0.5) / N; phi = np.arange(N) * GOLDEN; rr = np.sqrt(1 - z * z)
    cen = unit(np.c_[rr * np.cos(phi), rr * np.sin(phi), z] + rng.normal(0, 0.022, (N, 3)))
    dist = np.linalg.norm(d[:, None] - cen[None], axis=2); near = np.argsort(dist, axis=1)[:, :2]; k = np.arange(len(d))
    d1, d2 = dist[k, near[:, 0]], dist[k, near[:, 1]]; e = (d2 - d1) / (d2 + d1); own = near[:, 0]
    dome = 1 - (1 - np.clip(e * 1.1, 0, 1)) ** 2.3
    lip = np.clip((cen[own, 2] - d[:, 2]) / (3.5 / N ** 0.5), -1, 1)  # ขอบล่างของตานูนกว่า เหมือนเกล็ดซ้อนลง
    r = 0.88 + dome * (0.145 + 0.045 * lip) * (1 + rng.normal(0, 0.12, N)[own])
    low = 0.03 * np.sin(2 * np.arctan2(d[:, 1], d[:, 0]) + rng.uniform(0, 6.28))
    r += low - 0.2 * np.exp(-(1 - d[:, 2]) / 0.045)
    v = d * r[:, None] * [1, 1, 0.97]; v[:, :2] *= (1 + 0.09 * d[:, 2:3])
    wob = 0.5 + 0.5 * np.sin(9 * d[:, 0] + 3) * np.sin(8 * d[:, 1] + 1) * np.sin(7 * d[:, 2])
    mix = lambda A, B, m: A + (np.asarray(B) - A) * np.clip(m, 0, 1)[:, None]
    col = mix(np.tile([0.10, 0.135, 0.05], (len(d), 1)), [0.235, 0.32, 0.125], e / 0.28)
    col = mix(col, [0.5, 0.57, 0.4], dome ** 1.6 * (0.35 + 0.5 * wob))  # นวลขาวบนตาผล
    col = mix(col, [0.5, 0.45, 0.26], 0.55 * np.exp(-((e / 0.035) ** 2)))
    col *= (1 + rng.normal(0, 0.07, N))[own][:, None]
    return {"v": v, "f": f, "c": np.c_[np.clip(col, 0.01, 1), np.ones(len(d))]}


def build(seed=1, height=2.6, crown=3.0, density=1.0, fruits=24):
    """คืน wood, leaves และ fruits = รายการ (ตำแหน่ง, แกน 3x3 คูณรัศมี, แบบผล 0-3)"""
    rng = np.random.default_rng(seed)
    for _ in range(200):  # สุ่มโครงจนพุ่มแผ่รอบต้น ไม่เอียงข้างเดียว
        sk = skeleton(rng); allp = np.vstack([p for p, _, _ in sk]); xy = np.vstack([p for p, _, l in sk if l == 4])[:, :2]
        reach = np.percentile(np.linalg.norm(allp[:, :2], axis=1), 99.5)
        share = np.histogram(np.arctan2(xy[:, 1], xy[:, 0]), 6, (-np.pi, np.pi))[0] / len(xy)
        if np.linalg.norm(xy.mean(0)) < 0.12 * reach and share.min() > 0.09:
            break
    k = np.r_[(crown / 2 - 0.08) / np.abs(allp[:, :2]).max(0), (height - 0.05) / allp[:, 2].max()]  # เผื่อใบยื่น 8 ซม.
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
        st = grow(rng, q, d, rng.uniform(0.05, 0.085), 0.0032, 0.0036, droop=0.55, wobble=0.05, step=0.012)
        axis = unit(-UP * 1.2 + unit(st[0][-1] - st[0][-2]) * 0.5 + rng.normal(0, 0.1, 3)); c = st[0][-1] + axis * R * 0.8
        if np.linalg.norm(limbs - c, axis=1).min() < R * 1.12 or any(np.linalg.norm(c - x[0]) < R + x[2] + 0.004 for x in placed):
            continue
        a, b = side_axes(-axis); roll = rng.uniform(0, 6.28); a, b = np.cos(roll) * a + np.sin(roll) * b, np.cos(roll) * b - np.sin(roll) * a
        if np.cross(a, b) @ -axis < 0:
            b = -b
        placed.append((c, np.c_[a, b, -axis] * R, R, int(rng.integers(4)))); stalks.append((*st, 3))
    fr = leaf_frames(sk, rng, density)
    fr = tuple(x[fr[0][:, 2] > 0.22] for x in fr)  # ใบไม่ลากดิน
    if placed:  # ใบต้องไม่แทงทะลุผล
        mid = fr[0] + fr[1] * fr[3][:, None] * 0.5; cs = np.array([x[0] for x in placed]); rs = np.array([x[2] for x in placed])
        clear = np.minimum(np.linalg.norm(mid[:, None] - cs, axis=2), np.linalg.norm(fr[0][:, None] - cs, axis=2)) > rs * 1.35
        fr = tuple(x[clear.all(1)] for x in fr)
    return {"wood": tubes(sk + stalks, rng), "leaves": leaves(fr, rng), "fruits": [(c, m, k) for c, m, _, k in placed], "n_leaves": len(fr[3]), "leaf_len": fr[3]}


def sketch(tr, path, view=(1, -0.25), focus=None, span=3.4, size=900):
    """ภาพร่างหยาบไว้เช็กทรง ไม่ใช่ภาพเรนเดอร์"""
    from PIL import Image, ImageDraw
    parts = [tr["wood"], tr["leaves"]]
    for c, m, k in tr["fruits"]:
        g = fruit_mesh(k, 36); parts.append({"v": g["v"] @ m.T + c, "f": g["f"], "c": g["c"]})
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


if __name__ == "__main__":
    for seed, H, W in ((1, 2.6, 3.0), (2, 2.2, 2.6), (3, 3.0, 3.4)):
        tr = build(seed, H, W); L = tr["leaves"]["v"]; same = build(seed, H, W)["leaves"]["v"]
        width = np.ptp(L[:, :2], axis=0)
        assert np.array_equal(L, same) and abs(L[:, 2].max() - H) < 0.25 and (width < W + 0.1).all() and (width > W * 0.8).all(), (L[:, 2].max(), width)
        assert 0.05 <= tr["leaf_len"].min() and tr["leaf_len"].max() <= 0.17 and len(tr["fruits"]) == 24
        assert L[:, 2].min() > 0
        for m in (tr["wood"], tr["leaves"], fruit_mesh(seed)):
            assert np.isfinite(m["v"]).all() and m["f"].min() == 0 and m["f"].max() < len(m["v"]) and len(m["c"]) == len(m["v"])
        print(f"แบบ {seed}: สูง {L[:, 2].max():.2f} กว้าง {width.round(2)} ม. ใบ {tr['n_leaves']} ผล {len(tr['fruits'])} หน้า {sum(len(tr[k]['f']) for k in ('wood', 'leaves')):,}")
        if len(sys.argv) > 1 and seed == 1:
            sketch(tr, sys.argv[1]); c = tr["fruits"][0][0]; sketch(tr, sys.argv[1].replace(".png", "_near.png"), (1, 0.1), c, 0.5)
