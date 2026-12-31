"""เรนเดอร์ต้นน้อยหน่าจำลองทีละต้น (Blender บน Colab) ดูรายละเอียดใบและผลใกล้ๆ ส่วนทั้งสวนอยู่ใน scene.py
python ml/orchard/leaf.py SKIN และ python ml/orchard/sky.py SKIN ก่อน แล้ว
blender -b --factory-startup --python-exit-code 1 -P ml/orchard/render.py -- --skin SKIN --out OUT --seeds 1 2 3
ต้นแรกได้ 5 มุม (ทั้งต้น ใบ ใบย้อนแสง ผล ด้านบน) ต้นอื่นได้ทั้งต้นกับด้านบน
เติม --blend-only = แค่ประกอบไฟล์ .blend ไว้เปิดหมุนดู ไม่เรนเดอร์"""
import argparse
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree
from kit import SUN, add, add_tree, camera, daylight, fruit_material, make_mesh, pick_device, save, scene, shoot, soil_material, start, tree_materials

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--skin", type=Path, required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1])
ap.add_argument("--height", type=float, nargs="+", default=[2.6])
ap.add_argument("--crown", type=float, nargs="+", default=[3.0])
ap.add_argument("--fruits", type=int, default=24)
ap.add_argument("--samples", type=int, default=384)
ap.add_argument("--size", type=int, nargs=2, default=[1920, 1440])
ap.add_argument("--blend-only", action="store_true")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
args.out.mkdir(parents=True, exist_ok=True)


def flat_ground():
    k = 241; g = 2.0 * np.sinh(np.linspace(-7.5, 7.5, k)); x, y = np.meshgrid(g, g, indexing="ij")  # ละเอียดใกล้ต้น กว้างถึงขอบฟ้า
    z = 0.03 * np.sin(1.7 * x + 0.6) * np.sin(1.3 * y) + 0.012 * np.sin(5.1 * x) * np.sin(4.3 * y + 1); z -= z[k // 2, k // 2]
    i, j = np.meshgrid(np.arange(k - 1), np.arange(k - 1), indexing="ij"); q = (i * k + j).ravel()
    add("พื้นดิน", make_mesh("ground", {"v": np.c_[x.ravel(), y.ravel(), z.ravel()], "f": np.c_[q, q + k, q + k + 1, q + 1], "c": np.tile([0.27, 0.13, 0.075, 1.0], (k * k, 1))}, soil_material()))


def blocked(dg, start, way, dist=20.0):
    return scene.ray_cast(dg, Vector(start), Vector(way), distance=dist)[0]


def seen(dg, eye, points, tol):
    """จำนวนจุดที่กล้องเห็นจริง ไม่มีอะไรบัง"""
    hit = 0
    for q in points:
        ray = Vector(q - eye); ok, at, *_ = scene.ray_cast(dg, Vector(eye), ray.normalized(), distance=ray.length + tol); hit += bool(ok and (at - Vector(q)).length < tol)
    return hit


def best_fruit_view(fruits):
    dg = bpy.context.evaluated_depsgraph_get(); best = (-1, None, None)
    for c, m, _ in fruits:
        R = np.linalg.norm(m[:, 0])
        for az in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            for tilt in (-0.25, 0.0, 0.25):
                d = tree.unit(np.array([np.cos(az), np.sin(az), tilt])); eye = c + d * 0.62
                if eye[2] < 0.25:
                    continue
                side = tree.unit(np.cross(d, tree.UP)); up = np.cross(side, d); disc = [(0, 0)] + [(q * np.cos(w), q * np.sin(w)) for q in (0.45, 0.8) for w in np.linspace(0, 6.28, 8, endpoint=False)]
                face = [c + R * (a * side + b * up + d * (1 - a * a - b * b) ** 0.5) for a, b in disc]; score = seen(dg, eye, face, R * 0.35) + 3 * (d @ SUN) + 5 * (not blocked(dg, c + SUN * R * 1.3, SUN))
                if score > best[0]:
                    best = (score, eye, c)
    return best[1], best[2]


def best_leaf_view(tr, against_sun):
    """ใบที่หันเข้ากล้อง ไม่ถูกบัง และโดนแดดตรง; against_sun = กล้องอยู่คนละฝั่งกับแดด ให้เห็นแสงลอดใบ"""
    dg = bpy.context.evaluated_depsgraph_get(); rng = np.random.default_rng(0); fr = tr["frames"]; V = tr["leaves"]["v"].reshape(len(fr["size"]), len(tree.LEAF_T), len(tree.LEAF_C), 3); best = (-1, None, None)
    for i in rng.permutation(np.flatnonzero((fr["size"] > 0.1) & (fr["base"][:, 2] > 0.7) & ~tr["leaves"]["torn"].reshape(len(V), -1)[:, 0]))[:700]:
        pts = V[i][[4, 8, 12, 16, 20]][:, [2, 4, 6]].reshape(-1, 3); mid = V[i, 12, 4]; nor = fr["n"][i] * (np.sign(fr["n"][i] @ SUN) or 1.0)
        if nor @ SUN < 0.45 or sum(blocked(dg, q + SUN * 0.004, SUN) for q in pts[::3]) > 1:
            continue
        for _ in range(4):
            d = tree.unit(nor * (-1 if against_sun else 1) + rng.normal(0, 0.28, 3)); eye = mid + d * 0.47
            if eye[2] < 0.25 or (d @ SUN > -0.3 if against_sun else d @ SUN < 0.3):
                continue
            side = tree.unit(np.cross(d, tree.UP)); up = np.cross(side, d); spray = 0
            for a in (-0.08, -0.04, 0.04, 0.08):
                for b in (-0.055, 0.0, 0.055):
                    way = Vector(mid + a * side + b * up - eye); ok, at, *_ = scene.ray_cast(dg, Vector(eye), way.normalized(), distance=0.62); spray += bool(ok and (at - Vector(eye)).length > 0.36)
            score = seen(dg, eye, pts, 0.012) + 0.6 * spray
            if score > best[0]:
                best = (score, eye, mid)
    return best[1], best[2]


start(); flat_ground(); daylight(args.skin)
if not args.blend_only:
    pick_device(args.out)
mats, fruit = tree_materials(args.skin), fruit_material()
fruit_meshes = [make_mesh(f"fruit{k}", tree.fruit_mesh(k), fruit) for k in range(4)]
for n, seed in enumerate(args.seeds):
    H, W = (x[min(n, len(x) - 1)] for x in (args.height, args.crown))
    tr = tree.build(seed, H, W, fruits=args.fruits); obs = add_tree(tr, mats, fruit_meshes); bpy.context.view_layer.update()
    print(f"[ต้น {seed}] สูง {H} พุ่ม {W} ม. ใบ {len(tr['frames']['size'])} ผล {len(tr['fruits'])}", flush=True)
    far = max(H, W) * 1.75; views = [("1_whole", (far * 0.8, -far * 0.75, 1.55), (0, 0, H * 0.48), 34)]
    if n == 0:
        for name, (eye, target) in (("2_leaf", best_leaf_view(tr, False)), ("3_backlit", best_leaf_view(tr, True)), ("4_fruit", best_fruit_view(tr["fruits"]))):
            if eye is None:
                print(f"[ข้าม] {name} หามุมที่ไม่ถูกบังไม่ได้", flush=True); continue
            views.append((name, eye, target, 85, 13.0))
    views.append(("5_top", (0, -0.01, 9.0), (0, 0, 0), 50)); cams = []
    for name, *view in views:
        cams.append(camera(name, *view))
        if not args.blend_only:
            shoot(args.out, f"tree{seed}_{name}", args.size, args.samples)
    if n == 0:
        save(args.out / f"tree{seed}.blend", args.size, cams[0])
    for ob in obs + cams:
        bpy.data.objects.remove(ob, do_unlink=True)
print("[เสร็จ]", flush=True)
