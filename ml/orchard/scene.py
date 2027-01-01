"""ประกอบสวนน้อยหน่าจำลองทั้งสวนใน Blender: ดินเป็นเนิน ต้นน้อยหน่า หญ้า แนวต้นไม้ เขา ฟ้ามีเมฆ และนกบิน
python ml/orchard/leaf.py SKIN และ python ml/orchard/sky.py SKIN ก่อน แล้ว
blender -b --factory-startup --python-exit-code 1 -P ml/orchard/scene.py -- --skin SKIN --out OUT
ปรับสวนได้: --rows 6 --cols 8 --gap 4 4 (ระหว่างต้น ระหว่างแถว) --pattern grid|stagger|scatter --jitter --missing --relief --seed
--clip survey rise walk chase = ภาพที่โดรนถ่ายรอบ 1 และเฟรมของคลิป (ทำต่อจากเฟรมที่มีอยู่แล้วได้), --frames 10 22 = แค่บางเฟรม --frames 0 200 65 = ทุก 65 เฟรม
--clip visit low zoom = รอบ 2 (ต้องมี survey/trees.json จาก drone.py ก่อน), --sick 3-5 6-3 = ใส่ใบจุดให้ต้นเหล่านี้ (แถว-ต้น) ใช้ผิวใบจาก leaf.py SKIN/sick 768 sick
--light = รุ่นเบาสำหรับเปิดหมุนดู, --blend-only = ประกอบไฟล์อย่างเดียว ไม่เรนเดอร์"""
import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drone
import orchard as O
import tree
from kit import Nodes, add, add_tree, camera, daylight, fruit_material, make_mesh, meter, pick_device, render, save, scene, shoot, soil_material, start, tree_materials

ap = argparse.ArgumentParser()
ap.add_argument("--skin", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--cols", type=int, default=8)
ap.add_argument("--gap", type=float, nargs=2, default=[4.0, 4.0])
ap.add_argument("--pattern", choices=("grid", "stagger", "scatter"), default="grid")
ap.add_argument("--jitter", type=float, default=0.12)
ap.add_argument("--missing", type=float, default=0.0)
ap.add_argument("--relief", type=float, default=3.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--views", nargs="*", default=["1_drone", "2_walk", "3_top", "4_low", "5_ground"])
ap.add_argument("--clip", nargs="*", default=[], choices=("survey", "rise", "walk", "chase", "visit", "low", "zoom"))
ap.add_argument("--sick", nargs="*", default=[])
ap.add_argument("--frames", type=int, nargs="+", default=[0, None])
ap.add_argument("--clip-samples", type=int, default=64)
ap.add_argument("--noise", type=float, default=0.02)
ap.add_argument("--samples", type=int, default=256)
ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
ap.add_argument("--light", action="store_true")
ap.add_argument("--blend-only", action="store_true")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
args.out.mkdir(parents=True, exist_ok=True); L = args.light


def foliage(name, far=False, thin=True, lumpy=False):
    """หญ้า วัชพืช และใบไม้ฉากหลัง: สีต่อใบคูณสีต่อกอ; thin = แสงลอดได้, lumpy = เติมลายช่อใบบนพุ่มผิวเดียวของรุ่นเบา"""
    n = Nodes(name); col = n.mix(1.0, n.color(), n.color("shade", "INSTANCER"), "MULTIPLY"); tufts = n.noise(2.6, 5.0) if lumpy else None; col = n.mix(1.0, col, n.ramp(tufts, 0.36, 0.64, 0.35, 1.75), "MULTIPLY") if lumpy else col
    s = n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.55 if thin else 0.92, "Specular IOR Level": 0.3 if thin else 0.12, **({"Normal": n.bump(tufts, 1.0, 0.6)} if lumpy else {})})
    if thin:
        s = n.new("ShaderNodeAddShader", {0: s.outputs[0], 1: n.new("ShaderNodeBsdfTranslucent", {"Color": n.mix(1.0, col, (1.25, 1.2, 0.5, 1), "MULTIPLY")}).outputs[0]})
    return n.done(n.haze(s) if far else s)


def painted():
    """ท่อน้ำ เพิง และถัง: ช่องที่ 4 ของสีคือความด้านของผิว"""
    n = Nodes("ของใช้ในสวน"); at = n.new("ShaderNodeAttribute", attribute_name="tint").outputs; return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": at["Color"], "Roughness": at["Alpha"]}))


def group(name):
    c = bpy.data.collections.new(name); scene.collection.children.link(c); return c


def strew(name, s, meshes, home):
    """โปรยของเป็นสำเนา (instance) ตามจุดจาก orchard.py ใช้ความจำเท่าแบบต้นฉบับไม่กี่ชิ้น"""
    kinds = bpy.data.collections.new(f"แบบ{name}"); me = bpy.data.meshes.new(name); me.vertices.add(len(s["p"])); me.vertices.foreach_set("co", s["p"].astype(np.float32).ravel())
    for k, m in enumerate(meshes):
        add(f"{name} {k:02d}", m, home=kinds)  # โหนดเรียงแบบตามตัวอักษรของชื่อ
    for key, kind, field, dtype in (("rot", "FLOAT_VECTOR", "vector", np.float32), ("size", "FLOAT", "value", np.float32), ("kind", "INT", "value", np.int32), ("shade", "FLOAT_COLOR", "color", np.float32)):
        me.attributes.new(key, kind, "POINT").data.foreach_set(field, s[key].astype(dtype).ravel())
    g = bpy.data.node_groups.new(name, "GeometryNodeTree"); new, link = g.nodes.new, g.links.new
    for way in ("INPUT", "OUTPUT"):
        g.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")

    def read(key, kind):
        a = new("GeometryNodeInputNamedAttribute"); a.data_type = kind; a.inputs["Name"].default_value = key; return a.outputs[0]
    pick = new("GeometryNodeCollectionInfo"); pick.inputs["Collection"].default_value = kinds; pick.inputs["Separate Children"].default_value = pick.inputs["Reset Children"].default_value = True
    put = new("GeometryNodeInstanceOnPoints"); put.inputs["Pick Instance"].default_value = True; turn = new("FunctionNodeEulerToRotation"); link(read("rot", "FLOAT_VECTOR"), turn.inputs[0])
    for a, b in ((new("NodeGroupInput").outputs[0], "Points"), (pick.outputs[0], "Instance"), (read("kind", "INT"), "Instance Index"), (turn.outputs[0], "Rotation"), (read("size", "FLOAT"), "Scale")):
        link(a, put.inputs[b])
    link(put.outputs[0], new("NodeGroupOutput").inputs[0]); ob = add(name, me, home=home); ob.modifiers.new("โปรย", "NODES").node_group = g; return ob


def both(name, leaf, bark, a, b):
    m = leaf if bark is None else O.join(leaf, bark); m["mat"] = np.r_[np.zeros(len(leaf["f"]), int), np.ones(0 if bark is None else len(bark["f"]), int)]; return make_mesh(name, m, a, b)


def orchard_trees(field):
    lod = 4 if L else 1; mats, fruit = tree_materials(args.skin), fruit_material(); fruits = [make_mesh(f"fruit{k}", tree.fruit_mesh(k, 6 if L else 72), fruit) for k in range(4)]; kinds = {}; home = group("ต้นน้อยหน่า"); ill = np.isin([f"{r + 1}-{c + 1}" for r, c in zip(field.r, field.c)], args.sick); assert ill.sum() == len(args.sick), "ไม่มีต้นเลขนี้ในสวน"; spotted = tree_materials(args.skin / "sick")[:2] if args.sick else ()
    for k in range(len(O.KINDS)):
        kinds[k, False] = bpy.data.collections.new(f"ต้นแม่แบบ {k + 1}"); here = field.kind == k
        if here.any():
            tr = tree.build(*O.KINDS[k], fruits=26, lod=lod)
        if (here & ~ill).any():
            add_tree(tr, mats, fruits, kinds[k, False])
        if (here & ill).any():  # ต้นทรงเดิมทุกใบ เปลี่ยนแค่ผิวของใบราวครึ่งหนึ่งที่เกาะกลุ่มกันเป็นกิ่งๆ
            at = tr["frames"]["base"]; bad = np.random.default_rng(900 + k).random(len(at)) < 0.5 + 0.55 * O.noise(at[:, 0] / 0.55 + at[:, 2], at[:, 1] / 0.55, 900 + k); leaves = tr["leaves"]; kinds[k, True] = bpy.data.collections.new(f"ต้นแม่แบบ {k + 1} ใบจุด")
            add_tree({**tr, "leaves": {**leaves, "torn": leaves["torn"] + 2 * np.repeat(bad, len(leaves["f"]) // len(at))}}, mats, fruits, kinds[k, True], spotted)
    for r, c, (x, y), z, yaw, size, k, s in zip(field.r, field.c, field.xy, field.z, field.yaw, field.scale, field.kind, ill):
        ob = add(f"แถว {r + 1} ต้น {c + 1}", None, Matrix.LocRotScale(Vector((x, y, z)), Matrix.Rotation(yaw, 3, "Z"), Vector((size,) * 3)), home); ob.instance_type = "COLLECTION"; ob.instance_collection = kinds[k, bool(s)]; ob.empty_display_size = 0.3
    return mats


def floor(field, leaf):
    home, soil = group("พื้นดิน"), soil_material(); near, far = O.land(field, 0.16 if L else 0.05); add("ดินในแปลง", make_mesh("near", near, soil), home=home); add("ที่ดินไกล", make_mesh("far", far, soil_material(True)), home=home)
    paint = painted(); [add(name, make_mesh(name, m, paint), home=home) for name, m in (*(("ท่อน้ำ", m) for m in O.pipes(field, 5 if L else 10)), ("เพิงพักคนสวน", O.shed(field)))]
    grass, solid = foliage("หญ้า"), foliage("ก้อนดินและกิ่ง", thin=False); T = O.tuft; mk = lambda ms, *mat: [make_mesh("ของบนพื้น", m, *mat) for m in ms]
    short = mk([T(k, *((22, 0.075, 0.055, 0.0052, 0.35, 3, 0.6) if L else (46, 0.055, 0.055, 0.0032, 0.35, 4, 0.6))) for k in range(6)], grass)
    kinds = {"หญ้าเตี้ย": short, "หญ้านอกแปลง": short, "หญ้ากลาง": mk([T(10 + k, *((20, 0.06, 0.17, 0.0065, 0.25, 3) if L else (42, 0.05, 0.17, 0.004, 0.25, 5))) for k in range(4)], grass), "หญ้าสูงรอบแปลง": mk([T(20 + k, *((24, 0.1, 0.42, 0.01, 0.3, 4, 0.15) if L else (60, 0.09, 0.42, 0.006, 0.3, 6, 0.15))) for k in range(4)], grass),
             "ฟาง": mk([T(30 + k, *((20, 0.13, 0.15, 0.005, 1, 2, 0.8, 1) if L else (46, 0.12, 0.14, 0.0032, 1, 3, 0.8, 1))) for k in range(4)], grass), "วัชพืช": mk([O.weed(k, 3 if L else 6) for k in range(6)], grass), "ใบแห้ง": mk([O.litter(k, 4 if L else 2) for k in range(6)], leaf),
             "ก้อนดิน": mk([O.clod(k, 2 if L else 5) for k in range(6)], solid), "กิ่งตัดทิ้ง": mk([O.stick(k, 4 if L else 6) for k in range(5)], solid)}
    home = group("หญ้าและเศษบนพื้น")
    for name, s in O.cover_crop(field, 0.13 if L else 1.0).items():
        strew(name, s, kinds[name], home)


def around(field):
    home = group("ต้นไม้และเขารอบสวน"); leaf, bark = foliage("ใบไม้ฉากหลัง", True), foliage("เปลือกไม้ฉากหลัง", True, False)
    for name, s, big, small, palm in zip(("แนวต้นไม้รอบแปลง", "ต้นไม้ไกล"), O.surround(field, L), (1700, 0) if L else (15000, 2600), (600, 0) if L else (5500, 900), (14, 6) if L else (60, 26)):
        shapes = [O.big_tree(k, "dome" if k < 4 else "tall" if k < 7 else "bush", big if k < 7 else small) for k in range(10)] + [O.fronds(k, k > 11, palm if k < 12 else max(palm // 2, 6)) for k in range(10, 14)]
        strew(name, s, [both("ต้นไม้", a, b, leaf if big else foliage("พุ่มไม้ไกล", True, False, True), bark) for a, b in shapes], home)
    strew("พืชไร่", O.crops(field, L), [make_mesh("พืชไร่", m, leaf) for m in [O.cassava(k, *((16, 1) if L else (60, 5))) for k in range(3)] + [O.cane(k, *((16, 0.09, 3) if L else (48, 0.045, 5))) for k in range(3)]], home)


def birds(field, n=7, frames=250, still=60):
    """ฝูงนกยางบินผ่านสวน กดเล่น (Space) ใน Blender ได้; เฟรม still คือจังหวะที่ใช้ถ่ายภาพ"""
    rng = np.random.default_rng(field.seed); home = group("นกยาง"); m = Nodes("นก"); m.mat.use_backface_culling = False; white = m.done(m.new("ShaderNodeBsdfPrincipled", {"Base Color": m.color(), "Roughness": 0.7})); bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    go = O.unit(np.array([-0.9, 0.42, 0.02])); up, down = O.egret(0.62), O.egret(-0.42); lead = np.array([field.half[0] * 0.75, field.half[1] * 0.85, field.z.max() + 7.5])
    for k in range(n):
        ob = add(f"นกยาง {k + 1}", make_mesh("egret", down, white), home=home); ob.shape_key_add(name="ปีกลง"); wing = ob.shape_key_add(name="ปีกขึ้น"); wing.data.foreach_set("co", up["v"].astype(np.float32).ravel())
        row, sg = (k + 1) // 2, 1 if k % 2 else -1; at = lead - go * row * 1.7 + np.array([go[1], -go[0], 0]) * sg * row * 1.25 + rng.normal(0, 0.35, 3); ob.rotation_euler = (0, 0, np.arctan2(go[1], go[0]) + rng.normal(0, 0.05)); ob.scale = [rng.uniform(0.92, 1.08)] * 3; beat = rng.uniform(4.6, 5.6); t = 1 + rng.uniform(-beat, 0); high = bool(k % 2)
        for f in (1, frames):
            ob.location = at + go * 0.31 * (f - still); ob.keyframe_insert("location", frame=f)
        while t < frames + beat:
            wing.value = float(high); wing.keyframe_insert("value", frame=t); t += beat; high = not high
    scene.frame_start, scene.frame_end = 1, frames; scene.frame_set(still)


def spots_view(field):
    """ใกล้ใบของต้นใบจุดต้นแรก จากด้านที่แดดส่อง"""
    r, c = (int(v) - 1 for v in args.sick[0].split("-")); k = int(np.flatnonzero((field.r == r) & (field.c == c))[0]); p = np.array([*field.xy[k], field.z[k]]); return {"6_spots": (p + [0.55, -2.15, 2.2], p + [0.1, -1.0, 1.6], 50, 5.6)}


def viewpoints(field):
    """มุมกล้องคิดจากขนาดสวน: โดรนเฉียงตามแนวแถว เดินในแถว โดรนรอบแรกมองดิ่ง โดรนรอบสองใกล้ต้น และพื้นใต้ต้น"""
    hx, hy = field.half; z = lambda x, y: float(field.ground(np.array([x]), np.array([y]))["z"][0]); at = lambda x, y, up: (x, y, z(x, y) + up); lane = 0.0 if field.rows % 2 == 0 else field.gap[1] / 2; far = max(hx, hy)
    row = field.rows - 1; mine = np.flatnonzero(field.r == row) if (field.r == row).any() else np.arange(len(field.xy)); t = mine[len(mine) // 3]; tx, ty = field.xy[t]; tz = field.z[t]; high = max((hx + 3.0) / np.tan(np.radians(27.2)), (hy + 5.0) / np.tan(np.radians(16.1)))
    under = mine[min(len(mine) - 1, len(mine) // 3 + 1)]; ux, uy = field.xy[under]; eye = np.array(at(-hx - 0.85 * far - 7, -0.25 * hy - 0.2 * far, 7 + 0.5 * far))
    return {"1_drone": (eye, eye + [0.943, 0.253, -0.216], 26), "2_walk": (at(-hx - 2.6, lane - 0.3, 1.6), at(hx, lane, 1.35), 24), "3_top": ((0, -0.01, high + float(field.z.mean())), (0, 0, 0), 35),
            **(spots_view(field) if args.sick else {}), "4_low": ((tx - 2.3, ty - 3.1, tz + 2.7), (tx, ty, tz + 1.05), 30, 5.6), "5_ground": ((ux + 0.9, uy - 1.75, z(ux + 0.9, uy - 1.75) + 0.5), (ux - 0.1, uy + 0.2, field.z[under] + 0.12), 30, 7.1)}


def frames(folder, size, cams):
    """เรนเดอร์ภาพชุดด้วยความสว่างเดียวกันทั้งชุด ภาพจึงไม่กะพริบ; cams = [(เลขเฟรม, คำสั่งจัดฉากก่อนถ่าย)]"""
    out = args.out / folder; out.mkdir(exist_ok=True); cams[len(cams) // 2][1](); meter(out, size); todo = [(k, ready) for k, ready in cams[slice(*args.frames)] if not (out / f"{k:03d}.png").exists()]; t = time.time()
    for n, (k, ready) in enumerate(todo):
        ready(); sec = render(out / "_now.png", size, args.clip_samples); (out / "_now.png").rename(out / f"{k:03d}.png")  # เปลี่ยนชื่อเมื่อเขียนเสร็จ เฟรมที่ค้างครึ่งทางจึงไม่ถูกนับว่าเสร็จ
        print(f"[{folder}] {k:03d} {sec:.1f} วินาที เหลืออีก {(time.time() - t) / (n + 1) * (len(todo) - n - 1) / 60:.0f} นาที", flush=True)


def clip(field, kinds):
    cam = scene.camera = camera("กล้องคลิป", (0, 0, 9), (0, 0, 0), 24); c = scene.cycles; c.adaptive_threshold = args.noise; c.denoising_use_gpu = True; solid, spin = drone.body(); blur = Nodes("ใบพัดหมุน"); look = blur.done(blur.new("ShaderNodeMixShader", {0: 0.5, 1: blur.new("ShaderNodeBsdfTransparent").outputs[0], 2: blur.new("ShaderNodeBsdfPrincipled", {"Base Color": blur.color(), "Roughness": 0.5}).outputs[0]})); craft = [add(name, make_mesh(name, m, mat)) for name, m, mat in (("โดรน", solid, painted()), ("ใบพัด", spin, look))]

    def aim(eye, way, lens, frame=60, at=None, pose=(0, 0.1, 0)):  # ท่าเดิมคือก้มหัวเล็กน้อยตอนบินไปข้างหน้า
        scene.frame_set(frame); cam.location = eye; cam.rotation_euler = (0, 0, 0) if way is None else (Vector(way) - Vector(eye)).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens
        for ob in craft:
            ob.hide_render = at is None; ob.location = at if at is not None else (0, 0, 0); ob.rotation_euler = pose
    if "survey" in kinds:
        at = drone.waypoints(field.half + drone.EDGE); z = float(field.z.mean()) + drone.HEIGHT; (args.out / "survey").mkdir(exist_ok=True); frames("survey", drone.PHOTO, [(k, lambda p=p: aim((*p, z), None, drone.LENS)) for k, p in enumerate(at)])
        (args.out / "survey/poses.json").write_text(json.dumps({"height": drone.HEIGHT, "lens": drone.LENS, "bound": (field.half + drone.EDGE).tolist(), "photos": [{"file": f"{k:03d}.png", "at": p.tolist()} for k, p in enumerate(at)]}))
    for name in ("rise", "walk"):
        if name in kinds:
            path, lens = getattr(drone, name)(field); frames(name, args.size, [(k, lambda k=k, p=p: aim(*p, lens, k + 1)) for k, p in enumerate(path)])
    if "chase" in kinds:
        path, lens, at = drone.chase(field); frames("chase", args.size, [(k, lambda k=k, p=p: aim(*p, lens, k + 1, at[k])) for k, p in enumerate(path)])
    if {"visit", "low", "zoom"} & set(kinds):
        t = json.loads((args.out / "survey/trees.json").read_text()); order, at = drone.stops(np.array(t["xy"]), np.array(t["row"]), field); tag = [f"{t['row'][k] + 1}-{t['col'][k] + 1}" for k in order]; photo = lambda p: lambda: aim(p, p + [0, drone.SIDE, drone.AIM - drone.LOW], drone.LENS); first = tag.index(args.sick[0]) if args.sick else 1
        if "visit" in kinds:
            frames("visit", drone.PHOTO, [(k, photo(p)) for k, p in enumerate(at)]); (args.out / "visit/sick.json").write_text(json.dumps(args.sick))
        if "zoom" in kinds:  # ภาพเดียวกับที่โดรนถ่ายต้นใบจุดต้นแรก ที่ความละเอียด 12 ล้านพิกเซล
            frames("zoom", (4000, 3000), [(first, photo(at[first]))])
        if "low" in kinds:
            path, lens, way, roll = drone.low(at[first - 1:first + 2]); frames("low", args.size, [(k, lambda k=k, p=p: aim(*p, lens, k + 1, way[k], (roll[k], 0, np.pi / 2))) for k, p in enumerate(path)])


start(); field = O.Field(args.rows, args.cols, args.gap, args.pattern, args.jitter, args.missing, args.relief, args.seed); daylight(args.skin); mats = orchard_trees(field); floor(field, mats[0]); around(field); birds(field)
views = viewpoints(field); cams = group("กล้อง"); shots = {}
for name, view in views.items():
    shots[name] = camera(name, *view); scene.collection.objects.unlink(shots[name]); cams.objects.link(shots[name])
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); count, faces = 0, 0
for i in dg.object_instances:
    if i.object.type == "MESH":
        count += 1; faces += len(i.object.data.polygons)
print(f"[สวน] {len(field.xy)} ต้น แบบ {args.pattern} ระยะ {args.gap[0]:g}x{args.gap[1]:g} ม. ดินสูงต่ำ {np.ptp(field.z):.1f} ม. | ชิ้นในฉาก {count:,} สามเหลี่ยมรวม {faces * 2 / 1e6:.1f} ล้าน", flush=True)
if not args.blend_only:
    pick_device(args.out)
    for name in args.views:
        scene.camera = shots[name]; shoot(args.out, name, args.size, args.samples)
    if args.clip:
        clip(field, args.clip)
if L:
    e = scene.eevee; e.taa_samples = 8; e.shadow_pool_size = "1024"; e.use_raytracing = True; e.ray_tracing_options.trace_max_roughness = 0  # เงาในพุ่มแบบเร็ว ไม่มีแล้วใบซีด
    save(args.out / "orchard.blend", args.size, shots["1_drone"])
print("[เสร็จ]", flush=True)
