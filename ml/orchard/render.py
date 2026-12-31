"""เรนเดอร์ต้นน้อยหน่าจำลอง (Blender 4.5 LTS บน Colab)
python ml/orchard/leaf.py /content/skin
blender -b --python-exit-code 1 -P ml/orchard/render.py -- --skin /content/skin --out /content/out --seeds 1 2 3
ต้นแรกได้ 5 มุม (ทั้งต้น ใบ ใบย้อนแสง ผล ด้านบน) ต้นอื่นได้ทั้งต้นกับด้านบน
เติม --blend-only = แค่ประกอบไฟล์ .blend ไว้เปิดหมุนดู ไม่เรนเดอร์ (ใช้กับ Blender 5 ได้ด้วย)"""
import argparse
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree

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
scene: bpy.types.Scene = bpy.context.scene
SUN = np.array([0.0, -np.cos(np.radians(48)), np.sin(np.radians(48))])  # ทิศไปหาดวงอาทิตย์ สูง 48 องศา


# ---------- รูปทรง
def make_mesh(name, m, *mats):
    me = bpy.data.meshes.new(name); nf = len(m["f"])
    me.vertices.add(len(m["v"])); me.vertices.foreach_set("co", m["v"].astype(np.float32).ravel())
    me.loops.add(nf * 4); me.loops.foreach_set("vertex_index", m["f"].astype(np.int32).ravel())
    me.polygons.add(nf); me.polygons.foreach_set("loop_start", np.arange(0, nf * 4, 4, dtype=np.int32))
    if "uv" in m:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", m["uv"][m["f"].ravel()].astype(np.float32).ravel())
    me.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", m["c"].astype(np.float32).ravel())
    for mat in mats:
        me.materials.append(mat)
    if "torn" in m:
        me.polygons.foreach_set("material_index", m["torn"].astype(np.int32))
    me.update(calc_edges=True); me.shade_smooth()
    return me


def add(name, data, matrix=None):
    ob = bpy.data.objects.new(name, data); scene.collection.objects.link(ob)
    if matrix is not None:
        ob.matrix_world = matrix
    return ob


# ---------- วัสดุ
class Nodes:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name); self.mat.use_nodes = True
        self.t = self.mat.node_tree; self.t.nodes.clear()

    def new(self, kind, inputs=None, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, n.inputs[k])
            else:
                n.inputs[k].default_value = v
        return n

    def mix(self, fac, a, b, blend="MIX"):  # ช่องสีของโหนด Mix คือช่องที่ 6 และ 7
        return self.new("ShaderNodeMix", {0: fac, 6: a, 7: b}, data_type="RGBA", blend_type=blend).outputs[2]

    def math(self, op, a, b=0.0):
        return self.new("ShaderNodeMath", {0: a, 1: b}, operation=op).outputs[0]

    def noise(self, scale, detail=4.0, coords="Object"):
        tc = self.new("ShaderNodeTexCoord").outputs[coords]
        return self.new("ShaderNodeTexNoise", {"Vector": tc, "Scale": scale, "Detail": detail}).outputs[0]

    def bump(self, height, strength, distance):
        return self.new("ShaderNodeBump", {"Height": height, "Strength": strength, "Distance": distance}).outputs["Normal"]

    def done(self, shader):
        self.new("ShaderNodeOutputMaterial", {"Surface": shader.outputs[0]}); return self.mat


def leaf_material(torn):
    """แสงสะท้อนบวกแสงลอดใบ ลายจาก leaf.py; หลังใบใช้ความสูงกลับด้าน เส้นที่เป็นร่องด้านหน้าจึงนูนด้านหลัง"""
    n = Nodes("leaf_torn" if torn else "leaf")

    def tex(name, data):
        img = bpy.data.images.load(str(args.skin / f"leaf_{name}.png"), check_existing=True); img.colorspace_settings.name = "Non-Color" if data else "sRGB"
        return n.new("ShaderNodeTexImage", image=img, extension="EXTEND", interpolation="Cubic" if name == "height" else "Linear").outputs["Color"]
    tint = n.new("ShaderNodeAttribute", attribute_name="tint").outputs["Color"]; back = n.new("ShaderNodeNewGeometry").outputs["Backfacing"]
    col = n.mix(1.0, n.mix(back, tex("front", False), tex("back", False)), tint, "MULTIPLY"); thru = n.mix(1.0, tex("through", False), tint, "MULTIPLY")
    mask = n.new("ShaderNodeSeparateColor", {"Color": tex("mask", True)}).outputs
    flip = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", back, 2.0)); height = n.math("MULTIPLY", n.math("SUBTRACT", tex("height", True), 0.5), flip)
    nor = n.bump(height, 1.0, 0.0014)  # ช่วงความสูง 1.4 มม. ตรงกับ H_MIN, H_MAX ใน leaf.py
    skin = n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": n.math("ADD", mask["Green"], n.math("MULTIPLY", back, 0.27)), "Specular IOR Level": 0.5, "Normal": nor})
    leaf = n.new("ShaderNodeAddShader", {0: skin.outputs[0], 1: n.new("ShaderNodeBsdfTranslucent", {"Color": thru, "Normal": nor}).outputs[0]})
    return n.done(n.new("ShaderNodeMixShader", {0: mask["Red"], 1: n.new("ShaderNodeBsdfTransparent").outputs[0], 2: leaf.outputs[0]}) if torn else leaf)


def petiole_material():
    n = Nodes("petiole"); tint = n.new("ShaderNodeAttribute", attribute_name="tint").outputs["Color"]
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": tint, "Roughness": 0.45, "Subsurface Weight": 0.2, "Subsurface Radius": (0.6, 1.0, 0.3), "Subsurface Scale": 0.001, "Normal": n.bump(n.noise(900.0), 0.3, 0.0002)}))


def fruit_material():
    """เปลือกเขียวเหลืองใต้นวลเทาอมเขียว นวลลอกเป็นหย่อมตรงยอดตา ผิวเป็นหลุมเล็กๆ"""
    n = Nodes("fruit"); at = n.new("ShaderNodeAttribute", attribute_name="tint").outputs; tc = n.new("ShaderNodeTexCoord").outputs["Object"]
    ramp = lambda v, lo, hi: n.new("ShaderNodeMapRange", {"Value": v, "From Min": lo, "From Max": hi}).outputs[0]
    rubbed = n.math("MULTIPLY", ramp(n.noise(3.4, 12.0), 0.53, 0.58), ramp(at["Alpha"], 0.45, 0.8)); fine = n.noise(26.0, 8.0)
    wax = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, n.math("MULTIPLY", rubbed, 0.85)), ramp(at["Alpha"], -0.05, 0.4))
    col = n.mix(n.math("MULTIPLY", wax, 0.9), at["Color"], n.mix(fine, (0.33, 0.42, 0.28, 1), (0.47, 0.55, 0.42, 1)))
    pit = n.new("ShaderNodeTexVoronoi", {"Vector": tc, "Scale": 34.0}).outputs["Distance"]; dot = n.math("MULTIPLY", n.math("LESS_THAN", pit, 0.1), n.math("GREATER_THAN", n.noise(11.0, 2.0), 0.52))
    col = n.mix(n.math("MULTIPLY", dot, 0.7), col, (0.05, 0.035, 0.02, 1))
    h = n.math("ADD", n.math("ADD", n.noise(8.0, 6.0), n.math("MULTIPLY", fine, 0.35)), n.math("MULTIPLY", ramp(pit, 0.0, 0.35), 0.18))
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": n.math("SUBTRACT", 0.78, n.math("MULTIPLY", rubbed, 0.25)), "Specular IOR Level": 0.35, "Subsurface Weight": 0.1,
        "Subsurface Radius": (0.6, 1.0, 0.35), "Subsurface Scale": 0.003, "Normal": n.bump(h, 0.9, 0.0022)}))


def bark_material():
    n = Nodes("bark"); tint = n.new("ShaderNodeAttribute", attribute_name="tint").outputs["Color"]
    tc = n.new("ShaderNodeTexCoord").outputs["Object"]
    streak = n.new("ShaderNodeTexNoise", {"Vector": n.new("ShaderNodeMapping", {"Vector": tc, "Scale": (75.0, 75.0, 14.0)}).outputs[0], "Scale": 1.0, "Detail": 8.0, "Roughness": 0.65}).outputs[0]
    col = n.mix(n.math("MULTIPLY", streak, 0.95), tint, (0.075, 0.052, 0.034, 1))
    lichen = n.new("ShaderNodeMapRange", {"Value": n.noise(17.0, 6.0), "From Min": 0.56, "From Max": 0.68}).outputs[0]
    col = n.mix(n.math("MULTIPLY", lichen, 0.5), col, (0.42, 0.42, 0.34, 1))
    pores = n.new("ShaderNodeTexVoronoi", {"Vector": tc, "Scale": 190.0}).outputs["Distance"]
    h = n.math("SUBTRACT", streak, n.math("MULTIPLY", n.math("LESS_THAN", pores, 0.22), 0.25))
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.88, "Specular IOR Level": 0.2, "Normal": n.bump(h, 0.8, 0.003)}))


def soil_material():
    n = Nodes("soil"); a = n.noise(1.6, 8.0); b = n.noise(38.0, 10.0)
    col = n.mix(a, (0.19, 0.085, 0.042, 1), (0.32, 0.185, 0.1, 1)); col = n.mix(n.math("MULTIPLY", b, 0.6), col, (0.075, 0.038, 0.022, 1))
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.96, "Specular IOR Level": 0.1, "Normal": n.bump(n.math("ADD", a, b), 0.9, 0.02)}))


# ---------- ฉากชั่วคราว: พื้นดินกับแดดเท่านั้น สิ่งแวดล้อมจริงจะมาแทนฟังก์ชันนี้ทีหลัง
def simple_environment():
    k = 241; g = 2.0 * np.sinh(np.linspace(-7.5, 7.5, k)); x, y = np.meshgrid(g, g, indexing="ij")  # ละเอียดใกล้ต้น กว้างถึงขอบฟ้า
    z = 0.03 * np.sin(1.7 * x + 0.6) * np.sin(1.3 * y) + 0.012 * np.sin(5.1 * x) * np.sin(4.3 * y + 1); z -= z[k // 2, k // 2]
    i, j = np.meshgrid(np.arange(k - 1), np.arange(k - 1), indexing="ij"); q = (i * k + j).ravel()
    ground = {"v": np.c_[x.ravel(), y.ravel(), z.ravel()], "f": np.c_[q, q + k, q + k + 1, q + 1], "c": np.ones((k * k, 4))}
    add("พื้นดิน", make_mesh("ground", ground, soil_material()))
    world = bpy.data.worlds.new("sky"); scene.world = world; world.use_nodes = True; t = world.node_tree
    sky = t.nodes.new("ShaderNodeTexSky"); sky.sky_type = "NISHITA" if bpy.app.version < (5, 0, 0) else "MULTIPLE_SCATTERING"; sky.sun_elevation = np.radians(48); sky.sun_rotation = np.radians(180)
    sky.sun_size = np.radians(0.9); setattr(sky, "dust_density" if bpy.app.version < (5, 0, 0) else "aerosol_density", 1.6); sky.sun_intensity = 0.55
    bg = t.nodes["Background"]; bg.inputs["Strength"].default_value = 0.2; t.links.new(sky.outputs[0], bg.inputs["Color"])


# ---------- เรนเดอร์
def render(path, size, samples):
    r = scene.render; r.filepath = str(path); r.resolution_x, r.resolution_y = size; r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"; scene.cycles.samples = samples
    t = time.time(); bpy.ops.render.render(write_still=True); return time.time() - t


def pick_device():
    """อุปกรณ์มีชื่อในรายการไม่ได้แปลว่าใช้ได้ จึงเรนเดอร์ภาพจิ๋วจริงทีละแบบ"""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "NONE"):
        try:
            prefs.compute_device_type = kind
            if kind != "NONE":
                prefs.get_devices(); found = [d for d in prefs.devices if d.type == kind]
                if not found:
                    print(f"[อุปกรณ์] {kind}: ไม่พบ", flush=True); continue
                for d in prefs.devices:
                    d.use = d.type == kind
            scene.cycles.device = "CPU" if kind == "NONE" else "GPU"
            sec = render(args.out / "_test.png", (64, 48), 4)
            print(f"[อุปกรณ์] ใช้ {'CPU' if kind == 'NONE' else kind + ' ' + found[0].name} ภาพทดสอบ {sec:.1f} วินาที", flush=True)
            return
        except (RuntimeError, TypeError) as exc:
            print(f"[อุปกรณ์] {kind} ใช้ไม่ได้: {exc}", flush=True)
    raise SystemExit("เรนเดอร์ไม่ได้เลยทั้ง GPU และ CPU")


def camera(name, eye, target, lens, fstop=None):
    eye, target = Vector(eye), Vector(target); cam = scene.camera = add(name, bpy.data.cameras.new(name)); cam.data.clip_start, cam.data.clip_end = 0.01, 5000
    cam.location = eye; cam.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens
    cam.data.dof.use_dof = fstop is not None
    if fstop:
        cam.data.dof.focus_distance = (target - eye).length; cam.data.dof.aperture_fstop = fstop


def shoot(name):
    """วัดความสว่างจากภาพเล็กก่อน แล้วปรับให้พอดี เหมือนกล้องวัดแสงเอง"""
    if args.blend_only:
        return
    scene.view_settings.exposure = 0.0
    for _ in range(3):
        render(args.out / "_test.png", (120, 90), 12); img = bpy.data.images.load(str(args.out / "_test.png")); px = np.empty(120 * 90 * 4, np.float32)
        img.pixels.foreach_get(px); bpy.data.images.remove(img); level = px.reshape(-1, 4)[:, :3].mean()
        scene.view_settings.exposure += float(np.clip(np.log2(0.43 / max(level, 0.01)) * 1.4, -3, 3))
    sec = render(args.out / f"{name}.png", args.size, args.samples)
    print(f"[ภาพ] {name} {sec:.0f} วินาที แสง {scene.view_settings.exposure:+.1f}", flush=True)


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


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
scene.render.engine = "CYCLES"
scene.cycles.use_adaptive_sampling = True; scene.cycles.adaptive_threshold = 0.008
scene.cycles.use_denoising = True; scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 16; scene.cycles.diffuse_bounces = 8; scene.cycles.transmission_bounces = 12; scene.cycles.transparent_max_bounces = 16; scene.cycles.sample_clamp_indirect = 6
scene.view_settings.view_transform = "AgX"; scene.view_settings.look = "AgX - Medium High Contrast"
simple_environment()
if not args.blend_only:
    camera("ทดสอบ", (0, -4, 1.5), (0, 0, 1), 35); pick_device(); bpy.data.objects.remove(scene.camera, do_unlink=True)

leaf, torn, petiole, fruit, bark = leaf_material(False), leaf_material(True), petiole_material(), fruit_material(), bark_material()
fruit_meshes = [make_mesh(f"fruit{k}", tree.fruit_mesh(k), fruit) for k in range(4)]
for n, seed in enumerate(args.seeds):
    H, W = (x[min(n, len(x) - 1)] for x in (args.height, args.crown))
    tr = tree.build(seed, H, W, fruits=args.fruits)
    obs = [add("กิ่ง", make_mesh("wood", tr["wood"], bark)), add("ใบ", make_mesh("leaves", tr["leaves"], leaf, torn)), add("ก้านใบ", make_mesh("petioles", tr["petioles"], petiole))]
    for c, m, k in tr["fruits"]:
        M = np.eye(4); M[:3, :3] = m; M[:3, 3] = c; obs.append(add("ผล", fruit_meshes[k], Matrix(M.tolist())))
    bpy.context.view_layer.update()
    print(f"[ต้น {seed}] สูง {H} พุ่ม {W} ม. ใบ {len(tr['frames']['size'])} ผล {len(tr['fruits'])}", flush=True)
    far = max(H, W) * 1.75; views = [("1_whole", (far * 0.8, -far * 0.75, 1.55), (0, 0, H * 0.48), 34)]
    if n == 0:
        for name, (eye, target) in (("2_leaf", best_leaf_view(tr, False)), ("3_backlit", best_leaf_view(tr, True)), ("4_fruit", best_fruit_view(tr["fruits"]))):
            if eye is None:
                print(f"[ข้าม] {name} หามุมที่ไม่ถูกบังไม่ได้", flush=True); continue
            views.append((name, eye, target, 85, 13.0))
    views.append(("5_top", (0, -0.01, 9.0), (0, 0, 0), 50)); cams = []
    for name, *view in views:
        camera(name, *view); cams.append(scene.camera); shoot(f"tree{seed}_{name}")
    if n == 0:
        scene.camera = cams[0]; scene.render.resolution_x, scene.render.resolution_y = args.size
        for space in (a.spaces.active for w in bpy.data.screens for a in w.areas if a.type == "VIEW_3D"):  # เปิดไฟล์มาเห็นสีจริงจากมุมกล้องทันที
            space.shading.type = "MATERIAL"; space.region_3d.view_perspective = "CAMERA"; space.clip_start, space.clip_end = 0.01, 5000; space.overlay.show_overlays = False
        bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=str(args.out / f"tree{seed}.blend"), compress=True)
        print(f"[ไฟล์] tree{seed}.blend {(args.out / f'tree{seed}.blend').stat().st_size / 1e6:.0f} MB", flush=True)
    obs += cams
    for ob in obs:
        bpy.data.objects.remove(ob, do_unlink=True)
(args.out / "_test.png").unlink(missing_ok=True)
print("[เสร็จ]", flush=True)
