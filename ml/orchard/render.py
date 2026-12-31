"""เรนเดอร์ต้นน้อยหน่าจำลอง (Blender 4.5 LTS บน Colab)
blender -b --python-exit-code 1 -P ml/orchard/render.py -- --out /content/out --seeds 1 2 3"""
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
ap.add_argument("--seeds", type=int, nargs="+", default=[1])
ap.add_argument("--height", type=float, nargs="+", default=[2.6])
ap.add_argument("--crown", type=float, nargs="+", default=[3.0])
ap.add_argument("--fruits", type=int, default=24)
ap.add_argument("--samples", type=int, default=192)
ap.add_argument("--size", type=int, nargs=2, default=[1440, 1080])
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
args.out.mkdir(parents=True, exist_ok=True)
scene: bpy.types.Scene = bpy.context.scene


# ---------- รูปทรง
def make_mesh(name, m, mat):
    me = bpy.data.meshes.new(name); nf = len(m["f"])
    me.vertices.add(len(m["v"])); me.vertices.foreach_set("co", m["v"].astype(np.float32).ravel())
    me.loops.add(nf * 4); me.loops.foreach_set("vertex_index", m["f"].astype(np.int32).ravel())
    me.polygons.add(nf); me.polygons.foreach_set("loop_start", np.arange(0, nf * 4, 4, dtype=np.int32))
    if "uv" in m:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", m["uv"][m["f"].ravel()].astype(np.float32).ravel())
    me.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", m["c"].astype(np.float32).ravel())
    me.update(calc_edges=True); me.shade_smooth(); me.materials.append(mat)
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
        return self.new("ShaderNodeTexNoise", {"Vector": tc, "Scale": scale, "Detail": detail}).outputs["Fac"]

    def bump(self, height, strength, distance):
        return self.new("ShaderNodeBump", {"Height": height, "Strength": strength, "Distance": distance}).outputs["Normal"]

    def done(self, shader):
        self.new("ShaderNodeOutputMaterial", {"Surface": shader.outputs[0]}); return self.mat


def leaf_material():
    n = Nodes("leaf"); tex = tree.leaf_texture(); h, w, _ = tex.shape
    img = bpy.data.images.new("leaf_detail", w, h, is_data=True); img.pixels.foreach_set(tex.ravel()); img.update(); img.pack()
    sep = n.new("ShaderNodeSeparateColor", {"Color": n.new("ShaderNodeTexImage", image=img, extension="EXTEND").outputs["Color"]}).outputs
    tint = n.new("ShaderNodeAttribute", attribute_name="tint").outputs["Color"]
    col = n.mix(n.math("MULTIPLY", sep["Green"], 0.45), tint, (0.02, 0.05, 0.012, 1))
    col = n.mix(n.math("MULTIPLY", sep["Red"], 0.6), col, (0.2, 0.27, 0.07, 1))
    back = n.new("ShaderNodeNewGeometry").outputs["Backfacing"]
    col = n.mix(n.math("MULTIPLY", back, 0.45), col, (0.19, 0.25, 0.13, 1))  # หลังใบซีดกว่า
    nor = n.bump(sep["Blue"], 0.55, 0.0012)
    rough = n.math("ADD", n.math("MULTIPLY", back, 0.25), 0.46)
    front = n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": rough, "Specular IOR Level": 0.4, "Normal": nor})
    glow = n.mix(0.75, col, (0.3, 0.46, 0.05, 1))
    glow = n.mix(n.math("MULTIPLY", sep["Red"], 0.5), glow, (0.08, 0.12, 0.02, 1))
    thru = n.new("ShaderNodeBsdfTranslucent", {"Color": glow, "Normal": nor})
    return n.done(n.new("ShaderNodeMixShader", {0: 0.32, 1: front.outputs[0], 2: thru.outputs[0]}))


def fruit_material():
    n = Nodes("fruit"); tint = n.new("ShaderNodeAttribute", attribute_name="tint").outputs["Color"]
    col = n.mix(n.math("MULTIPLY", n.noise(9.0, 8.0), 0.35), tint, (0.56, 0.62, 0.48, 1))  # นวล
    spot = n.math("GREATER_THAN", n.noise(16.0, 2.0), 0.73)
    col = n.mix(n.math("MULTIPLY", spot, 0.55), col, (0.09, 0.06, 0.03, 1))
    grain = n.math("ADD", n.noise(60.0, 3.0), n.noise(14.0, 3.0))
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.68, "Specular IOR Level": 0.28, "Subsurface Weight": 0.12,
        "Subsurface Radius": (0.6, 1.0, 0.35), "Subsurface Scale": 0.004, "Normal": n.bump(grain, 0.35, 0.0007)}))


def bark_material():
    n = Nodes("bark"); tint = n.new("ShaderNodeAttribute", attribute_name="tint").outputs["Color"]
    tc = n.new("ShaderNodeTexCoord").outputs["Object"]
    streak = n.new("ShaderNodeTexNoise", {"Vector": n.new("ShaderNodeMapping", {"Vector": tc, "Scale": (75.0, 75.0, 14.0)}).outputs[0], "Scale": 1.0, "Detail": 8.0, "Roughness": 0.65}).outputs["Fac"]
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
    sky = t.nodes.new("ShaderNodeTexSky"); sky.sky_type = "NISHITA"; sky.sun_elevation = np.radians(48); sky.sun_rotation = np.radians(215)
    sky.sun_size = np.radians(0.9); sky.dust_density = 1.6; sky.sun_intensity = 0.55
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


def camera(eye, target, lens, fstop=None):
    cam = scene.camera; eye, target = Vector(eye), Vector(target)
    cam.location = eye; cam.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens
    cam.data.dof.use_dof = fstop is not None
    if fstop:
        cam.data.dof.focus_distance = (target - eye).length; cam.data.dof.aperture_fstop = fstop


def shoot(name):
    """วัดความสว่างจากภาพเล็กก่อน แล้วปรับให้พอดี เหมือนกล้องวัดแสงเอง"""
    scene.view_settings.exposure = 0.0
    for _ in range(3):
        render(args.out / "_test.png", (120, 90), 12); img = bpy.data.images.load(str(args.out / "_test.png")); px = np.empty(120 * 90 * 4, np.float32)
        img.pixels.foreach_get(px); bpy.data.images.remove(img); level = px.reshape(-1, 4)[:, :3].mean()
        scene.view_settings.exposure += float(np.clip(np.log2(0.43 / max(level, 0.01)) * 1.4, -3, 3))
    sec = render(args.out / f"{name}.png", args.size, args.samples)
    print(f"[ภาพ] {name} {sec:.0f} วินาที แสง {scene.view_settings.exposure:+.1f}", flush=True)


def best_fruit_view(fruits):
    """มุมที่เห็นผลเต็มที่สุดและไม่ย้อนแสง หาโดยยิงเส้นตรงจากกล้องไปที่ผิวผล"""
    dg = bpy.context.evaluated_depsgraph_get(); best = (-1, None, None); sun = np.array([-0.5, -0.6])
    for c, m, _ in fruits:
        R = np.linalg.norm(m[:, 0])
        for az in np.linspace(0, 2 * np.pi, 20, endpoint=False):
            for tilt in (-0.25, 0.0, 0.2):
                d = np.array([np.cos(az), np.sin(az), tilt]); d /= np.linalg.norm(d); eye = c + d * 0.62
                if eye[2] < 0.25:
                    continue
                side = np.cross(d, tree.UP); side /= np.linalg.norm(side); up = np.cross(side, d); hit = 0
                for a, b in [(0, 0)] + [(q * np.cos(w), q * np.sin(w)) for q in (0.5, 0.85) for w in np.linspace(0, 6.28, 8, endpoint=False)]:
                    goal = c + R * (a * side + b * up); ray = Vector(goal - eye)
                    ok, _, _, _, ob, _ = scene.ray_cast(dg, Vector(eye), ray.normalized(), distance=ray.length + R)
                    hit += bool(ok and ob.name.startswith("ผล"))
                score = hit + 2.5 * (d[:2] @ sun)
                if score > best[0]:
                    best = (score, eye, c)
    return best[1], best[2]


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
scene.render.engine = "CYCLES"
scene.camera = add("กล้อง", bpy.data.cameras.new("camera"))
scene.cycles.use_denoising = True; scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 10; scene.cycles.transmission_bounces = 6; scene.cycles.sample_clamp_indirect = 6
scene.view_settings.view_transform = "AgX"; scene.view_settings.look = "AgX - Medium High Contrast"
simple_environment(); camera((0, -4, 1.5), (0, 0, 1), 35); pick_device()

leaf, fruit, bark = leaf_material(), fruit_material(), bark_material()
fruit_meshes = [make_mesh(f"fruit{k}", tree.fruit_mesh(k), fruit) for k in range(4)]
for n, seed in enumerate(args.seeds):
    H, W = (x[min(n, len(x) - 1)] for x in (args.height, args.crown))
    tr = tree.build(seed, H, W, fruits=args.fruits)
    obs = [add("กิ่ง", make_mesh("wood", tr["wood"], bark)), add("ใบ", make_mesh("leaves", tr["leaves"], leaf))]
    for c, m, k in tr["fruits"]:
        M = np.eye(4); M[:3, :3] = m; M[:3, 3] = c; obs.append(add("ผล", fruit_meshes[k], Matrix(M.tolist())))
    bpy.context.view_layer.update()
    print(f"[ต้น {seed}] สูง {H} พุ่ม {W} ม. ใบ {tr['n_leaves']} ผล {len(tr['fruits'])}", flush=True)
    far = max(H, W) * 1.75
    camera((far * 0.55, -far * 0.95, 1.55), (0, 0, H * 0.48), 34); shoot(f"tree{seed}_1_whole")
    eye, target = best_fruit_view(tr["fruits"]); camera(eye, target, 62, 8.0); shoot(f"tree{seed}_2_fruit")
    camera((0, -0.01, 9.0), (0, 0, 0), 50); shoot(f"tree{seed}_3_top")
    if n == 0:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out / f"tree{seed}.blend"), compress=True)
    for ob in obs:
        bpy.data.objects.remove(ob, do_unlink=True)
(args.out / "_test.png").unlink()
print("[เสร็จ]", flush=True)
