"""ของที่ render.py (ต้นเดี่ยว) กับ scene.py (ทั้งสวน) ใช้ร่วมกันใน Blender: mesh วัสดุ แดดกับฟ้า กล้อง และการเรนเดอร์"""
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree
from orchard import PLOT, ROW, SUN

scene: bpy.types.Scene = bpy.context.scene
SUN_POWER = 4.0  # แสงแดด (วัตต์ต่อ ตร.ม.) ค่าอื่นเทียบจากค่านี้ แล้วกล้องวัดแสงเองอีกที
SKY_POWER, HAZE = 0.1, (0.36, 0.45, 0.56)  # ความสว่างฟ้า และสีหมอกแดดไกลๆ ที่กลืนกับขอบฟ้า


# ---------- รูปทรง
def make_mesh(name, m, *mats):
    """m = v, f (สี่เหลี่ยม), c (สี), uv และ torn หรือ mat = ลำดับวัสดุของแต่ละหน้า"""
    me = bpy.data.meshes.new(name); nf = len(m["f"])
    me.vertices.add(len(m["v"])); me.vertices.foreach_set("co", m["v"].astype(np.float32).ravel())
    me.loops.add(nf * 4); me.loops.foreach_set("vertex_index", m["f"].astype(np.int32).ravel())
    me.polygons.add(nf); me.polygons.foreach_set("loop_start", np.arange(0, nf * 4, 4, dtype=np.int32))
    if "uv" in m:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", m["uv"][m["f"].ravel()].astype(np.float32).ravel())
    me.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", m["c"].astype(np.float32).ravel())
    for mat in mats:
        me.materials.append(mat)
    for key in ("torn", "mat"):
        if key in m:
            me.polygons.foreach_set("material_index", m[key].astype(np.int32))
    me.update(calc_edges=True); me.shade_smooth()
    return me


def add(name, data, matrix=None, home=None):
    ob = bpy.data.objects.new(name, data); (home or scene.collection).objects.link(ob)
    if matrix is not None:
        ob.matrix_world = matrix
    return ob


def add_tree(tr, mats, fruit_meshes, home=None, more=()):
    """วางกิ่ง ใบ ก้านใบ และผลของต้นหนึ่งต้นจาก tree.build; more = วัสดุใบเพิ่มที่ช่อง torn ชี้ไปถึง"""
    leaf, torn, petiole, bark = mats; obs = [add("กิ่ง", make_mesh("wood", tr["wood"], bark), home=home), add("ใบ", make_mesh("leaves", tr["leaves"], leaf, torn, *more), home=home), add("ก้านใบ", make_mesh("petioles", tr["petioles"], petiole), home=home)]
    for c, m, k in tr["fruits"]:
        M = np.eye(4); M[:3, :3] = m; M[:3, 3] = c; obs.append(add("ผล", fruit_meshes[k], Matrix(M.tolist()), home))
    return obs


# ---------- วัสดุ
raw = lambda v: getattr(v, "socket", v)


class Num:
    """ตัวเลขในวัสดุที่เขียนบวกลบคูณหารได้ตรงๆ แทนการต่อโหนด Math ทีละอัน"""
    def __init__(self, n, socket):
        self.n, self.socket = n, socket

    def do(self, op, a, b=0.0):
        return Num(self.n, self.n.math(op, raw(a), raw(b)))
    __add__ = __radd__ = lambda a, b: a.do("ADD", a, b)
    __mul__ = __rmul__ = lambda a, b: a.do("MULTIPLY", a, b)
    __sub__ = lambda a, b: a.do("SUBTRACT", a, b)
    __rsub__ = lambda a, b: a.do("SUBTRACT", b, a)
    __truediv__ = lambda a, b: a.do("DIVIDE", a, b)
    __mod__ = lambda a, b: a.do("FLOORED_MODULO", a, b)


class Nodes:
    def __init__(self, name, tree_of=None):
        if tree_of is None:
            self.mat = bpy.data.materials.new(name); self.mat.use_nodes = True
        self.t = (tree_of or self.mat).node_tree; self.t.nodes.clear()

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

    def ramp(self, v, lo, hi, a=0.0, b=1.0):
        return self.new("ShaderNodeMapRange", {"Value": v, "From Min": lo, "From Max": hi, "To Min": a, "To Max": b}).outputs[0]

    def noise(self, scale, detail=4.0, coords="Object"):
        tc = self.new("ShaderNodeTexCoord").outputs[coords]
        return self.new("ShaderNodeTexNoise", {"Vector": tc, "Scale": scale, "Detail": detail}).outputs[0]

    def bump(self, height, strength, distance, normal=None):
        return self.new("ShaderNodeBump", {"Height": height, "Strength": strength, "Distance": distance, **({} if normal is None else {"Normal": normal})}).outputs["Normal"]

    def color(self, name="tint", where="GEOMETRY"):
        return self.new("ShaderNodeAttribute", attribute_name=name, attribute_type=where).outputs["Color"]

    def haze(self, shader):
        """หมอกแดด: ยิ่งไกลจากกล้องยิ่งกลืนกับสีขอบฟ้า ใช้กับของนอกสวนเท่านั้น"""
        self.mat.cycles.emission_sampling = "NONE"; far = self.new("ShaderNodeCameraData").outputs["View Distance"]
        return self.new("ShaderNodeMixShader", {0: self.math("SUBTRACT", 1.0, self.math("EXPONENT", self.math("MULTIPLY", far, -1 / 3800))), 1: shader.outputs[0], 2: self.new("ShaderNodeEmission", {"Color": (*HAZE, 1)}).outputs[0]})

    def done(self, shader):
        self.new("ShaderNodeOutputMaterial", {"Surface": shader.outputs[0]}); return self.mat


def leaf_material(skin, torn):
    """แสงสะท้อนบวกแสงลอดใบ ลายจาก leaf.py; หลังใบใช้ความสูงกลับด้าน เส้นที่เป็นร่องด้านหน้าจึงนูนด้านหลัง"""
    n = Nodes("leaf_torn" if torn else "leaf")

    def tex(name, data):
        img = bpy.data.images.load(str(skin / f"leaf_{name}.png"), check_existing=True); img.colorspace_settings.name = "Non-Color" if data else "sRGB"
        return n.new("ShaderNodeTexImage", image=img, extension="EXTEND", interpolation="Cubic" if name == "height" else "Linear").outputs["Color"]
    luck = n.new("ShaderNodeObjectInfo").outputs["Random"]; tint = n.mix(1.0, n.color(), n.mix(luck, (0.86, 0.9, 0.95, 1), (1.18, 1.1, 0.95, 1)), "MULTIPLY"); back = n.new("ShaderNodeNewGeometry").outputs["Backfacing"]  # แต่ละต้นเขียวไม่เท่ากัน
    col = n.mix(1.0, n.mix(back, tex("front", False), tex("back", False)), tint, "MULTIPLY"); thru = n.mix(1.0, tex("through", False), tint, "MULTIPLY")
    mask = n.new("ShaderNodeSeparateColor", {"Color": tex("mask", True)}).outputs
    flip = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", back, 2.0)); height = n.math("MULTIPLY", n.math("SUBTRACT", tex("height", True), 0.5), flip)
    nor = n.bump(height, 1.0, 0.0014)  # ช่วงความสูง 1.4 มม. ตรงกับ H_MIN, H_MAX ใน leaf.py
    shine = n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": n.math("ADD", mask["Green"], n.math("MULTIPLY", back, 0.27)), "Specular IOR Level": 0.5, "Normal": nor})
    leaf = n.new("ShaderNodeAddShader", {0: shine.outputs[0], 1: n.new("ShaderNodeBsdfTranslucent", {"Color": thru, "Normal": nor}).outputs[0]})
    return n.done(n.new("ShaderNodeMixShader", {0: mask["Red"], 1: n.new("ShaderNodeBsdfTransparent").outputs[0], 2: leaf.outputs[0]}) if torn else leaf)


def petiole_material():
    n = Nodes("petiole")
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": n.color(), "Roughness": 0.45, "Subsurface Weight": 0.2, "Subsurface Radius": (0.6, 1.0, 0.3), "Subsurface Scale": 0.001, "Normal": n.bump(n.noise(900.0), 0.3, 0.0002)}))


def fruit_material():
    """เปลือกเขียวอมเหลืองมีนวลบางๆ นวลลอกเป็นหย่อมตรงยอดตา สีวัดจากรูปผลจริงในชุดข้อมูล"""
    n = Nodes("fruit"); at = n.new("ShaderNodeAttribute", attribute_name="tint").outputs; fine = n.noise(26.0, 8.0)
    rubbed = n.math("MULTIPLY", n.ramp(n.noise(3.4, 12.0), 0.5, 0.62), n.ramp(at["Alpha"], 0.45, 0.8))
    wax = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, n.math("MULTIPLY", rubbed, 0.8)), n.ramp(at["Alpha"], -0.05, 0.4))
    col = n.mix(n.math("MULTIPLY", wax, 0.6), at["Color"], n.mix(fine, (0.24, 0.335, 0.17, 1), (0.36, 0.45, 0.28, 1)))
    speck = n.math("MULTIPLY", n.math("LESS_THAN", n.new("ShaderNodeTexVoronoi", {"Vector": n.new("ShaderNodeTexCoord").outputs["Object"], "Scale": 30.0}).outputs["Distance"], 0.09), n.math("GREATER_THAN", n.noise(9.0, 2.0), 0.58))
    col = n.mix(n.math("MULTIPLY", speck, 0.6), col, (0.05, 0.035, 0.02, 1)); h = n.math("ADD", n.noise(7.0, 3.0), n.math("MULTIPLY", fine, 0.25))
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": n.math("SUBTRACT", 0.66, n.math("MULTIPLY", rubbed, 0.2)), "Specular IOR Level": 0.4, "Subsurface Weight": 0.15,
        "Subsurface Radius": (0.6, 1.0, 0.35), "Subsurface Scale": 0.004, "Normal": n.bump(h, 0.35, 0.002)}))


def bark_material():
    n = Nodes("bark"); tc = n.new("ShaderNodeTexCoord").outputs["Object"]
    streak = n.new("ShaderNodeTexNoise", {"Vector": n.new("ShaderNodeMapping", {"Vector": tc, "Scale": (75.0, 75.0, 14.0)}).outputs[0], "Scale": 1.0, "Detail": 8.0, "Roughness": 0.65}).outputs[0]
    col = n.mix(n.math("MULTIPLY", streak, 0.95), n.color(), (0.075, 0.052, 0.034, 1)); col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(17.0, 6.0), 0.56, 0.68), 0.5), col, (0.42, 0.42, 0.34, 1))
    pores = n.new("ShaderNodeTexVoronoi", {"Vector": tc, "Scale": 190.0}).outputs["Distance"]
    h = n.math("SUBTRACT", streak, n.math("MULTIPLY", n.math("LESS_THAN", pores, 0.22), 0.25))
    return n.done(n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.88, "Specular IOR Level": 0.2, "Normal": n.bump(h, 0.8, 0.003)}))


def tree_materials(skin):
    return leaf_material(skin, False), leaf_material(skin, True), petiole_material(), bark_material()


def farmland(n, base, zone, dist):
    """ทับสีดิน base ด้วยแปลงไร่ตรงที่ zone ใกล้ 1 และเรือนยอดป่าตรงที่ zone ใกล้ 2; สูตรแปลงต้องตรงกับ orchard.cell; คืน (สี, ความสูงเป็นเมตร)"""
    at = n.new("ShaderNodeTexCoord").outputs["Object"]; x, y, _ = (Num(n, s) for s in n.new("ShaderNodeSeparateXYZ", {0: at}).outputs); fn = lambda op, a, b=0.0: a.do(op, a, b); mul = lambda c, v: n.mix(1.0, c, raw(v), "MULTIPLY")
    a = x * 0.88 + y * 0.47 + fn("SINE", y / 83 + 1) * 8; b = y * 0.88 - x * 0.47 + fn("SINE", x / 97 + 2) * 8; i = fn("FLOOR", a / PLOT[0]); t = b / PLOT[1] + i * 0.37; j = fn("FLOOR", t); u, v = a / PLOT[0] - i, t - j
    edge = fn("MINIMUM", fn("MINIMUM", u, 1 - u) * PLOT[0], fn("MINIMUM", v, 1 - v) * PLOT[1]); kind = (i * 7 + j * 13 + i * j % 5) % 6; turn = (i + j) % 2; fade = Num(n, n.ramp(dist, 90, 320, 1.0, 0.0)); row = 0.5 + 0.5 * fn("COSINE", (a * turn + b * (1 - turn)) * (2 * np.pi / ROW)) * fade

    def pick(*stops):  # สีตามชนิดแปลง 0-5
        r = n.new("ShaderNodeValToRGB", {0: raw((kind + 0.5) / 6)}); cr = r.color_ramp; cr.interpolation = "CONSTANT"
        for k, c in enumerate(stops):
            e = cr.elements[0] if k == 0 else cr.elements.new(k / 6); e.position = k / 6; e.color = c
        cr.elements.remove(cr.elements[-1]); return r.outputs[0], Num(n, r.outputs[1])
    plant, much = pick((0.085, 0.135, 0.035, 0.8), (0.14, 0.18, 0.055, 0.95), (0.13, 0.058, 0.035, 0.6), (0.42, 0.33, 0.17, 0.75), (0.14, 0.15, 0.055, 0.9), (0.15, 0.155, 0.06, 0.75))  # พืช และสัดส่วนที่คลุมดิน
    soil, lined = pick((0.27, 0.13, 0.075, 1), (0.2, 0.11, 0.065, 1), (0.27, 0.122, 0.068, 1), (0.27, 0.16, 0.1, 0.8), (0.33, 0.26, 0.14, 0), (0.3, 0.2, 0.11, 0))  # ดิน และความชัดของลายแถว
    wide, fine = Num(n, n.noise(0.05, 5.0)), n.noise(0.9, 6.0); crop = mul(n.mix(raw(much * (1 - lined * 0.9 * (1 - row))), soil, plant), 0.45 + 1.1 * wide); crop = mul(crop, n.ramp(fine, 0.3, 0.7, 0.72, 1.28))
    crop = n.mix(n.ramp(raw(edge + wide * 2), 1.6, 2.8), n.mix(n.ramp(fine, 0.42, 0.58), (0.12, 0.125, 0.045, 1), (0.3, 0.2, 0.115, 1)), crop)  # คันแปลงเป็นหญ้าปนดิน
    tops = n.new("ShaderNodeTexVoronoi", {"Vector": at, "Scale": 0.12}).outputs; crown = Num(n, n.ramp(tops["Distance"], 0.0, 0.75, 1.0, 0.0)); luck = Num(n, n.new("ShaderNodeSeparateColor", {0: tops["Color"]}).outputs[0])
    zone = Num(n, zone); wood = fn("MINIMUM", fn("MAXIMUM", zone - 1, 0.0), 1.0); farm = fn("MINIMUM", zone, 1.0); col = n.mix(raw(farm), base, crop); col = n.mix(raw(wood), col, mul(mul(base, 0.35 + 1.1 * crown), 0.65 + 0.8 * luck))
    return col, raw(wood * crown * 3.5 + farm * (1 - wood) * lined * row * fade * 0.25)


def soil_material(far=False):
    """ดินใช้สีจาก orchard.py แล้วเติมเม็ดดินละเอียด ไกลออกไปเม็ดดินจางลงจนเหลือแต่สี"""
    n = Nodes("land" if far else "soil"); dist = n.new("ShaderNodeCameraData").outputs["View Distance"]; near = n.ramp(dist, 4.0, 45.0, 1.0, 0.0); a, b, c = (0.08, 0.35, 1.6) if far else (3.2, 17.0, 95.0); at = n.new("ShaderNodeAttribute", attribute_name="tint").outputs
    grain = n.math("ADD", n.math("MULTIPLY", n.noise(a, 8.0), 0.45), n.math("ADD", n.math("MULTIPLY", n.noise(b, 8.0), 0.35), n.math("MULTIPLY", n.noise(c, 4.0), 0.2)))
    col, lift = farmland(n, n.mix(1.0, at["Color"], n.mix(n.ramp(grain, 0.36, 0.64), (0.5, 0.47, 0.45, 1), (1.5, 1.5, 1.52, 1)), "MULTIPLY"), at["Alpha"], dist); nor = n.bump(lift, 1.0, 1.0)
    if not far:
        crumb = n.new("ShaderNodeTexVoronoi", {"Vector": n.new("ShaderNodeTexCoord").outputs["Object"], "Scale": 42.0}).outputs["Distance"]; nor = n.bump(n.math("SUBTRACT", n.math("MULTIPLY", grain, 1.6), n.math("MULTIPLY", crumb, 0.35)), n.math("ADD", 0.25, n.math("MULTIPLY", near, 0.6)), 0.03, nor)
    out = n.new("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.95, "Specular IOR Level": 0.12, "Normal": nor}); return n.done(n.haze(out) if far else out)


def daylight(skin):
    """แดด ฟ้า และเมฆ: ดวงอาทิตย์เป็นไฟแยก เพื่อให้เงาในหน้าต่าง Blender ตรงกับภาพเรนเดอร์"""
    lamp = bpy.data.lights.new("แดด", "SUN"); lamp.energy = SUN_POWER; lamp.color = (1.0, 0.94, 0.85); lamp.angle = np.radians(0.6); ob = add("แดด", lamp); ob.rotation_euler = Vector(-SUN).to_track_quat("-Z", "Y").to_euler(); ob.location = Vector(SUN * 60)
    world = scene.world = bpy.data.worlds.new("ฟ้า"); world.use_nodes = True; n = Nodes("", world); way = n.new("ShaderNodeTexCoord").outputs["Generated"]; x, y, z = n.new("ShaderNodeSeparateXYZ", {0: way}).outputs[:3]; z = n.math("MAXIMUM", z, 0.0); old = bpy.app.version < (5, 0, 0)
    lift = n.new("ShaderNodeVectorMath", {0: n.new("ShaderNodeCombineXYZ", {0: x, 1: y, 2: n.math("ADD", n.math("MULTIPLY", z, 0.95), 0.05)}).outputs[0]}, operation="NORMALIZE").outputs[0]  # เลี่ยงแถบมืดตรงขอบฟ้า
    sky = n.new("ShaderNodeTexSky", {"Vector": lift}, sky_type="NISHITA" if old else "MULTIPLE_SCATTERING", sun_disc=False, sun_elevation=float(np.arcsin(SUN[2])), sun_rotation=float(np.arctan2(SUN[0], SUN[1])))
    setattr(sky, "dust_density" if old else "aerosol_density", 1.4); img = bpy.data.images.load(str(skin / "cloud.png"), check_existing=True); img.alpha_mode = "CHANNEL_PACKED"
    u = n.math("DIVIDE", n.math("ARCTAN2", y, x), 2 * np.pi); v = n.math("MINIMUM", n.math("MAXIMUM", n.math("SQRT", n.math("DIVIDE", n.math("ARCSINE", z), np.pi / 2)), 0.001), 0.999)
    cloud = n.new("ShaderNodeTexImage", {"Vector": n.new("ShaderNodeCombineXYZ", {0: u, 1: v}).outputs[0]}, image=img, extension="REPEAT").outputs; white = 1.4 * 0.85 * SUN_POWER / np.pi
    glow = n.new("ShaderNodeBackground", {"Color": n.mix(cloud["Alpha"], n.mix(1.0, sky.outputs[0], (SKY_POWER,) * 3 + (1,), "MULTIPLY"), n.mix(1.0, n.mix(0.16, cloud["Color"], (1, 1, 1, 1)), (white, white * 0.98, white * 0.95, 1), "MULTIPLY"))})
    n.new("ShaderNodeOutputWorld", {"Surface": glow.outputs[0]})


# ---------- เรนเดอร์
def start():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    c = scene.cycles; scene.render.engine = "CYCLES"; scene.render.use_persistent_data = True; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.008; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"
    c.max_bounces = 16; c.diffuse_bounces = 8; c.transmission_bounces = 12; c.transparent_max_bounces = 16; c.sample_clamp_indirect = 6; scene.view_settings.view_transform = "AgX"; scene.view_settings.look = "AgX - Medium High Contrast"


def render(path, size, samples):
    r = scene.render; r.filepath = str(path); r.resolution_x, r.resolution_y = size; r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"; scene.cycles.samples = samples
    t = time.time(); bpy.ops.render.render(write_still=True); return time.time() - t


def pick_device(out):
    """อุปกรณ์มีชื่อในรายการไม่ได้แปลว่าใช้ได้ จึงเรนเดอร์ภาพจิ๋วจริงทีละแบบ"""
    prefs = bpy.context.preferences.addons["cycles"].preferences; camera("ทดสอบ", (0, -4, 1.5), (0, 0, 1), 35)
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
            sec = render(out / "_test.png", (64, 48), 4); bpy.data.objects.remove(scene.camera, do_unlink=True)
            print(f"[อุปกรณ์] ใช้ {'CPU' if kind == 'NONE' else kind + ' ' + found[0].name} ภาพทดสอบ {sec:.1f} วินาที", flush=True); return
        except (RuntimeError, TypeError) as exc:
            print(f"[อุปกรณ์] {kind} ใช้ไม่ได้: {exc}", flush=True)
    raise SystemExit("เรนเดอร์ไม่ได้เลยทั้ง GPU และ CPU")


def camera(name, eye, target, lens, fstop=None):
    eye, target = Vector(eye), Vector(target); cam = scene.camera = add(name, bpy.data.cameras.new(name)); cam.data.clip_start, cam.data.clip_end = 0.01, 12000
    cam.location = eye; cam.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = lens
    cam.data.dof.use_dof = fstop is not None
    if fstop:
        cam.data.dof.focus_distance = (target - eye).length; cam.data.dof.aperture_fstop = fstop
    return cam


def meter(out, size):
    """วัดความสว่างจากภาพเล็กก่อน แล้วปรับให้พอดี เหมือนกล้องวัดแสงเอง"""
    scene.view_settings.exposure = 0.0; w, h = 128, round(128 * size[1] / size[0])
    for _ in range(3):
        render(out / "_test.png", (w, h), 12); img = bpy.data.images.load(str(out / "_test.png")); px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px); bpy.data.images.remove(img); level = px.reshape(-1, 4)[:, :3].mean()
        scene.view_settings.exposure += float(np.clip(np.log2(0.43 / max(level, 0.01)) * 1.4, -3, 3))
    (out / "_test.png").unlink(missing_ok=True)


def shoot(out, name, size, samples):
    meter(out, size); sec = render(out / f"{name}.png", size, samples)
    print(f"[ภาพ] {name} {sec:.0f} วินาที แสง {scene.view_settings.exposure:+.1f}", flush=True)


def save(path, size, first):
    """บันทึกไฟล์ที่เปิดมาแล้วเห็นแดด ฟ้า และสีจริงจากมุมกล้องทันที โดยไม่ต้องกดเรนเดอร์"""
    scene.camera = first; scene.render.resolution_x, scene.render.resolution_y = size
    for space in (a.spaces.active for w in bpy.data.screens for a in w.areas if a.type == "VIEW_3D"):
        sh = space.shading; sh.type = "MATERIAL"; sh.use_scene_lights = sh.use_scene_world = True; space.region_3d.view_perspective = "CAMERA"; space.clip_start, space.clip_end = 0.05, 12000; space.overlay.show_overlays = False
    bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True); print(f"[ไฟล์] {path.name} {path.stat().st_size / 1e6:.0f} MB", flush=True)
