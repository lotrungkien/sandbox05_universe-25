"""Universe 25 Blender scene library (Blender 5.3).

Builds Calhoun's enclosure to scale (metres), low-poly albino BALB/c mice with
body-language poses, and places mice from the simulation replay.
Used by make_stills.py now and by the animation build later.
"""
import math
import random

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix

SIDE = 2.57
WALL_H = 1.37
G = 12
TILE = SIDE / G
BOX0 = G * G
HOP0 = BOX0 + 256
WAT0 = HOP0 + 16
CORNER = 0.29                      # each wall leaves its first 0.29 m free for the previous wall's boxes
CELL_W = (SIDE - CORNER) / 4.0
KU = CELL_W / (SIDE / 4.0)         # layout scale inside a cell

R_PUP, R_JUV, R_OWNER, R_SUB, R_FLOOR, R_WD, R_BEAUT, R_FEM, R_FWD = range(9)


# ----------------------------------------------------------------- helpers
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    return sc


def mat(name, color, rough=0.6, metal=0.0, emit=None, sss=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if sss > 0:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.004, 0.002, 0.0015)
    if emit:
        b.inputs["Emission Color"].default_value = (*emit[0], 1)
        b.inputs["Emission Strength"].default_value = emit[1]
    return m


def bedding_mat():
    m = bpy.data.materials.get("bedding")
    if m:
        return m
    m = bpy.data.materials.new("bedding")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.32, 0.22, 0.12, 1)
    ramp.color_ramp.elements[1].color = (0.62, 0.48, 0.30, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.95
    return m


def add_box(name, size, loc, material, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(material)
    if parent:
        o.parent = parent
    return o


def link_to(coll, o):
    for c in o.users_collection:
        c.objects.unlink(o)
    coll.objects.link(o)


# ----------------------------------------------------------------- layout
def cell_frame(c):
    """origin on the wall at the start of cell c, unit vectors along wall (u) and inward (n)."""
    wall, seg = divmod(c, 4)
    s0 = CORNER + seg * CELL_W
    if wall == 0:
        o, u, n = Vector((s0, 0, 0)), Vector((1, 0, 0)), Vector((0, 1, 0))
    elif wall == 1:
        o, u, n = Vector((SIDE, s0, 0)), Vector((0, 1, 0)), Vector((-1, 0, 0))
    elif wall == 2:
        o, u, n = Vector((SIDE - s0, SIDE, 0)), Vector((-1, 0, 0)), Vector((0, -1, 0))
    else:
        o, u, n = Vector((0, SIDE - s0, 0)), Vector((0, -1, 0)), Vector((1, 0, 0))
    return o, u, n


def tunnel_pos(c, t):
    o, u, n = cell_frame(c)
    ut = [0.07, 0.20, 0.44, 0.57][t] * KU          # two pairs, hopper/water between them
    return o + u * ut + n * 0.045


def box_center(c, t, lv):
    """Boxes stick out from their tunnel into the pen like balconies (open end faces the centre)."""
    o, u, n = cell_frame(c)
    p = tunnel_pos(c, t)
    z = 0.20 + 0.203 * lv
    return p + n * (0.038 + 0.10) + Vector((0, 0, z)), u, n


def hopper_pos(c):
    """food hopper: a low trough on the wall between the two tunnel pairs"""
    o, u, n = cell_frame(c)
    return o + u * (0.32 * KU) + n * 0.05 + Vector((0, 0, 0.06))


def water_pos(c):
    """water bottles hang on the wall above the trough, spouts at mouse height"""
    o, u, n = cell_frame(c)
    return o + u * (0.32 * KU) + n * 0.02 + Vector((0, 0, 0.20))


class FloorPacker:
    """Places mice on the floor without overlap (circle per mouse, radius r)."""
    def __init__(self, r=0.038):
        self.r = r
        self.cell = 2 * r
        self.grid = {}

    def _near(self, x, y):
        cx, cy = int(x / self.cell), int(y / self.cell)
        for i in range(cx - 1, cx + 2):
            for j in range(cy - 1, cy + 2):
                for p in self.grid.get((i, j), ()):
                    yield p

    def free(self, x, y):
        if not (0.05 < x < SIDE - 0.05 and 0.05 < y < SIDE - 0.05):
            return False
        d2 = (2 * self.r) ** 2
        return all((x - px) ** 2 + (y - py) ** 2 >= d2 for px, py in self._near(x, y))

    def add(self, x, y):
        self.grid.setdefault((int(x / self.cell), int(y / self.cell)), []).append((x, y))

    def place(self, cx, cy, rng, spread=0.09):
        r = spread
        for k in range(200):
            if k and k % 10 == 0:
                r += 0.03
            x, y = cx + rng.uniform(-r, r), cy + rng.uniform(-r, r)
            if self.free(x, y):
                self.add(x, y)
                return x, y
        return None


def floor_anchor(node):
    """(x, y, facing) for a floor-level node: tile centre, trough or water spout."""
    if node < BOX0:
        y, x = divmod(node, G)
        return (x + 0.5) * TILE, (y + 0.5) * TILE, None
    if HOP0 <= node < WAT0:
        c = node - HOP0
        o, u, n = cell_frame(c)
        p = hopper_pos(c) + n * 0.09
        return p.x, p.y, math.atan2(-n.y, -n.x)
    c = node - WAT0
    o, u, n = cell_frame(c)
    p = water_pos(c) + n * 0.08
    return p.x, p.y, math.atan2(-n.y, -n.x)


BOX_SLOTS = [(dn, du, lay) for lay in range(3) for dn in (-0.055, 0.0, 0.055) for du in (-0.03, 0.03)]


def box_slot(node, k):
    """k-th resting spot inside a nest box (3 x 2 per layer, 3 layers); None if full."""
    if k >= len(BOX_SLOTS):
        return None
    b = node - BOX0
    c, rem = divmod(b, 16)
    t, lv = divmod(rem, 4)
    ctr, u, n = box_center(c, t, lv)
    dn, du, lay = BOX_SLOTS[k]
    p = ctr + n * dn + u * du
    p.z = ctr.z - 0.05 + 0.002 + 0.028 * lay
    return p, math.atan2(n.y, n.x)


# ----------------------------------------------------------------- enclosure
def build_enclosure(coll):
    metal = mat("galvanized", (0.55, 0.57, 0.60), rough=0.35, metal=0.9)
    wire = mat("wire", (0.75, 0.75, 0.72), rough=0.3, metal=1.0)
    boxm = mat("nestbox", (0.42, 0.44, 0.47), rough=0.45, metal=0.8)
    hop = mat("hopper", (0.30, 0.31, 0.33), rough=0.4, metal=0.85)
    glass = mat("bottle", (0.85, 0.9, 0.95), rough=0.05)
    glass.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 0.9
    pellet = mat("pellets", (0.45, 0.33, 0.18), rough=0.9)

    bpy.ops.mesh.primitive_plane_add(size=SIDE, location=(SIDE / 2, SIDE / 2, 0))
    fl = bpy.context.object
    fl.name = "floor_bedding"
    fl.data.materials.append(bedding_mat())
    link_to(coll, fl)
    for i, (loc, sc) in enumerate([((SIDE / 2, -0.01, WALL_H / 2), (SIDE + 0.04, 0.02, WALL_H)),
                                   ((SIDE + 0.01, SIDE / 2, WALL_H / 2), (0.02, SIDE + 0.04, WALL_H)),
                                   ((SIDE / 2, SIDE + 0.01, WALL_H / 2), (SIDE + 0.04, 0.02, WALL_H)),
                                   ((-0.01, SIDE / 2, WALL_H / 2), (0.02, SIDE + 0.04, WALL_H))]):
        wo = add_box(f"wall_{i}", sc, loc, metal)
        link_to(coll, wo)

    # one wire tunnel mesh, instanced
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.038, depth=0.86, location=(0, 0, 0))
    tun = bpy.context.object
    tun.name = "tunnel_src"
    mod = tun.modifiers.new("wire", "WIREFRAME")
    mod.thickness = 0.002
    bpy.ops.object.modifier_apply(modifier="wire")
    tun.data.materials.append(wire)
    tun_mesh = tun.data
    bpy.data.objects.remove(tun)

    # one nest box: open front so mice inside can be seen
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for f in list(bm.faces):
        if abs(f.normal.x) > 0.9:                  # open at both ends: +X to the pen, -X to the tunnel
            bm.faces.remove(f)
    me = bpy.data.meshes.new("nestbox_mesh")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(boxm)
    sol = None

    for c in range(16):
        o, u, n = cell_frame(c)
        ang = math.atan2(u.y, u.x)
        for t in range(4):
            p = tunnel_pos(c, t)
            ob = bpy.data.objects.new(f"tunnel_{c}_{t}", tun_mesh)
            ob.location = p + Vector((0, 0, 0.12 + 0.43))
            coll.objects.link(ob)
            for lv in range(4):
                ctr, uu, nn = box_center(c, t, lv)
                bo = bpy.data.objects.new(f"box_{c}_{t}_{lv}", me)
                bo.location = ctr
                bo.rotation_euler = (0, 0, math.atan2(nn.y, nn.x))
                bo.scale = (0.20, 0.108, 0.10)          # local +X (open end) points into the pen
                coll.objects.link(bo)
        h = hopper_pos(c)
        link_to(coll, add_box(f"hopper_{c}", (0.10, 0.06, 0.12), h, hop))
        bpy.context.object.rotation_euler = (0, 0, ang)
        link_to(coll, add_box(f"pellets_{c}", (0.085, 0.04, 0.03), h + Vector((0, 0, 0.05)) + n * 0.005, pellet))
        bpy.context.object.rotation_euler = (0, 0, ang)
        w = water_pos(c)
        link_to(coll, add_box(f"waterplat_{c}", (0.10, 0.03, 0.01), w + Vector((0, 0, -0.065)), hop))
        bpy.context.object.rotation_euler = (0, 0, ang)
        for k in range(4):
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.010, depth=0.16,
                                                location=w + u * (-0.036 + 0.024 * k) + Vector((0, 0, 0.09)))
            bo = bpy.context.object
            bo.data.materials.append(glass)
            link_to(coll, bo)
    return sol


# ----------------------------------------------------------------- mice
def _part(bm, kind, size, loc, rot=(0, 0, 0), mat_index=0, segs=6):
    if kind == "sphere":
        r = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
    else:
        r = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=0.5, radius2=0.12, depth=1.0)
    verts = r["verts"]
    M = (Matrix.Translation(loc) @ Matrix.Rotation(rot[2], 4, "Z") @ Matrix.Rotation(rot[1], 4, "Y")
         @ Matrix.Rotation(rot[0], 4, "X") @ Matrix.Diagonal((*size, 1)))
    bmesh.ops.transform(bm, matrix=M, verts=verts)
    faces = {f for v in verts for f in v.link_faces}
    for f in faces:
        f.material_index = mat_index
    return verts


def _segment(bm, p0, p1, r0, r1, mat_index, segs=5):
    """thin tapered limb from p0 to p1"""
    d = p1 - p0
    L = d.length
    r = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r0, radius2=r1, depth=L)
    q = d.normalized().to_track_quat("Z", "Y")
    M = Matrix.Translation((p0 + p1) * 0.5) @ q.to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=M, verts=r["verts"])
    for f in {f for v in r["verts"] for f in v.link_faces}:
        f.material_index = mat_index


POSE_NAMES = ["normal", "walk1", "walk2", "sniff", "alert", "hunched", "groom", "groom2", "lying"]

#            body size (x,y,z)        body z  body pitch head pitch head lift
_POSE = {"normal": ((0.085, 0.045, 0.040), 0.021, 0.00, 0.10, 0.012),
         "walk1": ((0.088, 0.044, 0.038), 0.022, 0.04, 0.05, 0.010),
         "walk2": ((0.088, 0.044, 0.038), 0.022, 0.04, 0.05, 0.010),
         "sniff": ((0.086, 0.045, 0.039), 0.021, 0.10, 0.60, 0.007),
         "alert": ((0.080, 0.046, 0.046), 0.032, -0.35, -0.25, 0.026),
         "hunched": ((0.062, 0.052, 0.054), 0.030, 0.15, 0.70, 0.000),
         "groom": ((0.058, 0.046, 0.068), 0.040, -1.15, 0.55, 0.045),
         "groom2": ((0.058, 0.046, 0.068), 0.040, -1.10, 0.85, 0.040),
         "lying": ((0.090, 0.055, 0.030), 0.016, 0.00, 0.22, 0.004)}


def make_mouse_mesh(pose="normal", eyes=True, tag=None):
    """Low-poly albino BALB/c mouse, ~9 cm body + 8 cm tail, +X forward, feet on z=0.
    Legs join body to feet (no floating paws); the head is built in its own
    frame and tilted as one piece, so nothing drifts off the face."""
    rnd = random.Random(hash(pose) % 1000)
    bm = bmesh.new()
    body, hz, bpitch, hpitch, hlift = _POSE.get(pose, _POSE["normal"])
    ctr = Vector((0, 0, hz))
    _part(bm, "sphere", body, ctr, (0, bpitch, 0), 0)
    Rb = Matrix.Rotation(bpitch, 3, "Y")
    if pose != "lying":
        if pose in ("groom", "groom2"):
            feet = [(0.010, 0.012), (-0.014, 0.014)]           # sitting on haunches
        else:
            feet = [(body[0] * 0.20, body[1] * 0.26), (-body[0] * 0.22, body[1] * 0.26)]
        for k, (fx, fy) in enumerate(feet):
            for sgn in (-1, 1):
                off = 0.0
                if pose in ("walk1", "walk2"):                     # diagonal pairs swing
                    phase = 1 if (k == 0) == (sgn > 0) else -1
                    off = 0.009 * phase * (1 if pose == "walk1" else -1)
                foot = Vector((fx + off, sgn * fy, 0.003))
                top = ctr + Rb @ Vector((fx * 0.9, sgn * fy * 0.9, -body[2] * 0.22))
                _segment(bm, top, foot + Vector((0, 0, 0.002)), 0.0045, 0.0032, 0)
                _part(bm, "sphere", (0.011, 0.0065, 0.006), foot, (0, 0, 0), 1)
    # ---- head in local frame: neck at origin, snout along +X
    hb = bmesh.new()
    L, R = 0.046, 0.033
    _part(hb, "cone", (R, R * 0.92, L), Vector((L * 0.35, 0, 0)), (0, math.pi / 2, 0), 0, segs=7)
    _part(hb, "sphere", (0.007, 0.007, 0.007), Vector((L * 0.85, 0, -0.002)), (0, 0, 0), 1)
    for sgn in (-1, 1):
        _part(hb, "sphere", (0.005, 0.024, 0.023), Vector((-0.002, sgn * 0.015, 0.017)), (sgn * 0.45, 0, sgn * 0.2), 1)
        if eyes:
            _part(hb, "sphere", (0.0045, 0.0045, 0.0045), Vector((L * 0.30, sgn * 0.0092, 0.0055)), (0, 0, 0), 2)
        if pose == "groom":
            _part(hb, "sphere", (0.008, 0.006, 0.010), Vector((L * 0.55, sgn * 0.008, -0.016)), (0, 0, 0), 1)
        if pose == "groom2":
            _part(hb, "sphere", (0.008, 0.006, 0.010), Vector((L * 0.30, sgn * 0.012, 0.004)), (0, 0, 0), 1)
    if tag:
        _part(hb, "sphere", (0.003, 0.011, 0.009), Vector((-0.004, 0.025, 0.016)), (0, 0, 0.3), 3)
    front = Vector((body[0] * 0.42, 0, hz + hlift))
    if pose in ("groom", "groom2"):
        front = Vector((0.010, 0, hz + body[2] * 0.45))
    M = Matrix.Translation(front) @ Matrix.Rotation(hpitch, 4, "Y")
    bmesh.ops.transform(hb, matrix=M, verts=hb.verts)
    tmp = bpy.data.meshes.new("_head_tmp")
    hb.to_mesh(tmp)
    hb.free()
    bm.from_mesh(tmp)
    bpy.data.meshes.remove(tmp)
    # tail: chain of tapered segments, lying on the floor
    p = ctr + Rb @ Vector((-body[0] * 0.45, 0, -body[2] * 0.2))
    ang = math.pi
    for k in range(6):
        ang += rnd.uniform(-0.25, 0.25) if pose != "lying" else 0.45
        q = p + Vector((math.cos(ang), math.sin(ang), 0)) * 0.014
        q.z = max(0.003, p.z - 0.004)
        _segment(bm, p, q, 0.0042 - k * 0.0005, 0.0037 - k * 0.0005, 1)
        p = q
    me = bpy.data.meshes.new(f"mouse_{pose}_{'e' if eyes else 'n'}_{tag or ''}")
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = False
    fur = mat("fur_albino", (0.93, 0.91, 0.88), rough=0.75, sss=0.15)
    pink = mat("skin_pink", (0.92, 0.55, 0.55), rough=0.5, sss=0.3)
    eye = mat("eye_red", (0.55, 0.05, 0.07), rough=0.15)
    tagm = mat(f"tag_{tag or 'none'}", TAG_COLORS.get(tag, (0.9, 0.6, 0.1)), rough=0.4,
               emit=(TAG_COLORS.get(tag, (0.9, 0.6, 0.1)), 0.6))
    for m_ in (fur, pink, eye, tagm):
        me.materials.append(m_)
    return me


TAG_COLORS = {"amber": (1.0, 0.55, 0.05), "teal": (0.05, 0.75, 0.70), "violet": (0.55, 0.25, 0.9),
              "red": (0.9, 0.1, 0.1)}


def pose_for(role, stress, rng):
    if role == R_BEAUT:
        return "groom" if rng.random() < 0.6 else "normal"
    if role in (R_WD, R_FWD):
        return "lying" if rng.random() < 0.6 else "hunched"
    if role == R_OWNER:
        return "alert"
    if stress > 60:            # stress*40 > 60  -> stress > 1.5
        return "hunched"
    return "normal"


def place_mice(coll, ids, nodes, roles, stress, rng, meshes, tagged=None, scale_juv=0.75, packer=None):
    """Place one frame of the replay. Floor mice never overlap; box mice fill
    slots (huddled piles up to 3 layers). Returns {mouse_id: object}."""
    packer = packer or FloorPacker()
    objs, fill = {}, {}
    order = sorted(range(len(ids)), key=lambda k: (int(ids[k]) not in (tagged or {}), k))  # tagged first
    for k in order:
        i, nd, rl, st = int(ids[k]), int(nodes[k]), int(roles[k]), int(stress[k])
        if rl == R_PUP:
            continue
        pose = pose_for(rl, st, rng)
        if BOX0 <= nd < HOP0:
            if pose not in ("lying", "groom", "hunched"):
                pose = "lying" if rng.random() < 0.7 else "hunched"
            slot = box_slot(nd, fill.get(nd, 0))
            if slot is None:
                continue                       # deep inside the pile: not visible
            fill[nd] = fill.get(nd, 0) + 1
            p, yaw = slot
            yaw += rng.uniform(-0.5, 0.5) + rng.choice([0, math.pi])
            s_ = 0.8
        else:
            ax, ay, face = floor_anchor(nd)
            xy = packer.place(ax, ay, rng, spread=0.05 if face is not None else 0.09)
            if xy is None:
                continue
            p = Vector((xy[0], xy[1], 0.0))
            yaw = (face + rng.uniform(-0.4, 0.4)) if face is not None else rng.uniform(0, 2 * math.pi)
            s_ = 1.0
        msh = tagged[i][pose] if tagged and i in tagged else meshes[pose]
        ob = bpy.data.objects.new(f"m{i}", msh)
        sc = s_ * (scale_juv if rl == R_JUV else 1.0)
        ob.location = p
        ob.rotation_euler = (0, 0, yaw)
        ob.scale = (sc, sc, sc)
        coll.objects.link(ob)
        objs[i] = ob
    return objs


def pups_in_boxes(coll, ids, nodes, roles, rng, mesh):
    for i, nd, rl in zip(ids, nodes, roles):
        if rl != R_PUP:
            continue
        if not (BOX0 <= int(nd) < HOP0):
            continue
        b = int(nd) - BOX0
        c, rem = divmod(b, 16)
        t, lv = divmod(rem, 4)
        ctr, u, n = box_center(c, t, lv)
        p = ctr + n * rng.uniform(-0.07, -0.04) + u * rng.uniform(-0.04, 0.04)
        p.z = ctr.z - 0.048
        yaw = rng.uniform(0, 6.28)
        ob = bpy.data.objects.new(f"pup{int(i)}", mesh)
        ob.location = p
        ob.rotation_euler = (0, 0, yaw)
        ob.scale = (0.35, 0.35, 0.35)
        coll.objects.link(ob)


# ----------------------------------------------------------------- look
def setup_render(sc, w=1920, h=1080, samples=64):
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Punchy"
    world = bpy.data.worlds.new("lab")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.006, 0.008, 0.012, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0


def lab_lights(coll, mood="day"):
    """Cinematic lab lighting: one warm overhead key, cool rims, dark room."""
    def light(name, kind, loc, energy, color, size=0.5, rot=(0, 0, 0), spot=None):
        ld = bpy.data.lights.new(name, kind)
        ld.energy = energy
        ld.color = color
        if kind == "AREA":
            ld.size = size
        if kind == "SPOT" and spot:
            ld.spot_size = spot
            ld.spot_blend = 0.6
        ob = bpy.data.objects.new(name, ld)
        ob.location = loc
        ob.rotation_euler = rot
        coll.objects.link(ob)
        return ob
    warm = (1.0, 0.78, 0.55)
    cool = (0.55, 0.70, 1.0)
    if mood == "day":
        light("key_overhead", "AREA", (SIDE / 2, SIDE / 2, 3.2), 900, warm, size=1.2)
        light("fill", "AREA", (SIDE / 2, -2.5, 2.0), 120, cool, size=2.0, rot=(math.radians(60), 0, 0))
    else:  # night: dim red-ish observation light + cold rim (mice are active in the dark)
        light("key_overhead", "AREA", (SIDE / 2, SIDE / 2, 3.2), 480, (1.0, 0.55, 0.38), size=1.4)
        light("fill", "AREA", (SIDE / 2, -2.5, 2.0), 50, cool, size=2.0, rot=(math.radians(60), 0, 0))
    light("rim_a", "SPOT", (-1.0, SIDE + 1.0, 1.4), 600, cool, rot=(math.radians(70), 0, math.radians(-135)),
          spot=math.radians(40))
    light("rim_b", "SPOT", (SIDE + 1.0, SIDE + 1.0, 1.6), 400, cool, rot=(math.radians(70), 0, math.radians(135)),
          spot=math.radians(40))


def camera(coll, loc, target, lens=35, name="cam", dof=None, focus=None):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cd.sensor_width = 36.0
    if dof:
        cd.dof.use_dof = True
        if focus is not None:
            cd.dof.focus_object = focus
        else:
            cd.dof.focus_distance = d.length
        cd.dof.aperture_fstop = dof
    coll.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def add_haze(coll, density=0.012, anisotropy=0.35):
    """Thin volumetric haze over the pen so light shafts read on camera."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=(SIDE / 2, SIDE / 2, 1.6))
    v = bpy.context.object
    v.name = "haze"
    v.scale = (SIDE + 3.0, SIDE + 3.0, 3.2)
    m = bpy.data.materials.new("haze")
    m.use_nodes = True
    nt = m.node_tree
    for n_ in list(nt.nodes):
        nt.nodes.remove(n_)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    sc = nt.nodes.new("ShaderNodeVolumePrincipled")
    sc.inputs["Density"].default_value = density
    sc.inputs["Anisotropy"].default_value = anisotropy
    nt.links.new(sc.outputs[0], out.inputs["Volume"])
    v.data.materials.append(m)
    v.visible_shadow = False
    link_to(coll, v)
    return v


def spot(coll, name, loc, target, energy, color, size_deg=30, blend=0.5, radius=0.05):
    ld = bpy.data.lights.new(name, "SPOT")
    ld.energy = energy
    ld.color = color
    ld.spot_size = math.radians(size_deg)
    ld.spot_blend = blend
    ld.shadow_soft_size = radius
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    coll.objects.link(ob)
    return ob


def area(coll, name, loc, target, energy, color, size=0.5):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.color = color
    ld.size = size
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    coll.objects.link(ob)
    return ob
