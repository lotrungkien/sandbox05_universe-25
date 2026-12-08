"""Film-building toolkit for Universe 25 (Blender 5.3).

Crowds  : one Geometry-Nodes point cloud per shot (positions from the replay,
          packed so no two mice overlap), instancing pose meshes.
Heroes  : named mice as rigs (an empty + one child per pose), keyframed along
          collision-checked paths; walk cycle by alternating leg poses.
Cameras : one camera per shot, bound with timeline markers; DOF on a target.
Lights  : one rig, presets keyed per shot (constant interpolation).
"""
import math
import random
import heapq

import bpy
import numpy as np
from mathutils import Vector, Matrix

import u25_scene as U

FPS = 24
POSES = U.POSE_NAMES + ["pup"]
PI = math.pi

BODY_R = 0.030          # body capsule radius used for clearance
CLEAR = 0.095           # min centre distance between two floor mice


def f_of(t):
    return int(round(t * FPS)) + 1


# ------------------------------------------------------------------ helpers
def new_coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def key_visibility(ob, ranges, total_frames):
    """Visible only inside [f0, f1] ranges (constant interpolation)."""
    ob.hide_render = True
    ob.hide_viewport = True
    ob.keyframe_insert("hide_render", frame=0)
    ob.keyframe_insert("hide_viewport", frame=0)
    for f0, f1 in ranges:
        ob.hide_render = False
        ob.hide_viewport = False
        ob.keyframe_insert("hide_render", frame=f0)
        ob.keyframe_insert("hide_viewport", frame=f0)
        ob.hide_render = True
        ob.hide_viewport = True
        ob.keyframe_insert("hide_render", frame=f1 + 1)
        ob.keyframe_insert("hide_viewport", frame=f1 + 1)
    set_constant(ob)


def set_constant(ob):
    ad = ob.animation_data
    if not ad or not ad.action:
        return
    for fc in _fcurves(ad.action):
        if fc.data_path in ("hide_render", "hide_viewport") or fc.data_path.startswith("data.energy") \
                or fc.data_path.startswith("data.color"):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def _fcurves(action):
    """Blender 4.4+ layered actions keep curves in channelbags."""
    if hasattr(action, "fcurves") and len(getattr(action, "fcurves", [])):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for cb in getattr(strip, "channelbags", []):
                out += list(cb.fcurves)
    return out


def fcurves_of(ob):
    ad = ob.animation_data
    return _fcurves(ad.action) if ad and ad.action else []


def interp_all(ob, mode="BEZIER"):
    for fc in fcurves_of(ob):
        if fc.data_path in ("location", "rotation_euler"):
            for kp in fc.keyframe_points:
                kp.interpolation = mode


# ------------------------------------------------------------------ poses / crowds
def build_pose_library(lib_coll):
    """POSES collection: P00_normal ... P09_pup (order = instance index)."""
    pose_coll = new_coll("POSE_LIBRARY", lib_coll)
    for k, name in enumerate(POSES):
        me = U.make_mouse_mesh("lying" if name == "pup" else name, eyes=True)
        if name == "pup":                       # bake the size into the mesh: instancing resets object transforms
            from mathutils import Matrix
            me.transform(Matrix.Scale(0.38, 4))
        ob = bpy.data.objects.new(f"P{k:02d}_{name}", me)
        pose_coll.objects.link(ob)
    pose_coll.hide_render = True
    pose_coll.hide_viewport = True
    return pose_coll


def crowd_node_group(pose_coll):
    ng = bpy.data.node_groups.new("CrowdInstancer", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi = N.new("NodeGroupInput")
    go = N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = pose_coll
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True

    def attr(name, dtype):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = dtype
        n.inputs["Name"].default_value = name
        return n
    a_pose = attr("pose", "INT")
    a_yaw = attr("yaw", "FLOAT")
    a_scl = attr("scl", "FLOAT")
    a_ph = attr("phase", "FLOAT")
    tm = N.new("GeometryNodeInputSceneTime")

    def math_node(op, a=None, b=None, val=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        if val is not None:
            n.inputs[1].default_value = val
        return n
    # idle: tiny yaw sway + breathing (no translation -> cannot create overlaps)
    m1 = math_node("MULTIPLY", val=0.9)
    L.new(tm.outputs["Seconds"], m1.inputs[0])
    m2 = math_node("ADD")
    L.new(m1.outputs[0], m2.inputs[0])
    m3 = math_node("MULTIPLY", val=6.0)
    L.new(a_ph.outputs[0] if "Attribute" not in a_ph.outputs else a_ph.outputs["Attribute"], m3.inputs[0])
    L.new(m3.outputs[0], m2.inputs[1])
    sn = math_node("SINE")
    L.new(m2.outputs[0], sn.inputs[0])
    sway = math_node("MULTIPLY", val=0.035)
    L.new(sn.outputs[0], sway.inputs[0])
    yaw = math_node("ADD")
    L.new(_out(a_yaw), yaw.inputs[0])
    L.new(sway.outputs[0], yaw.inputs[1])
    comb = N.new("ShaderNodeCombineXYZ")
    L.new(yaw.outputs[0], comb.inputs["Z"])
    rot_target = iop.inputs["Rotation"]
    try:
        e2r = N.new("FunctionNodeEulerToRotation")
        L.new(comb.outputs[0], e2r.inputs[0])
        L.new(e2r.outputs[0], rot_target)
    except Exception:
        L.new(comb.outputs[0], rot_target)
    b1 = math_node("MULTIPLY", val=2.3)
    L.new(tm.outputs["Seconds"], b1.inputs[0])
    b2 = math_node("ADD")
    L.new(b1.outputs[0], b2.inputs[0])
    L.new(m3.outputs[0], b2.inputs[1])
    bs = math_node("SINE")
    L.new(b2.outputs[0], bs.inputs[0])
    bm = math_node("MULTIPLY_ADD")
    bs_out = bs.outputs[0]
    L.new(bs_out, bm.inputs[0])
    bm.inputs[1].default_value = 0.012
    bm.inputs[2].default_value = 1.0
    sc = math_node("MULTIPLY")
    L.new(_out(a_scl), sc.inputs[0])
    L.new(bm.outputs[0], sc.inputs[1])
    L.new(gi.outputs[0], iop.inputs["Points"])
    L.new(ci.outputs[0], iop.inputs["Instance"])
    L.new(_out(a_pose), iop.inputs["Instance Index"])
    L.new(sc.outputs[0], iop.inputs["Scale"])
    L.new(iop.outputs[0], go.inputs[0])
    return ng


def _out(n):
    return n.outputs["Attribute"] if "Attribute" in n.outputs else n.outputs[0]


def make_crowd_object(name, pts, ng, coll):
    """pts: list of dicts {p: Vector, yaw, pose, scl}"""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(q["p"]) for q in pts], [], [])
    a_pose = me.attributes.new("pose", "INT", "POINT")
    a_yaw = me.attributes.new("yaw", "FLOAT", "POINT")
    a_scl = me.attributes.new("scl", "FLOAT", "POINT")
    a_ph = me.attributes.new("phase", "FLOAT", "POINT")
    rnd = random.Random(len(pts))
    for i, q in enumerate(pts):
        a_pose.data[i].value = POSES.index(q["pose"])
        a_yaw.data[i].value = q["yaw"]
        a_scl.data[i].value = q["scl"]
        a_ph.data[i].value = rnd.random()
    ob = bpy.data.objects.new(name, me)
    mod = ob.modifiers.new("crowd", "NODES")
    mod.node_group = ng
    coll.objects.link(ob)
    return ob


# ------------------------------------------------------------------ crowd placement
def pose_for_role(role, stress, rng):
    R = U
    if role == R.R_BEAUT:
        return rng.choice(["groom", "groom2", "groom", "normal"])
    if role in (R.R_WD, R.R_FWD):
        return "lying" if rng.random() < 0.6 else "hunched"
    if role == R.R_OWNER:
        return "alert"
    if stress > 60:
        return "hunched"
    return rng.choice(["normal", "normal", "sniff", "walk1"])


# box layout: adult slots (n-offset, u-offset, layer); pups go to the back
# box layout. Boxes are 0.20 deep (along n) x 0.108 wide (along u) x 0.10 high, open at both ends.
# Mice lie lengthwise (along n). slot = (n-offset, u-offset, layer, facing): facing +1 looks out to the pen.
# Offsets chosen from measured pose extents (scale 0.78 crowd / 1.0 heroes) so nothing pokes through a side wall.
SLOTS_NO_PUPS = [(0.0, -0.020, 0, 1), (0.0, 0.020, 0, -1), (0.0, -0.020, 1, 1), (0.0, 0.020, 1, -1)]
# with pups: pups lie in the front half (seen from the pen), the mother behind them facing out over them
SLOTS_WITH_PUPS = [(-0.036, -0.014, 0, 1), (-0.036, -0.014, 1, 1)]
PUP_SLOTS = [(0.062, du, 0, 1) for du in (-0.036, -0.006, 0.024)]
HERO_REST = {"alone": (0.0, -0.018, 0, 1), "mother": (-0.036, -0.018, 0, 1), "groom": (0.0, 0.0, 0, 1),
             "hunched": (-0.03, 0.0, 0, 1), "pup": (0.062, -0.006, 0, 1)}


def box_frame(node):
    b = node - U.BOX0
    c, rem = divmod(b, 16)
    t, lv = divmod(rem, 4)
    ctr, u, n = U.box_center(c, t, lv)
    return ctr, u, n, c, t, lv


def slot_world(node, slot):
    ctr, u, n, *_ = box_frame(node)
    dn, du, lay = slot[:3]
    p = ctr + n * dn + u * du
    p.z = ctr.z - 0.05 + 0.001 + 0.040 * lay
    return p, u, n


def slot_pose(node, slot, offset=Vector((0, 0, 0))):
    """(position, yaw) for a slot; yaw follows the slot's facing along n."""
    p, u, n = slot_world(node, slot)
    face = slot[3] if len(slot) > 3 else 1
    return p + offset, math.atan2(n.y * face, n.x * face)


class CrowdBuilder:
    """Turns a replay frame into overlap-free points; remembers where each mouse went."""

    def __init__(self, rp, offset=Vector((0, 0, 0))):
        self.rp = rp
        self.offset = offset

    def frame(self, day, t):
        m = self.rp["tick"] == day * 48 + t
        return self.rp["id"][m], self.rp["node"][m], self.rp["role"][m], self.rp["stress"][m]

    def build(self, day, t, seed, exclude=(), keep_out=()):
        """keep_out: list of (Vector xy, radius) floor discs kept free (hero paths, camera corridor)."""
        rng = random.Random(seed)
        ids, nodes, roles, stress = self.frame(day, t)
        packer = U.FloorPacker(r=CLEAR / 2)
        pts, where = [], {}
        # pre-fill keep-out discs so the packer avoids them
        blocked = list(keep_out)
        box_adults, box_pups = {}, {}
        for i, nd, rl, st in zip(ids, nodes, roles, stress):
            i, nd, rl, st = int(i), int(nd), int(rl), int(st)
            if i in exclude:
                continue
            if U.BOX0 <= nd < U.HOP0:
                (box_pups if rl == U.R_PUP else box_adults).setdefault(nd, []).append((i, rl, st))
        for nd in set(box_adults) | set(box_pups):
            pups = box_pups.get(nd, [])
            slots = SLOTS_WITH_PUPS if pups else SLOTS_NO_PUPS
            for k, (i, rl, st) in enumerate(box_adults.get(nd, [])[:len(slots)]):
                p, yaw = slot_pose(nd, slots[k])
                yaw += rng.uniform(-0.08, 0.08)
                pose = "lying" if rng.random() < 0.75 else "hunched"
                pts.append(dict(p=p + self.offset, yaw=yaw, pose=pose, scl=0.78, id=i, box=nd))
                where[i] = (p + self.offset, yaw, pose)
            for k, (i, rl, st) in enumerate(pups[:len(PUP_SLOTS)]):
                p, yaw = slot_pose(nd, PUP_SLOTS[k])
                yaw += rng.uniform(-0.1, 0.1)
                pts.append(dict(p=p + self.offset, yaw=yaw, pose="pup", scl=1.0, id=i, box=nd))
                where[i] = (p + self.offset, yaw, "pup")
        # floor mice
        for i, nd, rl, st in zip(ids, nodes, roles, stress):
            i, nd, rl, st = int(i), int(nd), int(rl), int(st)
            if i in exclude or rl == U.R_PUP or (U.BOX0 <= nd < U.HOP0):
                continue
            ax, ay, face = U.floor_anchor(nd)
            for _ in range(3):
                xy = packer.place(ax, ay, rng, spread=0.05 if face is not None else 0.09)
                if xy is None:
                    break
                if all((xy[0] - c.x) ** 2 + (xy[1] - c.y) ** 2 > r * r for c, r in blocked):
                    break
                xy = None
            if xy is None:
                continue
            pose = pose_for_role(rl, st, rng)
            yaw = (face + rng.uniform(-0.4, 0.4)) if face is not None else rng.uniform(0, 2 * PI)
            scl = 0.78 if rl == U.R_JUV else 1.0
            p = Vector((xy[0], xy[1], 0.0))
            pts.append(dict(p=p + self.offset, yaw=yaw, pose=pose, scl=scl, id=i, box=None))
            where[i] = (p + self.offset, yaw, pose)
        fix_tails(pts)
        return pts, where


def body_points(q):
    """sample points along a floor mouse's body+tail (for overlap tests)."""
    if q["box"] is not None:
        return []
    c, y, s = q["p"], q["yaw"], q["scl"]
    fwd = Vector((math.cos(y), math.sin(y), 0))
    return [(c + fwd * (d * s), r * s) for d, r in ((0.05, 0.022), (0.015, 0.026), (-0.025, 0.026),
                                                     (-0.065, 0.006), (-0.09, 0.005), (-0.115, 0.004))]


def fix_tails(pts):
    """rotate floor mice whose body or tail would touch a neighbour."""
    floor = [q for q in pts if q["box"] is None]
    grid = {}
    for k, q in enumerate(floor):
        grid.setdefault((int(q["p"].x / 0.15), int(q["p"].y / 0.15)), []).append(k)

    def near(q):
        cx, cy = int(q["p"].x / 0.15), int(q["p"].y / 0.15)
        for i in range(cx - 1, cx + 2):
            for j in range(cy - 1, cy + 2):
                for k in grid.get((i, j), ()):
                    yield floor[k]

    def clash(q):
        bp = body_points(q)
        for o in near(q):
            if o is q:
                continue
            for p1, r1 in bp:
                for p2, r2 in body_points(o):
                    if (p1 - p2).length < r1 + r2:
                        return True
        return False
    for q in floor:
        if clash(q):
            for k in range(1, 12):
                q["yaw"] += PI / 6
                if not clash(q):
                    break
            else:
                q["scl"] = 0.0          # cannot fit: hide this mouse (scale 0)


# ------------------------------------------------------------------ heroes
class Hero:
    """Rig = empty + one child per pose. Pose shown via keyed visibility."""

    def __init__(self, name, coll, tag=None, scale=1.0):
        self.name = name
        self.rig = bpy.data.objects.new(f"H_{name}", None)
        self.rig.empty_display_size = 0.03
        coll.objects.link(self.rig)
        self.children = {}
        for p in POSES[:-1]:
            me = U.make_mouse_mesh(p, eyes=True, tag=tag)
            ob = bpy.data.objects.new(f"H_{name}_{p}", me)
            ob.parent = self.rig
            coll.objects.link(ob)
            self.children[p] = ob
        self.rig.scale = (scale, scale, scale)
        # focus point at the head (the rig origin is mid-body: at 85 mm the face would fall out of focus)
        fo = bpy.data.objects.new(f"F_{name}", None)
        fo.empty_display_size = 0.01
        coll.objects.link(fo)
        fo.parent = self.rig
        fo.location = (0.052, 0.0, 0.03)
        self.pose_keys = []        # (frame, pose) ; pose None = hidden
        self.path = {}             # frame -> (Vector, yaw, pitch, roll)
        self._seg = []
        self.hidden_from = []

    # motion recording (applied in finalize)
    # Segments: every hide(f) closes the keys recorded since the previous hide; keys of that
    # segment later than f are dropped, so a long hold/walk can be cut by a hide.
    def put(self, f, p, yaw, pose, pitch=0.0, roll=0.0):
        self._seg.append((int(f), Vector(p), yaw, pitch, roll, pose))

    def hide(self, f):
        f = int(f)
        keep = [k for k in self._seg if k[0] < f]
        for k in keep:
            self.path[k[0]] = k[1:5]
            self.pose_keys.append((k[0], k[5]))
        self.pose_keys.append((f, None))
        self.hidden_from.append(f)
        self._seg = []

    def _flush(self):
        for k in self._seg:
            self.path[k[0]] = k[1:5]
            self.pose_keys.append((k[0], k[5]))
        self._seg = []

    def _view(self):
        path = dict(self.path)
        keys = list(self.pose_keys)
        for k in self._seg:
            path[k[0]] = k[1:5]
            keys.append((k[0], k[5]))
        return path, keys

    def visible_at(self, f):
        path, keys = self._view()
        last = None
        for k in sorted(keys, key=lambda k: k[0]):
            if k[0] > f:
                break
            last = k[1]
        return last is not None

    def finalize(self, total):
        self._flush()
        rig = self.rig
        last_yaw = None
        for f in sorted(self.path):
            p, yaw, pitch, roll = self.path[f]
            if last_yaw is not None:                      # unwrap to avoid spins
                while yaw - last_yaw > PI:
                    yaw -= 2 * PI
                while yaw - last_yaw < -PI:
                    yaw += 2 * PI
            last_yaw = yaw
            rig.location = p
            rig.rotation_euler = (roll, pitch, yaw)
            rig.keyframe_insert("location", frame=f)
            rig.keyframe_insert("rotation_euler", frame=f)
        interp_all(rig, "LINEAR")
        keys = sorted(self.pose_keys, key=lambda k: k[0])
        for pname, ch in self.children.items():
            ch.hide_render = True
            ch.hide_viewport = True
            ch.keyframe_insert("hide_render", frame=0)
            ch.keyframe_insert("hide_viewport", frame=0)
            state = True
            for f, pose in keys:
                want = (pose != pname)
                if want != state:
                    ch.hide_render = want
                    ch.hide_viewport = want
                    ch.keyframe_insert("hide_render", frame=f)
                    ch.keyframe_insert("hide_viewport", frame=f)
                    state = want
            set_constant(ch)

    def at(self, f):
        """position at frame (linear between recorded keys); None while hidden."""
        if not self.visible_at(f):
            return None
        path, _ = self._view()
        ks = sorted(path)
        if not ks:
            return None
        if f <= ks[0]:
            return path[ks[0]][0]
        for a, b in zip(ks, ks[1:]):
            if a <= f <= b:
                t = (f - a) / max(1, b - a)
                return path[a][0].lerp(path[b][0], t)
        return path[ks[-1]][0]


# ------------------------------------------------------------------ path planning on the floor
class FloorGrid:
    """1.5 cm occupancy grid of one pen's floor for A* walking paths."""
    RES = 0.015

    def __init__(self, offset=Vector((0, 0, 0))):
        self.off = offset
        n = int(U.SIDE / self.RES) + 1
        self.n = n
        self.block = np.zeros((n, n), bool)
        m = int(0.05 / self.RES)
        self.block[:m, :] = self.block[-m:, :] = self.block[:, :m] = self.block[:, -m:] = True
        for c in range(16):
            for t in range(4):
                self.disc(U.tunnel_pos(c, t), 0.038 + BODY_R + 0.006)
            o, u, nn = U.cell_frame(c)
            h = U.hopper_pos(c)
            for k in range(-4, 5):
                self.disc(h + u * (k * 0.012) + nn * 0.01, 0.03 + BODY_R)

    def idx(self, p):
        q = p - self.off
        return int(round(q.x / self.RES)), int(round(q.y / self.RES))

    def disc(self, p, r):
        q = p - self.off
        i0, j0 = int((q.x - r) / self.RES), int((q.y - r) / self.RES)
        i1, j1 = int((q.x + r) / self.RES) + 1, int((q.y + r) / self.RES) + 1
        for i in range(max(0, i0), min(self.n, i1 + 1)):
            for j in range(max(0, j0), min(self.n, j1 + 1)):
                if (i * self.RES - q.x) ** 2 + (j * self.RES - q.y) ** 2 <= r * r:
                    self.block[i, j] = True

    def add_crowd(self, pts, r=CLEAR):
        for q in pts:
            if q["box"] is None and q["scl"] > 0:
                self.disc(q["p"], r)

    def free(self, p):
        i, j = self.idx(p)
        return 0 <= i < self.n and 0 <= j < self.n and not self.block[i, j]

    def nearest_free(self, p, maxr=0.4):
        if self.free(p):
            return p
        for r in np.arange(0.015, maxr, 0.015):
            for a in np.linspace(0, 2 * PI, 24, endpoint=False):
                q = p + Vector((math.cos(a) * r, math.sin(a) * r, 0))
                if self.free(q):
                    return q
        return None

    def astar(self, a, b):
        a = self.nearest_free(a)
        b = self.nearest_free(b)
        if a is None or b is None:
            return None
        s, g = self.idx(a), self.idx(b)
        openh = [(0, s)]
        came = {s: None}
        cost = {s: 0}
        nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while openh:
            _, cur = heapq.heappop(openh)
            if cur == g:
                break
            for di, dj, w in nb:
                nx = (cur[0] + di, cur[1] + dj)
                if not (0 <= nx[0] < self.n and 0 <= nx[1] < self.n) or self.block[nx]:
                    continue
                nc = cost[cur] + w
                if nc < cost.get(nx, 1e18):
                    cost[nx] = nc
                    came[nx] = cur
                    heapq.heappush(openh, (nc + math.hypot(nx[0] - g[0], nx[1] - g[1]), nx))
        if g not in came:
            return None
        path, cur = [], g
        while cur is not None:
            path.append(Vector((cur[0] * self.RES, cur[1] * self.RES, 0)) + self.off)
            cur = came[cur]
        path.reverse()
        return smooth_path(path)


def smooth_path(path, step=4):
    if len(path) < 3:
        return path
    pts = path[::step] + [path[-1]]
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        out.append((pts[k - 1] + pts[k] * 2 + pts[k + 1]) * 0.25)
    out.append(pts[-1])
    return out


# ------------------------------------------------------------------ motion primitives
def walk(hero, f0, pts, speed=0.10, cycle=3, end_pose="normal"):
    """walk along floor points at `speed` m/s; legs alternate every `cycle` frames."""
    if not pts or len(pts) < 2:
        return f0
    dist = [0.0]
    for a, b in zip(pts, pts[1:]):
        dist.append(dist[-1] + (b - a).length)
    total = dist[-1]
    nfr = max(2, int(total / speed * FPS))
    k = 0
    for i in range(nfr + 1):
        s = total * i / nfr
        while k < len(dist) - 2 and dist[k + 1] < s:
            k += 1
        seg = max(1e-6, dist[k + 1] - dist[k])
        t = (s - dist[k]) / seg
        p = pts[k].lerp(pts[k + 1], t)
        d = pts[k + 1] - pts[k]
        yaw = math.atan2(d.y, d.x)
        pose = "walk1" if (i // cycle) % 2 == 0 else "walk2"
        hero.put(f0 + i, p, yaw, pose)
    p, yaw = pts[-1], math.atan2((pts[-1] - pts[-2]).y, (pts[-1] - pts[-2]).x)
    hero.put(f0 + nfr + 1, p, yaw, end_pose)
    return f0 + nfr + 1


def hold(hero, f0, f1, p, yaw, pose="normal", sway=0.0):
    hero.put(f0, p, yaw, pose)
    if sway:
        for f in range(f0 + 12, f1, 12):
            hero.put(f, p, yaw + sway * math.sin(f * 0.2), pose)
    hero.put(f1, p, yaw, pose)


def groom_loop(hero, f0, f1, p, yaw):
    f, k = f0, 0
    while f < f1:
        pose = "groom" if k % 2 == 0 else "groom2"
        hero.put(f, p, yaw + 0.08 * math.sin(k), pose)
        f += 10 + (k % 3) * 2
        k += 1
    hero.put(f1, p, yaw, "groom")


def climb(hero, f0, c, t, lv_from, lv_to, speed=0.06, offset=Vector((0, 0, 0))):
    """move inside wire tunnel (c, t) between levels; -1 = floor. Facing up/down."""
    base = U.tunnel_pos(c, t) + offset
    o, u, n = U.cell_frame(c)
    face_in = math.atan2(n.y, n.x)

    def z_of(lv):
        return 0.0 if lv < 0 else 0.20 + 0.203 * lv - 0.05 + 0.002
    z0, z1 = z_of(lv_from), z_of(lv_to)
    up = z1 > z0
    nfr = max(2, int(abs(z1 - z0) / speed * FPS))
    pitch = -1.35 if up else 1.35
    for i in range(nfr + 1):
        z = z0 + (z1 - z0) * i / nfr
        pose = "walk1" if (i // 4) % 2 == 0 else "walk2"
        hero.put(f0 + i, Vector((base.x, base.y, z + 0.03)), face_in + PI, pose, pitch=pitch)
    return f0 + nfr + 1


def enter_box(hero, f0, c, t, lv, depth=0.06, offset=Vector((0, 0, 0)), end_pose="lying", speed=0.08):
    """from inside the tunnel at level lv, walk out into the box along n."""
    base = U.tunnel_pos(c, t) + offset
    o, u, n = U.cell_frame(c)
    ctr, *_ = U.box_center(c, t, lv)
    z = ctr.z - 0.05 + 0.002
    a = Vector((base.x, base.y, z))
    b = (ctr + offset) + n * (depth - 0.10)
    b.z = z
    return walk(hero, f0, [a, a.lerp(b, 0.5), b], speed=speed, end_pose=end_pose)


def exit_box(hero, f0, c, t, lv, start, offset=Vector((0, 0, 0)), speed=0.08):
    base = U.tunnel_pos(c, t) + offset
    ctr, *_ = U.box_center(c, t, lv)
    z = ctr.z - 0.05 + 0.002
    a = Vector((start.x, start.y, z))
    b = Vector((base.x, base.y, z))
    return walk(hero, f0, [a, a.lerp(b, 0.5), b], speed=speed, end_pose="walk1")


def knock(victim, attacker, f, vpos, vyaw, apos):
    """comic tumble: attacker darts in, victim rolls once and lands hunched."""
    d = (vpos - apos)
    d.z = 0
    if d.length < 1e-4:
        d = Vector((1, 0, 0))
    d.normalize()
    hit = vpos - d * 0.075
    ay = math.atan2(d.y, d.x)
    attacker.put(f, apos, ay, "walk1")
    attacker.put(f + 4, apos.lerp(hit, 0.5), ay, "walk2")
    attacker.put(f + 7, hit, ay, "alert")
    attacker.put(f + 20, hit, ay, "alert")
    victim.put(f + 6, vpos, vyaw, "normal")
    for k in range(1, 11):
        p = vpos + d * (0.065 * k / 10)
        victim.put(f + 6 + k, p + Vector((0, 0, 0.02 * math.sin(PI * k / 10))), vyaw, "lying",
                   roll=2 * PI * k / 10)
    end = vpos + d * 0.065
    victim.put(f + 17, end, vyaw, "hunched")
    return end, f + 20


# ------------------------------------------------------------------ cameras & lights
def make_camera(name, coll, lens=35, fstop=None, focus_obj=None):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    if focus_obj is not None and focus_obj.name.startswith("H_"):
        focus_obj = bpy.data.objects.get("F_" + focus_obj.name[2:], focus_obj)
    if fstop is not None and lens >= 70:
        fstop = max(fstop, 4.0)        # long-lens close-ups: enough depth for the whole head
    cd.sensor_width = 36.0
    cd.clip_start = 0.01
    cd.clip_end = 200
    cam = bpy.data.objects.new(name, cd)
    coll.objects.link(cam)
    tgt = bpy.data.objects.new(name + "_LOOK", None)
    tgt.empty_display_size = 0.02
    coll.objects.link(tgt)
    con = cam.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.focus_object = focus_obj or tgt
    return cam, tgt


def key_move(ob, f0, f1, p0, p1, ease=True):
    ob.location = p0
    ob.keyframe_insert("location", frame=f0)
    ob.location = p1
    ob.keyframe_insert("location", frame=f1)
    for fc in fcurves_of(ob):
        if fc.data_path == "location":
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.easing = "AUTO"
                if ease:
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
