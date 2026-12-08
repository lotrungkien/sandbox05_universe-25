"""Build the whole Universe 25 film as ONE .blend.

python build_film.py -- --replay ../output/F_replay/seed_00041 --vo /path/vo_dir --out Universe25_Sandbox05.blend
vo_dir holds timeline.json and vo_clips/*.wav (from the VO split step).
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
import u25_scene as U  # noqa: E402
import film_lib as F  # noqa: E402

PI = math.pi
OFF = {"A": Vector((0, 0, 0)), "B": Vector((3.4, 0, 0))}
IVY, MABEL, DUKE, LUCKY, PREEN = 144, 14, 4765, 3910, 5883
TAGS = {IVY: "amber", MABEL: "teal", DUKE: "violet", LUCKY: "red"}
WARM, COOL, RED = (1.0, 0.62, 0.38), (0.45, 0.62, 1.0), (1.0, 0.42, 0.30)


def pc(pen):
    return OFF[pen] + Vector((U.SIDE / 2, U.SIDE / 2, 0))


def around(c, az, el, dist):
    a, e = math.radians(az), math.radians(el)
    return c + Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))) * dist


class Film:
    def __init__(self, rp, total_frames):
        self.rp = rp
        self.total = total_frames
        sc = bpy.context.scene
        self.sc = sc
        self.c_env = F.new_coll("ENVIRONMENT")
        self.c_crowd = F.new_coll("CROWDS")
        self.c_hero = F.new_coll("HEROES")
        self.c_cam = F.new_coll("CAMERAS")
        self.c_light = F.new_coll("LIGHTS")
        self.c_lib = F.new_coll("LIBRARY")
        self.c_mv = F.new_coll("MULTIVERSE")
        self.pose_coll = F.build_pose_library(self.c_lib)
        self.ng = F.crowd_node_group(self.pose_coll)
        self.heroes = {}
        self.crowd_log = []          # (obj, f0, f1, pts)
        self.pending = []
        self.unsafe = []
        self.shots = []              # dicts for validation
        self.env_ranges = {"B": []}
        self.mv_ranges = {}
        self.lights = {}

    # ---------------- environment
    def build_env(self):
        env_a = F.new_coll("PEN_A", self.c_env)
        U.build_enclosure(env_a)
        self.env_a = env_a
        inst = bpy.data.objects.new("PEN_B", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = env_a
        inst.location = OFF["B"]
        self.c_env.objects.link(inst)
        self.pen_b = inst
        haze = U.add_haze(self.c_env, 0.010)
        haze.location = (OFF["B"].x / 2 + U.SIDE / 2, U.SIDE / 2, 1.6)
        haze.scale = (OFF["B"].x + U.SIDE + 4.0, U.SIDE + 4.0, 3.2)
        # lab floor below the pens (dark concrete) so wide shots have ground
        bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -0.005))
        fl = bpy.context.object
        fl.name = "lab_floor"
        fl.data.materials.append(U.mat("lab_concrete", (0.035, 0.036, 0.04), rough=0.85))
        U.link_to(self.c_env, fl)

    # ---------------- lights
    def build_lights(self):
        L = self.lights
        c = self.c_light
        A, B = pc("A"), pc("B")
        L["KEY_A"] = U.area(c, "KEY_A", A + Vector((0, 0, 3.4)), A, 0, WARM, 1.2)
        L["KEY_B"] = U.area(c, "KEY_B", B + Vector((0, 0, 3.4)), B, 0, WARM, 1.2)
        L["POOL_1"] = U.spot(c, "POOL_1", A + Vector((-0.7, -0.4, 3.0)), A + Vector((-0.4, -0.1, 0)), 0, WARM, 22)
        L["POOL_2"] = U.spot(c, "POOL_2", A + Vector((0.7, 0.5, 3.0)), A + Vector((0.4, 0.2, 0)), 0, WARM, 20)
        L["POOL_B"] = U.spot(c, "POOL_B", B + Vector((0.2, -0.3, 3.0)), B, 0, WARM, 30)
        L["RIM"] = U.spot(c, "RIM", Vector((OFF["B"].x / 2 + U.SIDE / 2, U.SIDE + 2.2, 2.0)),
                          Vector((OFF["B"].x / 2 + U.SIDE / 2, U.SIDE * 0.4, 0.3)), 0, COOL, 55, 0.7)
        L["HERO_KEY"] = U.spot(c, "HERO_KEY", A + Vector((0, 0, 1)), A, 0, WARM, 26, 0.5, 0.03)
        L["HERO_RIM"] = U.spot(c, "HERO_RIM", A + Vector((0, 0, 1)), A, 0, COOL, 30, 0.6, 0.02)
        sd = bpy.data.lights.new("MV_KEY", "SUN")
        sd.energy = 0
        sd.color = WARM
        sd.angle = math.radians(8)
        sun = bpy.data.objects.new("MV_KEY", sd)
        sun.rotation_euler = (math.radians(14), 0, math.radians(-30))
        c.objects.link(sun)
        L["MV_KEY"] = sun
        for ob in self.c_light.objects:
            for attr in ("visible_camera", "visible_glossy"):
                try:
                    setattr(ob, attr, False)
                except Exception:
                    pass
        world = self.sc.world or bpy.data.worlds.new("lab")
        self.sc.world = world
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.006, 0.008, 0.012, 1)

    PRESETS = {
        #            KEY_A        KEY_B        POOL_1 POOL_2 POOL_B  RIM    HERO_KEY HERO_RIM MV
        "day":   dict(KEY_A=(320, WARM), KEY_B=(0, WARM), POOL_1=900, POOL_2=700, POOL_B=0, RIM=1400, HERO_KEY=160, HERO_RIM=90, MV_KEY=0),
        "night": dict(KEY_A=(170, RED), KEY_B=(0, RED), POOL_1=600, POOL_2=450, POOL_B=0, RIM=1700, HERO_KEY=140, HERO_RIM=110, MV_KEY=0),
        "dark":  dict(KEY_A=(45, RED), KEY_B=(0, RED), POOL_1=0, POOL_2=250, POOL_B=0, RIM=800, HERO_KEY=200, HERO_RIM=90, MV_KEY=0),
        "empty": dict(KEY_A=(40, COOL), KEY_B=(0, COOL), POOL_1=0, POOL_2=260, POOL_B=0, RIM=700, HERO_KEY=110, HERO_RIM=60, MV_KEY=0),
        "twin":  dict(KEY_A=(150, RED), KEY_B=(220, WARM), POOL_1=300, POOL_2=200, POOL_B=700, RIM=1600, HERO_KEY=120, HERO_RIM=90, MV_KEY=0),
        "twin_dark": dict(KEY_A=(40, COOL), KEY_B=(230, WARM), POOL_1=0, POOL_2=120, POOL_B=750, RIM=1500, HERO_KEY=100, HERO_RIM=80, MV_KEY=0),
        "pen_b": dict(KEY_A=(0, WARM), KEY_B=(300, WARM), POOL_1=0, POOL_2=0, POOL_B=900, RIM=1400, HERO_KEY=150, HERO_RIM=100, MV_KEY=0),
        "dark_b": dict(KEY_A=(0, RED), KEY_B=(70, RED), POOL_1=0, POOL_2=0, POOL_B=320, RIM=900, HERO_KEY=200, HERO_RIM=90, MV_KEY=0),
        "mv":    dict(KEY_A=(120, WARM), KEY_B=(0, WARM), POOL_1=300, POOL_2=200, POOL_B=0, RIM=900, HERO_KEY=0, HERO_RIM=0, MV_KEY=1.4),
    }

    def light(self, f0, preset, subj=None, key_from=None):
        P = self.PRESETS[preset]
        for name, val in P.items():
            ob = self.lights[name]
            e, col = (val if isinstance(val, tuple) else (val, None))
            ob.data.energy = e
            ob.data.keyframe_insert("energy", frame=f0)
            if col:
                ob.data.color = col
                ob.data.keyframe_insert("color", frame=f0)
        if subj is not None:
            k = self.lights["HERO_KEY"]
            r = self.lights["HERO_RIM"]
            kf = key_from or Vector((-0.5, -0.6, 0.9))
            sh = OFF["B"] if subj.x > OFF["B"].x - 0.35 else Vector((0, 0, 0))
            for ob, rel in ((k, kf), (r, Vector((-kf.x, -kf.y, 0.5)))):
                rel = Vector(rel)
                q = subj - sh + rel                       # keep lamps inside the pen walls (else the wall blocks them)
                if not (0.05 < q.x < U.SIDE - 0.05):
                    rel.x = -rel.x
                if not (0.05 < q.y < U.SIDE - 0.05):
                    rel.y = -rel.y
                ob.location = subj + rel
                ob.rotation_euler = (subj - ob.location).to_track_quat("-Z", "Y").to_euler()
                ob.keyframe_insert("location", frame=f0)
                ob.keyframe_insert("rotation_euler", frame=f0)
                for fc in F.fcurves_of(ob):
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"

    # ---------------- crowd
    def state(self, world, day, tick, pen="A", seed=1, exclude=()):
        cb = F.CrowdBuilder(self.rp[world], OFF[pen])
        pts, where = cb.build(day, tick, seed, exclude=set(exclude))
        return pts, where

    def commit(self, pts, f0, f1, heroes=(), cams=(), name="crowd"):
        """deferred: the crowd object is made in resolve_crowds(), once every hero key and camera is known."""
        self.pending.append(dict(pts=list(pts), f0=f0, f1=f1, name=name))
        return pts

    def resolve_crowds(self):
        heroes = list(self.heroes.values())
        for job in self.pending:
            f0, f1 = job["f0"], job["f1"]
            hero_samples = []
            for h in heroes:
                for f in range(f0, f1 + 1, 2):
                    p = h.at(f)
                    if p is not None:
                        hero_samples.append((p, h.rig.scale.x))
            segs = []
            for sh in self.shots:
                if sh["f1"] < f0 or sh["f0"] > f1:
                    continue
                for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                    segs.append((sh["p0"].lerp(sh["p1"], t), sh["l0"].lerp(sh["l1"], t)))
            keep = []
            for q in job["pts"]:
                if q["scl"] <= 0:
                    continue
                p = q["p"]
                bad = False
                for hp, hs in hero_samples:
                    lim = (F.CLEAR if q["box"] is None else 0.075) * min(1.0, hs / 0.8)
                    if abs(hp.z - p.z) < 0.06 and (Vector((hp.x - p.x, hp.y - p.y, 0))).length < lim:
                        bad = True
                        break
                if not bad:
                    pp = p + Vector((0, 0, 0.025))
                    for a, b in segs:
                        ab = b - a
                        L2 = max(1e-9, ab.length_squared)
                        t = max(0.0, min(1.0, (pp - a).dot(ab) / L2))
                        if t < 0.90 and (a + ab * t - pp).length < 0.07:
                            bad = True
                            break
                if not bad:
                    keep.append(q)
            ob = F.make_crowd_object(f"{job['name']}_{f0:05d}", keep, self.ng, self.c_crowd)
            F.key_visibility(ob, [(f0, f1)], self.total)
            self.crowd_log.append((ob, f0, f1, keep))

    # ---------------- camera safety (static geometry only)
    def build_bvh(self):
        from mathutils.bvhtree import BVHTree
        verts, polys = [], []
        dg = bpy.context.evaluated_depsgraph_get()
        for ob in self.env_a.all_objects:
            if ob.type != "MESH":
                continue
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            mw = ob.matrix_world
            base = len(verts)
            verts += [mw @ v.co for v in me.vertices]
            polys += [[base + k for k in p.vertices] for p in me.polygons]
            ev.to_mesh_clear()
        self.bvh = BVHTree.FromPolygons(verts, polys)

    def _local(self, p):
        return p - OFF["B"] if p.x > OFF["B"].x - 0.35 else p

    def cam_ok(self, cp, lp):
        d = cp - lp
        dist = d.length
        if dist > 12:
            return True
        twin = abs(lp.x - (OFF["B"].x / 2 + U.SIDE / 2)) < 0.4 and dist > 3
        if twin:      # look between the pens: test against both
            return self._ray_free(cp, lp) and self._ray_free(cp - OFF["B"], lp - OFF["B"])
        sh = OFF["B"] if lp.x > OFF["B"].x - 0.35 else Vector((0, 0, 0))
        cl, ll = cp - sh, lp - sh
        near = self.bvh.find_nearest(cl)
        if near[0] is not None and near[3] < 0.015:
            self.why = "inside"
            return False
        if not self._ray_free(cl, ll):
            self.why = "los"
            return False
        if dist > 1.8:                      # wide shots: most of the floor around the target must be visible
            blocked = 0
            for dx, dy in ((0.55, 0), (-0.55, 0), (0, 0.55), (0, -0.55)):
                if not self._ray_free(cl, Vector((ll.x + dx, ll.y + dy, 0.03))):
                    blocked += 1
            if blocked > 1:
                self.why = f"floor{blocked}"
                return False
        return True

    def _ray_free(self, a, b):
        d = a - b
        L = d.length
        if L < 1e-6:
            return True
        hit = self.bvh.ray_cast(b + d.normalized() * 0.004, d.normalized(), L - 0.01)
        return hit[0] is None

    def path_ok(self, p0, p1, l0, l1):
        return all(self.cam_ok(p0.lerp(p1, t), l0.lerp(l1, t)) for t in (0.0, 0.25, 0.5, 0.75, 1.0))

    def safe_pair(self, p0, p1, l0, l1):
        if self.path_ok(p0, p1, l0, l1):
            return p0, p1, 0
        from mathutils import Matrix
        best = None
        for el in (0, 5, 10, 16, 24, 34, 45):
            for rot in (0, 12, -12, 25, -25, 40, -40, 60, -60, 90, -90, 130, -130, 180):
                for sc in (1.0, 0.85, 0.7, 0.55):
                    cost = abs(rot) + 1.6 * el + 60 * (1 - sc)
                    if best and cost >= best[0]:
                        continue
                    out = []
                    for p, l in ((p0, l0), (p1, l1)):
                        r = (p - l) * sc
                        r = Matrix.Rotation(math.radians(rot), 3, "Z") @ r
                        h = Vector((r.x, r.y, 0))
                        if h.length > 1e-6 and el:
                            ax = h.normalized().cross(Vector((0, 0, 1)))
                            r = Matrix.Rotation(math.radians(el), 3, ax) @ r
                        out.append(l + r)
                    if self.path_ok(out[0], out[1], l0, l1):
                        best = (cost, out[0], out[1])
        if best:
            return best[1], best[2], best[0]
        # last resort: hold the end that works (static shot)
        for p in (p0, p1):
            if self.cam_ok(p, l0) and self.cam_ok(p, l1):
                return p, p, 999
        r0 = self.cam_ok(p0, l0) or self.why
        r1 = self.cam_ok(p1, l1) or self.why
        self.unsafe.append((p0, l0))
        print(f"   UNSAFE p0={tuple(round(x,2) for x in p0)} l0={tuple(round(x,2) for x in l0)} p1={tuple(round(x,2) for x in p1)} -> {r0} / {r1}")
        return p0, p1, -1

    # ---------------- heroes
    def hero(self, name, tag=None, scale=1.0):
        if name not in self.heroes:
            self.heroes[name] = F.Hero(name, self.c_hero, tag=tag, scale=scale)
        return self.heroes[name]

    # ---------------- camera
    def cam(self, f0, f1, p0, p1, l0, l1=None, lens=35, fstop=None, focus=None, name=None, split=True, safe=True):
        l1 = l1 if l1 is not None else l0
        p0, p1, l0, l1 = Vector(p0), Vector(p1), Vector(l0), Vector(l1)
        dur = (f1 - f0 + 1) / F.FPS
        if split and dur > 6.2:
            # long take -> two cuts on the same move: wide then a tighter punch-in
            fm = f0 + (f1 - f0) // 2
            pm, lm = p0.lerp(p1, 0.5), l0.lerp(l1, 0.5)
            self.cam(f0, fm, p0, pm, l0, lm, lens, fstop, focus, name, split=True)
            return self.cam(fm + 1, f1, pm, p1, lm, l1, round(lens * 1.45), fstop, focus, None, split=True)
        print(f"  cam f{f0} t={f0/24:.1f}s", end="")
        if safe:
            p0, p1, fixed = self.safe_pair(p0, p1, l0, l1)
        else:
            fixed = 0
            print(" (manual) ok0", self.cam_ok(p0, l0), getattr(self, "why", ""), "ok1", self.cam_ok(p1, l1), getattr(self, "why", ""), end="")
        print(f" fix={fixed}")
        name = name or f"CAM_{f0:05d}"
        cam, tgt = F.make_camera(name, self.c_cam, lens=lens, fstop=fstop, focus_obj=focus)
        F.key_move(cam, f0, f1, p0, p1)
        F.key_move(tgt, f0, f1, l0, l1)
        m = self.sc.timeline_markers.new(name, frame=f0)
        m.camera = cam
        self.shots.append(dict(name=name, f0=f0, f1=f1, cam=cam, look=tgt, p0=p0, p1=p1, l0=l0, l1=l1, fixed=fixed))
        return cam, tgt

    def mv_show(self, key, f0, f1):
        self.mv_ranges.setdefault(key, []).append((f0, f1))

    def pen_b_show(self, f0, f1):
        self.env_ranges["B"].append((f0, f1))


# ======================================================================== shots
def wide(film, f0, f1, world, day, tick, pen="A", az=(-60, -50), el=(48, 46), dist=(4.2, 3.9), lens=28,
         light="night", seed=None, look_z=0.12):
    pts, where = film.state(world, day, tick, pen, seed or day)
    c = pc(pen) + Vector((0, 0, look_z))
    p0, p1 = around(c, az[0], el[0], dist[0]), around(c, az[1], el[1], dist[1])
    film.commit(pts, f0, f1)
    film.light(f0, light)
    film.cam(f0, f1, p0, p1, c, c, lens=lens, fstop=11)
    return where


def floor_view(film, f0, f1, world, day, tick, subject, pen="A", rel0=(-0.5, -0.4, 0.05), rel1=None,
               lens=40, fstop=2.4, light="night", seed=None, exclude=(), heroes=(), look_up=0.03, hero_obj=None):
    """camera near the floor looking at `subject` (Vector)"""
    pts, where = film.state(world, day, tick, pen, seed or day, exclude)
    r0 = Vector(rel0)
    r1 = Vector(rel1) if rel1 else r0 * 0.88
    look = subject + Vector((0, 0, look_up))
    p0, p1 = subject + r0, subject + r1
    film.commit(pts, f0, f1, heroes=heroes, cams=[(p0, look), (p1, look)])
    film.light(f0, light, subj=subject, key_from=Vector((-r0.y, r0.x, 0.9)).normalized() * 0.9)
    film.cam(f0, f1, p0, p1, look, look, lens=lens, fstop=fstop, focus=hero_obj)
    return where


def box_view(film, f0, f1, world, day, tick, node, pen="A", dist=0.55, side=0.12, height=0.06, lens=65,
             fstop=2.8, light="night", seed=None, exclude=(), heroes=(), push=0.88, hero_obj=None):
    ctr, u, n, c, t, lv = F.box_frame(node)
    ctr = ctr + OFF[pen]
    look = ctr + n * 0.02 + Vector((0, 0, -0.025))
    # swing to the trough-gap side of the column (t1 -> +u, t2 -> -u); outer columns stay nearly square-on
    side = abs(side) * (1 if t == 1 else -1 if t == 2 else 0.35 * (1 if t == 3 else -1))
    p0 = look + n * dist + u * side + Vector((0, 0, height))
    p1 = look + (p0 - look) * push
    pts, where = film.state(world, day, tick, pen, seed or day, exclude)
    film.commit(pts, f0, f1, heroes=heroes, cams=[(p0, look), (p1, look)])
    ls = 1 if t in (0, 1) else -1
    film.light(f0, light, subj=look, key_from=n * 0.55 + u * (0.25 * ls) + Vector((0, 0, 0.35)))
    film.cam(f0, f1, p0, p1, look, look, lens=lens, fstop=fstop, focus=hero_obj)
    return where


def node_of(film, world, day, tick, mid):
    rp = film.rp[world]
    m = (rp["tick"] == day * 48 + tick) & (rp["id"] == mid)
    return int(rp["node"][m][0]) if m.any() else None


def find_tick(film, world, day, mid, want):
    """first tick of `day` where mouse `mid` is at a node of kind want ('floor'|'box')"""
    rp = film.rp[world]
    for t in list(range(24, 48)) + list(range(0, 24)):
        m = (rp["tick"] == day * 48 + t) & (rp["id"] == mid)
        if m.any():
            nd = int(rp["node"][m][0])
            if (want == "floor" and nd < U.BOX0) or (want == "box" and U.BOX0 <= nd < U.HOP0):
                if want == "box" and mid in (IVY, MABEL):
                    nd = open_column(nd)
                return t, nd
    return None, None


def open_column(nd):
    """same cell and level, but a column next to the trough gap (t=1 or 2) so the camera can see in and
    the climb can be filmed from the gap. Only used for the named heroes' nests."""
    b = nd - U.BOX0
    c, rem = divmod(b, 16)
    t, lv = divmod(rem, 4)
    if t not in (1, 2) or (c % 4 == 3 and t == 2):
        t = 1
    return U.BOX0 + c * 16 + t * 4 + lv


def us(tp, u):
    """u or -u: the along-wall direction that keeps a camera beside tunnel tp inside the pen."""
    q = Vector((tp.x % OFF["B"].x if tp.x > U.SIDE + 0.2 else tp.x, tp.y, 0)) + u * 0.40
    return u if (0.05 < q.x < U.SIDE - 0.05 and 0.05 < q.y < U.SIDE - 0.05) else -u


def rest(nd, mode, pen="A"):
    """hero resting spot + yaw inside box nd (lengthwise, clear of the side walls)."""
    slot = {"alone_in": (0.0, 0.018, 0, -1)}.get(mode) or F.HERO_REST[mode]
    return F.slot_pose(nd, slot, OFF[pen])


def settle(h, f, p, yaw, pose="lying"):
    """short shuffle from where the hero stands to its resting slot."""
    cur = h.at(f)
    if cur is None or (cur - p).length < 0.01:
        h.put(f + 1, p, yaw, pose)
        return f + 1
    return F.walk(h, f, [cur, p], speed=0.05, end_pose=pose)


def route(g, a, b, exact_end=False):
    """A* floor path that never fails: falls back to a straight segment; can end exactly at b (tunnel mouth)."""
    p = g.astar(a, b)
    if not p or len(p) < 2:
        p = [Vector(a), Vector(b)]
    p = [Vector((q.x, q.y, 0)) for q in p]
    if exact_end and (p[-1] - b).length > 1e-4:
        p.append(Vector((b.x, b.y, 0)))
    if (p[-1] - p[-2]).length < 1e-4:
        p = p[:-1] if len(p) > 2 else [p[0], p[0] + Vector((0.01, 0, 0))]
    return p


def nf(g, p, maxr=0.4):
    q = g.nearest_free(p, maxr)
    return Vector((p.x, p.y, 0)) if q is None else q


def floor_grid_for(film, pts, pen="A"):
    g = F.FloorGrid(OFF[pen])
    g.add_crowd(pts)
    return g


# ----------------------------------------------------------------- scene 1-2
def s01(film, T):
    f = T
    wide(film, f(0.0), f(4.6) - 1, "P", 560, 30, az=(-62, -55), el=(50, 47), dist=(4.3, 3.7))
    # mouse-eye dolly through the crowd
    pts, where = film.state("P", 560, 30, "A", 7)
    c = pc("A")
    p0, p1 = c + Vector((-0.75, -0.55, 0.05)), c + Vector((-0.45, -0.60, 0.05))
    l0, l1 = c + Vector((0.2, 0.3, 0.05)), c + Vector((0.4, 0.2, 0.05))
    film.commit(pts, f(4.6), f(7.8) - 1, cams=[(p0, l0), (p1, l1)])
    film.light(f(4.6), "night")
    film.cam(f(4.6), f(7.8) - 1, p0, p1, l0, l1, lens=32, fstop=3.5)
    wide(film, f(7.8), f(9.8) - 1, "P", 1799, 30, az=(-62, -60), el=(50, 49), dist=(4.3, 4.2), light="empty")
    # slow push to the empty towers
    pts, _ = film.state("P", 1799, 30, "A", 3)
    film.commit(pts, f(9.8), f(13.3) - 1)
    film.light(f(9.8), "empty")
    look = Vector((U.SIDE * 0.5, U.SIDE - 0.2, 0.45))
    film.cam(f(9.8), f(13.3) - 1, Vector((U.SIDE * 0.5, 1.0, 0.25)), Vector((U.SIDE * 0.5, 1.4, 0.3)), look, look,
             lens=35, fstop=4)
    wide(film, f(13.3), f(19.5) - 1, "P", 560, 30, az=(-120, -95), el=(55, 52), dist=(4.6, 4.2), lens=26)


def s02(film, T):
    f = T
    wide(film, f(19.5), f(24.0) - 1, "P", 0, 30, az=(-140, -125), el=(28, 30), dist=(5.2, 4.8), lens=30, light="day",
         seed=900)
    # crane up a tower (founders hidden: day 0 at night they are few; use an empty-looking box column)
    pts, _ = film.state("P", 0, 30, "A", 11)
    tp = U.tunnel_pos(1, 1)
    o, u, n = U.cell_frame(1)
    film.commit(pts, f(24.0), f(27.5) - 1)
    film.light(f(24.0), "day", subj=tp + Vector((0, 0, 0.4)))
    film.cam(f(24.0), f(27.5) - 1, tp + n * 0.75 + us(tp, u) * 0.3 + Vector((0, 0, 0.08)), tp + n * 0.75 + us(tp, u) * 0.3 + Vector((0, 0, 0.75)),
             tp + n * 0.18 + Vector((0, 0, 0.25)), tp + n * 0.18 + Vector((0, 0, 0.75)), lens=30, fstop=5.6)
    # trough + water close
    h = U.hopper_pos(1)
    film.commit(film.state("P", 0, 30, "A", 12)[0], f(27.5), f(31.0) - 1)
    film.light(f(27.5), "day", subj=h)
    film.cam(f(27.5), f(31.0) - 1, h + n * 0.34 - u * 0.16 + Vector((0, 0, 0.20)), h + n * 0.28 - u * 0.06 + Vector((0, 0, 0.17)),
             h + n * 0.03 + Vector((0, 0, 0.13)), h + n * 0.03 + Vector((0, 0, 0.13)), lens=50, fstop=3.2)
    wide(film, f(31.0), f(33.0) - 1, "P", 0, 30, az=(-90, -88), el=(78, 76), dist=(3.4, 3.2), lens=30, light="day", seed=901)
    # dolly across the empty floor at mouse height
    c = pc("A")
    film.commit(film.state("P", 0, 30, "A", 13)[0], f(33.0), f(36.6) - 1)
    film.light(f(33.0), "day")
    film.cam(f(33.0), f(36.6) - 1, c + Vector((-1.0, -0.9, 0.06)), c + Vector((-0.6, -0.95, 0.07)),
             c + Vector((0.6, 0.8, 0.15)), c + Vector((0.8, 0.6, 0.15)), lens=24, fstop=8)
    # eats... : busy trough (day 200) and a nursing box (day 250)
    t, nd = None, None
    pts, where = film.state("P", 200, 30, "A", 14)
    h = U.hopper_pos(5)
    o, u, n = U.cell_frame(5)
    film.commit(pts, f(36.6), f(40.5) - 1, cams=[(h + n * 0.42 + Vector((0, 0, 0.07)), h)])
    film.light(f(36.6), "day", subj=h)
    film.cam(f(36.6), f(40.5) - 1, h + n * 0.45 + u * 0.12 + Vector((0, 0, 0.07)), h + n * 0.38 + u * 0.05 + Vector((0, 0, 0.06)),
             h + n * 0.08, h + n * 0.08, lens=40, fstop=2.8)
    pup_box = busiest_box(film, "P", 250, 10, pups=True)
    box_view(film, f(40.5), f(44.4) - 1, "P", 250, 10, pup_box, light="day", lens=60)
    wide(film, f(44.4), f(47.9) - 1, "P", 315, 30, az=(-90, -60), el=(80, 74), dist=(3.6, 3.5), lens=28, light="night")
    # pull up to the multiverse
    c = pc("A")
    film.commit(film.state("P", 315, 30, "A", 15)[0], f(47.9), f(53.6) - 1)
    film.light(f(47.9), "mv")
    film.mv_show("all_full", f(47.9), f(53.6) - 1)
    film.cam(f(47.9), f(53.6) - 1, c + Vector((0.2, -1.2, 3.0)), c + Vector((6.0, -14.0, 26.0)),
             c, c + Vector((6.0, 18.0, 0)), lens=30)


def busiest_box(film, world, day, tick, pups=False):
    rp = film.rp[world]
    m = rp["tick"] == day * 48 + tick
    nodes, roles = rp["node"][m], rp["role"][m]
    from collections import Counter
    cnt = Counter(int(n) for n, r in zip(nodes, roles) if U.BOX0 <= n < U.HOP0 and ((r == U.R_PUP) if pups else True)
                  and ((n - U.BOX0) % 16) // 4 in (1, 2) and not ((n - U.BOX0) // 16 % 4 == 3 and ((n - U.BOX0) % 16) // 4 == 2))
    # prefer boxes on the north/west walls (cells 8..15) and low levels, facing the default cameras
    best = sorted(cnt.items(), key=lambda kv: (-min(kv[1], 6), (kv[0] - U.BOX0) % 4))
    return best[0][0] if best else U.BOX0 + 8 * 16


# ----------------------------------------------------------------- scene 3
def s03(film, T):
    f = T
    founders = [film.hero(f"founder_{k}", scale=1.0) for k in range(8)]
    pts, where = film.state("P", 0, 30, "A", 21, exclude=range(8))
    g = floor_grid_for(film, pts)
    rnd = random.Random(5)
    c = pc("A")
    # starting ring near the centre, walking outwards to explore (slow)
    plans = []
    for k, h in enumerate(founders):
        a = 2 * PI * k / 8
        start = c + Vector((math.cos(a) * 0.18, math.sin(a) * 0.18, 0))
        goal = c + Vector((math.cos(a + 0.3) * 0.85, math.sin(a + 0.3) * 0.85, 0))
        path = route(g, start, goal)
        plans.append(path)
    f0, f1 = f(53.6), f(65.7) - 1
    for k, (h, path) in enumerate(zip(founders, plans)):
        st = f0 + k * 6
        h.put(f0, path[0], math.atan2((path[1] - path[0]).y, (path[1] - path[0]).x), "sniff")
        hold(h, f0, st, path[0], 0, "sniff")
        end = F.walk(h, st, path, speed=0.07, end_pose="sniff")
        if end < f1:
            h.put(f1, path[-1], math.atan2((path[-1] - path[-2]).y, (path[-1] - path[-2]).x), "sniff")
        h.hide(f1 + 1)
    film.commit(pts, f0, f1, heroes=founders)
    # shot A: low wide, warm shaft (like still B)
    film.light(f0, "day", subj=c, key_from=Vector((-1.4, -1.1, 2.0)))
    film.cam(f0, f(59.7) - 1, c + Vector((-0.95, -0.85, 0.05)), c + Vector((-0.85, -0.8, 0.055)),
             c + Vector((0.1, 0.1, 0.06)), c + Vector((0.15, 0.12, 0.06)), lens=35, fstop=2.8, focus=founders[5].rig)
    # shot B (no VO): follow founder 2
    h = founders[2]
    pmid = h.at(f(62.0))
    film.cam(f(59.7), f(62.7) - 1, pmid + Vector((0.35, -0.30, 0.06)), pmid + Vector((0.30, -0.25, 0.07)),
             h.at(f(59.7)) + Vector((0, 0, 0.03)), h.at(f(62.7)) + Vector((0, 0, 0.03)), lens=50, fstop=2.2, focus=h.rig)
    h = founders[6]
    film.cam(f(62.7), f1, h.at(f(63.5)) + Vector((-0.30, 0.32, 0.05)), h.at(f(64.5)) + Vector((-0.26, 0.30, 0.06)),
             h.at(f(62.7)) + Vector((0, 0, 0.03)), h.at(f1) + Vector((0, 0, 0.03)), lens=55, fstop=2.2, focus=h.rig)
    # squabble: two males (founders 0 and 1) meet and bump
    f0 = f(65.7)
    pts, where = film.state("P", 1, 30, "A", 22, exclude=(0, 1))
    g = floor_grid_for(film, pts)
    a, b = film.hero("founder_0"), film.hero("founder_1")
    pa = nf(g, c + Vector((-0.30, 0.25, 0)))
    pb = nf(g, c + Vector((-0.05, 0.28, 0)))
    yaw_ab = math.atan2((pb - pa).y, (pb - pa).x)
    hold(a, f0, f0 + 10, pa, yaw_ab, "alert")
    hold(b, f0, f0 + 20, pb, yaw_ab + PI, "alert")
    end, fe = F.knock(b, a, f0 + 22, pb, yaw_ab + PI, pa)
    hold(b, fe, f(69.3) - 1, end, yaw_ab + PI, "hunched")
    a.put(f(69.3) - 1, a.at(fe), yaw_ab, "alert")
    a.hide(f(69.3))
    b.hide(f(69.3))
    mid = (pa + pb) * 0.5
    film.commit(pts, f0, f(69.3) - 1, heroes=[a, b], cams=[(mid + Vector((0.05, -0.55, 0.06)), mid)])
    film.light(f0, "day", subj=mid)
    film.cam(f0, f(69.3) - 1, mid + Vector((0.08, -0.55, 0.06)), mid + Vector((0.05, -0.48, 0.06)),
             mid + Vector((0, 0, 0.04)), mid + Vector((0, 0, 0.04)), lens=50, fstop=2.8, focus=b.rig)
    # babies (first litters ~day 104)
    nb = busiest_box(film, "P", 200, 10, pups=True)
    box_view(film, f(69.3), f(76.0) - 1, "P", 200, 10, nb, light="day", lens=70, push=0.85)
    # landlord claims a wall (day 200)
    land_shot(film, f(76.0), f(84.8) - 1, "P", 200)
    # Mabel with her litter (litter born day 281 -> pups on day 290)
    t, nd = find_tick(film, "P", 290, MABEL, "box")
    mabel = film.hero("Mabel", tag="teal")
    ctr, u, n, c_, t_, lv = F.box_frame(nd)
    p, yw = rest(nd, "mother")
    hold(mabel, f(84.8), f(92.6) - 1, p, yw, "lying")
    mabel.hide(f(92.6))
    box_view(film, f(84.8), f(92.6) - 1, "P", 290, t, nd, light="day", lens=70, push=0.82, exclude=(MABEL,),
             heroes=[mabel], hero_obj=mabel.rig)
    # Ivy as a pup (born day 234; day 250)
    t, nd = find_tick(film, "P", 250, IVY, "box")
    ivy = film.hero("Ivy", tag="amber")
    ivy_pup = film.hero("IvyPup", tag="amber", scale=0.42)
    p, yw = rest(nd, "pup")
    hold(ivy_pup, f(92.6), f(96.7) - 1, p, yw, "lying")
    ivy_pup.hide(f(96.7))
    box_view(film, f(92.6), f(96.7) - 1, "P", 250, t, nd, light="day", lens=85, push=0.8, exclude=(IVY,),
             heroes=[ivy_pup], hero_obj=ivy_pup.rig, dist=0.45)
    # juveniles chase (no VO), day 276
    juv_play(film, f(96.7), f(102.9) - 1)
    wide(film, f(102.9), f(107.5) - 1, "P", 315, 30, az=(-75, -65), el=(60, 57), dist=(4.0, 3.6), lens=28)
    wide(film, f(107.5), f(112.1) - 1, "P", 315, 30, az=(170, 160), el=(35, 33), dist=(4.6, 4.3), lens=32)


def hold(h, f0, f1, p, yaw, pose):
    F.hold(h, f0, max(f0 + 1, f1), p, yaw, pose)


def land_shot(film, f0, f1, world, day):
    """a territorial male on patrol at his wall chases an intruder off."""
    rp = film.rp[world]
    m = (rp["tick"] == day * 48 + 30) & (rp["role"] == U.R_OWNER)
    owner = int(rp["id"][m][0])
    lord = film.hero("landlord")
    intr = film.hero("intruder")
    pts, where = film.state(world, day, 30, "A", 31, exclude=(owner,))
    g = floor_grid_for(film, pts)
    # owner's cell: nearest wall cell to his position
    nd = node_of(film, world, day, 30, owner)
    c = U.node_cell[nd] if hasattr(U, "node_cell") else None
    cell = 9
    o, u, n = U.cell_frame(cell)
    home = nf(g, o + u * 0.32 + n * 0.22)
    intr_start = nf(g, home + n * 0.55 + u * 0.25)
    intr_goal = nf(g, home + n * 0.12 + u * 0.10)
    flee = nf(g, home + n * 0.80 + u * 0.45)
    yaw_out = math.atan2(n.y, n.x)
    hold(lord, f0, f0 + 36, home, yaw_out, "alert")
    path_i = route(g, intr_start, intr_goal)
    fe = F.walk(intr, f0, path_i, speed=0.06, end_pose="sniff")
    hold(intr, fe, fe + 8, path_i[-1], math.atan2(-n.y, -n.x), "sniff")
    # owner charges, intruder flees
    lunge = home.lerp(intr_goal, 0.55)
    F.walk(lord, f0 + 37, [home, lunge], speed=0.16, end_pose="alert")
    path_f = route(g, intr_goal, flee)
    F.walk(intr, max(fe + 9, f0 + 44), path_f, speed=0.18, end_pose="normal")
    lord.put(f1, lunge, math.atan2((lunge - home).y, (lunge - home).x), "alert")
    intr.put(f1, path_f[-1], 0, "normal")
    lord.hide(f1 + 1)
    intr.hide(f1 + 1)
    look = home.lerp(intr_goal, 0.5) + Vector((0, 0, 0.04))
    cam0 = look + n * 0.62 - u * 0.32 + Vector((0, 0, 0.07))
    film.commit(pts, f0, f1, heroes=[lord, intr], cams=[(cam0, look)])
    film.light(f0, "day", subj=look)
    film.cam(f0, f0 + (f1 - f0) // 2, cam0, cam0 + (look - cam0) * 0.12, look, look, lens=40, fstop=3.2, focus=lord.rig)
    # hero low-angle of the landlord for "Landlords, basically."
    fm = f0 + (f1 - f0) // 2 + 1
    lp = lord.at(fm)
    cl = lp + n * 0.40 - u * 0.30 + Vector((0, 0, 0.025))     # low hero angle, from the side he is not charging
    film.cam(fm, f1, cl, cl + (lp - cl) * 0.08, lp + Vector((0, 0, 0.05)), lp + Vector((0, 0, 0.05)), lens=50, fstop=2.4,
             focus=lord.rig)


def juv_play(film, f0, f1):
    pts, where = film.state("P", 276, 30, "A", 41)
    g = floor_grid_for(film, pts)
    c = pc("A") + Vector((0.25, -0.35, 0))
    juvs = [film.hero(f"juv_{k}", scale=0.78) for k in range(3)]
    loops = []
    ok_center = nf(g, c)
    for k, h in enumerate(juvs):
        pts_loop = []
        for i in range(9):
            a = 2 * PI * i / 8 + k * 0.6
            q = nf(g, ok_center + Vector((math.cos(a) * 0.20, math.sin(a) * 0.14, 0)), 0.2)
            pts_loop.append(q)
        loops.append([q for q in pts_loop if q is not None])
    for k, (h, loop) in enumerate(zip(juvs, loops)):
        st = f0 + k * 5
        hold(h, f0, st, loop[0], 0, "normal")
        F.walk(h, st, loop + loop[1:4], speed=0.14, end_pose="normal")
        h.put(f1, h.at(f1), 0, "sniff")
        h.hide(f1 + 1)
    # keep juveniles apart: stagger is k*5 frames on the same loop radius offset by angle
    film.commit(pts, f0, f1, heroes=juvs)
    film.light(f0, "day", subj=ok_center)
    mid = f0 + (f1 - f0) // 2
    film.cam(f0, mid, ok_center + Vector((-0.55, -0.35, 0.05)), ok_center + Vector((-0.48, -0.36, 0.05)),
             ok_center, ok_center, lens=40, fstop=2.8, focus=juvs[0].rig)
    film.cam(mid + 1, f1, ok_center + Vector((0.45, 0.42, 0.10)), ok_center + Vector((0.40, 0.44, 0.09)),
             ok_center, ok_center, lens=45, fstop=2.8, focus=juvs[1].rig)


# ----------------------------------------------------------------- scene 4
def s04(film, T):
    f = T
    wide(film, f(112.1), f(115.0) - 1, "P", 450, 30, az=(-40, -30), el=(55, 52), dist=(4.0, 3.7))
    h = U.hopper_pos(10)
    o, u, n = U.cell_frame(10)
    pts, _ = film.state("P", 560, 30, "A", 51)
    film.commit(pts, f(115.0), f(116.4) - 1, cams=[(h + n * 0.40 + Vector((0, 0, 0.05)), h)])
    film.light(f(115.0), "night", subj=h)
    film.cam(f(115.0), f(116.4) - 1, h + n * 0.42 + u * 0.1 + Vector((0, 0, 0.05)), h + n * 0.40 + u * 0.08 + Vector((0, 0, 0.05)),
             h + n * 0.08, h + n * 0.08, lens=45, fstop=2.8)
    w = U.water_pos(10)
    pts, _ = film.state("P", 560, 30, "A", 52)
    film.commit(pts, f(116.4), f(117.9) - 1, cams=[(w + n * 0.35, w)])
    film.light(f(116.4), "night", subj=w)
    film.cam(f(116.4), f(117.9) - 1, w + n * 0.55 - u * 0.20 + Vector((0, 0, 0.05)), w + n * 0.50 - u * 0.16 + Vector((0, 0, 0.05)),
             w + n * 0.08 + Vector((0, 0, -0.12)), w + n * 0.08 + Vector((0, 0, -0.12)), lens=40, fstop=3.5)
    c = pc("A")
    floor_view(film, f(117.9), f(121.2) - 1, "P", 560, 30, c + Vector((0.1, -0.2, 0)), rel0=(-0.6, -0.5, 0.05),
               rel1=(-0.45, -0.55, 0.05), lens=35, fstop=2.4)
    wide(film, f(121.2), f(126.2) - 1, "P", 560, 30, az=(200, 190), el=(30, 30), dist=(3.8, 3.5), lens=35)
    floor_view(film, f(126.2), f(131.8) - 1, "P", 560, 30, c, rel0=(-0.7, 0.1, 0.04), rel1=(-0.7, -0.2, 0.04),
               lens=30, fstop=4)
    lucky_shots(film, f(131.8), f(139.8) - 1)
    duke_shots(film, f(139.8), f(158.7) - 1, T)
    pushed_out(film, f(158.7), f(163.7) - 1)
    chaos_shots(film, f(163.7), f(177.9) - 1)
    preen_shots(film, f(177.9), f(193.5) - 1)
    ivy_climb(film, f(193.5), f(211.0) - 1)
    mabel_quits(film, f(211.0), f(218.9) - 1)


def lucky_shots(film, f0, f1):
    day = 545
    t, nd = find_tick(film, "P", day, LUCKY, "floor")
    lucky = film.hero("Lucky", tag="red")
    att1, att2 = film.hero("bully_1"), film.hero("bully_2")
    pts, where = film.state("P", day, t or 30, "A", 61, exclude=(LUCKY,))
    g = floor_grid_for(film, pts)
    ax, ay, _ = U.floor_anchor(nd if nd is not None else 70)
    p = nf(g, Vector((ax, ay, 0)))
    mid = f0 + int((f1 - f0) * 0.47)
    hold(lucky, f0, mid, p, 0.6, "hunched")
    # two knocks
    a1 = nf(g, p + Vector((-0.20, -0.12, 0)))
    end, fe = F.knock(lucky, att1, mid + 4, p, 0.6, a1)
    a2 = nf(g, end + Vector((0.22, 0.10, 0)))
    hold(att2, f0, fe + 4, a2, PI + 0.4, "alert")
    end2, fe2 = F.knock(lucky, att2, fe + 6, end, 0.6, a2)
    hold(lucky, fe2, f1, end2, 0.6, "hunched")
    hold(att1, fe, f1, att1.at(fe), 0.6, "alert")
    att1.put(f0, a1, 0.6, "alert")
    hold(att2, fe2, f1, att2.at(fe2), PI + 0.4, "alert")
    for h in (lucky, att1, att2):
        h.hide(f1 + 1)
    look = p + Vector((0.05, 0.03, 0.03))
    cam0 = p + Vector((0.10, -0.48, 0.07))
    film.commit(pts, f0, f1, heroes=[lucky, att1, att2], cams=[(cam0, look)])
    film.light(f0, "night", subj=p)
    film.cam(f0, mid, cam0, cam0 + Vector((0, 0.06, 0)), look, look, lens=50, fstop=2.8, focus=lucky.rig)
    film.cam(mid + 1, f1, p + Vector((-0.50, -0.30, 0.06)), p + Vector((-0.45, -0.28, 0.06)), look, look, lens=40,
             fstop=3.2, focus=lucky.rig)


def duke_shots(film, f0, f1, T):
    f = T
    day = 560
    t, nd = find_tick(film, "P", day, DUKE, "floor")
    duke = film.hero("Duke", tag="violet")
    intr = film.hero("intruder_2")
    sneak = film.hero("intruder_3")
    pts, where = film.state("P", day, t, "A", 71, exclude=(DUKE,))
    g = floor_grid_for(film, pts)
    ax, ay, _ = U.floor_anchor(nd)
    p = nf(g, Vector((ax, ay, 0)))
    # wall cell nearest Duke
    cell = min(range(16), key=lambda cc: ((U.cell_frame(cc)[0] + U.cell_frame(cc)[1] * 0.32) - p).length)
    o, u, n = U.cell_frame(cell)
    out = math.atan2(n.y, n.x)
    fA, fB, fC, fD = f(139.8), f(145.3), f(148.6), f(151.4)
    # A: Duke stands guard, slow push (still C look)
    hold(duke, fA, fB, p, out, "alert")
    # B: chases an intruder away
    i0 = nf(g, p + n * 0.45 + u * 0.12)
    i1 = nf(g, p + n * 0.16 + u * 0.05)
    fe = F.walk(intr, fB, route(g, i0, i1), speed=0.07, end_pose="sniff")
    lunge = p.lerp(i1, 0.5)
    F.walk(duke, fe + 2, [p, lunge], speed=0.16, end_pose="alert")
    fl = F.walk(intr, fe + 6, route(g, i1, nf(g, i1 + n * 0.6 + u * 0.3)), speed=0.18, end_pose="normal")
    duke.put(fC - 1, lunge, out, "alert")
    # C: meanwhile another one climbs into a nursery box behind him
    box_node = U.BOX0 + cell * 16 + 2 * 4 + 1           # tunnel 2, level 1
    s0 = nf(g, U.tunnel_pos(cell, 2) + n * 0.20)
    fs = F.walk(sneak, fC, route(g, s0, U.tunnel_pos(cell, 2) + n * 0.075, exact_end=True), speed=0.10, end_pose="walk1")
    fs = F.climb(sneak, fs, cell, 2, -1, 1, speed=0.07)
    F.enter_box(sneak, fs, cell, 2, 1, depth=0.10, end_pose="sniff")
    hold(duke, fC, fD + 30, lunge, out, "alert")
    for h in (intr,):
        h.put(fC - 1, h.at(fC - 1), 0, "normal")
        h.hide(fC)
    # D: inside the nursery: mother hunched, pups; then she leaves (abandon)
    film.commit(pts, fA, fD - 1, heroes=[duke, intr, sneak],
                cams=[(p + n * 0.55, p)])
    film.light(fA, "night", subj=p, key_from=n * 0.6 - u * 0.5 + Vector((0, 0, 0.9)))
    cA = p + n * 0.45 + u * 0.16 + Vector((0, 0, 0.10))
    film.cam(fA, fB - 1, cA, cA + (p - cA) * 0.15, p + Vector((0, 0, 0.05)), p + Vector((0, 0, 0.05)), lens=50, fstop=2.8,
             focus=duke.rig)
    cB = p + n * 0.70 - u * 0.30 + Vector((0, 0, 0.12))
    film.cam(fB, fC - 1, cB, cB + u * 0.08, p + n * 0.25, p + n * 0.3, lens=35, fstop=4, focus=duke.rig)
    tp = U.tunnel_pos(cell, 2)
    cC = tp + n * 0.60 + us(tp, u) * 0.25 + Vector((0, 0, 0.15))
    film.cam(fC, fD - 1, cC, cC + Vector((0, 0, 0.06)), tp + n * 0.18 + Vector((0, 0, 0.12)), tp + n * 0.18 + Vector((0, 0, 0.30)), lens=40,
             fstop=4, focus=sneak.rig)
    sneak.hide(fD)
    duke.hide(fD)
    # D: nursery box (tunnel 2 level 1 of Duke's cell, day 560): mother stressed, then leaves
    mother = film.hero("mother_1")
    ctr, u2, n2, *_ = F.box_frame(box_node)
    pm, yaw_m = rest(box_node, "hunched")
    fE = f(154.1)
    hold(mother, fD, fE, pm, yaw_m, "hunched")
    # she walks to the tunnel, climbs down, walks away (pups stay)
    fe = F.exit_box(mother, fE, cell, 2, 1, pm)
    fe = F.climb(mother, fe, cell, 2, 1, -1, speed=0.07)
    away = nf(g, U.tunnel_pos(cell, 2) + n * 0.45 - u * 0.25)
    fe = F.walk(mother, fe, route(g, U.tunnel_pos(cell, 2) + n * 0.075, away), speed=0.09, end_pose="normal")
    mother.put(f1, away, 0, "normal")
    mother.hide(f1 + 1)
    pups_box_crowd(film, fD, f1, box_node, n_pups=5)
    film.commit(film.state("P", day, t, "A", 72, exclude=(DUKE,))[0], fD, f1, heroes=[mother])
    film.light(fD, "night", subj=ctr)
    look = ctr + n2 * 0.02 + Vector((0, 0, -0.02))
    cD = look + n2 * 0.5 + u2 * 0.12 + Vector((0, 0, 0.05))
    film.cam(fD, fE - 1, cD, cD + (look - cD) * 0.12, look, look, lens=65, fstop=2.8, focus=mother.rig)
    tp = U.tunnel_pos(cell, 2)
    cE = tp + n * 0.75 + us(tp, u) * 0.35 + Vector((0, 0, 0.20))
    film.cam(fE, f1, cE, cE + Vector((0, 0, -0.10)), tp + n * 0.18 + Vector((0, 0, 0.20)), tp + n * 0.18 + Vector((0, 0, 0.03)) + n * 0.2,
             lens=35, fstop=4, focus=mother.rig)


def pups_box_crowd(film, f0, f1, node, n_pups=5, adults=0, pen="A"):
    pts = []
    rnd = random.Random(node)
    for k in range(min(n_pups, len(F.PUP_SLOTS))):
        p, yw = F.slot_pose(node, F.PUP_SLOTS[k], OFF[pen])
        pts.append(dict(p=p, yaw=yw + rnd.uniform(-0.1, 0.1), pose="pup", scl=1.0, id=-1, box=node))
    ob = F.make_crowd_object(f"pups_{f0:05d}", pts, film.ng, film.c_crowd)
    F.key_visibility(ob, [(f0, f1)], film.total)


def pushed_out(film, f0, f1):
    """no VO: pups pushed out on the floor below a tunnel; mother walks off."""
    pts, where = film.state("P", 560, 30, "A", 81)
    g = floor_grid_for(film, pts)
    cell = 12
    o, u, n = U.cell_frame(cell)
    tp = U.tunnel_pos(cell, 1)
    base = nf(g, tp + n * 0.16)
    pups = [film.hero(f"pup_out_{k}", scale=0.5) for k in range(3)]
    for k, h in enumerate(pups):
        q = base + u * (k - 1) * 0.08 + n * (0.02 * k)      # fixed spacing: never snapped onto each other
        hold(h, f0, f1, q, math.atan2(n.y, n.x) + (k - 1) * 0.5, "hunched" if k != 1 else "sniff")
        h.hide(f1 + 1)
    mom = film.hero("mother_2")
    m0 = nf(g, base + n * 0.06 - u * 0.12)
    F.walk(mom, f0 + 10, route(g, m0, nf(g, base + n * 0.6 - u * 0.4)), speed=0.08, end_pose="normal")
    mom.put(f0, m0, math.atan2(n.y, n.x), "normal")
    mom.put(f1, mom.at(f1), 0, "normal")
    mom.hide(f1 + 1)
    look = base + Vector((0, 0, 0.02))
    cam0 = base + n * 0.42 + u * 0.22 + Vector((0, 0, 0.05))
    film.commit(pts, f0, f1, heroes=pups + [mom], cams=[(cam0, look)])
    film.light(f0, "night", subj=base)
    mid = f0 + (f1 - f0) // 2
    film.cam(f0, mid, cam0, cam0 + (look - cam0) * 0.1, look, look, lens=50, fstop=2.4, focus=pups[1].rig)
    c2 = base + n * 0.30 - u * 0.25 + Vector((0, 0, 0.03))
    film.cam(mid + 1, f1, c2, c2 + u * 0.03, look, look, lens=60, fstop=2.2, focus=pups[1].rig)


def chaos_shots(film, f0, f1):
    """a juvenile watches adults fight, flee and hide (day 560)."""
    pts, where = film.state("P", 560, 30, "A", 91)
    g = floor_grid_for(film, pts)
    c = pc("A") + Vector((-0.35, 0.30, 0))
    kid = film.hero("kid", scale=0.75)
    pk = nf(g, c)
    a, b = film.hero("fighter_1"), film.hero("fighter_2")
    pa = nf(g, pk + Vector((0.28, 0.14, 0)))
    pb = nf(g, pa + Vector((0.16, 0.02, 0)))
    yaw_k = math.atan2((pa - pk).y, (pa - pk).x)
    hold(kid, f0, f1, pk, yaw_k, "normal")
    mid = f0 + int((f1 - f0) * 0.6)
    hold(a, f0, f0 + 30, pa, math.atan2((pb - pa).y, (pb - pa).x), "alert")
    hold(b, f0, f0 + 40, pb, math.atan2((pa - pb).y, (pa - pb).x), "alert")
    end, fe = F.knock(b, a, f0 + 42, pb, math.atan2((pa - pb).y, (pa - pb).x), pa)
    flee = nf(g, end + Vector((0.5, -0.1, 0)))
    F.walk(b, fe + 2, route(g, end, flee), speed=0.18, end_pose="hunched")
    hold(a, fe, f1, a.at(fe), 0, "alert")
    b.put(f1, flee, 0, "hunched")
    # kid flinches (hunches) after the fight
    kid.put(f0 + 50, pk, yaw_k, "hunched")
    kid.put(f1, pk, yaw_k + 0.3, "hunched")
    for h in (kid, a, b):
        h.hide(f1 + 1)
    look = pk + Vector((0, 0, 0.03))
    cam0 = pk + Vector((-0.25, -0.22, 0.04))
    film.commit(pts, f0, f1, heroes=[kid, a, b], cams=[(cam0, look), (cam0, pa)])
    film.light(f0, "night", subj=pk)
    film.cam(f0, mid, cam0, cam0 + Vector((0.02, 0.03, 0)), look, look, lens=45, fstop=2.0, focus=kid.rig)
    film.cam(mid + 1, f1, pk + Vector((-0.45, 0.20, 0.07)), pk + Vector((-0.42, 0.24, 0.07)), pa, pa, lens=40, fstop=4,
             focus=kid.rig)


def preen_shots(film, f0, f1):
    day = 700
    t, nd = find_tick(film, "P", day, PREEN, "box")
    preen = film.hero("Preen")
    ctr, u, n, *_ = F.box_frame(nd)
    p, yaw = rest(nd, "groom")
    yaw += PI                                # (groom_loop below adds PI back: facing the opening)
    # wide of grooming boxes, then Preen grooming, eating at trough, sleeping, grooming again
    seg = [f0, f0 + int((f1 - f0) * 0.30), f0 + int((f1 - f0) * 0.55), f0 + int((f1 - f0) * 0.72), f1]
    F.groom_loop(preen, seg[0], seg[2], p, yaw + PI)
    hold(preen, seg[2], seg[3], p, yaw + PI, "lying")
    F.groom_loop(preen, seg[3], seg[4], p, yaw + PI)
    preen.hide(f1 + 1)
    # shot 1: wide on the beautiful ones' boxes
    box_view(film, seg[0], seg[1] - 1, "P", day, t, nd, dist=1.0, side=0.35, height=0.12, lens=35, fstop=5.6,
             exclude=(PREEN,), heroes=[preen])
    box_view(film, seg[1], seg[2] - 1, "P", day, t, nd, dist=0.42, side=0.10, height=0.04, lens=70, fstop=2.8,
             exclude=(PREEN,), heroes=[preen], hero_obj=preen.rig)
    box_view(film, seg[2], seg[3] - 1, "P", day, t, nd, dist=0.36, side=-0.12, height=0.05, lens=70, fstop=2.8,
             exclude=(PREEN,), heroes=[preen], hero_obj=preen.rig)
    box_view(film, seg[3], seg[4], "P", day, t, nd, dist=0.32, side=0.05, height=0.02, lens=85, fstop=2.4,
             exclude=(PREEN,), heroes=[preen], hero_obj=preen.rig, push=0.92)


def ivy_climb(film, f0, f1):
    """'And Ivy?' -> she gives up and climbs to her top box, curls up (day 329)."""
    day = 329
    tb, nd_box = find_tick(film, "P", day, IVY, "box")
    ivy = film.hero("Ivy", tag="amber")
    ctr, u, n, cell, tun, lv = F.box_frame(nd_box)
    pts, where = film.state("P", day, 30, "A", 101, exclude=(IVY,))
    g = floor_grid_for(film, pts)
    tp = U.tunnel_pos(cell, tun)
    gap = u if tun == 1 else -u                       # side of the trough gap next to this column
    start = nf(g, tp + n * 0.24 + gap * 0.06)
    T = F.f_of
    fA, fB, fC, fD = f0, T(197.6), T(203.5), T(207.5)
    # A: hunched near the tower, then walks to the tunnel mouth
    hold(ivy, fA, fA + 30, start, math.atan2(-n.y, -n.x), "hunched")
    fe = F.walk(ivy, fA + 31, route(g, start, tp + n * 0.075, exact_end=True), speed=0.09, end_pose="walk1")
    # B: climb, timed to reach her level just before the cut to the box
    z1 = 0.20 + 0.203 * lv - 0.05 + 0.002
    speed = max(0.06, min(0.16, z1 / max(1, (fC - 8 - fe)) * F.FPS))
    fe = F.climb(ivy, fe, cell, tun, -1, lv, speed=speed)
    fe = F.enter_box(ivy, fe, cell, tun, lv, depth=0.10, end_pose="walk1", speed=0.05)
    pr, yr = rest(nd_box, "alone")
    fe = settle(ivy, fe, pr, yr, pose="hunched")
    hold(ivy, fe, fe + 30, pr, yr, "hunched")
    hold(ivy, fe + 31, f1, pr, yr, "lying")            # curls up
    ivy.hide(f1 + 1)
    film.commit(pts, f0, f1, heroes=[ivy])
    film.light(f0, "night", subj=tp + n * 0.2 + Vector((0, 0, 0.3)))
    cam0 = start + n * 0.40 - gap * 0.18 + Vector((0, 0, 0.05))
    film.cam(fA, fB - 1, cam0, cam0 + (start - cam0) * 0.12, start + Vector((0, 0, 0.03)), tp + n * 0.1 + Vector((0, 0, 0.04)),
             lens=50, fstop=2.4, focus=ivy.rig)
    # B: from the gap between the towers, looking along the wall at the wire tunnel; the camera rises with her
    cb0 = tp + gap * 0.107 + n * 0.028 + Vector((0, 0, 0.17))
    cb1 = tp + gap * 0.107 + n * 0.028 + Vector((0, 0, z1 - 0.02))
    film.light(fB, "night", subj=tp + Vector((0, 0, z1 * 0.5)), key_from=gap * 0.10 + n * 0.035 + Vector((0, 0, z1 * 0.5 + 0.25)))
    hk = film.lights["HERO_KEY"].data          # a hard top light down the gap: Ivy glints on the wire as she climbs
    hk.energy = 420
    hk.keyframe_insert("energy", frame=fB)
    hk.energy = 200
    hk.keyframe_insert("energy", frame=fC)
    cam, tgt = film.cam(fB, fC - 1, cb0, cb1, tp + Vector((0, 0, 0.30)), tp + Vector((0, 0, z1 + 0.06)),
                        lens=24, fstop=4, focus=ivy.rig, split=False, safe=False)
    tgt.animation_data_clear()
    for f in range(fB, fC, 4):
        q = ivy.at(f)
        tgt.location = (q if q is not None else tp) + Vector((0, 0, 0.05))
        tgt.keyframe_insert("location", frame=f)
    look = ctr + n * 0.02 + Vector((0, 0, -0.025))
    film.light(fC, "night", subj=look, key_from=n * 0.5 + gap * 0.4 + Vector((0, 0, 0.35)))
    cbx = look + n * 0.55 + gap * 0.10 + Vector((0, 0, 0.07))
    film.cam(fC, fD - 1, cbx, cbx + (look - cbx) * 0.12, look, look, lens=60, fstop=2.8, focus=ivy.rig)
    film.cam(fD, f1, look + n * 0.36 + gap * 0.05 + Vector((0, 0, 0.04)), look + n * 0.31 + gap * 0.04 + Vector((0, 0, 0.035)),
             look, look, lens=85, fstop=2.8, focus=ivy.rig)


def mabel_quits(film, f0, f1):
    day = 560
    t, nd = find_tick(film, "P", day, MABEL, "box")
    mabel = film.hero("Mabel", tag="teal")
    ctr, u, n, *_ = F.box_frame(nd)
    p, yw = rest(nd, "alone")
    mid = f0 + (f1 - f0) // 2
    hold(mabel, f0, f1, p, yw, "lying")
    mabel.hide(f1 + 1)
    box_view(film, f0, mid, "P", day, t, nd, dist=0.45, lens=70, fstop=2.8, exclude=(MABEL,), heroes=[mabel],
             hero_obj=mabel.rig, push=0.9)
    box_view(film, mid + 1, f1, "P", day, t, nd, dist=1.4, side=0.55, height=0.25, lens=35, fstop=6, exclude=(MABEL,),
             heroes=[mabel], push=0.8)


# ----------------------------------------------------------------- scene 5
def s05(film, T):
    f = T
    wide(film, f(218.9), f(225.0) - 1, "P", 560, 30, az=(-55, -40), el=(52, 50), dist=(4.2, 3.9), lens=26)
    wide(film, f(225.0), f(229.6) - 1, "P", 561, 30, az=(150, 140), el=(40, 38), dist=(4.0, 3.8), lens=30, seed=561)
    last_pup(film, f(229.6), f(239.1) - 1)
    wide(film, f(239.1), f(243.7) - 1, "P", 900, 10, az=(-80, -70), el=(55, 53), dist=(4.0, 3.8), lens=28, light="dark")
    wide(film, f(243.7), f(246.4) - 1, "P", 1200, 30, az=(20, 30), el=(45, 43), dist=(3.8, 3.6), lens=30, light="dark")
    # Preen grooming in a sparse pen (day 1600)
    t, nd = find_tick(film, "P", 1600, PREEN, "box")
    preen = film.hero("Preen")
    if nd is not None:
        p, yw = rest(nd, "groom")
        F.groom_loop(preen, f(246.4), f(249.9) - 1, p, yw)
        preen.hide(f(249.9))
        box_view(film, f(246.4), f(249.9) - 1, "P", 1600, t, nd, dist=0.40, lens=70, fstop=2.8, light="dark",
                 exclude=(PREEN,), heroes=[preen], hero_obj=preen.rig)
    wide(film, f(249.9), f(255.1) - 1, "P", 1799, 30, az=(-65, -62), el=(50, 49), dist=(4.0, 3.9), light="empty")
    # 162 of 200 worlds end like Calhoun's
    c = pc("A")
    film.commit(film.state("P", 1799, 30, "A", 5)[0], f(255.1), f(262.0) - 1)
    film.light(f(255.1), "mv")
    film.mv_show("dead162", f(255.1), f(262.0) - 1)
    film.cam(f(255.1), f(262.0) - 1, c + Vector((5, -20, 26)), c + Vector((6, -16, 22)), c + Vector((6, 18, 0)),
             c + Vector((6, 18, 0)), lens=32)
    wide(film, f(262.0), f(271.5) - 1, "P", 1799, 30, az=(110, 95), el=(35, 38), dist=(4.4, 4.0), lens=30, light="empty")
    pts, _ = film.state("P", 1799, 30, "A", 6)
    film.commit(pts, f(271.5), f(275.5) - 1)
    film.light(f(271.5), "empty")
    look = Vector((U.SIDE * 0.5, U.SIDE * 0.5, 0.0))
    film.cam(f(271.5), f(275.5) - 1, Vector((U.SIDE * 0.5, U.SIDE * 0.5 - 0.05, 3.2)), Vector((U.SIDE * 0.5, U.SIDE * 0.5 - 0.05, 3.0)),
             look, look, lens=24)


def last_pup(film, f0, f1):
    """the last young mouse to make it (weaned day 800) walks out among old adults."""
    pts, where = film.state("P", 800, 30, "A", 111)
    g = floor_grid_for(film, pts)
    kid = film.hero("last_pup", scale=0.72)
    cell = 3
    o, u, n = U.cell_frame(cell)
    tp = U.tunnel_pos(cell, 1)
    a = nf(g, tp + n * 0.12)
    b = nf(g, pc("A") + Vector((0.10, -0.25, 0)))
    hold(kid, f0, f0 + 24, a, math.atan2(n.y, n.x), "sniff")
    F.walk(kid, f0 + 25, route(g, a, b), speed=0.05, end_pose="sniff")
    kid.put(f1, kid.at(f1), 0, "sniff")
    kid.hide(f1 + 1)
    film.commit(pts, f0, f1, heroes=[kid])
    film.light(f0, "dark", subj=a)
    mid = f0 + int((f1 - f0) * 0.45)
    film.cam(f0, mid, a + n * 0.35 + u * 0.18 + Vector((0, 0, 0.05)), a + n * 0.32 + u * 0.16 + Vector((0, 0, 0.05)),
             a + Vector((0, 0, 0.02)), kid.at(mid) + Vector((0, 0, 0.02)), lens=55, fstop=2.2, focus=kid.rig)
    pm = kid.at(f1)
    film.cam(mid + 1, f1, pm + Vector((-0.30, -0.25, 0.55)), pm + Vector((-0.34, -0.30, 0.62)), kid.at(mid + 1),
             pm, lens=40, fstop=4, focus=kid.rig)


# ----------------------------------------------------------------- scene 6
def s06(film, T):
    f = T
    # tracking along top boxes of withdrawn females (day 650, light phase)
    cell = 9
    o, u, n = U.cell_frame(cell)
    pts, _ = film.state("P", 650, 10, "A", 121)
    film.commit(pts, f(275.5), f(279.3) - 1)
    film.light(f(275.5), "dark", subj=o + u * 0.32 + Vector((0, 0, 0.8)))
    z = 0.20 + 0.203 * 3
    film.cam(f(275.5), f(279.3) - 1, o + u * 0.0 + n * 0.75 + Vector((0, 0, z)), o + u * 0.6 + n * 0.75 + Vector((0, 0, z)),
             o + u * 0.15 + n * 0.12 + Vector((0, 0, z - 0.04)), o + u * 0.75 + n * 0.12 + Vector((0, 0, z - 0.04)),
             lens=45, fstop=4)
    nb = busiest_box(film, "P", 650, 10, pups=True)
    box_view(film, f(279.3), f(285.7) - 1, "P", 650, 10, nb, lens=70, light="dark")
    # reveal: wide on a wall of top boxes
    pts, _ = film.state("P", 650, 10, "A", 122)
    film.commit(pts, f(285.7), f(288.4) - 1)
    film.light(f(285.7), "dark")
    wc = o + u * 1.28 + n * 0.0 + Vector((0, 0, 0.6))
    wc = Vector((U.SIDE * 0.5, U.SIDE, 0.6))
    film.cam(f(285.7), f(288.4) - 1, Vector((U.SIDE * 0.5, 0.9, 0.55)), Vector((U.SIDE * 0.5, 1.0, 0.62)), wc, wc, lens=32,
             fstop=6)
    # Ivy, healthy, withdrawn (day 700)
    t, nd = find_tick(film, "P", 700, IVY, "box")
    ivy = film.hero("Ivy", tag="amber")
    ctr, u2, n2, *_ = F.box_frame(nd)
    p, yw = rest(nd, "alone")
    hold(ivy, f(288.4), f(303.2) - 1, p, yw, "lying")
    ivy.hide(f(303.2))
    box_view(film, f(288.4), f(293.8) - 1, "P", 700, t, nd, dist=0.36, lens=85, fstop=2.8, light="dark",
             exclude=(IVY,), heroes=[ivy], hero_obj=ivy.rig)
    box_view(film, f(293.8), f(303.2) - 1, "P", 700, t, nd, dist=0.9, side=0.45, height=0.08, lens=45, fstop=4,
             light="dark", exclude=(IVY,), heroes=[ivy], push=0.75)
    # from inside Ivy's box looking out over the pen ("a door that only opened one way")
    look = ctr + n2 * 1.2 + Vector((0, 0, -0.35))
    cin = ctr - n2 * 0.06 + Vector((0, 0, -0.02))
    film.commit([q for q in film.state("P", 700, 10, "A", 123, exclude=(IVY,))[0] if q["box"] != nd], f(303.2), f(310.5) - 1)
    film.light(f(303.2), "dark")
    film.cam(f(303.2), f(310.5) - 1, cin, cin + n2 * 0.05, look, look, lens=24, fstop=5.6)
    wide(film, f(310.5), f(314.8) - 1, "P", 700, 10, az=(-90, -85), el=(30, 29), dist=(4.4, 4.3), lens=30, light="empty")


# ----------------------------------------------------------------- scene 7
def twin(film, f0, f1, wa, da, ta, wb, db, tb, az=(-90, -88), el=(46, 45), dist=(7.0, 6.6), lens=32, light="twin",
         heroes=()):
    pa, _ = film.state(wa, da, ta, "A", da)
    pb, _ = film.state(wb, db, tb, "B", db + 7)
    film.commit(pa, f0, f1, heroes=heroes, name="crowdA")
    film.commit(pb, f0, f1, heroes=heroes, name="crowdB")
    film.pen_b_show(f0, f1)
    c = (pc("A") + pc("B")) * 0.5
    film.light(f0, light)
    film.cam(f0, f1, around(c, az[0], el[0], dist[0]), around(c, az[1], el[1], dist[1]), c, c, lens=lens, fstop=11)


def s07(film, T):
    f = T
    twin(film, f(314.8), f(322.7) - 1, "P", 330, 30, "C", 330, 30, light="twin_dark")
    # right pen: the first mother (id 77) comes down on day 347
    first_mother(film, f(322.7), f(329.9) - 1)
    c = pc("A")
    film.commit(film.state("P", 900, 10, "A", 5)[0], f(329.9), f(338.0) - 1)
    film.light(f(329.9), "mv")
    film.mv_show("alive179", f(329.9), f(338.0) - 1)
    film.cam(f(329.9), f(338.0) - 1, c + Vector((6, -16, 22)), c + Vector((5, -20, 27)), c + Vector((6, 18, 0)),
             c + Vector((6, 18, 0)), lens=32)
    # both Ivys in their top boxes, day 329 (identical worlds)
    t, nd = find_tick(film, "P", 329, IVY, "box")
    ivyA, ivyB = film.hero("Ivy", tag="amber"), film.hero("IvyB", tag="amber")
    ctr, u, n, *_ = F.box_frame(nd)
    p, yw = rest(nd, "alone")
    fA, fB = f(338.0), f(353.6)
    hold(ivyA, fA, fB - 1, p, yw, "lying")
    hold(ivyB, fA, f(346.6) - 1, p + OFF["B"], yw, "lying")       # ends where ivy_returns takes over
    ivyA.hide(fB)
    # the same mouse in the same box, in both worlds: cold closed-door world, then the warm open-door one
    box_view(film, fA, f(342.3) - 1, "P", 330, 10, nd, dist=0.42, lens=75, light="dark", exclude=(IVY,),
             heroes=[ivyA], hero_obj=ivyA.rig, push=0.9)
    box_view(film, f(342.3), f(346.6) - 1, "C", 330, 10, nd, pen="B", dist=0.42, lens=75, light="pen_b",
             exclude=(IVY,), heroes=[ivyB], hero_obj=ivyB.rig, push=0.9)
    film.pen_b_show(f(342.3), f(346.6) - 1)
    # (no VO) right world: a mother walks home with pups waiting (day 349) -> Ivy climbs down
    ivy_returns(film, f(346.6), f(361.9) - 1, ivyB)
    # closed-door world: Ivy lying in her top box, day 754 (dies 755)
    t, nd = find_tick(film, "P", 754, IVY, "box")
    if nd is not None:
        ctr, u, n, *_ = F.box_frame(nd)
        p, yw = rest(nd, "alone")
        hold(ivyA, f(361.9), f(367.2) - 1, p, yw, "lying")
        ivyA.hide(f(367.2))
        box_view(film, f(361.9), f(367.2) - 1, "P", 754, t, nd, dist=0.38, lens=85, light="dark", exclude=(IVY,),
                 heroes=[ivyA], hero_obj=ivyA.rig)
    # open-door world: Ivy nursing (litter day 402)
    t, nd = find_tick(film, "C", 403, IVY, "box")
    ctr, u, n, *_ = F.box_frame(nd)
    p, yw = rest(nd, "mother", "B")
    hold(ivyB, f(367.2), f(369.3) - 1, p, yw, "lying")
    ivyB.hide(f(369.3))
    box_view(film, f(367.2), f(369.3) - 1, "C", 403, t, nd, pen="B", dist=0.40, lens=75, light="pen_b",
             exclude=(IVY,), heroes=[ivyB], hero_obj=ivyB.rig)
    film.pen_b_show(f(367.2), f(369.3) - 1)
    # right world thrives
    wide(film, f(369.3), f(374.2) - 1, "C", 560, 30, pen="B", az=(-50, -40), el=(48, 46), dist=(4.0, 3.7), light="pen_b")
    film.pen_b_show(f(369.3), f(374.2) - 1)
    wide(film, f(374.2), f(379.0) - 1, "C", 1799, 30, pen="B", az=(140, 125), el=(45, 42), dist=(4.0, 3.7), light="pen_b")
    film.pen_b_show(f(374.2), f(379.0) - 1)
    # its own beautiful one, grooming
    rp = film.rp["C"]
    m = (rp["tick"] == 1799 * 48 + 10) & (rp["role"] == U.R_BEAUT) & (rp["node"] >= U.BOX0) & (rp["node"] < U.HOP0)
    bid, bnd = int(rp["id"][m][0]), int(rp["node"][m][0])
    bo = film.hero("beautyB")
    ctr, u, n, *_ = F.box_frame(bnd)
    p, yw = rest(bnd, "groom", "B")
    F.groom_loop(bo, f(379.0), f(383.7) - 1, p, yw)
    bo.hide(f(383.7))
    box_view(film, f(379.0), f(383.7) - 1, "C", 1799, 10, bnd, pen="B", dist=0.40, lens=75, light="pen_b",
             exclude=(bid,), heroes=[bo], hero_obj=bo.rig)
    film.pen_b_show(f(379.0), f(383.7) - 1)
    twin(film, f(383.7), f(387.4) - 1, "P", 1799, 30, "C", 1799, 30, az=(-95, -92), el=(40, 41), dist=(7.2, 7.0),
         light="twin_dark")


def descend(film, hero, nd, pen, f_out, f_end, light="pen_b", vmax=0.16, settle_s=2.5):
    """hero leaves top box nd at f_out, climbs down the tunnel and settles in the bottom box of the same column
    by about f_end - 2 s. Returns (f_climb_start, f_climb_end, bottom_node)."""
    ctr, u, n, cell, tun, lv = F.box_frame(nd)
    off = OFF[pen]
    p, yin = rest(nd, "alone_in", pen)
    hero.put(f_out, p, yin, "normal")
    fs = F.exit_box(hero, f_out + 4, cell, tun, lv, p, offset=off, speed=0.07)
    z0 = 0.20 + 0.203 * lv - 0.05
    speed = max(0.06, min(vmax, (z0 - 0.15) / max(1, (f_end - int(settle_s * F.FPS) - fs)) * F.FPS))
    fc = F.climb(hero, fs, cell, tun, lv, 0, speed=speed, offset=off)
    fe = F.enter_box(hero, fc, cell, tun, 0, depth=0.10, offset=off, end_pose="walk1", speed=0.06)
    bottom = U.BOX0 + cell * 16 + tun * 4 + 0
    pr, yr = rest(bottom, "alone", pen)
    fe = settle(hero, fe, pr, yr)
    hold(hero, fe, f_end, pr, yr, "lying")
    return fs, fc, bottom


def gap_cam(film, f0, f1, hero, nd, pen, z_from, z_to, light="pen_b", look_dz=0.04):
    """camera in the gap between towers, beside the tunnel, panning with the hero (see ivy_climb)."""
    ctr, u, n, cell, tun, lv = F.box_frame(nd)
    tp = U.tunnel_pos(cell, tun) + OFF[pen]
    gap = u if tun == 1 else -u
    film.light(f0, light, subj=tp + Vector((0, 0, (z_from + z_to) / 2)),
               key_from=gap * 0.10 + n * 0.035 + Vector((0, 0, 0.30)))
    hk = film.lights["HERO_KEY"].data
    hk.energy = 420
    hk.keyframe_insert("energy", frame=f0)
    c0 = tp + gap * 0.107 + n * 0.028 + Vector((0, 0, z_from))
    c1 = tp + gap * 0.107 + n * 0.028 + Vector((0, 0, z_to))
    cam, tgt = film.cam(f0, f1, c0, c1, tp + Vector((0, 0, z_from)), tp + Vector((0, 0, z_to)), lens=20, fstop=4,
                        focus=hero.rig, split=False, safe=False)
    tgt.animation_data_clear()
    cam.animation_data_clear()
    # the camera rides just below her, looking up the tunnel at her face as she comes down
    base = tp + gap * 0.107 + n * 0.028
    for f in range(f0, f1 + 1, 4):
        q = hero.at(f)
        q = q if q is not None else tp + Vector((0, 0, z_to))
        cam.location = Vector((base.x, base.y, max(0.15, q.z - 0.09)))
        cam.keyframe_insert("location", frame=f)
        tgt.location = q + Vector((0, 0, look_dz))
        tgt.keyframe_insert("location", frame=f)


def first_mother(film, f0, f1):
    mid = 77
    day = 347
    rp = film.rp["C"]
    m = (rp["id"] == mid) & (rp["tick"] >= day * 48) & (rp["tick"] < day * 48 + 48)
    nodes = rp["node"][m]
    high = [int(x) for x in nodes if U.BOX0 <= x < U.HOP0 and (x - U.BOX0) % 4 == 3
            and ((x - U.BOX0) % 16) // 4 in (1, 2) and not ((x - U.BOX0) // 16 % 4 == 3)]   # open columns only
    nd = high[0] if high else U.BOX0 + 9 * 16 + 1 * 4 + 3
    ctr, u, n, cell, tun, lv = F.box_frame(nd)
    mom = film.hero("first_mother")
    pts, where = film.state("C", day, 10, "B", 141, exclude=(mid,))
    p, yin = rest(nd, "alone_in", "B")
    hold(mom, f0, f0 + 10, p, yin, "lying")
    fs, fc, bottom = descend(film, mom, nd, "B", f0 + 11, f1, vmax=0.24, settle_s=1.8)
    mom.hide(f1 + 1)
    film.commit(pts, f0, f1, heroes=[mom], name="crowdB")
    film.pen_b_show(f0, f1)
    look = ctr + OFF["B"] + n * 0.02 + Vector((0, 0, -0.025))
    film.light(f0, "pen_b", subj=look, key_from=n * 0.55 + u * 0.2 + Vector((0, 0, 0.35)))
    film.cam(f0, fs - 1, look + n * 0.50 + u * 0.12 + Vector((0, 0, 0.07)), look + n * 0.45 + u * 0.11 + Vector((0, 0, 0.065)),
             look, look, lens=60, fstop=2.8, focus=mom.rig)
    z0 = ctr.z - 0.02
    fg = min(fc + 6, f1 - 30)
    gap_cam(film, fs, fg, mom, nd, "B", z0, 0.17, look_dz=-0.03)
    fc = fg - 6
    bc, bu, bn, *_ = F.box_frame(bottom)
    bl = bc + OFF["B"] + bn * 0.02 + Vector((0, 0, -0.025))
    film.light(fc + 7, "pen_b", subj=bl, key_from=bn * 0.55 + bu * 0.2 + Vector((0, 0, 0.35)))
    film.cam(fc + 7, f1, bl + bn * 0.48 + bu * 0.10 + Vector((0, 0, 0.06)), bl + bn * 0.42 + bu * 0.09 + Vector((0, 0, 0.055)),
             bl, bl, lens=60, fstop=2.8, focus=mom.rig)


def ivy_returns(film, f0, f1, ivyB):
    day = 349
    t, nd = find_tick(film, "C", 330, IVY, "box")       # her top box (same as day 329)
    ctr, u, n, cell, tun, lv = F.box_frame(nd)
    pts, where = film.state("C", day, 30, "B", 151, exclude=(IVY, 77))
    p, yin = rest(nd, "alone_in", "B")
    # wait (no VO) then come out at ~ "Two days later, Ivy follows"
    fw = F.f_of(353.4)
    hold(ivyB, f0, fw, p, yin, "lying")
    fs, fc, bottom = descend(film, ivyB, nd, "B", fw + 1, f1)
    ivyB.hide(f1 + 1)
    film.commit(pts, f0, f1, heroes=[ivyB], name="crowdB")
    film.pen_b_show(f0, f1)
    look = ctr + OFF["B"] + n * 0.02 + Vector((0, 0, -0.025))
    film.light(f0, "pen_b", subj=look, key_from=n * 0.55 + u * 0.2 + Vector((0, 0, 0.35)))
    film.cam(f0, fs - 1, look + n * 0.55 + u * 0.14 + Vector((0, 0, 0.08)), look + n * 0.48 + u * 0.12 + Vector((0, 0, 0.075)),
             look, look, lens=65, fstop=2.8, focus=ivyB.rig)
    fg = min(fc + 6, f1 - 30)
    gap_cam(film, fs, fg, ivyB, nd, "B", ctr.z - 0.02, 0.17, look_dz=-0.03)
    fc = fg - 6
    bc, bu, bn, *_ = F.box_frame(bottom)
    bl = bc + OFF["B"] + bn * 0.02 + Vector((0, 0, -0.025))
    film.light(fc + 7, "pen_b", subj=bl, key_from=bn * 0.55 + bu * 0.2 + Vector((0, 0, 0.35)))
    film.cam(fc + 7, f1, bl + bn * 0.50 + bu * 0.10 + Vector((0, 0, 0.06)), bl + bn * 0.43 + bu * 0.09 + Vector((0, 0, 0.055)),
             bl, bl, lens=65, fstop=2.8, focus=ivyB.rig)


# ----------------------------------------------------------------- scene 8
def s08(film, T):
    f = T
    wide(film, f(387.4), f(391.4) - 1, "F", 330, 30, pen="B", az=(-70, -60), el=(48, 46), dist=(4.0, 3.8), light="pen_b")
    film.pen_b_show(f(387.4), f(391.4) - 1)
    flood_back(film, f(391.4), f(401.3) - 1)
    nb = busiest_box(film, "F", 490, 10)
    box_view(film, f(401.3), f(405.8) - 1, "F", 490, 10, nb, pen="B", lens=60, light="pen_b")
    film.pen_b_show(f(401.3), f(405.8) - 1)
    nb = busiest_box(film, "F", 544, 10, pups=True)
    box_view(film, f(405.8), f(411.1) - 1, "F", 544, 10, nb, pen="B", lens=60, light="pen_b", push=0.8)
    film.pen_b_show(f(405.8), f(411.1) - 1)
    floor_view(film, f(411.1), f(413.1) - 1, "F", 560, 30, pc("B") + Vector((0.2, 0.1, 0)), pen="B",
               rel0=(-0.5, -0.45, 0.05), lens=40, light="pen_b")
    film.pen_b_show(f(411.1), f(413.1) - 1)
    t, nd = find_tick(film, "F", 516, IVY, "box")
    ivyF = film.hero("IvyF", tag="amber")
    ctr, u, n, *_ = F.box_frame(nd)
    p, yw = rest(nd, "alone", "B")
    hold(ivyF, f(413.1), f(415.6) - 1, p, yw, "lying")
    ivyF.hide(f(415.6))
    box_view(film, f(413.1), f(415.6) - 1, "F", 516, t, nd, pen="B", dist=0.40, lens=80, light="pen_b",
             exclude=(IVY,), heroes=[ivyF], hero_obj=ivyF.rig)
    film.pen_b_show(f(413.1), f(415.6) - 1)
    wide(film, f(415.6), f(419.0) - 1, "F", 1000, 30, pen="B", az=(160, 150), el=(42, 40), dist=(4.0, 3.8), light="dark_b")
    film.pen_b_show(f(415.6), f(419.0) - 1)
    wide(film, f(419.0), f(422.9) - 1, "F", 1799, 30, pen="B", az=(-60, -58), el=(55, 54), dist=(4.0, 3.9), light="dark_b")
    film.pen_b_show(f(419.0), f(422.9) - 1)


def flood_back(film, f0, f1):
    """5% world: many mothers climb down at once into packed boxes (day 382)."""
    day = 382
    rp = film.rp["F"]
    pts, where = film.state("F", day, 10, "B", 161)
    cell = 9
    o, u, n = U.cell_frame(cell)
    moms = []
    for k, tun in enumerate((0, 1, 2, 3)):
        h = film.hero(f"flood_{k}")
        moms.append((h, tun))
    excl_boxes = set()
    for k, (h, tun) in enumerate(moms):
        lv = 3
        start, yin = rest(U.BOX0 + cell * 16 + tun * 4 + lv, "alone_in", "B")
        st = f0 + 10 + k * 14
        hold(h, f0, st, start, math.atan2(-n.y, -n.x), "normal")
        fe = F.exit_box(h, st, cell, tun, lv, start, offset=OFF["B"], speed=0.07)
        fe = F.climb(h, fe, cell, tun, lv, k % 2, speed=0.07, offset=OFF["B"])
        fe = F.enter_box(h, fe, cell, tun, k % 2, depth=0.10, offset=OFF["B"], end_pose="hunched")
        hold(h, fe, f1, h.at(fe), math.atan2(n.y, n.x), "hunched")
        h.hide(f1 + 1)
    film.commit(pts, f0, f1, heroes=[h for h, _ in moms], name="crowdB")
    film.pen_b_show(f0, f1)
    tp = U.tunnel_pos(cell, 1) + OFF["B"] + u * 0.12
    film.light(f0, "pen_b", subj=tp + Vector((0, 0, 0.4)))
    film.cam(f0, f1, tp + n * 1.1 + Vector((0, 0, 0.65)), tp + n * 0.95 + Vector((0, 0, 0.45)), tp + n * 0.18 + Vector((0, 0, 0.55)),
             tp + n * 0.18 + Vector((0, 0, 0.30)), lens=35, fstop=5.6)


# ----------------------------------------------------------------- scene 9
def s09(film, T):
    f = T
    wide(film, f(422.9), f(428.7) - 1, "P", 900, 10, az=(-75, -70), el=(40, 39), dist=(4.0, 3.8), light="dark")
    transfer(film, f(428.7), f(489.0) - 1, T)


def transfer(film, f0, f1, T):
    f = T
    rp = film.rp["P"]
    day = 800
    m = (rp["tick"] == day * 48 + 10)
    ids, roles = rp["id"][m], rp["role"][m]
    fem = [int(i) for i, r in zip(ids, roles) if r == U.R_FWD][:8]
    beau = [int(i) for i, r in zip(ids, roles) if r == U.R_BEAUT][:8]
    rnd = random.Random(9)
    c = pc("B")

    def small_pen(mice_spec, seed):
        pts = []
        packer = U.FloorPacker(r=F.CLEAR / 2)
        for k, pose in enumerate(mice_spec):
            a = 2 * PI * k / len(mice_spec) + rnd.uniform(-0.2, 0.2)
            rr = 0.35 + rnd.uniform(-0.1, 0.25)
            xy = packer.place(U.SIDE / 2 + math.cos(a) * rr, U.SIDE / 2 + math.sin(a) * rr, rnd, 0.05)
            if xy:
                pts.append(dict(p=Vector((xy[0], xy[1], 0)) + OFF["B"], yaw=rnd.uniform(0, 2 * PI), pose=pose, scl=1.0,
                                id=-1, box=None))
        F.fix_tails(pts)
        return pts
    spec_old = ["lying", "hunched"] * 4 + ["groom", "groom2"] * 4
    spec_new = ["lying", "hunched"] * 4 + ["alert", "normal", "sniff", "walk1"] * 2
    # 428.7-434.9 nobody recovered (old pen dark wide, closed-door world day 800)
    wide(film, f(428.7), f(434.9) - 1, "P", 800, 10, az=(-110, -100), el=(45, 43), dist=(4.0, 3.8), light="dark")
    # 434.9-445.8 different species could recover: a calm empty new pen with one young pair nesting
    pair = [film.hero("pair_a", scale=0.85), film.hero("pair_b", scale=0.85)]
    cpos = c + Vector((0.2, -0.1, 0))
    hold(pair[0], f(434.9), f(445.8) - 1, cpos, 0.4, "sniff")
    hold(pair[1], f(434.9), f(445.8) - 1, cpos + Vector((0.11, 0.05, 0)), 0.4 + PI, "normal")
    for h in pair:
        h.hide(f(445.8))
    film.pen_b_show(f(434.9), f(445.8) - 1)
    film.light(f(434.9), "pen_b", subj=cpos)
    film.cam(f(434.9), f(440.0) - 1, cpos + Vector((-0.6, -0.55, 0.30)), cpos + Vector((-0.5, -0.5, 0.25)), cpos, cpos,
             lens=40, fstop=4, focus=pair[0].rig)
    film.cam(f(440.0), f(445.8) - 1, cpos + Vector((0.30, -0.25, 0.04)), cpos + Vector((0.26, -0.22, 0.04)),
             cpos + Vector((0.05, 0.02, 0.03)), cpos + Vector((0.05, 0.02, 0.03)), lens=60, fstop=2.4, focus=pair[1].rig)
    # 445.8-452.7 the move: old pen (dim) -> new pen with 16 mice
    pts_old = small_pen(spec_old, 1)
    film.commit(pts_old, f(445.8), f(473.2) - 1, name="newpen_old")
    film.commit(film.state("P", 800, 10, "A", 171)[0], f(445.8), f(452.7) - 1, name="crowdA")
    film.pen_b_show(f(445.8), f(475.8) - 1)
    film.light(f(445.8), "twin_dark")
    mid = (pc("A") + pc("B")) * 0.5
    film.cam(f(445.8), f(452.7) - 1, around(mid, -100, 35, 5.0), around(c, -95, 50, 3.6), pc("A"), c, lens=32, fstop=8)
    # 452.7-459.7 nothing happens
    film.light(f(452.7), "pen_b")
    film.cam(f(452.7), f(459.7) - 1, around(c, -60, 48, 3.2), around(c, -50, 46, 3.0), c, c, lens=32, fstop=8)
    # 459.7-469.4 beautiful males grooming close, females waiting
    gm = [q for q in pts_old if q["pose"] in ("groom", "groom2")]
    fm = [q for q in pts_old if q["pose"] in ("lying", "hunched")]
    g0 = gm[0]["p"] if gm else c
    film.cam(f(459.7), f(464.5) - 1, g0 + Vector((-0.35, -0.30, 0.06)), g0 + Vector((-0.30, -0.27, 0.06)), g0 + Vector((0, 0, 0.05)),
             g0 + Vector((0, 0, 0.05)), lens=60, fstop=2.4)
    g1 = gm[1]["p"] if len(gm) > 1 else c
    film.cam(f(464.5), f(469.4) - 1, g1 + Vector((0.32, -0.30, 0.05)), g1 + Vector((0.28, -0.28, 0.05)), g1 + Vector((0, 0, 0.05)),
             g1 + Vector((0, 0, 0.05)), lens=60, fstop=2.4)
    # 469.4-475.8 comic beat: a female walks up to a grooming male, he keeps grooming, she leaves
    she = film.hero("hopeful")
    tgt = gm[2]["p"] if len(gm) > 2 else c
    g = F.FloorGrid(OFF["B"])
    g.add_crowd([q for q in pts_old])
    s0 = nf(g, tgt + Vector((-0.40, -0.20, 0)))
    s1 = nf(g, tgt + Vector((-0.11, -0.03, 0)))
    fe = F.walk(she, f(469.4) + 10, route(g, s0, s1), speed=0.07, end_pose="sniff")
    she.put(f(469.4), s0, 0.3, "normal")
    hold(she, fe, fe + 36, she.at(fe), math.atan2((tgt - s1).y, (tgt - s1).x), "sniff")
    F.walk(she, fe + 37, route(g, s1, s0), speed=0.07, end_pose="normal")
    she.put(f(475.8) - 1, she.at(f(475.8) - 1), 0, "normal")
    she.hide(f(475.8))
    film.cam(f(469.4), f(475.8) - 1, tgt + Vector((0.05, -0.55, 0.07)), tgt + Vector((0.02, -0.48, 0.07)),
             tgt + Vector((-0.12, -0.05, 0.04)), tgt + Vector((-0.12, -0.05, 0.04)), lens=45, fstop=3.2, focus=she.rig)
    # 475.8-482.0 same females with healthy males: a nest with pups
    pts_new = small_pen(spec_new, 2)
    film.commit(pts_new, f(475.8), f(482.0) - 1, name="newpen_new")
    nest = U.BOX0 + 9 * 16 + 1 * 4 + 0
    pups_box_crowd(film, f(475.8), f(489.0) - 1, nest, n_pups=6, pen="B")
    film.pen_b_show(f(475.8), f(482.0) - 1)
    film.light(f(475.8), "pen_b")
    film.cam(f(475.8), f(482.0) - 1, around(c, 120, 40, 3.0), around(c, 110, 38, 2.8), c, c, lens=32, fstop=8)
    # 482.0-489.0 two new pens side by side: left (old males) no pups, right (healthy males) pups
    pts_l = [dict(q, p=q["p"] - OFF["B"]) for q in pts_old]
    film.commit(pts_l, f(482.0), f(489.0) - 1, name="newpen_left")
    film.commit(pts_new, f(482.0), f(489.0) - 1, name="newpen_right")
    film.pen_b_show(f(482.0), f(489.0) - 1)
    film.light(f(482.0), "twin")
    film.cam(f(482.0), f(489.0) - 1, around(mid, -90, 45, 6.8), around(mid, -90, 44, 6.4), mid, mid, lens=32, fstop=11)


# ----------------------------------------------------------------- scene 10
def s10(film, T):
    f = T
    twin(film, f(489.0), f(492.9) - 1, "P", 1799, 30, "C", 1799, 30, az=(-100, -95), el=(48, 47), dist=(7.0, 6.6))
    floor_view(film, f(492.9), f(497.4) - 1, "P", 560, 30, pc("A") + Vector((-0.1, 0.2, 0)), rel0=(-0.55, -0.35, 0.04),
               rel1=(-0.45, -0.40, 0.04), lens=35)
    # Ivy's top box, empty, closed-door world
    t, nd = find_tick(film, "P", 329, IVY, "box")
    box_view(film, f(497.4), f(503.5) - 1, "P", 1799, 30, nd, dist=0.8, lens=50, light="dark", push=0.6)
    wide(film, f(503.5), f(508.9) - 1, "P", 1799, 30, az=(-80, -78), el=(30, 40), dist=(3.6, 5.0), light="empty")
    wide(film, f(508.9), f(512.7) - 1, "C", 1799, 30, pen="B", az=(-60, -50), el=(52, 50), dist=(4.0, 3.7), light="pen_b")
    film.pen_b_show(f(508.9), f(512.7) - 1)
    nb = busiest_box(film, "C", 1799, 10, pups=True)
    box_view(film, f(512.7), f(517.8) - 1, "C", 1799, 10, nb, pen="B", lens=60, light="pen_b")
    film.pen_b_show(f(512.7), f(517.8) - 1)
    # (no VO) Ivy with pups -> the same box empty in the closed-door world
    t, nd = find_tick(film, "C", 403, IVY, "box")
    ivyB = film.hero("IvyB", tag="amber")
    ctr, u, n, *_ = F.box_frame(nd)
    p, yw = rest(nd, "mother", "B")
    fm = f(520.8)
    hold(ivyB, f(517.8), fm - 1, p, yw, "lying")
    ivyB.hide(fm)
    box_view(film, f(517.8), fm - 1, "C", 403, t, nd, pen="B", dist=0.40, lens=75, light="pen_b", exclude=(IVY,),
             heroes=[ivyB], hero_obj=ivyB.rig)
    film.pen_b_show(f(517.8), fm - 1)
    box_view(film, fm, f(523.8) - 1, "P", 1799, 10, nd, dist=0.40, lens=75, light="dark")
    # end screen: slow orbit over the thriving world
    for k, (a0, a1) in enumerate(((-40, -20), (-20, 0), (0, 20))):
        s0 = 523.8 + k * 7.67
        wide(film, f(s0), f(s0 + 7.67) - 1, "C", 1799, 30, pen="B", az=(a0, a1), el=(46, 45), dist=(4.6, 4.5),
             light="pen_b", seed=1799 + k)
        film.pen_b_show(f(s0), f(s0 + 7.67) - 1)


# ======================================================================== multiverse, audio, render
def build_multiverse(film):
    c_full = F.new_coll("MV_FULL", film.c_lib)
    c_empty = F.new_coll("MV_EMPTY", film.c_lib)
    for cc in (c_full, c_empty):
        e = bpy.data.objects.new(f"{cc.name}_pen", None)
        e.instance_type = "COLLECTION"
        e.instance_collection = film.env_a
        cc.objects.link(e)
    pts, _ = film.state("P", 560, 30, "A", 999)
    F.make_crowd_object("MV_crowd", [q for q in pts if q["scl"] > 0], film.ng, c_full)
    bpy.ops.mesh.primitive_plane_add(size=U.SIDE * 0.96, location=(U.SIDE / 2, U.SIDE / 2, 0.003))
    glow = bpy.context.object
    glow.name = "MV_glow"
    glow.data.materials.append(U.mat("mv_glow", (0.9, 0.55, 0.25), rough=0.9, emit=((1.0, 0.6, 0.3), 4.0)))
    for cc in glow.users_collection:
        cc.objects.unlink(glow)
    c_full.objects.link(glow)
    rnd = random.Random(162)
    cells = [(i, j) for i in range(-4, 6) for j in range(0, 20) if not (i in (0, 1) and j == 0)]
    cells = cells[:199]
    dead = set(rnd.sample(range(len(cells)), 162))
    alive_after = set(range(len(cells))) - set(rnd.sample(sorted(dead), 21))     # 141 of 162 survive
    sets = {"all_full": lambda k: True, "dead162": lambda k: k not in dead, "alive179": lambda k: k in alive_after}
    for key, rule in sets.items():
        ranges = film.mv_ranges.get(key, [])
        if not ranges:
            continue
        for k, (i, j) in enumerate(cells):
            e = bpy.data.objects.new(f"MV_{key}_{k:03d}", None)
            e.instance_type = "COLLECTION"
            e.instance_collection = c_full if rule(k) else c_empty
            e.location = Vector((i * 3.4, j * 3.4 + 3.4, 0))
            film.c_mv.objects.link(e)
            F.key_visibility(e, ranges, film.total)


def add_audio(film, vo_dir, timeline):
    sc = film.sc
    se = sc.sequence_editor_create()
    coll = se.strips if hasattr(se, "strips") else se.sequences
    for k, c in enumerate(timeline["clips"]):
        path = os.path.join(vo_dir, "vo_clips", c["clip"])
        s = coll.new_sound(f"VO_{k + 1:02d}", path, channel=1 + (k % 2), frame_start=c["frame_start"])
        try:
            s.sound.pack()
        except Exception:
            pass


def render_settings(film, frames):
    sc = film.sc
    sc.render.fps = F.FPS
    sc.frame_start = 1
    sc.frame_end = frames
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x = 3840
    sc.render.resolution_y = 2160
    sc.render.resolution_percentage = 100
    ee = sc.eevee
    for attr, val in (("taa_render_samples", 64), ("use_raytracing", True), ("use_shadows", True),
                      ("volumetric_tile_size", "4"), ("volumetric_samples", 64), ("use_volumetric_shadows", True),
                      ("volumetric_end", 40.0), ("use_gtao", True)):
        try:
            setattr(ee, attr, val)
        except Exception:
            pass
    sc.render.use_motion_blur = True
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = "//render/u25_"
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    # Cycles fallback settings (if switched): GPU, denoise
    sc.cycles.device = "GPU"
    sc.cycles.samples = 96
    sc.cycles.use_denoising = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--vo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    U.reset_scene()
    timeline = json.load(open(os.path.join(a.vo, "timeline.json")))
    total = timeline["total_frames"]
    rp = {k: dict(np.load(os.path.join(a.replay, f"{v}.npz"))) for k, v in
          (("P", "permanent"), ("C", "comeback_0.5pct"), ("F", "comeback_5pct"))}
    film = Film(rp, total)
    film.build_env()
    film.build_lights()
    film.build_bvh()
    T = F.f_of
    for fn in (s01, s02, s03, s04, s05, s06, s07, s08, s09, s10):
        fn(film, T)
        print("built", fn.__name__, "shots so far", len(film.shots), flush=True)
    film.resolve_crowds()
    for ld in bpy.data.lights:
        if ld.animation_data and ld.animation_data.action:
            for fc in F._fcurves(ld.animation_data.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"
    for h in film.heroes.values():
        h.finalize(total)
    F.key_visibility(film.pen_b, film.env_ranges["B"], total)
    build_multiverse(film)
    # library collections are only sources for instancing: keep them out of the render itself
    def _lc(layer, name):
        if layer.collection.name == name:
            return layer
        for ch in layer.children:
            r = _lc(ch, name)
            if r:
                return r
    lc = _lc(bpy.context.view_layer.layer_collection, film.c_lib.name)
    lc.exclude = True
    add_audio(film, a.vo, timeline)
    render_settings(film, total)
    json.dump([dict(name=s["name"], f0=s["f0"], f1=s["f1"]) for s in film.shots],
              open(os.path.splitext(a.out)[0] + "_shots.json", "w"), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), compress=True)
    print("camera fixes:", sum(1 for x in film.shots if x["fixed"] > 0), "unsafe:", len(film.unsafe))
    for sh in film.shots:
        if sh["fixed"]:
            print("  moved", sh["name"], sh["fixed"])
    print("saved", a.out, "shots", len(film.shots), "heroes", len(film.heroes), "crowds", len(film.crowd_log))


if __name__ == "__main__":
    main()
