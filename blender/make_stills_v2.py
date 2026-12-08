"""Style stills v2 for approval (cinematic pass).

python make_stills_v2.py -- --replay ../output/F_replay/seed_00041 --out ../output/stills_v2 [--fast] [--only A,B,C,D]
  A  hook / peak, day 560: crane shot over the wall
  B  day 1: one founder on the bedding, mouse-eye level
  C  Duke on patrol at his wall, intruder near
  D  Ivy alone in a top box, day 329
"""
import argparse
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
import u25_scene as U  # noqa: E402

POSES = ["normal", "alert", "hunched", "groom", "lying"]
TAGS = {144: "amber", 14: "teal", 4765: "violet", 3910: "red"}


def frame_at(rp, day, t):
    m = rp["tick"] == day * 48 + t
    return rp["id"][m], rp["node"][m], rp["role"][m], rp["stress"][m]


def world_scene(rp, day, t, seed, tagged_ids=()):
    sc = U.reset_scene()
    coll = sc.collection
    U.build_enclosure(coll)
    rng = random.Random(seed)
    random.seed(seed)
    meshes = {p: U.make_mouse_mesh(p, eyes=True) for p in POSES}
    tagged = {i: {p: U.make_mouse_mesh(p, eyes=True, tag=TAGS[i]) for p in POSES} for i in tagged_ids}
    ids, nodes, roles, stress = frame_at(rp, day, t)
    objs = U.place_mice(coll, ids, nodes, roles, stress, rng, meshes, tagged)
    U.pups_in_boxes(coll, ids, nodes, roles, rng, meshes["lying"])
    return sc, coll, objs, (ids, nodes, roles)


def clear_line_of_sight(objs, cam, target_obj, radius=0.07):
    """Hide extras standing between camera and subject (stills only; animation frames around them)."""
    a = Vector(cam)
    b = target_obj.location.copy()
    ab = b - a
    L2 = ab.length_squared
    for ob in objs.values():
        if ob is target_obj:
            continue
        q = ob.location
        t = max(0.0, min(1.0, (q - a).dot(ab) / L2))
        if 0.02 < t < 0.97 and (a + ab * t - q).length < radius:
            ob.hide_render = True


def render(sc, path, W, H, S):
    U.setup_render(sc, W, H, S)
    sc.cycles.volume_step_rate = 4.0
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def shot_A(rp, out, W, H, S):
    sc, coll, objs, _ = world_scene(rp, 560, 30, 560)
    warm, cool = (1.0, 0.62, 0.38), (0.45, 0.62, 1.0)
    U.area(coll, "key_top", (U.SIDE / 2, U.SIDE / 2, 3.4), (U.SIDE / 2, U.SIDE / 2, 0), 260, warm, 1.0)
    U.spot(coll, "pool_1", (0.6, 0.9, 3.0), (0.9, 1.2, 0), 900, warm, 22)
    U.spot(coll, "pool_2", (2.0, 1.8, 3.0), (1.7, 1.5, 0), 700, warm, 20)
    U.spot(coll, "rim_back", (U.SIDE / 2, U.SIDE + 1.6, 1.9), (U.SIDE / 2, U.SIDE * 0.4, 0.3), 1800, cool, 45, 0.7)
    U.add_haze(coll, 0.010)
    U.camera(coll, (U.SIDE * 0.5 + 0.35, -0.95, 2.75), (U.SIDE * 0.5, U.SIDE * 0.56, 0.15), lens=28, dof=8.0)
    render(sc, os.path.join(out, "A_hook_peak_day560.png"), W, H, S)


def pick_floor_mouse(objs, ids, nodes, prefer_center=True):
    best, bd = None, 1e9
    for i, nd in zip(ids, nodes):
        i = int(i)
        if int(nd) < U.BOX0 and i in objs:
            p = objs[i].location
            d = (p.x - U.SIDE / 2) ** 2 + (p.y - U.SIDE / 2) ** 2 if prefer_center else 0
            if d < bd:
                best, bd = objs[i], d
    return best


def shot_B(rp, out, W, H, S):
    sc, coll, objs, (ids, nodes, roles) = world_scene(rp, 0, 30, 1)
    hero = pick_floor_mouse(objs, ids, nodes)
    if hero is None:                       # all founders in boxes at this tick: put one on the floor
        hero = list(objs.values())[0]
        hero.location = Vector((U.SIDE * 0.5, U.SIDE * 0.45, 0))
    p = hero.location.copy()
    hero.rotation_euler = (0, 0, math.radians(110))
    warm, cool = (1.0, 0.70, 0.45), (0.5, 0.65, 1.0)
    U.spot(coll, "sun_shaft", (p.x - 1.6, p.y - 1.2, 2.2), (p.x, p.y, 0), 2200, warm, 18, 0.4, 0.02)
    U.area(coll, "fill", (p.x + 0.8, p.y - 0.6, 0.5), (p.x, p.y, 0.03), 8, cool, 0.8)
    U.spot(coll, "rim", (p.x + 0.4, p.y + 0.9, 0.35), (p.x, p.y, 0.03), 120, cool, 25, 0.6)
    U.add_haze(coll, 0.02)
    cam = (p.x - 0.32, p.y - 0.30, 0.045)
    U.camera(coll, cam, (p.x + 0.4, p.y + 0.55, 0.12), lens=40, dof=2.0, focus=hero)
    render(sc, os.path.join(out, "B_day1_founder.png"), W, H, S)


def shot_C(rp, out, W, H, S):
    duke = 4765
    tick = None
    for d in (560, 561):
        for t in range(24, 48):
            m = (rp["tick"] == d * 48 + t) & (rp["id"] == duke)
            if m.any() and int(rp["node"][m][0]) < U.BOX0:
                tick = (d, t)
                break
        if tick:
            break
    d, t = tick or (560, 30)
    sc, coll, objs, (ids, nodes, roles) = world_scene(rp, d, t, 77, tagged_ids=(duke,))
    o = objs.get(duke)
    p = o.location.copy()
    # Duke looks out at his floor, standing tall
    c = None
    nd = int(nodes[list(ids).index(duke)])
    from math import atan2
    wall_c = None
    for cc in range(16):
        o_, u_, n_ = U.cell_frame(cc)
        q = o_ + u_ * 0.32
        if (q - p).length < 0.5:
            wall_c = cc
    if wall_c is not None:
        _, u_, n_ = U.cell_frame(wall_c)
        o.rotation_euler = (0, 0, atan2(n_.y, n_.x))
        camdir = n_
    else:
        camdir = Vector((0, 1, 0))
    warm, cool = (1.0, 0.6, 0.35), (0.45, 0.6, 1.0)
    cam = p + camdir * 0.42 + Vector((0, 0, 0.06)) + Vector((-camdir.y, camdir.x, 0)) * 0.12
    U.spot(coll, "key", p + camdir * 0.6 + Vector((-camdir.y, camdir.x, 0)) * -0.5 + Vector((0, 0, 0.9)),
           p, 260, warm, 25, 0.5, 0.03)
    U.spot(coll, "rim", p - camdir * 0.3 + Vector((0, 0, 0.6)), p, 220, cool, 30, 0.6)
    U.area(coll, "ambient", (U.SIDE / 2, U.SIDE / 2, 3.0), (U.SIDE / 2, U.SIDE / 2, 0), 60, (1, 0.6, 0.4), 2.0)
    U.add_haze(coll, 0.015)
    cam = p + camdir * 0.36 + Vector((0, 0, 0.12)) + Vector((-camdir.y, camdir.x, 0)) * 0.16
    clear_line_of_sight(objs, cam, o, 0.09)
    U.camera(coll, cam, p + Vector((0, 0, 0.04)), lens=50, dof=2.8, focus=o)
    render(sc, os.path.join(out, "C_duke_patrol.png"), W, H, S)


def shot_D(rp, out, W, H, S):
    ivy = 144
    sc, coll, objs, (ids, nodes, roles) = world_scene(rp, 329, 10, 329, tagged_ids=(ivy,))
    o = objs[ivy]
    p = o.location.copy()
    nd = int(nodes[list(ids).index(ivy)])
    c = (nd - U.BOX0) // 16
    _, u, n = U.cell_frame(c)
    warm, cool = (1.0, 0.72, 0.5), (0.5, 0.65, 1.0)
    cam = p + n * 0.55 + u * 0.16 + Vector((0, 0, 0.09))
    # Ivy curled at the open end of the box, turned three-quarters to camera
    o.location = p + n * 0.045
    d = cam - o.location
    o.rotation_euler = (0, 0, math.atan2(d.y, d.x) + math.radians(35))
    q = o.location
    U.area(coll, "key_soft", q + n * 0.30 - u * 0.30 + Vector((0, 0, 0.22)), q, 45, warm, 0.20)
    U.spot(coll, "rim", q + u * 0.30 + n * 0.10 + Vector((0, 0, 0.12)), q, 30, cool, 25, 0.6, 0.01)
    U.area(coll, "room", (U.SIDE / 2, U.SIDE / 2, 3.0), (U.SIDE / 2, U.SIDE / 2, 0), 60, (0.8, 0.6, 0.5), 2.0)
    U.add_haze(coll, 0.008)
    U.camera(coll, cam, q + Vector((0, 0, 0.012)), lens=65, dof=2.8, focus=o)
    render(sc, os.path.join(out, "D_ivy_day329.png"), W, H, S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", default="A,B,C,D")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    os.makedirs(a.out, exist_ok=True)
    rp = dict(np.load(os.path.join(a.replay, "permanent.npz")))
    W, H, S = (960, 540, 24) if a.fast else (1280, 720, 48)
    for k in a.only.split(","):
        {"A": shot_A, "B": shot_B, "C": shot_C, "D": shot_D}[k](rp, a.out, W, H, S)


if __name__ == "__main__":
    main()
