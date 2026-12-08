"""Validation pass over the built film .blend.
python validate_film.py -- film.blend report.json
Checks per shot (start / middle / end frames, plus every 6 frames for hero checks):
  - marker coverage (no gap / overlap), shot length
  - camera occlusion: centre ray reaches the look target; share of frame rays blocked near the camera
  - camera inside solid geometry
  - hero vs crowd, hero vs hero spacing, hero below floor
"""
import json
import math
import sys
from collections import defaultdict

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=argv[0])
sc = bpy.context.scene
total = sc.frame_end
marks = sorted(sc.timeline_markers, key=lambda m: m.frame)
rep = {"coverage": [], "shots": []}

# ---------------- coverage
for a, b in zip(marks, marks[1:] + [None]):
    end = (b.frame - 1) if b else total
    ln = (end - a.frame + 1) / 24
    if ln < 1.5 or ln > 8.0:
        rep["coverage"].append(f"{a.name}: length {ln:.1f}s")
if marks[0].frame > 1:
    rep["coverage"].append(f"first marker at {marks[0].frame}")

heroes = [o for o in bpy.data.objects if o.name.startswith("H_") and o.type == "EMPTY"]
crowds = [o for o in bpy.data.objects if o.type == "MESH" and o.modifiers.get("crowd") and not o.name.startswith("MV_")]


def visible(ob):
    return not ob.hide_render


def hero_state(h):
    kids = [c for c in h.children if c.type == "MESH" and not c.hide_render]
    if not kids:
        return None
    return h.matrix_world.translation.copy(), kids[0].name.split("_")[-1]


def crowd_pts(ob):
    me = ob.data
    scl = me.attributes["scl"].data
    pose = me.attributes["pose"].data
    return [(ob.matrix_world @ v.co, pose[i].value) for i, v in enumerate(me.vertices) if scl[i].value > 0]


dg = None


def ray(o, d, dist):
    global dg
    hit, loc, nrm, idx, ob, mtx = sc.ray_cast(dg, o, d, distance=dist)
    return (hit, (loc - o).length if hit else None, ob.name if hit else None)


def cam_dirs(cam, nx=7, ny=5):
    cd = cam.data
    mw = cam.matrix_world
    frame = cd.view_frame(scene=sc)                # local corners at z=-d
    tr, br, bl, tl = frame
    out = []
    for j in range(ny):
        for i in range(nx):
            u, v = (i + 0.5) / nx, (j + 0.5) / ny
            top = tl.lerp(tr, u)
            bot = bl.lerp(br, u)
            p = top.lerp(bot, v)
            out.append(((mw @ p) - mw.translation).normalized())
    return out


cam_by_name = {o.name: o for o in bpy.data.objects if o.type == "CAMERA"}
for a, b in zip(marks, marks[1:] + [None]):
    f0, f1 = a.frame, ((b.frame - 1) if b else total)
    cam = a.camera
    look = bpy.data.objects.get(cam.name + "_LOOK")
    issues = []
    for f in sorted(set([f0, (f0 + f1) // 2, f1])):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        cp = cam.matrix_world.translation.copy()
        lp = look.matrix_world.translation.copy()
        dvec = lp - cp
        dist = dvec.length
        hit, hd, hn = ray(cp, dvec.normalized(), dist)
        if hit and hd < 0.7 * dist and not hn.startswith(("H_", "crowd", "pups", "newpen", "MV_", "haze")):
            issues.append(f"f{f}: centre blocked by {hn} at {hd:.2f}/{dist:.2f}")
        near = 0
        walls = 0
        for d in cam_dirs(cam):
            h2, hd2, hn2 = ray(cp, d, 60)
            if h2 and hd2 < 0.035:
                near += 1
            if h2 and hn2 and hn2.startswith("wall_") and hd2 < 0.85 * dist:
                walls += 1
        if near > 3:
            issues.append(f"f{f}: camera inside/against geometry ({near}/35 rays)")
        if walls > 8:
            issues.append(f"f{f}: wall blocks {walls}/35 rays")
    # hero checks every 6 frames
    vis_crowds = []
    for f in range(f0, f1 + 1, 6):
        sc.frame_set(f)
        hs = []
        for h in heroes:
            st = hero_state(h)
            if st:
                hs.append((h.name, st[0], st[1], h.scale.x))
        if not hs:
            continue
        cpts = []
        for ob in crowds:
            if visible(ob):
                cpts += crowd_pts(ob)
        for name, p, pose, s in hs:
            if p.z < -0.005:
                issues.append(f"f{f}: {name} below floor z={p.z:.3f}")
            lim = 0.075 * max(0.6, s)
            for q, qp in cpts:
                if abs(q.z - p.z) < 0.03 and (Vector((q.x - p.x, q.y - p.y))).length < lim:
                    issues.append(f"f{f}: {name} overlaps crowd mouse at {(q - p).length:.3f}")
                    break
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                n1, p1, _, s1 = hs[i]
                n2, p2, _, s2 = hs[j]
                if abs(p1.z - p2.z) < 0.03 and (Vector((p1.x - p2.x, p1.y - p2.y))).length < 0.06 * max(s1, s2):
                    issues.append(f"f{f}: {n1} overlaps {n2} {(p1 - p2).length:.3f}")
    # dedupe
    seen, uniq = set(), []
    for s in issues:
        k = s.split(": ", 1)[1].split(" at ")[0][:40]
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    rep["shots"].append({"name": a.name, "f0": f0, "f1": f1, "issues": uniq})
    if uniq:
        print(a.name, f0, f1, uniq[:4], flush=True)

json.dump(rep, open(argv[1], "w"), indent=1)
print("coverage:", rep["coverage"])
print("shots with issues:", sum(1 for s in rep["shots"] if s["issues"]), "/", len(rep["shots"]))
