"""Export everything the sound needs from the film .blend, without stepping the scene frame by frame:
camera per frame (position + orientation of the active marker camera), every named mouse per frame
(position, rotation, pose, visible) and every crowd (points + the frames it is shown).

blender -b Universe25_Sandbox05.blend --python export_audio_data.py -- scene_audio.npz
(also runs with the bpy module: python export_audio_data.py -- file.blend scene_audio.npz)
"""
import json
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
if argv and argv[0].endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=argv[0])
    argv = argv[1:]
OUT = argv[0] if argv else "scene_audio.npz"
sc = bpy.context.scene
N = sc.frame_end
FR = np.arange(1, N + 1)


def fcurves(idb):
    ad = getattr(idb, "animation_data", None)
    if not ad or not ad.action:
        return []
    act = ad.action
    if hasattr(act, "fcurves") and len(getattr(act, "fcurves", [])):
        return list(act.fcurves)
    out = []
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for cb in strip.channelbags:
                out += list(cb.fcurves)
    return out


def sample(ob, path, size, default):
    """evaluate an animated property over all frames -> (N, size)"""
    arr = np.tile(np.array(default, dtype=float), (N, 1))
    for fc in fcurves(ob):
        if fc.data_path == path:
            arr[:, fc.array_index] = [fc.evaluate(float(f)) for f in FR]
    return arr


def hidden(ob):
    for fc in fcurves(ob):
        if fc.data_path == "hide_render":
            return np.array([fc.evaluate(float(f)) > 0.5 for f in FR])
    return np.full(N, bool(ob.hide_render))


# ---------------- cameras (active camera from the markers; Track-To: -Z at the LOOK empty, up = +Z)
marks = sorted(sc.timeline_markers, key=lambda m: m.frame)
cam_pos = np.zeros((N, 3))
cam_fwd = np.zeros((N, 3))
cam_up = np.zeros((N, 3))
cam_lens = np.zeros(N)
cam_idx = np.zeros(N, dtype=int)
for k, (a, b) in enumerate(zip(marks, marks[1:] + [None])):
    f0, f1 = a.frame, (b.frame - 1 if b else N)
    cam = a.camera
    look = bpy.data.objects[cam.name + "_LOOK"]
    P = sample(cam, "location", 3, cam.location[:])
    L = sample(look, "location", 3, look.location[:])
    s = slice(f0 - 1, f1)
    fwd = L[s] - P[s]
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right, axis=1, keepdims=True) + 1e-9
    cam_pos[s], cam_fwd[s], cam_up[s] = P[s], fwd, np.cross(right, fwd)
    cam_lens[s] = cam.data.lens
    cam_idx[s] = k

# ---------------- heroes
POSES = ["normal", "walk1", "walk2", "sniff", "alert", "hunched", "groom", "groom2", "lying"]
heroes = sorted((o for o in bpy.data.objects if o.name.startswith("H_") and o.type == "EMPTY"), key=lambda o: o.name)
H = len(heroes)
h_pos = np.zeros((H, N, 3), np.float32)
h_rot = np.zeros((H, N, 3), np.float32)
h_pose = np.full((H, N), -1, np.int8)
h_scale = np.zeros(H, np.float32)
for i, h in enumerate(heroes):
    h_pos[i] = sample(h, "location", 3, h.location[:])
    h_rot[i] = sample(h, "rotation_euler", 3, h.rotation_euler[:])
    h_scale[i] = h.scale.x
    for c in h.children:
        if c.type != "MESH":
            continue
        pose = c.name.split("_")[-1]
        if pose in POSES:
            vis = ~hidden(c)
            h_pose[i][vis] = POSES.index(pose)

# ---------------- crowds
crowd_pts, crowd_meta = [], []
for o in bpy.data.objects:
    if o.type != "MESH" or not o.modifiers.get("crowd") or o.name.startswith("MV_"):
        continue
    vis = ~hidden(o)
    if not vis.any():
        continue
    idx = np.nonzero(vis)[0]
    me = o.data
    scl = np.array([d.value for d in me.attributes["scl"].data])
    pose = np.array([d.value for d in me.attributes["pose"].data])
    co = np.array([o.matrix_world @ v.co for v in me.vertices])
    keep = scl > 0
    crowd_meta.append(dict(name=o.name, f0=int(idx[0]) + 1, f1=int(idx[-1]) + 1, n=int(keep.sum())))
    crowd_pts.append(np.c_[co[keep], pose[keep], scl[keep]].astype(np.float32))

np.savez_compressed(OUT, cam_pos=cam_pos, cam_fwd=cam_fwd, cam_up=cam_up, cam_lens=cam_lens, cam_idx=cam_idx,
                    h_pos=h_pos, h_rot=h_rot, h_pose=h_pose, h_scale=h_scale,
                    h_names=np.array([h.name[2:] for h in heroes]), poses=np.array(POSES + ["pup"]),
                    crowd_meta=json.dumps(crowd_meta),
                    **{f"crowd_{k}": p for k, p in enumerate(crowd_pts)})
print("exported", N, "frames,", H, "heroes,", len(crowd_pts), "crowds ->", OUT)
