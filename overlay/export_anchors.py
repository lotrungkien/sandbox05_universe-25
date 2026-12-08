"""Export per-frame screen positions (0..1, y down) of hero heads and pen tops from the film .blend.
blender -b Universe25_Sandbox05.blend --python export_anchors.py -- anchors.json"""
import bpy, json, sys
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
sc = bpy.context.scene
F = lambda s: int(round(s * 24)) + 1
REQ = [("Mabel", 84.8, 89.5), ("IvyPup", 92.6, 96.6), ("Lucky", 131.8, 139.7), ("Duke", 139.8, 145.2),
       ("Preen", 177.9, 183.0), ("Ivy", 193.5, 197.5), ("Mabel", 211.0, 215.5), ("Ivy", 361.9, 367.2),
       ("IvyB", 367.2, 369.3)]
PENS = [(314.8, 322.7), (383.7, 387.4), (482.0, 492.9)]
S = 2.5703
out = {"hero": {}, "pens": {}}
for name, a, b in REQ:
    ob = bpy.data.objects["F_" + name]
    for f in range(F(a), F(b) + 1):
        sc.frame_set(f)
        u, v, d = world_to_camera_view(sc, sc.camera, ob.matrix_world.translation)
        out["hero"].setdefault(name, {})[f] = [round(u, 4), round(1 - v, 4), d > 0]
for a, b in PENS:
    for f in range(F(a), F(b) + 1):
        sc.frame_set(f)
        r = []
        for x in (S / 2, 3.4 + S / 2):
            u, v, d = world_to_camera_view(sc, sc.camera, Vector((x, S / 2, 1.45)))
            r.append([round(u, 4), round(1 - v, 4)])
        out["pens"][f] = r
json.dump(out, open(sys.argv[-1], "w"))
print("ok", {k: len(v) for k, v in out["hero"].items()}, len(out["pens"]))
