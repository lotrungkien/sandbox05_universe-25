"""Render the 2D overlay layer as a transparent PNG sequence matching the film frame for frame.

python render_overlay.py                      # 4K, all 13123 frames into ./render_overlay/
python render_overlay.py --start 5200 --end 5600 --workers 40
python render_overlay.py --scale 0.5          # 1920x1080 preview

Frames are numbered like the film (overlay_00001.png = film frame 1). Frames with nothing on them are
written as a shared empty transparent PNG, so Resolve sees one unbroken sequence. Existing frames are
skipped unless --overwrite.
"""
import argparse
import os
import shutil
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TOTAL = 13123
ARGS = None


def _init(args):
    global ARGS, cues, O, Image
    ARGS = args
    import cues as _c
    import u25_overlay as _o
    from PIL import Image as _I
    cues, O, Image = _c, _o, _I


def path_of(f):
    return os.path.join(ARGS.out, f"overlay_{f:05d}.png")


def render(f):
    out = path_of(f)
    if os.path.exists(out) and not ARGS.overwrite:
        return 0
    W, H = int(3840 * ARGS.scale), int(2160 * ARGS.scale)
    active = [q for q in cues.CUES if q["f0"] <= f <= q["f1"]]
    if not active:
        shutil.copyfile(ARGS.blank, out)
        return 0
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for q in active:
        c = O.Canvas(W, H)
        t = (f - q["f0"]) / cues.FPS
        q["fn"](c, t, f)
        layer = c.result()
        fo = q["fade_out"] * cues.FPS
        k = min(1.0, (q["f1"] + 1 - f) / fo) if fo > 0 else 1.0
        if k < 1.0:
            a = layer.getchannel("A").point(lambda v: int(v * O.ease(k)))
            layer.putalpha(a)
        img.alpha_composite(layer)
    img.save(out, compress_level=4)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_overlay"))
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=TOTAL)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=min(60, max(1, (os.cpu_count() or 2) - 2)),
                    help="parallel processes (capped at 60 for Windows); each needs ~0.5 GB RAM at 4K")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only-active", action="store_true", help="skip empty frames (preview)")
    args = ap.parse_args()
    args.workers = min(60, args.workers)
    os.makedirs(args.out, exist_ok=True)
    from PIL import Image
    args.blank = os.path.join(args.out, "_blank.png")
    Image.new("RGBA", (int(3840 * args.scale), int(2160 * args.scale)), (0, 0, 0, 0)).save(args.blank)
    import cues as _c
    frames = list(range(args.start, args.end + 1))
    if args.only_active:
        frames = [f for f in frames if any(q["f0"] <= f <= q["f1"] for q in _c.CUES)]
    t0 = time.time()
    done = 0
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for k, r in enumerate(pool.imap_unordered(render, frames, chunksize=4)):
            done += r
            if k % 200 == 0:
                print(f"{k}/{len(frames)} frames  ({time.time() - t0:.0f}s)", flush=True)
    print(f"finished {len(frames)} frames, {done} drawn, {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
