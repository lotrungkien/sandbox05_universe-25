"""Export per-tick replay data (for Blender) for one story seed.

For each rule (permanent / comeback 0.5% / comeback 5%) the world is re-run and
every mouse's node, role and stress is recorded every 30 min on the story days,
plus every attack. Worlds are deterministic, so this matches the E_story runs.

Usage: python export_replay.py --seed 41 --mouse 144
Output: output/F_replay/seed_00041/<rule>.npz  and  story_days.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from u25 import run, core, world  # noqa: E402

RULES = [("permanent", 0.0), ("comeback_0.5pct", 0.005), ("comeback_5pct", 0.05)]
BASE_DAYS = [0, 1, 104, 105, 200, 250, 315, 450, 560, 561, 700, 900, 1000, 1200, 1300, 1450, 1600, 1799]


def key_days(res, mouse):
    ev = res["events"]
    days = set()
    mine = ev[((ev[:, 1] == core.E_ROLE) & (ev[:, 2] == mouse)) |
              ((ev[:, 1] == core.E_LITTER) & (ev[:, 2] == mouse)) |
              ((ev[:, 1] == core.E_ABANDON) & (ev[:, 2] == mouse)) |
              ((ev[:, 1] == core.E_WEAN) & (ev[:, 3] == mouse))]
    for d in mine[:, 0]:
        days.update([int(d), int(d) + 1])
    A = res["agents"]
    if 0 <= A["death"][mouse]:
        days.add(int(A["death"][mouse]) - 1)
    return days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--mouse", type=int, default=144)
    ap.add_argument("--extra-days", default="", help="comma list of extra days to record")
    args = ap.parse_args()
    p = json.load(open(os.path.join(HERE, "calibrated_params.json")))
    out = os.path.join(HERE, "output", "F_replay", f"seed_{args.seed:05d}")
    os.makedirs(out, exist_ok=True)
    w = world.build_world()
    extra = [int(x) for x in args.extra_days.split(",") if x]
    story = {}
    for name, v in RULES:
        q = dict(p, fwd_recover=v)
        first = run.run_one(args.seed, days=1800, p=q)          # find the days that matter
        days = sorted(set(BASE_DAYS) | key_days(first, args.mouse) | set(extra))
        days = [d for d in days if 0 <= d < 1800]
        r = run.run_one(args.seed, days=1800, p=q, rec_days=days)
        assert np.array_equal(first["stats"], r["stats"]), "recording changed the run"
        R, A = r["replay"], r["agents"]
        np.savez_compressed(
            os.path.join(out, f"{name}.npz"),
            tick=R["tick"], id=R["id"], node=R["node"], role=R["role"], stress=R["stress"],
            fx_tick=R["fx_tick"], fx_attacker=R["fx_attacker"], fx_victim=R["fx_victim"], fx_node=R["fx_node"],
            events=r["events"], stats=r["stats"], stat_names=np.array(core.STAT_NAMES),
            **{"agent_" + k: val for k, val in A.items()},
            node_pos=w["pos"], node_type=w["node_type"], node_cell=w["node_cell"],
            node_level=w["node_level"], role_names=np.array(core.ROLE_NAMES),
            ticks_per_day=int(p.get("tpd", 48)))
        story[name] = dict(days=days, rows=int(len(R["tick"])), attacks=int(len(R["fx_tick"])),
                           overflow=R["overflow"])
        print(f"  {name}: {len(days)} days recorded, {len(R['tick'])} rows, {len(R['fx_tick'])} attacks")
    story["mouse"] = args.mouse
    story["notes"] = ("tick = day*48 + t (t=0..47, 30 min each; t>=24 is the dark/active phase). "
                      "node -> node_pos (metres, z up). role names in role_names. "
                      "stress is stress*40 clipped to 255.")
    json.dump(story, open(os.path.join(out, "story_days.json"), "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
