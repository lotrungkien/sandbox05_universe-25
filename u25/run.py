"""Run one universe and save its results."""
import json
import os
import time

import numpy as np

from . import core, params, world

AGENT_FIELDS = ["sex", "birth", "death", "death_cause", "max_role", "role", "mother",
                "father", "competence", "n_weaned_offspring", "n_conceptions",
                "fights_won", "times_attacked", "home_cell", "genes", "alive_at_end",
                "early_weaned"]

_W = None


def _world():
    global _W
    if _W is None:
        _W = world.build_world()
    return _W


def run_one(seed, days=1800, p=None, cap=60000, maxe=600000, init=None, rec_days=None, rec_cap=12000000):
    """init: optional dict of arrays (sex, age, comp, role, genes) for a
    transferred population; default = Calhoun's 8 founders."""
    w = _world()
    par = params.to_array(p)
    if init is None:
        init = dict(sex=np.zeros(0, np.int8), age=np.zeros(0, np.int32),
                    comp=np.zeros(0, np.float64), role=np.zeros(0, np.int8),
                    genes=np.zeros((0, 7), np.float64))
    flags = np.zeros(days if rec_days else 0, np.int8)
    if rec_days:
        for d in rec_days:
            if 0 <= d < days:
                flags[d] = 1
        rc, fc = rec_cap, 2000000
    else:
        rc, fc = 0, 0
    rbuf = (np.zeros(rc, np.int32), np.zeros(rc, np.int32), np.zeros(rc, np.int16),
            np.zeros(rc, np.int8), np.zeros(rc, np.uint8))
    fbuf = (np.zeros(fc, np.int32), np.zeros(fc, np.int32), np.zeros(fc, np.int32), np.zeros(fc, np.int16))
    stats, ev, agents, lsb, lc, stopped, ne, nrec, nfx = core.simulate(
        par, int(seed), int(days), int(cap), int(maxe),
        w["node_type"], w["node_cell"], w["node_level"], w["comfort"], w["hardcap"],
        w["cell_tiles"], w["cell_boxes"], w["cell_hop"], w["cell_wat"],
        w["inner"], w["pool"],
        np.asarray(init["sex"], np.int8), np.asarray(init["age"], np.int32),
        np.asarray(init["comp"], np.float64), np.asarray(init["role"], np.int8),
        np.asarray(init["genes"], np.float64).reshape(-1, 7),
        flags, *rbuf, *fbuf)
    replay = None
    if rec_days:
        replay = dict(tick=rbuf[0][:nrec], id=rbuf[1][:nrec], node=rbuf[2][:nrec],
                      role=rbuf[3][:nrec], stress=rbuf[4][:nrec],
                      fx_tick=fbuf[0][:nfx], fx_attacker=fbuf[1][:nfx], fx_victim=fbuf[2][:nfx],
                      fx_node=fbuf[3][:nfx], overflow=int(nrec >= rc))
    return dict(stats=stats, events=ev, agents=dict(zip(AGENT_FIELDS, agents)),
                last_surviving_birth=int(lsb), last_conception=int(lc),
                cap_hit=int(stopped), n_events=int(ne), seed=int(seed), replay=replay,
                params=params.defaults() | (p or {}))


def save_run(res, out_dir, full=True):
    os.makedirs(out_dir, exist_ok=True)
    tag = f"seed_{res['seed']:05d}"
    np.savez_compressed(os.path.join(out_dir, tag + "_stats.npz"), stats=res["stats"],
                        names=np.array(core.STAT_NAMES))
    if full:
        np.savez_compressed(os.path.join(out_dir, tag + "_detail.npz"), events=res["events"],
                            **{"agent_" + k: v for k, v in res["agents"].items()})
    meta = {k: res[k] for k in ("seed", "last_surviving_birth", "last_conception",
                                "cap_hit", "n_events", "params")}
    with open(os.path.join(out_dir, tag + "_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t = time.time()
    r = run_one(seed)
    print("seconds", round(time.time() - t, 1))
