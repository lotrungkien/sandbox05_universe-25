"""'Same universe, two fates': pick story seeds and export full detail.

Step 1 (scan): run seeds under three rules and find worlds where
    permanent (0)        -> dies out
    comeback 0.5%/day    -> survives
    comeback 5%/day      -> survives only after a deep 'lost generation' dip (or dies)
Because comeback decisions use their own random stream, each pair of worlds is
identical, mouse for mouse, until the day the first mother comes back.

Step 2 (export): for the chosen seeds, save events/agents for all three rules,
a comparison plot, and candidate characters (characters.json).

Usage:
  python export_story.py --scan 200 --pick 5 --workers 60
  python export_story.py --seeds 93,137      (export specific seeds only)
"""
import argparse
import json
import os
import sys
import multiprocessing as mp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from u25 import run, core, metrics  # noqa: E402

RULES = [("permanent", 0.0), ("comeback_0.5pct", 0.005), ("comeback_5pct", 0.05)]
N = core.STAT_NAMES


def _params():
    return json.load(open(os.path.join(HERE, "calibrated_params.json")))


def _scan(seed):
    p = _params()
    out = {"seed": seed}
    curves = {}
    for name, v in RULES:
        r = run.run_one(seed, days=1800, p=dict(p, fwd_recover=v))
        m = metrics.metrics(r)
        c = r["stats"][:, N.index("N_weaned")]
        curves[name] = c
        out[name + "_survived"] = int(m["last_surviving_birth_day"] >= 1700)
        out[name + "_trough"] = int(c[600:].min())
        if v > 0:
            ev = r["events"]
            rc = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 3] == core.R_FWD) & (ev[:, 4] == core.R_FEM)]
            out[name + "_first_comeback"] = int(rc[0, 0]) if len(rc) else -1
    out["contrast"] = out["comeback_0.5pct_trough"] - out["comeback_5pct_trough"]
    return out


def _owner_tenures(ev, A, end_day):
    tk = ev[ev[:, 1] == core.E_TAKEOVER]
    best = []
    for k, e in enumerate(tk):
        day, cell, new = e[0], e[2], e[3]
        later = tk[(tk[:, 2] == cell) & (tk[:, 0] > day)]
        stop = later[0, 0] if len(later) else end_day
        d = A["death"][new]
        if d >= 0:
            stop = min(stop, d)
        best.append((stop - day, int(new), int(cell), int(day), int(stop)))
    best.sort(reverse=True)
    return best


def characters(res, rule):
    ev, A = res["events"], res["agents"]
    end = len(res["stats"]) - 1
    life = np.where(A["death"] >= 0, A["death"], end) - np.maximum(A["birth"], 0)
    ch = {}
    ten = _owner_tenures(ev, A, end)
    if ten:
        t, i, c, a, b = ten[0]
        ch["landlord"] = dict(id=i, cell=c, from_day=a, to_day=b, days=int(t),
                              note="territorial male who held one wall cell longest")
    beaut = np.nonzero(A["max_role"] == core.R_BEAUT)[0]
    if len(beaut):
        i = int(beaut[np.argmax(life[beaut])])
        ch["beautiful_one"] = dict(id=i, born=int(A["birth"][i]), died=int(A["death"][i]),
                                   note="longest-lived 'beautiful one'")
    victims = np.nonzero((A["sex"] == 1) & (A["times_attacked"] > 0))[0]
    if len(victims):
        i = int(victims[np.argmax(A["times_attacked"][victims])])
        ch["punching_bag"] = dict(id=i, attacked=int(A["times_attacked"][i]), born=int(A["birth"][i]),
                                  note="male attacked most often")
    wean = ev[ev[:, 1] == core.E_WEAN]
    if len(wean):
        last = wean[np.argmax(A["birth"][wean[:, 2]])]
        ch["last_weaned"] = dict(id=int(last[2]), mother=int(last[3]), born=int(A["birth"][last[2]]),
                                 weaned_day=int(last[0]), note="last young to survive to weaning")
    # Phase-B mother: competent female born before day 300 who later withdrew
    wd = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 3] == core.R_FEM) & (ev[:, 4] == core.R_FWD)]
    cand = [(int(A["n_weaned_offspring"][e[2]]), int(e[2]), int(e[0])) for e in wd
            if A["birth"][e[2]] < 300 and A["competence"][e[2]] >= 0.6]
    if cand:
        n, i, d = max(cand)
        ch["phase_B_mother"] = dict(id=i, born=int(A["birth"][i]), withdrew_day=d, young_raised=n,
                                    note="good mother from the boom years who later gave up")
    if rule != "permanent":
        rc = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 3] == core.R_FWD) & (ev[:, 4] == core.R_FEM)]
        for e in rc:
            i, d = int(e[2]), int(e[0])
            kids = wean[(wean[:, 3] == i) & (A["birth"][wean[:, 2]] > d)]
            if len(kids):
                ch["returning_mother"] = dict(id=i, returned_day=d, born=int(A["birth"][i]),
                                              young_after_return=int(len(kids)),
                                              first_young_weaned_day=int(kids[0, 0]),
                                              note="first mother who came back and raised young")
                break
    return ch


def export(seed, out_root):
    p = _params()
    out_dir = os.path.join(out_root, f"seed_{seed:05d}")
    os.makedirs(out_dir, exist_ok=True)
    allc = {}
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = {"permanent": "#3b0f4f", "comeback_0.5pct": "#1f9e89", "comeback_5pct": "#e3c414"}
    first = None
    for name, v in RULES:
        r = run.run_one(seed, days=1800, p=dict(p, fwd_recover=v))
        run.save_run(r, os.path.join(out_dir, name), full=True)
        allc[name] = characters(r, name)
        c = r["stats"][:, N.index("N_weaned")]
        ax.plot(c, color=colors[name], lw=2, label=name)
        if v > 0:
            ev = r["events"]
            rc = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 3] == core.R_FWD) & (ev[:, 4] == core.R_FEM)]
            if len(rc):
                first = int(rc[0, 0]) if first is None else min(first, int(rc[0, 0]))
    if first is not None:
        ax.axvline(first, color="#999", ls="--")
        ax.annotate(f"day {first}: first mother comes back\n(worlds identical before this)",
                    (first, 200), fontsize=8, color="#555")
    ax.set_title(f"Seed {seed}: same universe, different rule for giving up")
    ax.set_xlabel("day")
    ax.set_ylabel("weaned mice")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "two_fates.png"), dpi=130)
    plt.close(fig)
    json.dump(allc, open(os.path.join(out_dir, "characters.json"), "w"), indent=1)
    print(f"  exported seed {seed} -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, default=200)
    ap.add_argument("--pick", type=int, default=5)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    args = ap.parse_args()
    workers = max(1, min(60, args.workers))
    out_root = os.path.join(HERE, "output", "E_story")
    os.makedirs(out_root, exist_ok=True)
    run.run_one(0, days=5, p=_params())
    if args.seeds:
        chosen = [int(s) for s in args.seeds.split(",")]
    else:
        print(f"Scanning {args.scan} seeds x 3 rules ...")
        with mp.Pool(workers) as pool:
            rows = pool.map(_scan, range(1, args.scan + 1))
        json.dump(rows, open(os.path.join(out_root, "scan.json"), "w"), indent=1)
        good = [r for r in rows if r["permanent_survived"] == 0 and r["comeback_0.5pct_survived"] == 1]
        good.sort(key=lambda r: (-r["contrast"], -r["comeback_0.5pct_first_comeback"]))
        print(f"{len(good)} seeds: dies when giving up is permanent, lives with a 0.5% door")
        for r in good[:args.pick]:
            print(f"  seed {r['seed']}: first comeback day {r['comeback_0.5pct_first_comeback']}, "
                  f"trough 0.5% {r['comeback_0.5pct_trough']}, trough 5% {r['comeback_5pct_trough']} "
                  f"({'survives' if r['comeback_5pct_survived'] else 'dies'} at 5%)")
        chosen = [r["seed"] for r in good[:args.pick]]
    with mp.Pool(min(workers, len(chosen))) as pool:
        pool.starmap(export, [(s, out_root) for s in chosen])
    print("Done. See output/E_story/seed_*/two_fates.png and characters.json")


if __name__ == "__main__":
    mp.freeze_support()
    main()
