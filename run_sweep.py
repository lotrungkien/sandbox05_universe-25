"""Experiment C: what makes Universe 25 irreversible?

Same calibrated replica, same seeds. The only thing that changes is
fwd_recover = daily chance that a socially competent female who withdrew
because of stress comes back once things are calm.
  0      -> withdrawal is permanent (the replica, Experiment A)
  > 0    -> mothers can come back

Usage:  python run_sweep.py --seeds 100 --workers 60
Output: output/C_comeback/  (summary.csv, curves_*.npy, comeback_overview.png)
"""
import argparse
import csv
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from u25 import run, metrics, core  # noqa: E402

VALUES = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def _job(args):
    seed, rec, days, p, out_dir, detail = args
    q = dict(p, fwd_recover=rec, gene_mode=0)
    r = run.run_one(seed, days=days, p=q)
    if detail:
        run.save_run(r, os.path.join(out_dir, f"rec_{rec:.4f}"), full=True)
    m = metrics.metrics(r)
    m.update(seed=seed, fwd_recover=rec, cap_hit=r["cap_hit"])
    m["survived"] = int(m["last_surviving_birth_day"] >= days - 100)
    return m, r["stats"][:, core.STAT_NAMES.index("N_weaned")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--days", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--values", default=",".join(str(v) for v in VALUES))
    ap.add_argument("--detail", action="store_true", help="also save events/agents per world (large)")
    args = ap.parse_args()
    workers = max(1, min(60, args.workers))  # Windows multiprocessing handle limit
    vals = [float(v) for v in args.values.split(",")]
    p = json.load(open(os.path.join(HERE, "calibrated_params.json")))
    out_dir = os.path.join(HERE, "output", "C_comeback")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Experiment C: {len(vals)} settings x {args.seeds} worlds, {workers} workers")
    run.run_one(0, days=5, p=p)  # compile once before workers start
    tasks = [(s, v, args.days, p, out_dir, args.detail)
             for v in vals for s in range(1, args.seeds + 1)]
    t0 = time.time()
    rows, curves = [], {v: {} for v in vals}
    with mp.Pool(workers) as pool:
        for k, (m, c) in enumerate(pool.imap_unordered(_job, tasks), 1):
            rows.append(m)
            curves[m["fwd_recover"]][m["seed"]] = c
            if k % max(1, len(tasks) // 20) == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}  ({time.time()-t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r["fwd_recover"], r["seed"]))
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for v in vals:
        np.save(os.path.join(out_dir, f"curves_{v:.4f}.npy"),
                np.array([curves[v][s] for s in sorted(curves[v])]))
    json.dump({"values": vals, "seeds": args.seeds, "days": args.days, "params": p},
              open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)

    print("\nfwd_recover  survived  extinct  median N day 1000  median N day 1800")
    for v in vals:
        R = [r for r in rows if r["fwd_recover"] == v]
        C = np.array([curves[v][s] for s in sorted(curves[v])])
        print(f"  {v:8.4f}   {sum(r['survived'] for r in R):3d}/{len(R)}   "
              f"{sum(r['extinction_day'] >= 0 for r in R):3d}/{len(R)}   "
              f"{np.median(C[:, 1000]):8.0f}          {np.median(C[:, -1]):8.0f}")
    try:
        from plot_results import plot_comeback
        plot_comeback(out_dir)
        print(f"\nPlot: {os.path.join(out_dir, 'comeback_overview.png')}")
    except Exception as e:
        print("plot skipped:", e)
    print(f"Total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()
    main()
