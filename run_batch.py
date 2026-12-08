"""Run many Universe 25 worlds in parallel and summarise them.

Experiment A (replica): genes frozen, parameters calibrated to Calhoun 1973.
Experiment B (evolution): same parameters, genes inherited with mutation.

Usage:
  python run_batch.py --exp A --seeds 100
  python run_batch.py --exp B --seeds 300
Options: --workers (default min(60, cores)), --days 1800, --start 1, --no-detail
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
from u25.reference import MILESTONES  # noqa: E402

PARAMS_FILE = os.path.join(HERE, "calibrated_params.json")


def load_params(exp):
    p = json.load(open(PARAMS_FILE)) if os.path.exists(PARAMS_FILE) else {}
    p["gene_mode"] = 1 if exp == "B" else 0
    return p


def _job(args):
    seed, days, p, out_dir, detail = args
    t = time.time()
    r = run.run_one(seed, days=days, p=p)
    run.save_run(r, out_dir, full=detail)
    m = metrics.metrics(r)
    m["seed"] = seed
    m["seconds"] = round(time.time() - t, 2)
    m["score_vs_calhoun"] = metrics.score(m)
    m["cap_hit"] = r["cap_hit"]
    return m, r["stats"][:, core.STAT_NAMES.index("N_weaned")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["A", "B"], default="A")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--days", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--no-detail", action="store_true")
    args = ap.parse_args()

    workers = max(1, min(60, args.workers))  # Windows multiprocessing handle limit
    p = load_params(args.exp)
    name = "A_replica" if args.exp == "A" else "B_evolution"
    out_dir = os.path.join(HERE, "output", name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Experiment {name}: {args.seeds} worlds x {args.days} days, {workers} workers")
    print("compiling...", flush=True)
    run.run_one(0, days=5, p=p)  # compile once (Numba cache) before forking workers

    seeds = list(range(args.start, args.start + args.seeds))
    tasks = [(s, args.days, p, out_dir, not args.no_detail) for s in seeds]
    t0 = time.time()
    rows, curves = [], {}
    with mp.Pool(workers) as pool:
        for k, (m, curve) in enumerate(pool.imap_unordered(_job, tasks), 1):
            rows.append(m)
            curves[m["seed"]] = curve
            if k % max(1, len(tasks) // 20) == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} done  ({time.time()-t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: r["seed"])
    keys = list(rows[0].keys())
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    C = np.array([curves[s] for s in sorted(curves)])
    np.save(os.path.join(out_dir, "population_curves.npy"), C)
    json.dump({"exp": args.exp, "params": p, "seeds": seeds, "days": args.days},
              open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)

    # outcome counts
    ext = sum(1 for r in rows if r["extinction_day"] >= 0)
    births_stop = sum(1 for r in rows if 0 <= r["last_surviving_birth_day"] < args.days - 100)
    print(f"\nWorlds where births stopped for good: {births_stop}/{len(rows)}")
    print(f"Worlds fully extinct by day {args.days}: {ext}/{len(rows)}")
    med = {k: float(np.nanmedian([r[k] for r in rows])) for k in metrics.TARGETS + ["doubling_days_phase_B"]}
    print("\nMedian across worlds vs Calhoun 1973:")
    for k, v in med.items():
        print(f"  {k:32s} sim {v:9.2f}   Calhoun {MILESTONES[k]}")

    try:
        from plot_results import plot_experiment
        plot_experiment(out_dir)
        print(f"\nPlots written to {out_dir}")
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print(f"Total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    mp.freeze_support()
    main()
