"""Transfer test: move mice out of a collapsing Universe 25 into an empty one.

Mirrors the real follow-up: Phase D mice moved to new, uncrowded habitats did
not recover normal social or reproductive behaviour (Calhoun / Marsden).

For each world (replica rules, fwd_recover = 0) we stop at --day, sample adults,
and start a fresh, calm universe with them (no Phase A turmoil):
  group : 8 females + 8 males taken from the old colony   (like Calhoun's transfers)
  pair  : the same 8 females + 8 healthy, normally reared males (like Terman's
          pairing tests with deermice)
Each new universe runs under both withdrawal rules:
  permanent  (fwd_recover = 0)      and   comeback (fwd_recover = --rec)

Usage: python run_transfer.py --worlds 200 --workers 60
Output: output/D_transfer/transfer_results.csv and printed summary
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
from u25 import run, core  # noqa: E402

FEM_TYPES = ["active", "withdrawn_competent", "withdrawn_incompetent", "incompetent_other"]


def female_type(role, comp, c_fw):
    if comp < c_fw:
        return 2 if role == core.R_FWD else 3
    return 1 if role == core.R_FWD else 0


def _job(args):
    seed, day, rec, new_days, p = args
    rng = np.random.default_rng(seed * 7919 + 1)
    src = run.run_one(seed, days=day, p=dict(p, fwd_recover=0.0))
    A = src["agents"]
    age = day - A["birth"]
    alive = (A["alive_at_end"] == 1) & (age >= 42)
    F = np.nonzero(alive & (A["sex"] == 0))[0]
    M = np.nonzero(alive & (A["sex"] == 1))[0]
    out = []
    if len(F) < 8 or len(M) < 8:
        return out
    fi = rng.choice(F, 8, replace=False)
    mi = rng.choice(M, 8, replace=False)
    c_fw = p.get("c_fw", 0.3)
    ftype = [female_type(A["role"][i], A["competence"][i], c_fw) for i in fi]
    fertile = [int(age[i] < p.get("menopause_age", 560)) for i in fi]
    base_f = dict(sex=np.zeros(8, np.int8), age=age[fi], comp=A["competence"][fi],
                  role=A["role"][fi], genes=A["genes"][fi])
    healthy_m = dict(sex=np.ones(8, np.int8), age=np.full(8, 100), comp=np.full(8, 0.9),
                     role=np.full(8, core.R_OWNER, np.int8), genes=rng.normal(size=(8, 7)))
    old_m = dict(sex=np.ones(8, np.int8), age=age[mi], comp=A["competence"][mi],
                 role=A["role"][mi], genes=A["genes"][mi])
    for variant, males in (("group", old_m), ("pair", healthy_m)):
        init = {k: np.concatenate([base_f[k], males[k]]) for k in base_f}
        for rule, r in (("permanent", 0.0), ("comeback", rec)):
            q = dict(p, fwd_recover=r, nov0=0.0)
            res = run.run_one(seed + 100000, days=new_days, p=q, init=init)
            B = res["agents"]
            weaned = (B["birth"] >= 0) & (B["max_role"] >= core.R_JUV)
            moms = B["mother"][weaned]
            bred = [int(np.any(moms == k)) for k in range(8)]
            out.append(dict(seed=seed, day=day, variant=variant, rule=rule,
                            weaned_young=int(weaned.sum()), any_young=int(weaned.sum() > 0),
                            n_fertile_age=int(sum(fertile)),
                            **{f"n_{t}": int(sum(1 for x in ftype if x == k)) for k, t in enumerate(FEM_TYPES)},
                            **{f"bred_{t}": int(sum(b for b, x in zip(bred, ftype) if x == k)) for k, t in enumerate(FEM_TYPES)},
                            males_old_roles=",".join(core.ROLE_NAMES[x] for x in A["role"][mi]) if variant == "group" else "healthy"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=200)
    ap.add_argument("--day", type=int, default=800, help="day of transfer (Phase D)")
    ap.add_argument("--rec", type=float, default=0.005, help="comeback rate for the comeback rule")
    ap.add_argument("--new-days", type=int, default=400)
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    args = ap.parse_args()
    workers = max(1, min(60, args.workers))
    p = json.load(open(os.path.join(HERE, "calibrated_params.json")))
    out_dir = os.path.join(HERE, "output", "D_transfer")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Transfer test: {args.worlds} worlds, transfer on day {args.day}, {workers} workers")
    run.run_one(0, days=5, p=p)
    tasks = [(s, args.day, args.rec, args.new_days, p) for s in range(1, args.worlds + 1)]
    rows = []
    t0 = time.time()
    with mp.Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, tasks), 1):
            rows += r
            if k % max(1, len(tasks) // 10) == 0:
                print(f"  {k}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["seed"], r["variant"], r["rule"]))
    with open(os.path.join(out_dir, "transfer_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nNew universes that produced at least one weaned young (within", args.new_days, "days):")
    for variant in ("group", "pair"):
        for rule in ("permanent", "comeback"):
            R = [r for r in rows if r["variant"] == variant and r["rule"] == rule]
            share = 100 * np.mean([r["any_young"] for r in R])
            young = np.median([r["weaned_young"] for r in R])
            print(f"  {variant:5s} / {rule:9s}: {share:5.1f}%   median young {young:.0f}")
            for t in FEM_TYPES:
                n = sum(r[f"n_{t}"] for r in R)
                b = sum(r[f"bred_{t}"] for r in R)
                if n:
                    print(f"        {t:24s} {b:4d}/{n:<4d} females raised young ({100*b/n:.0f}%)")
    print(f"\nSaved {os.path.join(out_dir, 'transfer_results.csv')}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    mp.freeze_support()
    main()
