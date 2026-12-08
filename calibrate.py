"""Random-search calibration of the frozen-gene replica against Calhoun (1973).

Usage:  python calibrate.py --configs 400 --seeds 4 --workers 60
Writes output/calibration/results.jsonl and best_params.json
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from u25 import run, metrics  # noqa: E402

SPACE = {  # name: (low, high, log-scale?)
    "conc_base": (0.08, 0.30, True),
    "pup_base_mort": (0.002, 0.02, True),
    "comp_dis": (1.5, 9.0, False),
    "comp_model": (2.0, 12.0, False),
        "h_w": (0.002, 0.02, True),
    "spread_at": (0.5, 1.0, False),
    "thr_ab": (0.8, 3.0, False),
    "c_fw": (0.35, 0.55, False),
    "litter_mean": (5.0, 6.5, False),
    "p_ff": (0.03, 0.15, True),
    "j_ok": (2.0, 10.0, False),
    "dis_contact": (0.3, 3.0, True),
    "mstress_w": (0.0, 1.0, False),
    "thr_fwd": (1.5, 4.0, False),
    "conc_thr": (0.3, 4.0, False),
    "conc_w": (0.5, 2.0, False),
    "c_beaut": (0.25, 0.45, False),
    "comp_k0": (2.0, 5.0, False),
}


def sample(rng, base):
    p = dict(base)
    for k, (lo, hi, lg) in SPACE.items():
        if lg:
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            p[k] = float(rng.uniform(lo, hi))
    return p


def perturb(rng, p, scale=0.15):
    q = dict(p)
    for k, (lo, hi, lg) in SPACE.items():
        if lg:
            v = np.exp(np.log(q[k]) + rng.normal() * scale * (np.log(hi) - np.log(lo)))
        else:
            v = q[k] + rng.normal() * scale * (hi - lo)
        q[k] = float(np.clip(v, lo, hi))
    return q


def job(args):
    cid, p, seed = args
    r = run.run_one(seed, days=1500, p=p)
    m = metrics.metrics(r)
    return cid, seed, m, metrics.score(m)


def evaluate(pool, configs, seeds):
    tasks = [(cid, p, s) for cid, p in configs for s in seeds]
    acc = {}
    for cid, seed, m, sc in pool.imap_unordered(job, tasks):
        acc.setdefault(cid, []).append((m, sc))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--refine", type=int, default=3, help="refinement rounds")
    ap.add_argument("--workers", type=int, default=min(60, os.cpu_count() or 1))
    ap.add_argument("--base", default="", help="json file of starting params")
    ap.add_argument("--local", action="store_true", help="search around --base instead of uniformly")
    args = ap.parse_args()
    out = os.path.join("output", "calibration")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(12345)
    base = {"c_beaut": 0.35, "fw_conc": 0.0, "comp_noise": 0.3}
    if args.base:
        base.update(json.load(open(args.base)))
    seeds = list(range(1001, 1001 + args.seeds))
    workers = max(1, min(60, args.workers))  # Windows: stay under the 61-handle limit
    t0 = time.time()
    results = []
    with mp.Pool(workers) as pool:
        if args.local:
            configs = [(i, perturb(rng, dict(sample(rng, {}), **base), 0.08)) for i in range(args.configs)]
        else:
            configs = [(i, sample(rng, base)) for i in range(args.configs)]
        configs[0] = (0, dict(base, **{k: v for k, v in base.items()}))
        for rnd in range(args.refine + 1):
            acc = evaluate(pool, configs, seeds)
            for cid, p in configs:
                sc = float(np.mean([x[1] for x in acc[cid]]))
                ms = {k: float(np.mean([x[0].get(k, np.nan) for x in acc[cid]])) for k in acc[cid][0][0]}
                results.append(dict(round=rnd, score=sc, params=p, metrics=ms))
            results.sort(key=lambda r: r["score"])
            print(f"round {rnd}: best {results[0]['score']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            top = results[:max(4, args.configs // 10)]
            nid = 100000 * (rnd + 1)
            configs = [(nid + j, perturb(rng, top[j % len(top)]["params"], 0.12 / (rnd + 1)))
                       for j in range(max(8, args.configs // 2))]
    with open(os.path.join(out, "results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    best = results[0]
    json.dump(best["params"], open(os.path.join(out, "best_params.json"), "w"), indent=1)
    print(json.dumps(best["metrics"], indent=1))
    print("score", best["score"])


if __name__ == "__main__":
    main()
