"""Plots for a batch: population vs Calhoun milestones, roles over time, competence."""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from u25 import core  # noqa: E402
from u25.reference import MILESTONES as M  # noqa: E402

N = core.STAT_NAMES
CAL_POINTS = [(104, 8, "first litters"), (315, M["N_day_315"], "end Phase B"),
              (560, M["peak_N"], "peak"), (736, M["N_day_736"], ""),
              (1444, M["survivors_day_1444"], "122 survivors")]


def plot_experiment(out_dir):
    C = np.load(os.path.join(out_dir, "population_curves.npy"))
    days = np.arange(C.shape[1])
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    a = ax[0, 0]
    for c in C[:50]:
        a.plot(days, c, color="#999", lw=0.5, alpha=0.4)
    a.plot(days, np.median(C, 0), color="#1f4e79", lw=2.5, label="simulation (median)")
    a.fill_between(days, np.percentile(C, 10, 0), np.percentile(C, 90, 0), color="#1f4e79", alpha=0.15,
                   label="10-90% of worlds")
    for d, n, lab in CAL_POINTS:
        a.plot(d, n, "o", color="#c0392b", ms=8)
        if lab:
            a.annotate(lab, (d, n), textcoords="offset points", xytext=(6, 6), fontsize=8, color="#c0392b")
    a.plot([], [], "o", color="#c0392b", label="Calhoun 1973")
    for x in (104, 315, 560):
        a.axvline(x, color="#ccc", ls="--", lw=0.8)
    a.set_title("Weaned population")
    a.set_xlabel("day after colonization")
    a.legend(fontsize=8)

    a = ax[0, 1]
    a.semilogy(days, np.maximum(np.median(C, 0), 1), color="#1f4e79", lw=2)
    for d, n, lab in CAL_POINTS:
        a.plot(d, n, "o", color="#c0392b")
    a.set_title("Weaned population (log scale)")
    a.set_xlabel("day")

    # median seed detail
    finals = C[:, min(736, C.shape[1] - 1)]
    files = sorted(glob.glob(os.path.join(out_dir, "seed_*_stats.npz")))
    if files:
        order = np.argsort(finals)
        info = json.load(open(os.path.join(out_dir, "run_info.json")))
        seeds = info["seeds"]
        med_seed = seeds[order[len(order) // 2]]
        S = np.load(os.path.join(out_dir, f"seed_{med_seed:05d}_stats.npz"))["stats"]
        a = ax[1, 0]
        for k, col in [("owners", "#8e44ad"), ("subs", "#2980b9"), ("floor", "#e67e22"),
                       ("withdrawn", "#7f8c8d"), ("beautiful", "#16a085"),
                       ("females", "#c0392b"), ("withdrawn_f", "#e8a0a0"), ("N_juv", "#f1c40f")]:
            a.plot(S[:, 0], S[:, N.index(k)], label=k, color=col)
        a.set_title(f"Social roles over time (median world, seed {med_seed})")
        a.set_xlabel("day")
        a.legend(fontsize=7, ncol=2)

        a = ax[1, 1]
        comp = S[:, N.index("mean_comp_matured")].copy()
        comp[comp < 0] = np.nan
        k = 15
        sm = np.array([np.nanmean(comp[max(0, i - k):i + k]) if np.isfinite(comp[max(0, i - k):i + k]).any() else np.nan
                       for i in range(len(comp))])
        a.plot(S[:, 0], sm, color="#16a085", label="social competence of mice coming of age")
        a2 = a.twinx()
        lit = np.convolve(S[:, N.index("litters")], np.ones(30), "same")
        wn = np.convolve(S[:, N.index("weaned")], np.ones(30), "same")
        a2.plot(S[:, 0], lit, color="#c0392b", alpha=0.6, label="litters / 30 d")
        a2.plot(S[:, 0], wn, color="#2c3e50", alpha=0.6, label="weaned / 30 d")
        a.set_ylim(0, 1)
        a.set_title("Learned competence vs reproduction (median world)")
        a.set_xlabel("day")
        a.legend(loc="upper right", fontsize=7)
        a2.legend(loc="center right", fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "overview.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot_experiment(sys.argv[1])


def plot_comeback(out_dir):
    import csv
    info = json.load(open(os.path.join(out_dir, "run_info.json")))
    vals = info["values"]
    rows = list(csv.DictReader(open(os.path.join(out_dir, "summary.csv"))))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    a = ax[0]
    cmap = plt.get_cmap("viridis")
    for k, v in enumerate(vals):
        C = np.load(os.path.join(out_dir, f"curves_{v:.4f}.npy"))
        lab = "permanent (replica)" if v == 0 else f"comeback {v*100:g}%/day"
        a.plot(np.arange(C.shape[1]), np.median(C, 0), color=cmap(k / max(1, len(vals) - 1)),
               lw=3 if v == 0 else 1.6, label=lab)
    for d, n, lab in CAL_POINTS:
        a.plot(d, n, "o", color="#c0392b", ms=7)
    a.plot([], [], "o", color="#c0392b", label="Calhoun 1973")
    a.set_title("Median population: can stressed mothers come back?")
    a.set_xlabel("day after colonization")
    a.set_ylabel("weaned mice")
    a.legend(fontsize=8)

    a = ax[1]
    surv = [np.mean([int(r["survived"]) for r in rows if float(r["fwd_recover"]) == v]) * 100 for v in vals]
    xs = np.arange(len(vals))
    a.bar(xs, surv, color=[cmap(k / max(1, len(vals) - 1)) for k in range(len(vals))])
    for x, s in zip(xs, surv):
        a.text(x, s + 1.5, f"{s:.0f}%", ha="center", fontsize=9)
    a.set_xticks(xs)
    a.set_xticklabels(["0\n(replica)"] + [f"{v*100:g}%" for v in vals[1:]])
    a.set_ylim(0, 110)
    a.set_xlabel("daily chance a stress-withdrawn mother returns when calm")
    a.set_ylabel("% of worlds still breeding at day 1700+")
    a.set_title("Worlds that escape extinction")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comeback_overview.png"), dpi=130)
    plt.close(fig)
