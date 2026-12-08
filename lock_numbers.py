"""Recompute every number the video uses, from the saved run outputs.

Reads output/A_replica, output/C_comeback, output/D_transfer, output/E_story,
output/F_replay. Writes output/numbers_locked.json and output/numbers_locked.md.
Run it again after any re-run: if a number in the script differs from this file,
the script is wrong.

Usage: python lock_numbers.py [--out-root output] [--seed 41] [--mouse 144]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from u25 import core  # noqa: E402
from u25.reference import MILESTONES as M  # noqa: E402

L = []


def put(key, value, source, how, group):
    if isinstance(value, (np.integer,)):
        value = int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    L.append(dict(key=key, value=value, source=source, how=how, group=group))


def pct(x):
    return round(100.0 * float(x), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.path.join(HERE, "output"))
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--mouse", type=int, default=144)
    a = ap.parse_args()
    R = a.out_root

    # ---- Calhoun reference ----
    for k in ["first_litters_day", "N_day_315", "peak_N", "peak_day", "last_surviving_birth_day",
              "N_day_736", "last_conception_day", "survivors_day_1444", "survivors_males_day_1444",
              "survivors_females_day_1444", "territorial_males_end_B"]:
        put("calhoun." + k, M[k], "u25/reference.py (Calhoun 1973)", "from the paper", "Calhoun 1973")
    put("calhoun.nest_boxes", 256, "u25/reference.py", "16 cells x 4 tunnels x 4 boxes", "Calhoun 1973")
    put("calhoun.founders", 8, "u25/reference.py", "4 pairs, 48 days old, 9 July 1968", "Calhoun 1973")

    # ---- A: replica ----
    f = os.path.join(R, "A_replica", "summary.csv")
    rows = list(csv.DictReader(open(f)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    put("A.worlds", len(rows), f, "rows", "A replica")
    for k in ["first_litters_day", "N_day_315", "peak_N", "peak_day", "N_day_736",
              "last_surviving_birth_day", "survivors_day_1444", "territorial_males_end_B"]:
        put("A.median." + k, float(np.median(col(k))), f, f"median of {k}", "A replica")
    lsb = col("last_surviving_birth_day")
    days = 1800
    put("A.collapsed_worlds", int((lsb < days - 100).sum()), f, "last surviving birth < day 1700", "A replica")
    put("A.collapsed_pct", pct((lsb < days - 100).mean()), f, "", "A replica")
    put("A.recovered_worlds", int((lsb >= days - 100).sum()), f, "births still near the end", "A replica")
    put("A.extinct_by_1800", int((col("extinction_day") >= 0).sum()), f, "extinction_day >= 0", "A replica")

    # female roles at day 650 (needs detail files)
    det = [os.path.join(R, "A_replica", x) for x in sorted(os.listdir(os.path.join(R, "A_replica")))
           if x.endswith("_detail.npz")]
    if det:
        act, wdc, inc = [], [], []
        for fn in det:
            d = np.load(fn)
            t = 650
            ev = d["events"]
            Rr = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 0] <= t)]
            n = len(d["agent_sex"])
            role = np.full(n, -1)
            role[Rr[:, 2]] = Rr[:, 4]
            B, D, sx, cp = d["agent_birth"], d["agent_death"], d["agent_sex"], d["agent_competence"]
            role[(B < 0) & (role < 0)] = core.R_FEM
            alive = (B <= t) & ((D > t) | (D < 0))
            fert = alive & (sx == 0) & (t - B >= 42) & (t - B < 560)
            ok = cp >= 0.47
            act.append((fert & ok & (role == core.R_FEM)).sum())
            wdc.append((fert & ok & (role == core.R_FWD)).sum())
            inc.append((fert & ~ok).sum())
        put("A.day650.median_competent_withdrawn_females", float(np.median(wdc)), "A_replica/*_detail.npz",
            "fertile-age females, competence >= 0.47, role withdrawn, day 650", "A replica")
        put("A.day650.median_competent_active_females", float(np.median(act)), "A_replica/*_detail.npz",
            "same, role active", "A replica")
        put("A.day650.median_incompetent_females", float(np.median(inc)), "A_replica/*_detail.npz",
            "fertile-age females, competence < 0.47", "A replica")

    # ---- C: comeback sweep ----
    f = os.path.join(R, "C_comeback", "summary.csv")
    rows = list(csv.DictReader(open(f)))
    vals = sorted(set(float(r["fwd_recover"]) for r in rows))
    base = {int(r["seed"]): int(r["survived"]) for r in rows if float(r["fwd_recover"]) == 0}
    for v in vals:
        S = [r for r in rows if float(r["fwd_recover"]) == v]
        C = np.load(os.path.join(R, "C_comeback", f"curves_{v:.4f}.npy"))
        tag = f"C.rec_{v*100:g}pct"
        put(tag + ".survived_pct", pct(np.mean([int(r["survived"]) for r in S])), f,
            "worlds still breeding at day 1700+", "C comeback")
        put(tag + ".extinct_pct", pct(np.mean([float(r["extinction_day"]) >= 0 for r in S])), f, "", "C comeback")
        put(tag + ".median_trough", float(np.median(C[:, 600:].min(1))), "curves npy", "min weaned pop after day 600",
            "C comeback")
        if v > 0:
            m = {int(r["seed"]): int(r["survived"]) for r in S}
            put(tag + ".saved", sum(base[k] == 0 and m[k] == 1 for k in base), f, "dies at 0, lives here (same seed)",
                "C comeback")
            put(tag + ".killed", sum(base[k] == 1 and m[k] == 0 for k in base), f, "lives at 0, dies here (same seed)",
                "C comeback")
    put("C.worlds_per_setting", len(base), f, "", "C comeback")
    put("C.mothers_returning_per_day_at_0.05pct", round(0.0005 * float(
        next((x["value"] for x in L if x["key"] == "A.day650.median_competent_withdrawn_females"), 830)), 2),
        "derived", "0.05%/day x median competent withdrawn females at day 650", "C comeback")

    # ---- D: transfer ----
    f = os.path.join(R, "D_transfer", "transfer_results.csv")
    rows = list(csv.DictReader(open(f)))
    for var in ("group", "pair"):
        for rule in ("permanent", "comeback"):
            S = [r for r in rows if r["variant"] == var and r["rule"] == rule]
            put(f"D.{var}.{rule}.groups_with_young_pct", pct(np.mean([int(r["any_young"]) for r in S])), f,
                "new universes with >= 1 weaned young within 400 days", "D transfer")
            n = sum(int(r["n_withdrawn_competent"]) for r in S)
            b = sum(int(r["bred_withdrawn_competent"]) for r in S)
            put(f"D.{var}.{rule}.competent_withdrawn_bred", f"{b}/{n}", f, "competent withdrawn females that raised young",
                "D transfer")
    S = [r for r in rows if r["variant"] == "group" and r["rule"] == "permanent"]
    roles = [x for r in S for x in r["males_old_roles"].split(",")]
    put("D.transferred_males_beautiful_pct", pct(np.mean([x == "beautiful" for x in roles])), f,
        "share of old-colony males that were 'beautiful ones'", "D transfer")
    put("D.transfers", len(S), f, "", "D transfer")
    put("D.transfer_day", int(S[0]["day"]), f, "", "D transfer")

    # ---- E/F: story seed ----
    sd = a.seed
    for name in ("permanent", "comeback_0.5pct", "comeback_5pct"):
        fn = os.path.join(R, "E_story", f"seed_{sd:05d}", name, f"seed_{sd:05d}_detail.npz")
        if not os.path.exists(fn):
            continue
        d = np.load(fn)
        S = np.load(fn.replace("_detail", "_stats"))["stats"]
        ev = d["events"]
        mo = a.mouse
        g = f"E.seed{sd}.{name}"
        put(g + ".peak", int(S[:, 1].max()), fn, "max weaned pop", "E story")
        put(g + ".N_day_1799", int(S[-1, 1]), fn, "", "E story")
        ext = np.nonzero(S[:, core.STAT_NAMES.index("pop_total")] == 0)[0]
        put(g + ".extinct_day", int(ext[0]) if len(ext) else -1, fn, "", "E story")
        rc = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 3] == core.R_FWD) & (ev[:, 4] == core.R_FEM)]
        put(g + ".first_comeback_day", int(rc[0, 0]) if len(rc) else -1, fn, "", "E story")
        put(g + ".mothers_who_came_back", int(len(set(rc[:, 2].tolist()))), fn,
            "distinct withdrawn females who returned at least once", "E story")
        wean = ev[ev[:, 1] == core.E_WEAN]
        put(g + ".last_weaned_day", int(wean[:, 0].max()) if len(wean) else -1, fn,
            "last day any young reached weaning", "E story")
        put(g + f".mouse{mo}.born", int(d["agent_birth"][mo]), fn, "", "E story")
        put(g + f".mouse{mo}.died", int(d["agent_death"][mo]), fn, "", "E story")
        put(g + f".mouse{mo}.young_weaned", int((wean[:, 3] == mo).sum()), fn, "", "E story")
        put(g + f".mouse{mo}.litters", int(((ev[:, 1] == core.E_LITTER) & (ev[:, 2] == mo)).sum()), fn, "", "E story")
        hist = ev[(ev[:, 1] == core.E_ROLE) & (ev[:, 2] == mo)]
        put(g + f".mouse{mo}.role_changes", "; ".join(f"day {e[0]}: {core.ROLE_NAMES[e[4]]}" for e in hist),
            fn, "", "E story")
        ch = json.load(open(os.path.join(R, "E_story", f"seed_{sd:05d}", "characters.json")))[name]
        for k, v in ch.items():
            put(g + ".character." + k, {kk: vv for kk, vv in v.items() if kk != "note"}, "characters.json", v.get("note", ""),
                "E story")

    os.makedirs(R, exist_ok=True)
    json.dump({x["key"]: x["value"] for x in L}, open(os.path.join(R, "numbers_locked.json"), "w"), indent=1)
    with open(os.path.join(R, "numbers_locked.md"), "w", encoding="utf-8") as fh:
        fh.write("# Numbers locked for the video\n\nRe-generate with `python lock_numbers.py`.\n")
        grp = None
        for x in L:
            if x["group"] != grp:
                grp = x["group"]
                fh.write(f"\n## {grp}\n\n| key | value | how |\n|---|---|---|\n")
            fh.write(f"| `{x['key']}` | {x['value']} | {x['how']} |\n")
    print(f"wrote {len(L)} numbers to {os.path.join(R, 'numbers_locked.md')}")


if __name__ == "__main__":
    main()
