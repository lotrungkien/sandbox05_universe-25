"""Compare a run with Calhoun's milestones."""
import numpy as np
from . import core
from .reference import MILESTONES as M

N = core.STAT_NAMES


def col(stats, name):
    return stats[:, N.index(name)]


def metrics(res):
    S = res["stats"]
    Nw = col(S, "N_weaned")
    lit = col(S, "litters")
    days = len(Nw)
    first_lit = int(np.argmax(lit > 0)) if lit.max() > 0 else -1
    peak_day = int(np.argmax(Nw))
    out = dict(
        first_litters_day=first_lit,
        N_day_315=float(Nw[315]) if days > 315 else np.nan,
        peak_N=float(Nw.max()), peak_day=peak_day,
        N_day_736=float(Nw[736]) if days > 736 else np.nan,
        last_surviving_birth_day=res["last_surviving_birth"],
        last_conception_day=res["last_conception"],
        survivors_day_1444=float(Nw[1444]) if days > 1444 else np.nan,
        territorial_males_end_B=float(col(S, "owners")[315]) if days > 315 else np.nan,
        adults_in_brood_groups_end_B=float(col(S, "brood_adults")[315]) if days > 315 else np.nan,
        empty_nest_fraction_peak=float(1 - col(S, "occupied_boxes")[peak_day] / 256.0),
    )
    # doubling time in phase B from log-linear fit on days 120..300
    a, b = 120, 300
    y = Nw[a:b]
    if (y > 0).all():
        k = np.polyfit(np.arange(a, b), np.log(y), 1)[0]
        out["doubling_days_phase_B"] = float(np.log(2) / k) if k > 0 else np.inf
    comp = col(S, "mean_comp_matured")
    nm = col(S, "n_matured")
    def cohort(a, b):
        w = nm[a:b]
        return float((comp[a:b] * w).sum() / w.sum()) if w.sum() > 0 else np.nan
    out["comp_cohort_250_315"] = cohort(250, 315) if days > 315 else np.nan
    out["comp_cohort_560_640"] = cohort(560, 640) if days > 640 else np.nan
    ext = np.nonzero(col(S, "pop_total") == 0)[0]
    out["extinction_day"] = int(ext[0]) if len(ext) else -1
    if days > 1444:
        A = res["agents"]
        alive1444 = (A["birth"] <= 1444 - 21) & ((A["death"] > 1444) | (A["death"] < 0)) & (A["birth"] > -1000)
        out["survivors_males_day_1444"] = int((alive1444 & (A["sex"] == 1)).sum())
        out["survivors_females_day_1444"] = int((alive1444 & (A["sex"] == 0)).sum())
    return out


# weights for the calibration score (relative errors)
# Note: Calhoun's "doubling every 55 days" in Phase B is inconsistent with his
# own figure (8 mice at day 104 -> 620 at day 315 needs ~34-day doubling), so
# the doubling time is reported but not scored.
TARGETS = ["first_litters_day", "N_day_315", "peak_N", "peak_day", "N_day_736",
           "last_surviving_birth_day", "last_conception_day", "survivors_day_1444",
           "territorial_males_end_B", "adults_in_brood_groups_end_B",
           "empty_nest_fraction_peak", "survivors_males_day_1444",
           "survivors_females_day_1444"]
WEIGHTS = {"peak_day": 2.0, "peak_N": 2.0, "last_surviving_birth_day": 1.5, "survivors_males_day_1444": 0.5, "survivors_females_day_1444": 0.5,
           "empty_nest_fraction_peak": 0.5, "adults_in_brood_groups_end_B": 0.5,
           "territorial_males_end_B": 0.5}


def score(m):
    tot = 0.0
    # Calhoun: social structure broke down in Phase C (after day 315), not before.
    cb = m.get("comp_cohort_250_315", np.nan)
    if not np.isfinite(cb):
        tot += 2.0
    elif cb < 0.65:
        tot += 2.0 * ((0.65 - cb) / 0.65) ** 2 * 4
    for k in TARGETS:
        v = m.get(k, np.nan)
        t = M[k]
        if v is None or not np.isfinite(v):
            tot += 4.0
            continue
        e = (v - t) / t
        tot += WEIGHTS.get(k, 1.0) * min(e * e, 4.0)
    return tot


def table(m):
    rows = []
    for k in TARGETS + ["doubling_days_phase_B"]:
        if k in M:
            rows.append((k, M[k], m.get(k)))
    return rows
