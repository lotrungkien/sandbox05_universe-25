"""Universe 25 agent simulation kernel (Numba).

One call = one universe (one seed). Everything happens on the node graph from
world.py. Ticks are 30 min. Demography (births, deaths, maturation, conception,
territory takeovers) runs once per day; movement and social contact every tick.

Mechanisms (see README):
  a) territory monopoly: one territorial male per cell defends its boxes and
     wall tiles; losers are pushed to the open floor.
  b) contact overload: overcrowding, attacks and nest intrusions raise stress;
     stress lowers defence, conception, maternal attendance, and triggers
     abandonment of litters.
  c) failed social learning: competence is learned during development from
     maternal care and calm play, and damaged by disruption. It is not
     inherited. Low-competence males become withdrawn / 'beautiful ones';
     low-competence females withdraw and rarely breed or nurse well.
"""
import numpy as np
from numba import njit

from .params import INDEX as _IX
from .world import (N_NODES, N_CELLS, T_FLOOR, T_BOX, T_HOP, T_WAT)

# parameter indices as compile-time constants
for _n, _i in _IX.items():
    globals()["P_" + _n.upper()] = _i

N_GENES = 7
G_AGG, G_TERR, G_FERT, G_CARE, G_STOL, G_SOC, G_EXPL = range(7)

R_PUP, R_JUV, R_OWNER, R_SUB, R_FLOOR, R_WD, R_BEAUT, R_FEM, R_FWD = range(9)
ROLE_NAMES = ["pup", "juvenile", "territorial", "subordinate", "floor",
              "withdrawn", "beautiful", "female", "withdrawn_female"]

# event types
E_LITTER, E_DEATH, E_ROLE, E_TAKEOVER, E_ABANDON, E_CONCEIVE, E_WEAN, E_RESORB = range(1, 9)
# death causes
D_AGE, D_WOUND, D_PUP_CARE, D_PUP_BASE, D_ABANDON, D_ORPHAN = range(6)

STAT_NAMES = ["day", "N_weaned", "N_pups", "N_juv", "owners", "subs", "floor",
              "withdrawn", "beautiful", "females", "withdrawn_f", "litters",
              "pups_born", "weaned", "pup_deaths", "abandonments", "conceptions",
              "resorptions", "adult_deaths", "fights", "mean_stress", "occupied_boxes",
              "brood_adults", "males_weaned", "females_weaned", "early_weaned",
              "mean_comp_matured", "n_matured", "intrusions", "pop_total", "mat_care", "mat_play", "mat_dis", "mat_model"]
N_STATS = len(STAT_NAMES)


@njit(cache=True)
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=True)
def _rr(st):
    # separate xorshift64* stream for comeback decisions, so that a world with
    # comebacks stays identical to the replica until the first mother returns
    x = st[0]
    x ^= (x >> np.uint64(12))
    x ^= (x << np.uint64(25))
    x ^= (x >> np.uint64(27))
    st[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True)
def _log(ev, ne, maxe, day, typ, a, b, c, d):
    if ne < maxe:
        ev[ne, 0] = day
        ev[ne, 1] = typ
        ev[ne, 2] = a
        ev[ne, 3] = b
        ev[ne, 4] = c
        ev[ne, 5] = d
    return ne + 1


@njit(cache=True)
def simulate(par, seed, days, cap, maxe,
             node_type, node_cell, node_level, comfort, hardcap,
             cell_tiles, cell_boxes, cell_hop, cell_wat, inner, pool,
             init_sex, init_age, init_comp, init_role, init_genes,
             rec_flags, rec_tick, rec_id, rec_node, rec_role, rec_stress,
             fx_tick, fx_a, fx_b, fx_node):
    np.random.seed(seed)
    rst = np.zeros(1, np.uint64)
    rst[0] = np.uint64(seed) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
    TPD = int(par[P_TPD])
    gs = par[P_GENE_SCALE]

    # ---------------- agent arrays ----------------
    alive = np.zeros(cap, np.int8)
    sex = np.zeros(cap, np.int8)            # 1 = male
    birth = np.zeros(cap, np.int32)         # day of birth (founders negative)
    death = -np.ones(cap, np.int32)
    dcause = -np.ones(cap, np.int8)
    role = np.zeros(cap, np.int8)
    maxrole = np.zeros(cap, np.int8)
    node = np.zeros(cap, np.int32)
    home_cell = -np.ones(cap, np.int32)
    home_box = np.zeros(cap, np.int32)      # nest box, or pool tile
    nest_box = np.zeros(cap, np.int32)      # where a female's current litter lies
    mother = -np.ones(cap, np.int32)
    father = -np.ones(cap, np.int32)
    stress = np.zeros(cap, np.float64)
    stress_sum = np.zeros(cap, np.float64)
    stress_avg = np.zeros(cap, np.float64)
    wounds = np.zeros(cap, np.float64)
    hunger = np.zeros(cap, np.int32)
    thirst = np.zeros(cap, np.int32)
    competence = np.zeros(cap, np.float64)
    care_acc = np.zeros(cap, np.float64)
    play_acc = np.zeros(cap, np.float64)
    dis_acc = np.zeros(cap, np.float64)
    model_acc = np.zeros(cap, np.float64)   # competence of adults met while juvenile
    model_n = np.zeros(cap, np.float64)
    early = np.zeros(cap, np.int8)
    preg_due = -np.ones(cap, np.int32)
    preg_father = -np.ones(cap, np.int32)
    dep = np.zeros(cap, np.int32)           # dependent pups alive
    att = np.zeros(cap, np.int32)           # ticks at nest today
    att_y = np.zeros(cap, np.int32)         # yesterday
    n_off = np.zeros(cap, np.int32)         # offspring weaned
    n_conc = np.zeros(cap, np.int32)
    fights_won = np.zeros(cap, np.int32)
    times_attacked = np.zeros(cap, np.int32)
    genes = np.zeros((cap, N_GENES), np.float64)

    owner = -np.ones(N_CELLS, np.int32)
    stats = np.zeros((days, N_STATS), np.float64)
    ev = np.zeros((maxe, 6), np.int32)
    ne = 0

    # ---------------- transferred population (optional) ----------------
    nid = 0
    n_init = len(init_sex)
    for k in range(n_init):
        i = nid
        nid += 1
        alive[i] = 1
        sex[i] = init_sex[k]
        birth[i] = -init_age[k]
        competence[i] = init_comp[k]
        for g in range(N_GENES):
            genes[i, g] = init_genes[k, g]
        r = init_role[k]
        c = np.random.randint(0, N_CELLS)
        home_cell[i] = c
        home_box[i] = cell_boxes[c, np.random.randint(0, 16)]
        if r == R_OWNER:
            if owner[c] < 0:
                owner[c] = i
            else:
                r = R_FLOOR
        if r == R_FLOOR or r == R_WD or r == R_SUB:
            if r == R_SUB:
                r = R_FLOOR
            home_box[i] = pool[np.random.randint(0, len(pool))]
        if r == R_BEAUT or r == R_FWD:
            home_box[i] = cell_boxes[c, np.random.randint(0, 4) * 4 + 3]
        role[i] = r
        maxrole[i] = r
        node[i] = home_box[i]
        hunger[i] = np.random.randint(0, 8)
        thirst[i] = np.random.randint(0, 10)

    # ---------------- founders ----------------
    for k in range(8 if n_init == 0 else 0):
        i = nid
        nid += 1
        alive[i] = 1
        sex[i] = 1 if k < 4 else 0
        birth[i] = -int(par[P_FOUNDER_AGE])
        competence[i] = par[P_FOUNDER_COMP]
        for g in range(N_GENES):
            genes[i, g] = np.random.normal()
        c = (k % 4) * 4 + 1           # one pair per wall
        if sex[i] == 1:
            role[i] = R_OWNER
            owner[c] = i
        else:
            role[i] = R_FEM
        maxrole[i] = role[i]
        home_cell[i] = c
        home_box[i] = cell_boxes[c, 0]
        node[i] = home_box[i]
        hunger[i] = np.random.randint(0, 8)
        thirst[i] = np.random.randint(0, 10)

    occ = np.zeros(N_NODES, np.int32)
    cnt = np.zeros(N_NODES, np.int32)
    start = np.zeros(N_NODES + 1, np.int32)
    box_dis = np.zeros(N_NODES, np.float64)
    order = np.zeros(cap, np.int32)
    lst = np.zeros(cap, np.int32)
    fill = np.zeros(N_NODES, np.int32)
    ccount = np.zeros(N_CELLS + 1, np.int32)
    n_alive_list = 0
    nrec = 0
    nfx = 0
    rec_cap = len(rec_tick)
    fx_cap = len(fx_tick)
    last_surv_birth = -1
    last_conc = -1
    stop_births = 0

    for day in range(days):
        # =================== DAILY STEP ===================
        nov = par[P_NOV0] * np.exp(-max(0.0, day - par[P_SETTLE_DAY]) / par[P_NOV_TAU])
        s_litters = 0; s_born = 0; s_weaned = 0; s_pupd = 0; s_ab = 0
        s_conc = 0; s_res = 0; s_ad = 0; s_early = 0; s_comp = 0.0; s_mat = 0
        s_mc = 0.0; s_mp = 0.0; s_md = 0.0; s_mm = 0.0

        for i in range(nid):
            att_y[i] = att[i]
            att[i] = 0
        # stress average (EMA over days)
        for i in range(nid):
            if alive[i] == 1 and role[i] != R_PUP:
                stress_avg[i] = 0.6 * stress_avg[i] + 0.4 * (stress_sum[i] / TPD)
                stress_sum[i] = 0.0

        # abandonment decisions (mothers)
        abandon = np.zeros(nid, np.int8)
        for i in range(nid):
            if alive[i] == 1 and sex[i] == 0 and dep[i] > 0:
                p = par[P_AB_SCALE] * _sig((stress_avg[i] + nov - par[P_THR_AB]) / par[P_W_AB])
                p *= (1.5 - competence[i])
                if np.random.random() < p:
                    abandon[i] = 1
                    s_ab += 1
                    ne = _log(ev, ne, maxe, day, E_ABANDON, i, dep[i], 0, 0)

        # mortality, pups, weaning, maturation
        for i in range(nid):
            if alive[i] == 0:
                continue
            age = day - birth[i]
            if role[i] == R_PUP:
                m = mother[i]
                died = -1
                if alive[m] == 0 or (m < nid and abandon[m] == 1):
                    if age >= par[P_EARLY_WEAN_AGE] and np.random.random() < par[P_EARLY_SURV]:
                        early[i] = 1
                    else:
                        died = D_ORPHAN if alive[m] == 0 else D_ABANDON
                if died < 0 and early[i] == 0:
                    frac = att_y[m] / TPD
                    need = par[P_NEED_FRAC]
                    pd = par[P_PUP_BASE_MORT]
                    if frac < need:
                        pd += par[P_K_DEF] * (need - frac) / need
                        if np.random.random() < pd:
                            died = D_PUP_CARE
                    elif np.random.random() < pd:
                        died = D_PUP_BASE
                    care_acc[i] += frac * competence[m]
                if died < 0:
                    dis_acc[i] += box_dis[node[i]] / TPD
                    if alive[m] == 1:
                        dis_acc[i] += par[P_MSTRESS_W] * stress_avg[m]
                if died >= 0:
                    alive[i] = 0
                    death[i] = day
                    dcause[i] = died
                    s_pupd += 1
                    ne = _log(ev, ne, maxe, day, E_DEATH, i, died, R_PUP, age)
                    continue
                if age >= par[P_WEAN_AGE] or early[i] == 1:
                    role[i] = R_JUV
                    maxrole[i] = R_JUV
                    home_cell[i] = node_cell[node[i]]
                    home_box[i] = node[i]
                    s_weaned += 1
                    if early[i] == 1:
                        s_early += 1
                    if alive[m] == 1:
                        n_off[m] += 1
                    if age + 0 >= 0 and birth[i] > last_surv_birth:
                        last_surv_birth = birth[i]
                    ne = _log(ev, ne, maxe, day, E_WEAN, i, m, early[i], age)
                continue

            # adult/juvenile mortality
            h = par[P_GOMP_A] * np.exp(par[P_GOMP_B] * age) + par[P_H_W] * wounds[i]
            if np.random.random() < h:
                alive[i] = 0
                death[i] = day
                cause = D_AGE
                if par[P_H_W] * wounds[i] > par[P_GOMP_A] * np.exp(par[P_GOMP_B] * age):
                    cause = D_WOUND
                dcause[i] = cause
                s_ad += 1
                ne = _log(ev, ne, maxe, day, E_DEATH, i, cause, role[i], age)
                if role[i] == R_OWNER:
                    for c in range(N_CELLS):
                        if owner[c] == i:
                            owner[c] = -1
                continue
            wounds[i] *= par[P_HEAL]

            # maturation: social role set by learned competence
            if role[i] == R_JUV and age >= par[P_MATURE_AGE]:
                ww = par[P_WEAN_AGE]
                # each term ~1 under calm Phase B conditions
                care_n = care_acc[i] / (ww * 0.65)
                play_n = play_acc[i] / ((par[P_MATURE_AGE] - ww) * TPD * 0.6)
                dis_n = dis_acc[i] / (par[P_MATURE_AGE])
                model_m = model_acc[i] / model_n[i] if model_n[i] > 0 else par[P_FOUNDER_COMP]
                x = (par[P_COMP_K0] + par[P_COMP_CARE] * (care_n - 1.0)
                     + par[P_COMP_MODEL] * (model_m - par[P_FOUNDER_COMP])
                     + par[P_COMP_PLAY] * (play_n - 1.0) - par[P_COMP_DIS] * dis_n
                     - par[P_EARLY_PEN] * early[i]
                     + 3.0 * gs * genes[i, G_SOC] + par[P_COMP_NOISE] * np.random.normal())
                competence[i] = _sig(x)
                s_mc += care_n; s_mp += play_n; s_md += dis_n; s_mm += model_m
                s_comp += competence[i]
                s_mat += 1
                c = home_cell[i]
                old = role[i]
                if sex[i] == 1:
                    if competence[i] < par[P_C_BEAUT]:
                        role[i] = R_BEAUT
                        # a quiet high box
                        cc = np.random.randint(0, N_CELLS)
                        home_box[i] = cell_boxes[cc, np.random.randint(0, 4) * 4 + 3]
                    elif c >= 0 and owner[c] >= 0:
                        role[i] = R_SUB
                    elif c >= 0 and owner[c] < 0 and competence[i] > par[P_C_CLAIM]:
                        role[i] = R_OWNER
                        owner[c] = i
                        ne = _log(ev, ne, maxe, day, E_TAKEOVER, c, i, -1, 0)
                    else:
                        role[i] = R_FLOOR
                        home_box[i] = pool[np.random.randint(0, len(pool))]
                else:
                    if competence[i] < par[P_C_FW]:
                        role[i] = R_FWD
                        cc = np.random.randint(0, N_CELLS)
                        home_box[i] = cell_boxes[cc, np.random.randint(0, 4) * 4 + 3]
                    else:
                        role[i] = R_FEM
                if role[i] > maxrole[i]:
                    maxrole[i] = role[i]
                ne = _log(ev, ne, maxe, day, E_ROLE, i, old, role[i], 0)

        for n in range(N_NODES):
            box_dis[n] = 0.0
        # pregnancy: resorption and births
        for i in range(nid):
            if alive[i] == 0 or sex[i] == 1 or preg_due[i] < 0:
                continue
            pr = par[P_RES_BASE] + par[P_RES_K] * max(0.0, stress_avg[i] + nov - par[P_RES_THR])
            if np.random.random() < pr:
                preg_due[i] = -1
                s_res += 1
                ne = _log(ev, ne, maxe, day, E_RESORB, i, 0, 0, 0)
                continue
            if day >= preg_due[i]:
                lam = par[P_LITTER_MEAN] * (1.0 + gs * genes[i, G_FERT])
                n = np.random.poisson(max(0.5, lam))
                if n < 1:
                    n = 1
                if n > 12:
                    n = 12
                f = preg_father[i]
                preg_due[i] = -1
                if nid + n >= cap:
                    stop_births = 1
                    continue
                nest = home_box[i]
                if node_type[nest] != T_BOX:
                    nest = cell_boxes[np.random.randint(0, N_CELLS), 15]
                nest_box[i] = nest
                first = nid
                for k in range(n):
                    j = nid
                    nid += 1
                    alive[j] = 1
                    sex[j] = 1 if np.random.random() < 0.5 else 0
                    birth[j] = day
                    role[j] = R_PUP
                    maxrole[j] = R_PUP
                    node[j] = nest
                    home_box[j] = nest
                    mother[j] = i
                    father[j] = f
                    for g in range(N_GENES):
                        if par[P_GENE_MODE] < 0.5 or f < 0:
                            genes[j, g] = np.random.normal()
                        else:
                            mid = 0.5 * (genes[i, g] + genes[f, g])
                            genes[j, g] = mid + np.random.normal() * (0.7071 * 0.5) + np.random.normal() * par[P_MUT_SD]
                s_litters += 1
                s_born += n
                ne = _log(ev, ne, maxe, day, E_LITTER, i, f, first, n)

        # dependent pup counts
        for i in range(nid):
            dep[i] = 0
        for i in range(nid):
            if alive[i] == 1 and role[i] == R_PUP:
                dep[mother[i]] += 1

        # conception
        for i in range(nid):
            if alive[i] == 0 or sex[i] == 1 or preg_due[i] >= 0:
                continue
            if role[i] != R_FEM and role[i] != R_FWD:
                continue
            age = day - birth[i]
            if age < par[P_MATURE_AGE] or age >= par[P_MENOPAUSE_AGE]:
                continue
            c = home_cell[i]
            p = par[P_CONC_BASE] * (1.0 + gs * genes[i, G_FERT]) * competence[i] * competence[i]
            sx = stress_avg[i] + nov
            if sx > par[P_CONC_THR]:
                p *= np.exp(-(sx - par[P_CONC_THR]) / par[P_CONC_W])
            if dep[i] > 0:
                p *= par[P_LACT_FACTOR]
            if role[i] == R_FWD:
                # incompetent females barely breed; stress-withdrawn ones still conceive sometimes
                p *= par[P_FW_CONC] if competence[i] < par[P_C_FW] else par[P_FWD_STRESS_CONC]
            has_owner = c >= 0 and owner[c] >= 0
            if not has_owner:
                p *= par[P_NOOWNER_FACTOR]
            if np.random.random() < p:
                f = -1
                if has_owner and np.random.random() < 0.8:
                    f = owner[c]
                else:
                    # a random adult non-withdrawn male
                    for tries in range(20):
                        j = np.random.randint(0, nid)
                        if alive[j] == 1 and sex[j] == 1 and (role[j] == R_OWNER or role[j] == R_SUB or role[j] == R_FLOOR):
                            f = j
                            break
                if f < 0:
                    continue
                preg_due[i] = day + int(par[P_GEST_DAYS])
                preg_father[i] = f
                n_conc[i] += 1
                s_conc += 1
                last_conc = day
                ne = _log(ev, ne, maxe, day, E_CONCEIVE, i, f, 0, 0)

        # territory dynamics
        # subordinate counts and tolerance
        subs_in = np.zeros(N_CELLS, np.int32)
        for i in range(nid):
            if alive[i] == 1 and role[i] == R_SUB:
                c = home_cell[i]
                if c < 0 or owner[c] < 0:
                    continue
                o = owner[c]
                vig = np.exp(-stress_avg[o] / par[P_DEF_STRESS])
                tol = par[P_TOL_BASE] * vig
                if subs_in[c] + 1 > tol:
                    old = role[i]
                    role[i] = R_FLOOR
                    home_box[i] = pool[np.random.randint(0, len(pool))]
                    ne = _log(ev, ne, maxe, day, E_ROLE, i, old, R_FLOOR, 1)
                else:
                    subs_in[c] += 1

        for i in range(nid):
            if alive[i] == 0 or sex[i] == 0:
                continue
            r = role[i]
            if r == R_SUB or r == R_FLOOR:
                c = home_cell[i]
                # claim an unowned cell
                if competence[i] > par[P_C_CLAIM] and np.random.random() < par[P_P_CLAIM] * (1.0 + gs * genes[i, G_TERR]):
                    cc = c if (r == R_SUB and c >= 0) else np.random.randint(0, N_CELLS)
                    if cc >= 0 and owner[cc] < 0:
                        owner[cc] = i
                        old = role[i]
                        role[i] = R_OWNER
                        home_cell[i] = cc
                        home_box[i] = cell_boxes[cc, np.random.randint(0, 4) * 4]
                        if R_OWNER > maxrole[i]:
                            maxrole[i] = R_OWNER
                        ne = _log(ev, ne, maxe, day, E_TAKEOVER, cc, i, -1, 0)
                        ne = _log(ev, ne, maxe, day, E_ROLE, i, old, R_OWNER, 2)
                        continue
                # challenge an owner
                if r == R_FLOOR and np.random.random() < par[P_P_CHAL] * (1.0 + 3 * gs * genes[i, G_AGG]):
                    cc = np.random.randint(0, N_CELLS)
                    o = owner[cc]
                    if o >= 0 and o != i:
                        def_pow = (1.0 + gs * genes[o, G_AGG]) * np.exp(-stress_avg[o] / par[P_DEF_STRESS]) - 0.1 * wounds[o]
                        age_o = day - birth[o]
                        if age_o > 400:
                            def_pow *= np.exp(-(age_o - 400) / 300.0)
                        ch_pow = (1.0 + gs * genes[i, G_AGG]) * competence[i] * np.exp(-stress_avg[i] / par[P_DEF_STRESS]) - 0.1 * wounds[i]
                        pw = _sig(par[P_CHAL_K] * (ch_pow - def_pow))
                        wounds[i] += 1.0
                        wounds[o] += 1.0
                        if np.random.random() < pw:
                            owner[cc] = i
                            role[i] = R_OWNER
                            home_cell[i] = cc
                            home_box[i] = cell_boxes[cc, np.random.randint(0, 4) * 4]
                            if R_OWNER > maxrole[i]:
                                maxrole[i] = R_OWNER
                            fights_won[i] += 1
                            role[o] = R_FLOOR
                            home_box[o] = pool[np.random.randint(0, len(pool))]
                            ne = _log(ev, ne, maxe, day, E_TAKEOVER, cc, i, o, 1)
                            ne = _log(ev, ne, maxe, day, E_ROLE, o, R_OWNER, R_FLOOR, 3)
                            ne = _log(ev, ne, maxe, day, E_ROLE, i, R_FLOOR, R_OWNER, 3)
                        else:
                            fights_won[o] += 1
                            stress_avg[i] += 0.5
                # withdraw
                if role[i] == R_FLOOR:
                    if (stress_avg[i] > par[P_THR_WD] or wounds[i] > par[P_WOUNDS_WD]) and np.random.random() < par[P_P_WD]:
                        role[i] = R_WD
                        if R_WD > maxrole[i]:
                            maxrole[i] = R_WD
                        home_box[i] = pool[np.random.randint(0, len(pool))]
                        ne = _log(ev, ne, maxe, day, E_ROLE, i, R_FLOOR, R_WD, 0)
        # stress-withdrawn but competent females may return when calm (fwd_recover > 0)
        if par[P_FWD_RECOVER] > 0:
            for i in range(nid):
                if alive[i] == 1 and role[i] == R_FWD and competence[i] >= par[P_C_FW]:
                    if stress_avg[i] < 0.5 * par[P_THR_FWD] and _rr(rst) < par[P_FWD_RECOVER]:
                        role[i] = R_FEM
                        ne = _log(ev, ne, maxe, day, E_ROLE, i, R_FWD, R_FEM, 4)
        # female withdrawal
        for i in range(nid):
            if alive[i] == 1 and role[i] == R_FEM and dep[i] == 0:
                if stress_avg[i] > par[P_THR_FWD] and np.random.random() < par[P_P_FWD]:
                    role[i] = R_FWD
                    if R_FWD > maxrole[i]:
                        maxrole[i] = R_FWD
                    cc = np.random.randint(0, N_CELLS)
                    home_box[i] = cell_boxes[cc, np.random.randint(0, 4) * 4 + 3]
                    ne = _log(ev, ne, maxe, day, E_ROLE, i, R_FEM, R_FWD, 0)

        # alive list (shuffled)
        n_alive_list = 0
        for i in range(nid):
            if alive[i] == 1:
                order[n_alive_list] = i
                n_alive_list += 1
        for k in range(n_alive_list - 1, 0, -1):
            j = np.random.randint(0, k + 1)
            t = order[k]; order[k] = order[j]; order[j] = t

        # =================== TICKS ===================
        rec_on = len(rec_flags) > day and rec_flags[day] == 1
        s_fights = 0
        s_intr = 0
        occupied_rest = 0
        for t in range(TPD):
            night = t >= TPD // 2
            for n in range(N_NODES):
                occ[n] = 0
            # ---- movement ----
            for k in range(n_alive_list):
                i = order[k]
                if alive[i] == 0 or role[i] == R_PUP:
                    continue
                hunger[i] += 1
                thirst[i] += 1
                pa = par[P_P_ACTIVE_NIGHT] if night else par[P_P_ACTIVE_DAY]
                active = np.random.random() < pa
                r = role[i]
                c = home_cell[i]
                tgt = -1
                feed_c = c if (c >= 0 and (r == R_OWNER or r == R_SUB or r == R_FEM or r == R_JUV)) else np.random.randint(0, N_CELLS)
                if active and thirst[i] > par[P_THIRST_THR]:
                    tgt = cell_wat[feed_c]
                elif active and hunger[i] > par[P_HUNGER_THR]:
                    tgt = cell_hop[feed_c]
                elif not active:
                    tgt = home_box[i]
                    # spread out: leave a box that is already at comfort level
                    if node_type[tgt] == T_BOX and occ[tgt] >= comfort[tgt] * par[P_SPREAD_AT] and dep[i] == 0:
                        tc = node_cell[tgt]
                        for tries in range(4):
                            if r == R_FEM or r == R_SUB or r == R_OWNER or r == R_JUV:
                                b = cell_boxes[tc, np.random.randint(0, 16)]
                            else:
                                b = cell_boxes[np.random.randint(0, N_CELLS), np.random.randint(0, 4) * 4 + 2 + np.random.randint(0, 2)]
                            if occ[b] < comfort[b] * par[P_SPREAD_AT]:
                                tgt = b
                                home_box[i] = b
                                break
                else:
                    if r == R_OWNER:
                        u = np.random.random()
                        if u < 0.5:
                            tgt = cell_tiles[c, np.random.randint(0, 3)]
                        else:
                            tgt = cell_boxes[c, np.random.randint(0, 16)]
                    elif r == R_SUB or r == R_JUV:
                        u = np.random.random()
                        if c >= 0 and u < 0.6:
                            tgt = cell_tiles[c, np.random.randint(0, 3)]
                        elif c >= 0 and u < 0.8:
                            tgt = home_box[i]
                        else:
                            tgt = inner[np.random.randint(0, len(inner))]
                    elif r == R_FLOOR:
                        if np.random.random() < par[P_P_INTRUDE] * (1.0 + gs * genes[i, G_EXPL]):
                            cc = np.random.randint(0, N_CELLS)
                            tgt = cell_boxes[cc, np.random.randint(0, 16)]
                        else:
                            tgt = inner[np.random.randint(0, len(inner))]
                    elif r == R_WD:
                        tgt = home_box[i]
                    elif r == R_BEAUT:
                        tgt = home_box[i]          # grooming in its box
                    elif r == R_FEM:
                        if dep[i] > 0:
                            pst = par[P_ATTEND_BASE] * (1.0 + gs * genes[i, G_CARE]) * competence[i] * np.exp(-stress[i] / par[P_ATTEND_STRESS])
                            if np.random.random() < pst:
                                tgt = nest_box[i]
                            else:
                                tgt = cell_tiles[c, np.random.randint(0, 3)] if c >= 0 else inner[np.random.randint(0, len(inner))]
                        else:
                            if c >= 0 and np.random.random() < 0.6:
                                tgt = cell_tiles[c, np.random.randint(0, 3)]
                            else:
                                tgt = home_box[i]
                    else:  # R_FWD: withdrawn females nurse poorly
                        if dep[i] > 0 and np.random.random() > par[P_FWD_ATTEND]:
                            cc = np.random.randint(0, N_CELLS)
                            tgt = cell_boxes[cc, np.random.randint(0, 4) * 4 + 3]
                        else:
                            tgt = home_box[i]
                # mothers sleep at their litter (withdrawn mothers often don't)
                if not active and dep[i] > 0 and (r != R_FWD or np.random.random() < par[P_FWD_ATTEND]):
                    tgt = nest_box[i]
                # capacity
                if occ[tgt] >= hardcap[tgt]:
                    ok = False
                    tc = node_cell[tgt]
                    if node_type[tgt] == T_BOX and tc >= 0:
                        for tries in range(4):
                            b = cell_boxes[tc, np.random.randint(0, 16)]
                            if occ[b] < hardcap[b]:
                                tgt = b
                                ok = True
                                if not active and (r == R_FEM or r == R_SUB or r == R_OWNER or r == R_JUV) and dep[i] == 0:
                                    home_box[i] = b
                                break
                    if not ok:
                        if tc >= 0:
                            tgt = cell_tiles[tc, 1]
                        else:
                            tgt = inner[np.random.randint(0, len(inner))]
                else:
                    if node_type[tgt] == T_WAT:
                        thirst[i] = -np.random.randint(0, 3)
                    elif node_type[tgt] == T_HOP:
                        hunger[i] = -np.random.randint(0, 3)
                node[i] = tgt
                occ[tgt] += 1

            if t == 6:   # mid light phase: count occupied boxes
                occupied_rest = 0
                for b in range(N_NODES):
                    if node_type[b] == T_BOX and occ[b] > 0:
                        occupied_rest += 1

            # ---- bucket agents by node ----
            for n in range(N_NODES):
                cnt[n] = 0
            for k in range(n_alive_list):
                i = order[k]
                if alive[i] == 1 and role[i] != R_PUP:
                    cnt[node[i]] += 1
            start[0] = 0
            for n in range(N_NODES):
                start[n + 1] = start[n] + cnt[n]
                fill[n] = start[n]
            for k in range(n_alive_list):
                i = order[k]
                if alive[i] == 1 and role[i] != R_PUP:
                    lst[fill[node[i]]] = i
                    fill[node[i]] += 1

            # ---- interactions per node ----
            for n in range(N_NODES):
                a0 = start[n]
                a1 = start[n + 1]
                m = a1 - a0
                if m == 0:
                    continue
                cf = comfort[n]
                crowd = (m - cf) / cf if m > cf else 0.0
                if crowd > 0:
                    for q in range(a0, a1):
                        i = lst[q]
                        stress[i] += par[P_W_CROWD] * crowd * (1.0 - gs * genes[i, G_STOL])
                if m < 2:
                    continue
                c = node_cell[n]
                defended = c >= 0 and (node_type[n] == T_BOX or node_type[n] == T_FLOOR)
                o = owner[c] if c >= 0 else -1
                o_here = defended and o >= 0 and node[o] == n
                n_unch = 0
                n_int = 0
                if defended:
                    for q in range(a0, a1):
                        i = lst[q]
                        if sex[i] == 0 or i == o:
                            continue
                        r = role[i]
                        intr = r == R_FLOOR or (r == R_OWNER and i != o) or (r == R_SUB and home_cell[i] != c)
                        if not intr:
                            continue
                        n_int += 1
                        if o_here:
                            vig = par[P_DEF_BASE] * (1.0 + gs * genes[o, G_AGG]) * np.exp(-stress[o] / par[P_DEF_STRESS])
                            vig /= (1.0 + par[P_DEF_K] * (n_int - 1))
                            if np.random.random() < vig:
                                wounds[i] += 0.5
                                stress[i] += par[P_W_ATTACKED]
                                times_attacked[i] += 1
                                stress[o] += par[P_W_FIGHT]
                                if rec_on and nfx < fx_cap:
                                    fx_tick[nfx] = day * TPD + t; fx_a[nfx] = o; fx_b[nfx] = i; fx_node[nfx] = n
                                    nfx += 1
                                node[i] = inner[np.random.randint(0, len(inner))]
                                s_fights += 1
                                continue
                        n_unch += 1
                    s_intr += n_unch
                    if n_unch > 0 and node_type[n] == T_BOX:
                        box_dis[n] += n_unch
                        for q in range(a0, a1):
                            i = lst[q]
                            if sex[i] == 0 and dep[i] > 0 and node[i] == n:
                                stress[i] += par[P_W_INTRUDE] * n_unch
                if crowd > 0 and node_type[n] == T_BOX:
                    box_dis[n] += crowd
                if node_type[n] == T_FLOOR:
                    # floor fights: floor males attack floor/withdrawn males
                    nf = 0
                    for q in range(a0, a1):
                        if role[lst[q]] == R_FLOOR or role[lst[q]] == R_WD:
                            nf += 1
                    if nf >= 2:
                        for q in range(a0, a1):
                            i = lst[q]
                            if role[i] != R_FLOOR and role[i] != R_WD:
                                continue
                            if node[i] != n:
                                continue
                            pf = par[P_P_FF] if role[i] == R_FLOOR else par[P_P_WD_ATT] * 0.5
                            if np.random.random() < pf * (nf - 1) / (1.0 + 0.1 * (nf - 1)):
                                # pick a victim
                                v = lst[a0 + np.random.randint(0, m)]
                                if v != i and node[v] == n and (role[v] == R_FLOOR or role[v] == R_WD):
                                    pv = 0.5 if role[v] == R_FLOOR else 0.8
                                    if rec_on and nfx < fx_cap:
                                        fx_tick[nfx] = day * TPD + t; fx_a[nfx] = i; fx_b[nfx] = v; fx_node[nfx] = n
                                        nfx += 1
                                    if np.random.random() < pv:
                                        wounds[v] += 0.5
                                        stress[v] += par[P_W_ATTACKED]
                                        times_attacked[v] += 1
                                    else:
                                        wounds[i] += 0.5
                                        stress[i] += par[P_W_ATTACKED]
                                        times_attacked[i] += 1
                                    s_fights += 1
                # juvenile play / disruption / role models
                nj = 0
                sc = 0.0
                na = 0
                for q in range(a0, a1):
                    rq = role[lst[q]]
                    if rq == R_JUV:
                        nj += 1
                    elif node[lst[q]] == n:
                        sc += competence[lst[q]]
                        na += 1
                if nj > 0 and na > 0:
                    mc = sc / na
                    for q in range(a0, a1):
                        i = lst[q]
                        if role[i] == R_JUV:
                            model_acc[i] += mc
                            model_n[i] += 1.0
                if nj > 0:
                    # strangers = mice from other home cells (family/group members don't count)
                    for cc in range(N_CELLS + 1):
                        ccount[cc] = 0
                    for q in range(a0, a1):
                        hc = home_cell[lst[q]]
                        ccount[hc if hc >= 0 else N_CELLS] += 1
                    for q in range(a0, a1):
                        i = lst[q]
                        if role[i] != R_JUV:
                            continue
                        hc = home_cell[i]
                        strangers = m - ccount[hc if hc >= 0 else N_CELLS]
                        if strangers > par[P_J_OK]:
                            dis_acc[i] += par[P_DIS_CONTACT] * (strangers - par[P_J_OK]) / par[P_J_OK] / TPD
                        if crowd > 0:
                            dis_acc[i] += crowd / TPD
                        elif nj >= 2:
                            play_acc[i] += 1.0
                        if n_unch > 0:
                            dis_acc[i] += 0.5 * n_unch / TPD

            # ---- per-agent tick end ----
            dec = 1.0 - par[P_STRESS_DECAY]
            for k in range(n_alive_list):
                i = order[k]
                if alive[i] == 0 or role[i] == R_PUP:
                    continue
                if dep[i] > 0 and node[i] == nest_box[i]:
                    att[i] += 1
                stress[i] *= dec
                stress_sum[i] += stress[i]
            if rec_on:
                for k in range(n_alive_list):
                    i = order[k]
                    if alive[i] == 0 or nrec >= rec_cap:
                        continue
                    rec_tick[nrec] = day * TPD + t
                    rec_id[nrec] = i
                    rec_node[nrec] = node[i]
                    rec_role[nrec] = role[i]
                    sv = stress[i] * 40.0
                    rec_stress[nrec] = 255 if sv > 255 else int(sv)
                    nrec += 1

        # =================== DAILY STATS ===================
        s = stats[day]
        s[0] = day
        tot_st = 0.0
        n_ad = 0
        brood = 0
        for i in range(nid):
            if alive[i] == 0:
                continue
            s[29] += 1
            r = role[i]
            if r == R_PUP:
                s[2] += 1
                continue
            s[1] += 1
            if sex[i] == 1:
                s[23] += 1
            else:
                s[24] += 1
            if r == R_JUV:
                s[3] += 1
            else:
                tot_st += stress_avg[i]
                n_ad += 1
            if r == R_OWNER: s[4] += 1
            elif r == R_SUB: s[5] += 1
            elif r == R_FLOOR: s[6] += 1
            elif r == R_WD: s[7] += 1
            elif r == R_BEAUT: s[8] += 1
            elif r == R_FEM: s[9] += 1
            elif r == R_FWD: s[10] += 1
            c = home_cell[i]
            if (r == R_OWNER) or ((r == R_SUB or r == R_FEM) and c >= 0 and owner[c] >= 0):
                brood += 1
        s[11] = s_litters; s[12] = s_born; s[13] = s_weaned; s[14] = s_pupd
        s[15] = s_ab; s[16] = s_conc; s[17] = s_res; s[18] = s_ad; s[19] = s_fights
        s[20] = tot_st / n_ad if n_ad > 0 else 0.0
        s[21] = occupied_rest
        s[22] = brood
        s[25] = s_early
        s[26] = s_comp / s_mat if s_mat > 0 else -1.0
        s[27] = s_mat
        s[28] = s_intr
        if s_mat > 0:
            s[30] = s_mc / s_mat; s[31] = s_mp / s_mat; s[32] = s_md / s_mat; s[33] = s_mm / s_mat
        else:
            s[30] = -1; s[31] = -1; s[32] = -1; s[33] = -1

        if s[29] == 0:
            # extinct: fill remaining rows with day index only
            for d2 in range(day + 1, days):
                stats[d2, 0] = d2
            break

    agents = (sex[:nid].copy(), birth[:nid].copy(), death[:nid].copy(), dcause[:nid].copy(),
              maxrole[:nid].copy(), role[:nid].copy(), mother[:nid].copy(), father[:nid].copy(),
              competence[:nid].copy(), n_off[:nid].copy(), n_conc[:nid].copy(),
              fights_won[:nid].copy(), times_attacked[:nid].copy(), home_cell[:nid].copy(),
              genes[:nid].copy(), alive[:nid].copy(), early[:nid].copy())
    return stats, ev[:min(ne, maxe)].copy(), agents, last_surv_birth, last_conc, stop_births, ne, nrec, nfx
