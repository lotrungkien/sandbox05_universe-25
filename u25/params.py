"""Model parameters.

Each entry: name -> (default, source tag, note)
  CAL = Calhoun 1973 (see reference.py)
  BIO = standard laboratory-mouse biology (assumption, not from Calhoun)
  FIT = free parameter, calibrated so the frozen-gene replica matches Calhoun's
        milestones. In the video, say these were tuned to reproduce the original.
"""
from collections import OrderedDict

SPEC = OrderedDict([
    # --- time ---
    ("tpd",            (48,     "FIT", "ticks per day (1 tick = 30 min)")),
    # --- biology ---
    ("founder_age",    (48,     "CAL", "founders introduced at 48 days old")),
    ("wean_age",       (21,     "BIO", "weaning age, days")),
    ("mature_age",     (42,     "BIO", "age when social role is set, days")),
    ("gest_days",      (20,     "BIO", "gestation, days")),
    ("litter_mean",    (5.5,    "BIO", "mean litter size at birth (BALB/c ~5-6)")),
    ("menopause_age",  (560,    "CAL", "females stop conceiving ~day 560 of age")),
    ("gomp_a",         (5.3e-5, "BIO", "Gompertz baseline daily hazard (median life ~730 d)")),
    ("gomp_b",         (0.006,  "BIO", "Gompertz ageing rate; Calhoun: some mice lived to 800 d, survivors averaged 776 d at day 1331")),
    ("pup_base_mort",  (0.004,  "FIT", "baseline daily pup death prob")),
    # --- activity ---
    ("p_active_night", (0.80,   "FIT", "prob active per tick, dark phase")),
    ("p_active_day",   (0.15,   "FIT", "prob active per tick, light phase")),
    ("hunger_thr",     (8,      "FIT", "ticks between meals (+jitter)")),
    ("thirst_thr",     (10,     "FIT", "ticks between drinks (+jitter)")),
    ("gene_scale",     (0.10,   "FIT", "behavioural effect of 1 SD of a gene")),
    # --- stress ---
    ("stress_decay",   (0.03,   "FIT", "per-tick decay of stress")),
    ("w_crowd",        (0.15,   "FIT", "stress per tick per unit overcrowding")),
    ("w_attacked",     (1.0,    "FIT", "stress when attacked")),
    ("w_fight",        (0.05,   "FIT", "owner stress per fight")),
    ("w_intrude",      (0.40,   "FIT", "nursing female stress per unchallenged intruder")),
    ("nov0",           (15.0,   "FIT", "Phase A turmoil stress (Calhoun: 104 days of turmoil)")),
    ("settle_day",     (75.0,   "FIT", "day the turmoil starts to fade")),
    ("nov_tau",        (6.0,    "FIT", "fade time of the turmoil, days")),
    # --- territory / males ---
    ("def_base",       (0.90,   "FIT", "owner prob to repel one intruder")),
    ("def_k",          (0.15,   "FIT", "dilution of defence per extra intruder")),
    ("def_stress",     (3.0,    "FIT", "stress scale that halves owner vigour (~)")),
    ("p_intrude",      (0.08,   "FIT", "floor male prob per active tick to enter a box")),
    ("tol_base",       (3.0,    "FIT", "subordinate males tolerated per territory")),
    ("p_claim",        (0.20,   "FIT", "daily prob a male claims an unowned cell")),
    ("c_claim",        (0.50,   "FIT", "min competence to hold a territory")),
    ("p_chal",         (0.02,   "FIT", "daily prob a floor male challenges an owner")),
    ("chal_k",         (4.0,    "FIT", "steepness of fight outcome")),
    ("p_ff",           (0.05,   "FIT", "floor male fight prob per co-located male")),
    ("p_wd_att",       (0.05,   "FIT", "prob a withdrawn male is attacked per co-located male")),
    ("thr_wd",         (2.0,    "FIT", "avg stress above which floor males withdraw")),
    ("wounds_wd",      (4.0,    "FIT", "wound level above which floor males withdraw")),
    ("p_wd",           (0.05,   "FIT", "daily withdraw prob when over threshold")),
    # --- females / reproduction ---
    ("conc_base",      (0.10,   "FIT", "daily conception prob, ideal conditions")),
    ("conc_thr",       (0.5,    "FIT", "avg stress where conception starts to drop")),
    ("conc_w",         (1.0,    "FIT", "stress scale of conception drop")),
    ("lact_factor",    (0.6,    "FIT", "conception factor while nursing")),
    ("noowner_factor", (0.5,    "FIT", "conception factor in a cell with no territorial male")),
    ("res_base",       (0.002,  "FIT", "daily fetal resorption prob")),
    ("res_k",          (0.03,   "FIT", "resorption increase per unit stress over res_thr")),
    ("res_thr",        (0.8,    "FIT", "")),
    ("attend_base",    (0.70,   "FIT", "prob nursing mother stays at nest per active tick")),
    ("attend_stress",  (2.0,    "FIT", "stress scale reducing attendance")),
    ("need_frac",      (0.40,   "FIT", "fraction of the day a litter needs its mother")),
    ("k_def",          (0.5,    "FIT", "pup death prob per day at zero care")),
    ("thr_ab",         (2.0,    "FIT", "avg stress where mothers start abandoning")),
    ("w_ab",           (0.4,    "FIT", "")),
    ("ab_scale",       (0.3,    "FIT", "max daily abandonment prob")),
    ("early_wean_age", (15,     "FIT", "abandoned pups this old survive as early-weaned")),
    ("thr_fwd",        (2.5,    "FIT", "avg stress where member females withdraw")),
    ("p_fwd",          (0.02,   "FIT", "")),
    ("fwd_stress_conc",(0.3,    "FIT", "conception factor for competent females withdrawn by stress")),
    ("fwd_attend",     (0.3,    "FIT", "how often a withdrawn mother attends her litter, relative")),
    ("fwd_recover",    (0.0,    "FIT", "daily prob a competent, stress-withdrawn female returns when calm (0 = never)")),
    ("fw_conc",        (0.05,    "FIT", "conception factor for withdrawn females")),
    # --- development (learned social competence) ---
    ("comp_k0",        (3.0,    "FIT", "baseline logit of competence")),
    ("comp_care",      (2.0,    "FIT", "weight of maternal care")),
    ("comp_play",      (1.0,    "FIT", "weight of calm juvenile play")),
    ("comp_dis",       (2.5,    "FIT", "weight of disruption")),
    ("comp_noise",     (0.5,    "FIT", "individual noise in competence logit")),
    ("early_pen",      (1.0,    "FIT", "logit penalty for early weaning")),
    ("c_beaut",        (0.25,   "FIT", "males below -> 'beautiful ones'")),
    ("c_fw",           (0.30,   "FIT", "females below -> withdrawn")),
    ("comp_model",     (6.0,    "FIT", "weight of adult role models' competence (social learning)")),
    ("j_ok",           (4.0,    "FIT", "co-located mice a juvenile meets calmly per tick")),
    ("dis_contact",    (1.0,    "FIT", "disruption per unit of contact overload (juveniles)")),
    ("mstress_w",      (0.3,    "FIT", "pup disruption per unit of mother's stress")),
    ("early_surv",     (0.3,    "FIT", "survival prob of pups expelled before weaning")),
    ("spread_at",      (1.0,    "FIT", "resting mice leave a box above comfort x this")),
    ("founder_comp",   (0.90,   "FIT", "competence of lab-reared founders")),
    # --- wounds ---
    ("heal",           (0.95,   "FIT", "daily wound healing factor")),
    ("h_w",            (0.002,  "FIT", "daily death hazard per wound unit")),
    # --- genetics ---
    ("gene_mode",      (0,      "FIT", "0 = frozen (replica), 1 = heredity + mutation")),
    ("mut_sd",         (0.10,   "FIT", "mutation SD per gene per birth (gene_mode 1)")),
])

NAMES = list(SPEC.keys())
INDEX = {n: i for i, n in enumerate(NAMES)}


def defaults():
    return {n: v[0] for n, v in SPEC.items()}


def to_array(p):
    import numpy as np
    d = defaults()
    d.update(p or {})
    unknown = set(d) - set(NAMES)
    if unknown:
        raise KeyError(f"unknown params: {unknown}")
    return np.array([float(d[n]) for n in NAMES], dtype=np.float64)
