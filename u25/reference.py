"""Universe 25 reference values, checked against the original paper.

Primary source:
  Calhoun JB (1973). "Death Squared: The Explosive Growth and Demise of a Mouse
  Population." Proc. R. Soc. Med. 66(1 Pt 2): 80-88. PMCID PMC1644264.
  Full text transcription used: wgbis.ces.iisc.ac.in/envis/doc97/ecodeath1030.html

Day 0 = 9 July 1968 (colonization). Calendar dates converted to days with Python.
"N" in Calhoun's figure counts weaned mice, so the simulation compares against
mice aged >= 21 days.
"""

# ---- Enclosure (Calhoun 1973) ---------------------------------------------
ENCLOSURE = {
    "side_m": 2.57,            # 101 in square
    "wall_height_m": 1.37,     # 54 in, top 17 in (43 cm) unclimbable
    "cells": 16,               # 4 per wall, each 25 in (64 cm) of wall
    "tunnels_per_cell": 4,     # vertical wire-mesh tunnels, 3 in diameter, 34 in long
    "boxes_per_tunnel": 4,     # at 8 in intervals, box 8x5x4 in
    "nest_boxes": 256,
    "mice_per_box_comfortable": 15,
    "shelter_capacity": 3840,
    "food_hoppers": 16,        # 1 per cell, 25 mice can feed at once
    "mice_per_hopper": 25,
    "water_bottles": 64,       # 4 per cell, 2 mice per bottle -> 8 per cell
    "drinkers_per_cell": 8,
    "food_limit_mice": 9500,   # Calhoun's estimate
    "water_limit_mice": 6144,  # Calhoun's estimate
    "temperature_c": "20 (cool months) to 21-32 (warm months)",
}

FOUNDERS = {"pairs": 4, "age_days": 48, "strain": "BALB/c", "date": "1968-07-09"}

# ---- Milestones used for calibration ---------------------------------------
# (day, weaned population or event, note)
MILESTONES = {
    "first_litters_day": 104,       # end of Phase A (104 days of turmoil)
    "doubling_days_phase_B": 55,    # Phase B, days 105-315
    "N_day_315": 620,               # end of Phase B
    "doubling_days_phase_C": 145,   # Phase C, days 315-560
    "peak_N": 2200,
    "peak_day": 560,                # population increase stopped
    "last_surviving_birth_day": 600,  # "Last born, 1 Mar 1970" (= day 600)
    "N_day_736": 2056,              # figure annotation
    "last_conception_day": 920,     # approximately
    "survivors_day_1444": 122,      # 22 June 1972: 22 males, 100 females
    "survivors_males_day_1444": 22,
    "survivors_females_day_1444": 100,
    "territorial_males_end_B": 14,  # 14 brood groups, each with a territorial male
    "adults_in_brood_groups_end_B": 150,
    "immature_end_B": 470,
    "empty_nest_fraction_peak": 0.20,  # ~20% of nest sites usually unoccupied
    "female_menopause_age": 560,
}

# Phase boundaries (days)
PHASES = {"A": (0, 104), "B": (105, 315), "C": (315, 560), "D": (560, None)}

# Things the paper reports qualitatively (used to judge the replica, not scored):
QUALITATIVE = [
    "Phase C: conception declined, fetal resorption rose, maternal care broke down",
    "Nursing females attacked intruders and their own young; young driven out "
    "several days before normal weaning; many abandoned",
    "Territorial males failed to defend territory",
    "Failed males withdrew, pooled on the floor, were wounded by other withdrawn males",
    "Withdrawn females moved to higher, less-preferred boxes",
    "'Beautiful ones': males that never courted or fought; eat, drink, sleep, groom",
    "Mice moved to new low-density universes in Phase D never regained "
    "structured social or reproductive behaviour (Marsden)",
]

# Calhoun projected the last male would die on day ~1780; this is a projection,
# not an observation, so it is not used for calibration.
