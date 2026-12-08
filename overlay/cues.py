"""Every 2D overlay cue of the film, timed to the 9:07 cut (seconds on the timeline, 24 fps).
Numbers come from numbers_locked (Calhoun 1973, my 200 runs, and the story world, seed 41)."""
import json
import os

import numpy as np

import u25_overlay as O

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FPS = 24


def F(s):
    return int(round(s * FPS)) + 1


# ------------------------------------------------------------------ data
_curves = np.load(os.path.join(DATA, "population_curves.npy"))     # 200 x 1800, my replica runs
MED = np.median(_curves, axis=0)
DAYS = np.arange(MED.size)
STORY = {}
for w in ("permanent", "comeback_0.5pct", "comeback_5pct"):
    d = np.load(os.path.join(DATA, f"story_{w}.npz"))
    STORY[w] = d["stats"][:, list(d["names"]).index("N_weaned")]
ANCH = json.load(open(os.path.join(DATA, "anchors.json")))
CALHOUN = [(315, 620), (560, 2200), (736, 2056), (1444, 122)]
DOOR0 = np.median(np.load(os.path.join(DATA, "curves_door_0.npy")), axis=0)        # 200 worlds, door shut
DOOR05 = np.median(np.load(os.path.join(DATA, "curves_door_0.5pct.npy")), axis=0)  # 200 worlds, 0.5 %/day
SP, SC, SF = STORY["permanent"], STORY["comeback_0.5pct"], STORY["comeback_5pct"]


def grow(t, d0, d1, secs):
    return d0 + (d1 - d0) * O.ease(t / secs)


def pop(world, day):
    return int(STORY[world][min(int(day), 1799)])


def hero_anchor(name, f, f0):
    """head position (3840x2160) this frame, plus a fixed card point from the cue's first frames."""
    H = ANCH["hero"][name]
    keys = sorted(int(k) for k in H)
    fk = min(max(f, keys[0]), keys[-1])
    u, v, _ = H[str(fk)]
    first = [H[str(k)] for k in keys if f0 <= k < f0 + 12] or [H[str(keys[0])]]
    mu = sum(p[0] for p in first) / len(first)
    mv = sum(p[1] for p in first) / len(first)
    side = -1 if mu > 0.5 else 1
    rise = 1 if mv > 0.42 else -1
    card = (mu * 3840 + side * 420, mv * 2160 - rise * 340)
    cx = min(max(card[0], 260 if side < 0 else 200), 3640)
    card = (max(cx, 1300) if side < 0 else min(cx, 2500), min(max(card[1], 330), 1850))
    return (u * 3840, v * 2160), card, side


def pens(f):
    P = ANCH["pens"]
    keys = sorted(int(k) for k in P)
    fk = min(max(f, keys[0]), keys[-1])
    return [(u * 3840, v * 2160) for u, v in P[str(fk)]]


# ------------------------------------------------------------------ cue helpers
CUES = []


def cue(t0, t1, fn, fade_in=0.0, fade_out=0.4):
    CUES.append(dict(f0=F(t0), f1=F(t1) - 1, t0=t0, fn=fn, fade_out=fade_out))


def tag(name, t0, t1, label, sub, colour):
    f0 = F(t0)

    def fn(c, t, f):
        a, card, side = hero_anchor(name, f, f0)
        O.draw_nametag(c, t, a, label, sub, colour, side=side, card=card)
    cue(t0, t1, fn)


def counter(t0, t1, day, world="permanent", label_pop=True):
    cue(t0, t1, lambda c, t, f: O.draw_daycounter(c, t, max(1, day), pop(world, day) if label_pop else None))


def twin_labels(t0, t1, left, right):
    def fn(c, t, f):
        (lx, ly), (rx, ry) = pens(f)
        O.draw_penlabel(c, t, lx, max(260, ly - 260), left[0], left[1], left[2], rule_w=820)
        O.draw_penlabel(c, t, rx, max(260, ry - 260), right[0], right[1], right[2], rule_w=820)
    cue(t0, t1, fn)


A, R, T, C, V = O.AMBER, O.RED, O.TEAL, O.CREAM, O.VIOLET

# ------------------------------------------------------------------ scene 1: hook
cue(5.07, 7.9, lambda c, t, f: O.draw_callout(c, t, "3,840", "MICE OF ROOM", A))
cue(13.3, 17.3, lambda c, t, f: O.draw_callout(c, t, "200", "REBUILDS", A, sub="same rules, different luck"))
cue(17.5, 21.7, lambda c, t, f: O.draw_title(c, t, "UNIVERSE 25", "REBUILT 200 TIMES"), fade_out=0.6)
# ------------------------------------------------------------------ scene 2: the rules
cue(21.9, 36.5, lambda c, t, f: O.draw_speclist(
    c, t, "UNIVERSE 25 · JOHN B. CALHOUN · 1968",
    [("256", "nest boxes"), ("∞", "food and water"), ("3,840", "mice of room"), ("8", "founding mice")],
    footer="Source: Calhoun, J. B. (1973). Death squared. Proc. R. Soc. Med. 66, 80–88.", step=2.4))
cue(47.9, 53.5, lambda c, t, f: O.draw_callout(c, t, "× 200", "WORLDS RUNNING SIDE BY SIDE", A, x=1920, y=1450,
                                               anchor="m"))
# ------------------------------------------------------------------ scene 3: settling in
counter(53.85, 59.6, 1)
cue(70.5, 76.0, lambda c, t, f: O.draw_compare(c, t, "FIRST LITTERS", [
    ("CALHOUN 1973", "day 104", C), ("MINE · MEDIAN OF 200", "day 101", A)]))
tag("Mabel", 84.8, 89.5, "Mabel", "born into the boom · raises 36 pups", "teal")
tag("IvyPup", 92.6, 96.6, "Ivy", "born day 234 · the orange tag", "amber")
cue(102.9, 110.0, lambda c, t, f: O.draw_compare(c, t, "DAY 315", [
    ("CALHOUN COUNTED", "620", C), ("MINE · MEDIAN OF 200", "≈ 500", A)]))
# ------------------------------------------------------------------ scene 4: fills up
counter(112.1, 117.8, 450)
cue(121.2, 126.1, lambda c, t, f: O.draw_chip(c, t, "16 WALLS TO RULE", V))
tag("Lucky", 131.8, 139.7, "Lucky", "attacked 51 times", "red")
tag("Duke", 139.8, 145.2, "Duke", "holds his wall for 996 days", "violet")
tag("Preen", 177.9, 183.0, "Preen", "a beautiful one: eats, sleeps, grooms", "cream")
tag("Ivy", 193.5, 197.5, "Ivy", "95 days old · healthy · gives up", "amber")
counter(197.6, 201.5, 329)
tag("Mabel", 211.0, 215.5, "Mabel", "quits on day 524", "teal")
# ------------------------------------------------------------------ scene 5: peak and fall
cue(218.9, 229.5, lambda c, t, f: O.draw_popgraph(
    c, t, DAYS, MED, 260 + (587 - 260) * O.ease(t / 6.0), refs=CALHOUN,
    notes=[(587, MED[587], "mine: 2,155 · day 587", A)]))
cue(229.6, 238.9, lambda c, t, f: O.draw_callout(c, t, "DAY 800", "LAST PUP WEANED IN THIS WORLD", A))
# the fall: this world against the median of 200, continuing the rise drawn at 3:38
cue(239.1, 255.0, lambda c, t, f: O.draw_lines(
    c, t, [(DAYS, MED, C, 2, "median of 200"), (DAYS, SP, A, 6, "this world")], grow(t, 587, 1799, 12.0),
    "POPULATION · THE DOOR SHUT", refs=CALHOUN,
    notes=[(800, SP[800], "last pup weaned · day 800", A), (1701, 0, "last mouse · day 1,701", R)]))
cue(255.1, 266.0, lambda c, t, f: O.draw_statcard(
    c, t, "162", R, "of 200 worlds", "ended like Calhoun's" + (" · 81%" if t > 4.5 else ""),
    grid=[(162, R), (38, C)]))
cue(266.0, 271.4, lambda c, t, f: O.draw_note(
    c, t, "Not a perfect match: my mice breed about six months longer, and fewer are left at the end."))
# ------------------------------------------------------------------ scene 6: the twist
cue(279.3, 293.5, lambda c, t, f: O.draw_bars(c, t, "DAY 650 · A TYPICAL WORLD · FERTILE-AGE FEMALES", [
    ("still raising families", 26, A, "26"), ("healthy, but checked out", 830, R, "≈ 830")], vmax=900))
cue(303.2, 311.6, lambda c, t, f: O.draw_question(c, t, ["Crowding alone?", "Or a one-way door?"], [C, R]),
    fade_out=0.6)
# ------------------------------------------------------------------ scene 7: the door
twin_labels(314.8, 322.6, ("ONE-WAY DOOR", "no mother ever comes back", R),
            ("DOOR OPENS", "a tiny daily chance to come back", A))
cue(322.7, 329.8, lambda c, t, f: O.draw_callout(c, t, "1 in 2,000", "CHANCE PER DAY TO COME BACK", A,
                                                 sub="about one mother every two or three days"))
cue(329.9, 337.9, lambda c, t, f: O.draw_statcard(
    c, t, "141", A, "of the 162 dead worlds survive",
    "1 in 200 a day: all 162 survive" if t > 4.4 else "same rules, same worlds",
    grid=[(38, C), (141 if t <= 4.4 else 162, A), (21 if t <= 4.4 else 0, R)]))
cue(338.0, 342.2, lambda c, t, f: O.draw_chip(c, t, "DOOR SHUT", R, sub="Ivy · day 329"))
cue(342.3, 346.5, lambda c, t, f: O.draw_chip(c, t, "DOOR OPEN", A, sub="Ivy · day 329"))
cue(346.6, 353.5, lambda c, t, f: O.draw_chip(c, t, "DAY 347", A, sub="the first mother walks home"))
cue(353.6, 361.8, lambda c, t, f: O.draw_chip(c, t, "DAY 349", A, sub="Ivy follows"))
tag("Ivy", 361.9, 367.1, "Ivy · door shut", "3 pups · dies on day 755", "amber")
cue(367.2, 374.1, lambda c, t, f: O.draw_callout(c, t, "11", "PUPS WITH THE DOOR OPEN", A, x=2500, y=1400))
# same world, door shut vs door open (thick: this world; thin: median of 200 worlds each)
cue(374.2, 383.6, lambda c, t, f: O.draw_lines(
    c, t, [(DAYS, DOOR0, R, 2, None), (DAYS, DOOR05, A, 2, None),
           (DAYS, SP, R, 6, "door shut"), (DAYS, SC, A, 6, "door open · 1,793")], grow(t, 300, 1799, 6.0),
    "SAME WORLD, TWO DOORS · THIN LINES: MEDIAN OF 200 WORLDS EACH"))
twin_labels(383.7, 387.3, ("DOOR SHUT", "empty", R), ("DOOR OPEN", "1,793 mice", A))
# ------------------------------------------------------------------ scene 8: too wide
cue(387.4, 397.0, lambda c, t, f: O.draw_columns(
    c, t, "WORLDS STILL BREEDING AT DAY 1,700",
    [("never", 19, R, False), ("0.05%", 89.5, A, False), ("0.1%", 97, A, False), ("0.2%", 100, A, False),
     ("0.5%", 100, A, True), ("1%", 100, A, False), ("2%", 96.5, A, False), ("5%", 90, T, True)],
     sub="share of withdrawn mothers who come back each day · 200 worlds per setting · at 5%: 4 worlds lost that would have lived"))
cue(405.8, 411.0, lambda c, t, f: O.draw_chip(c, t, "BABY BOOM", A, sub="in still-packed boxes"))
cue(413.1, 418.9, lambda c, t, f: O.draw_chip(c, t, "A SECOND LOST GENERATION", R))
cue(411.1, 422.8, lambda c, t, f: O.draw_lines(
    c, t, [(DAYS, SP, R, 4, "door shut"), (DAYS, SC, A, 4, "0.5% a day"), (DAYS, SF, T, 6, "5% a day · 135 left")],
    grow(t, 300, 1799, 7.0), "THIS WORLD, THREE DOORS"))
cue(419.0, 422.8, lambda c, t, f: O.draw_daycounter(c, t, 1799, pop("comeback_5pct", 1799)))
# ------------------------------------------------------------------ scene 9: real mice
cue(434.9, 445.7, lambda c, t, f: O.draw_note(
    c, t, "Prairie deer mice: over 3 in 4 young taken from crowded colonies and paired up went on to breed."))
cue(445.8, 452.6, lambda c, t, f: O.draw_chip(c, t, "DAY 800", A, sub="small groups moved to a new enclosure"))
cue(452.7, 461.0, lambda c, t, f: O.draw_bars(c, t, "GROUPS THAT HAD BABIES IN THE NEW ENCLOSURE", [
    ("door shut", 0.5, R, "0.5%"), ("door open", 7.5, A, "7.5%")], vmax=10))
cue(461.1, 469.3, lambda c, t, f: O.draw_callout(c, t, "98%", "OF THE MOVED MALES: BEAUTIFUL ONES", C,
                                                 sub="they never court"))
cue(475.8, 481.9, lambda c, t, f: O.draw_callout(c, t, "3 in 4", "GROUPS HAD BABIES WITH HEALTHY MALES", A))
twin_labels(482.0, 488.9, ("BEAUTIFUL ONES", "no babies", R), ("HEALTHY MALES", "babies", A))
# ------------------------------------------------------------------ scene 10: the answer
twin_labels(489.0, 492.8, ("ONE-WAY DOOR", "extinct", R), ("DOOR OPEN A CRACK", "still breeding", A))
cue(523.8, 546.79, lambda c, t, f: O.draw_endscreen(c, t, "Hunters & Prey", "100 AIs vs 136 Zombies"),
    fade_out=0.8)
