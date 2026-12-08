"""Procedural mouse sound effects for Universe 25, placed by the camera.

Reads scene_audio.npz (export_audio_data.py) and writes 48 kHz / 24-bit stereo WAVs the length of the film:
  SFX_heroes.wav  - the named and staged mice (footsteps, climbing, squeaks, fights, grooming, sniffing...)
  SFX_crowd.wav   - the crowds in each shot (squeaks, chitter, bedding rustle, off-screen scuffles)
  SFX_mix.wav     - both
  sfx_events.csv  - every sound: time, frame, source, kind, distance, gain (for checking or re-timing)

python synth_sfx.py [--seed 25] [--in scene_audio.npz] [--out .]

Every sound is synthesised (no samples). Each one is placed from the camera of its frame:
distance -> level (inverse distance) and air absorption (low-pass), left/right -> constant-power pan plus
inter-aural delay, behind the camera or outside its view -> quieter and duller. Cuts change the
perspective instantly, as a picture cut does.
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 48000
FPS = 24
TAU = 2 * math.pi
rng = np.random.default_rng(25)


# ====================================================================== sound sources (mono)
def env_ar(n, a, r_shape=4.0):
    """attack (samples) then exponential-ish decay to the end"""
    e = np.ones(n)
    a = max(1, min(a, n - 1))
    e[:a] = np.linspace(0, 1, a)
    e[a:] = np.exp(-r_shape * np.linspace(0, 1, n - a))
    return e


def bp(x, lo, hi, order=2):
    hi = min(hi, SR / 2 * 0.95)
    lo = max(20, min(lo, hi * 0.9))
    return sosfilt(butter(order, [lo, hi], btype="band", fs=SR, output="sos"), x)


def lp(x, fc, order=1):
    if fc >= SR / 2 * 0.95:
        return x
    return sosfilt(butter(order, fc, btype="low", fs=SR, output="sos"), x)


def hp(x, fc, order=1):
    return sosfilt(butter(order, fc, btype="high", fs=SR, output="sos"), x)


def tone_sweep(f_curve, harm=(1.0, 0.35, 0.12), jitter=0.0, am=None):
    """harmonic tone following an instantaneous-frequency curve (Hz per sample)"""
    f = f_curve * (1 + jitter * rng.standard_normal(f_curve.size).cumsum() / max(1, f_curve.size) ** 0.5)
    ph = TAU * np.cumsum(f) / SR
    x = sum(a * np.sin((k + 1) * ph + rng.uniform(0, TAU)) for k, a in enumerate(harm) if (k + 1) * f.max() < SR / 2)
    if am is not None:
        x = x * am
    return x


def squeak(pitch=1.0, dur=None, kind="short"):
    """mouse audible squeak: arched FM chirp with 2-3 harmonics and a little breath"""
    dur = dur or rng.uniform(0.05, 0.14)
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    f0 = rng.uniform(3600, 5600) * pitch
    shape = rng.choice(["arch", "rise", "fall"], p=[0.5, 0.25, 0.25])
    if shape == "arch":
        curve = f0 * (1 + 0.22 * np.sin(np.pi * t) - 0.08 * t)
    elif shape == "rise":
        curve = f0 * (0.85 + 0.3 * t ** 0.7)
    else:
        curve = f0 * (1.15 - 0.3 * t ** 1.3)
    curve *= 1 + 0.015 * np.sin(TAU * rng.uniform(25, 45) * t * dur)
    x = tone_sweep(curve, harm=(1.0, 0.3, 0.1), jitter=0.004)
    x += 0.08 * bp(rng.standard_normal(n), 2500 * pitch, 9000)
    return x * env_ar(n, int(0.006 * SR), 2.2) * np.sin(np.pi * np.clip(t * 1.2, 0, 1)) ** 0.3


def squeal(pitch=1.0, dur=None):
    """fight / pain squeal: long, rough (fast AM + jitter), noisy, harmonically rich"""
    dur = dur or rng.uniform(0.22, 0.5)
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    f0 = rng.uniform(3000, 4600) * pitch
    curve = f0 * (1 + 0.25 * np.sin(np.pi * t ** 0.8) + 0.04 * np.sin(TAU * 11 * t * dur))
    rough = 1 + 0.55 * np.sin(TAU * rng.uniform(55, 90) * np.arange(n) / SR)
    x = tone_sweep(curve, harm=(1.0, 0.6, 0.35, 0.2), jitter=0.02, am=rough)
    x += 0.35 * bp(rng.standard_normal(n), 2000, 10000) * rough
    e = env_ar(n, int(0.01 * SR), 1.2) * np.clip(1.4 - t, 0, 1)
    return np.tanh(1.6 * x * e) * 0.8


def chitter(pitch=1.0):
    """quick run of 3-7 tiny chirps (social chatter)"""
    k = rng.integers(3, 8)
    gap = rng.uniform(0.035, 0.06)
    out = np.zeros(int((k * gap + 0.08) * SR))
    for i in range(k):
        s = squeak(pitch * rng.uniform(1.05, 1.3), dur=rng.uniform(0.018, 0.035)) * rng.uniform(0.5, 1)
        o = int(i * gap * SR)
        out[o:o + s.size] += s
    return out


def whimper(pitch=1.0):
    """soft falling squeak, breathy (stressed, hunched)"""
    dur = rng.uniform(0.12, 0.25)
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    curve = rng.uniform(2600, 3400) * pitch * (1.1 - 0.25 * t)
    x = tone_sweep(curve, harm=(1.0, 0.2))
    x += 0.4 * bp(rng.standard_normal(n), 1500, 6000)
    return x * env_ar(n, int(0.02 * SR), 1.5) * 0.5


def pup_call(pitch=1.0):
    """pups: very high, thin, quick chirps (their real calls are mostly ultrasonic)"""
    return squeak(pitch * rng.uniform(1.6, 1.9), dur=rng.uniform(0.03, 0.07)) * 0.6


def foot_floor(weight=1.0):
    """claws + pad on the bedding: tiny crunchy click cluster and a soft low tap"""
    n = int(rng.uniform(0.018, 0.03) * SR)
    x = np.zeros(n)
    for _ in range(rng.integers(2, 5)):                     # bedding grains
        o = rng.integers(0, n // 2)
        g = int(rng.uniform(0.0015, 0.004) * SR)
        x[o:o + g] += rng.standard_normal(min(g, n - o)) * rng.uniform(0.3, 1)
    x = bp(x, 1800, 9000)
    tap = np.sin(TAU * rng.uniform(180, 320) * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.004 * SR)) * 0.5
    return (x + tap) * weight


def foot_box(weight=1.0):
    """step on the nest-box floor: hollow little knock (plywood/plastic resonance)"""
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    f = rng.uniform(850, 1350)
    body = np.sin(TAU * f * t) * np.exp(-t / 0.012) + 0.4 * np.sin(TAU * f * 2.3 * t) * np.exp(-t / 0.006)
    click = bp(rng.standard_normal(n), 3000, 10000) * np.exp(-t / 0.002)
    return (0.5 * body + 0.6 * click) * weight


def foot_wire(weight=1.0):
    """claw gripping the wire-mesh tunnel: small metallic ping (inharmonic partials) + click"""
    n = int(rng.uniform(0.06, 0.11) * SR)
    t = np.arange(n) / SR
    f = rng.uniform(2300, 3600)
    x = sum(a * np.sin(TAU * f * r * t + rng.uniform(0, TAU)) * np.exp(-t / d)
            for r, a, d in ((1.0, 1.0, 0.035), (2.76, 0.55, 0.022), (5.40, 0.3, 0.014), (8.93, 0.15, 0.009)))
    click = bp(rng.standard_normal(n), 4000, 12000) * np.exp(-t / 0.0015)
    return (0.35 * x + 0.7 * click) * weight


def groom_stroke():
    """one burst of grooming: fast paw strokes / licks (scratchy, a little wet)"""
    dur = rng.uniform(0.25, 0.45)
    n = int(dur * SR)
    out = np.zeros(n)
    rate = rng.uniform(7, 11)
    k = int(dur * rate)
    for i in range(k):
        o = int((i / rate + rng.uniform(0, 0.01)) * SR)
        g = int(rng.uniform(0.02, 0.04) * SR)
        s = bp(rng.standard_normal(g), 2500, 11000) * np.hanning(g) * rng.uniform(0.4, 1)
        if rng.random() < 0.3:                               # lick: short wet click
            s[: g // 4] += np.sin(TAU * rng.uniform(1500, 2500) * np.arange(g // 4) / SR) * 0.4
        out[o:o + g] += s[: max(0, min(g, n - o))]
    return out * 0.6


def sniff():
    """quick nasal sniffs: 3-6 noise puffs at ~8 Hz"""
    k = rng.integers(3, 7)
    out = np.zeros(int((k / 8 + 0.05) * SR))
    for i in range(k):
        g = int(0.03 * SR)
        o = int(i / 8 * SR)
        out[o:o + g] += hp(rng.standard_normal(g), 1200) * np.hanning(g) * rng.uniform(0.5, 1)
    return out * 0.35


def rustle(dur=None):
    """bedding shifting: granular micro-clicks"""
    dur = dur or rng.uniform(0.12, 0.35)
    n = int(dur * SR)
    x = np.zeros(n)
    for _ in range(int(dur * rng.uniform(60, 140))):
        o = rng.integers(0, n - 50)
        x[o:o + 30] += rng.standard_normal(30) * rng.uniform(0.1, 1)
    return bp(x, 900, 8000) * np.hanning(n) * 0.5


def thump():
    """body hitting the floor in a tumble"""
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    x = np.sin(TAU * rng.uniform(110, 190) * t) * np.exp(-t / 0.03)
    x += 0.5 * lp(rng.standard_normal(n), 900) * np.exp(-t / 0.02)
    r = np.pad(rustle(0.1), (int(0.01 * SR), 0))
    x[: min(n, r.size)] += 0.5 * r[: min(n, r.size)]
    return x


# ====================================================================== placement
class Space:
    def __init__(self, d):
        self.P, self.Fw, self.Up, self.lens = d["cam_pos"], d["cam_fwd"], d["cam_up"], d["cam_lens"]
        self.R = np.cross(self.Fw, self.Up)

    def params(self, fi, pos):
        """frame index (0-based), world position -> (gL, gR, delayL, delayR, lowpass Hz, distance)"""
        v = np.asarray(pos, float) - self.P[fi]
        d = float(np.linalg.norm(v)) + 1e-6
        x, z = float(v @ self.R[fi]), float(v @ self.Fw[fi])
        az = math.atan2(x, z)                                # 0 ahead, +right
        g = min(1.0 / max(d, 0.15), 12.0) * 0.3              # inverse distance, 1.0 at 0.3 m (closer = no louder than 15 cm)
        fc = float(np.clip(20000 * (0.35 / d) ** 0.55, 2200, 20000))
        half_fov = math.atan(18.0 / max(self.lens[fi], 10))
        if abs(az) > half_fov * 1.15:                        # off screen: the "mic" points at the picture
            g *= 0.75
        if z < 0:                                            # behind the camera
            g *= 0.6
            fc *= 0.55
        pan = math.sin(az) * 0.85
        gl, gr = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        itd = 0.00055 * pan
        return g * gl * 1.41, g * gr * 1.41, max(0, itd), max(0, -itd), fc, d


class Bus:
    def __init__(self, n):
        self.L = np.zeros(n)
        self.R = np.zeros(n)

    def add(self, mono, t0, prm, level):
        gl, gr, dl, dr, fc, _ = prm
        if gl + gr < 1e-4:
            return
        x = lp(mono, fc) * level
        i0 = int(t0 * SR)
        for buf, g, dly in ((self.L, gl, dl), (self.R, gr, dr)):
            o = i0 + int(dly * SR)
            if o >= buf.size or o < 0:
                continue
            m = min(x.size, buf.size - o)
            buf[o:o + m] += g * x[:m]


# ====================================================================== events
def hero_events(d, sp, bus, log):
    names = list(d["h_names"])
    POS, ROT, POSE, SC = d["h_pos"], d["h_rot"], d["h_pose"], d["h_scale"]
    P = list(d["poses"])
    iw1, iw2, ial, ihu, ig1, ig2, isn, ily = (P.index(k) for k in
                                             ("walk1", "walk2", "alert", "hunched", "groom", "groom2", "sniff", "lying"))
    H, N = POSE.shape
    for h in range(H):
        sc = float(SC[h])
        small = sc < 0.6
        pitch = 1.0 / max(sc, 0.35) ** 0.35                  # smaller mouse -> higher voice
        wt = max(sc, 0.35) ** 1.5                            # and lighter steps
        pose = POSE[h]
        pos, rot = POS[h], ROT[h]
        vis = pose >= 0
        sniff_next = 0
        knock_until = -1
        for f in range(1, N):
            if not vis[f]:
                continue
            t = f / FPS                                      # frame f (0-based) starts at f/24 s
            p, pp = pose[f], pose[f - 1]
            climbing = abs(rot[f, 1]) > 1.0
            spd = float(np.linalg.norm(pos[f] - pos[f - 1])) * FPS
            prm = None

            def emit(sound, kind, level, dt=0.0):
                nonlocal prm
                prm = prm or sp.params(f, pos[f])
                bus.add(sound, t + dt, prm, level)
                log.append((round(t + dt, 3), f + 1, names[h], kind, round(prm[5], 2), round(level * (prm[0] + prm[1]) / 2, 4)))

            # steps: every leg swap is one diagonal pair landing
            if vis[f - 1] and {p, pp} == {iw1, iw2}:
                w = wt * float(np.clip(0.55 + spd * 4, 0.5, 1.4))
                if climbing:
                    snd, kind, lev = foot_wire, "climb_grip", 0.08
                elif pos[f, 2] > 0.12:
                    snd, kind, lev = foot_box, "step_box", 0.05
                else:
                    snd, kind, lev = foot_floor, "step", 0.07
                emit(snd(w), kind, lev, rng.uniform(0, 0.012))
                emit(snd(w * 0.7), kind, lev, rng.uniform(0.018, 0.035))
                if spd > 0.14 and not climbing:                # running: gallop scuffle
                    emit(rustle(0.06), "scurry", 0.06 * wt)
            # tumble (knock): the roll channel spins past 0.6 rad
            if f > knock_until and abs(rot[f, 0]) > 0.6 and abs(rot[f - 1, 0]) <= 0.6:
                knock_until = f + 20
                emit(thump(), "tumble_thump", 0.25 * wt, 0.0)
                emit(squeal(pitch), "pain_squeal", 0.30, 0.02)
                # the attacker: nearest other visible mouse within 25 cm
                best = None
                for o in range(H):
                    if o != h and POSE[o, f] >= 0:
                        dd = float(np.linalg.norm(POS[o, f] - pos[f]))
                        if dd < 0.25 and (best is None or dd < best[0]):
                            best = (dd, o)
                if best:
                    o = best[1]
                    prm_a = sp.params(f, POS[o, f])
                    bus.add(chitter(1.0), t - 0.12, prm_a, 0.22)
                    log.append((round(t - 0.12, 3), f + 1, names[o], "attack_chitter", round(prm_a[5], 2), 0.22))
            # pose onsets
            if vis[f - 1] and p != pp:
                if p == ial and pp not in (iw1, iw2) or (p == ial and rng.random() < 0.5):
                    if rng.random() < 0.7:
                        emit(pup_call(pitch) if small else squeak(pitch), "alert_squeak", 0.20)
                elif p == ihu and rng.random() < 0.4:
                    emit(whimper(pitch), "whimper", 0.16)
                elif p == ily and pp not in (ig1, ig2):
                    emit(rustle(), "settle_rustle", 0.08 * wt)
                if p in (ig1, ig2) and pp in (ig1, ig2):
                    emit(groom_stroke(), "groom", 0.09)
                elif p in (ig1, ig2):
                    emit(groom_stroke(), "groom", 0.09)
            # sniffing while standing in the sniff pose
            if p == isn and spd < 0.02 and f >= sniff_next:
                emit(sniff(), "sniff", 0.07)
                sniff_next = f + int(rng.uniform(0.6, 1.4) * FPS)
            # pups chirp now and then
            if small and spd < 0.02 and rng.random() < 0.25 / FPS:
                emit(pup_call(pitch), "pup_call", 0.12)


# crowd mood by timeline second, separately for pen A (x < 3) and pen B (x >= 3)
MOOD_A = [(0, 7.8, "stress"), (7.8, 13.3, "none"), (13.3, 19.5, "stress"), (19.5, 112.1, "calm"),
          (112.1, 239.1, "stress"), (239.1, 255.1, "quiet"), (255.1, 275.5, "none"), (275.5, 314.8, "quiet"),
          (314.8, 489.0, "quiet"), (489.0, 492.9, "none"), (492.9, 497.4, "stress"), (497.4, 546.8, "none")]
MOOD_B = [(0, 387.4, "calm"), (387.4, 401.3, "stress"), (401.3, 411.1, "busy"), (411.1, 423.0, "quiet"),
          (423.0, 475.8, "quiet"), (475.8, 482.0, "calm"), (482.0, 489.0, "quiet"), (489.0, 546.8, "calm")]
RATE = {"none": 0, "quiet": 0.007, "calm": 0.018, "busy": 0.03, "stress": 0.045}
FIGHT = {"none": 0, "quiet": 0, "calm": 0.0, "busy": 0.03, "stress": 0.12}


def mood(t, x):
    for a, b, m in (MOOD_B if x >= 3.0 else MOOD_A):
        if a <= t < b:
            return m
    return "none"


def crowd_events(d, sp, bus, log, max_dist=7.0, block=6):
    meta = json.loads(str(d["crowd_meta"]))
    P = list(d["poses"])
    ily, ig1, ig2 = P.index("lying"), P.index("groom"), P.index("groom2")
    ipup = len(P) - 1
    N = d["cam_pos"].shape[0]
    dt = block / FPS
    for k, m in enumerate(meta):
        pts = d[f"crowd_{k}"]
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 5:
            continue
        xyz, pose = pts[:, :3], pts[:, 3].astype(int)
        pose_w = np.where(pose == ily, 0.35, np.where(pose == ipup, 0.5, 1.0))
        groomer = (pose == ig1) | (pose == ig2)
        for f0 in range(m["f0"] - 1, min(m["f1"], N), block):
            t = f0 / FPS
            dist = np.linalg.norm(xyz - sp.P[f0], axis=1)
            near = dist < max_dist
            if not near.any():
                continue
            mA, mB = mood(t, 0.0), mood(t, 9.0)
            rate = np.where(xyz[:, 0] >= 3.0, RATE[mB], RATE[mA]) * pose_w
            fight = np.where(xyz[:, 0] >= 3.0, FIGHT[mB], FIGHT[mA])
            go = near & (rng.random(len(xyz)) < rate * dt)
            gr = near & groomer & (rng.random(len(xyz)) < 0.35 * dt) & ((RATE[mA] > 0) | (xyz[:, 0] >= 3.0))
            for i in np.nonzero(go | gr)[0]:
                if gr[i]:
                    snd, kind, lev = groom_stroke(), "groom", 0.08
                elif pose[i] == ipup:
                    snd, kind, lev = pup_call(), "pup_call", 0.10
                else:
                    u = rng.random()
                    if u < fight[i]:
                        snd, kind, lev = squeal(), "scuffle_squeal", 0.22
                    elif u < fight[i] + 0.45:
                        snd, kind, lev = squeak(), "squeak", 0.15
                    elif u < fight[i] + 0.65:
                        snd, kind, lev = chitter(), "chitter", 0.12
                    else:
                        snd, kind, lev = rustle(), "rustle", 0.06
                tt = t + rng.uniform(0, dt)
                prm = sp.params(f0, xyz[i])
                bus.add(snd, tt, prm, lev)
                log.append((round(tt, 3), f0 + 1, f"crowd:{m['name']}", kind, round(prm[5], 2),
                            round(lev * (prm[0] + prm[1]) / 2, 4)))


# ====================================================================== main
def main():
    global rng
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_audio.npz"))
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=25)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = np.load(a.inp)
    N = d["cam_pos"].shape[0]
    n = int(N / FPS * SR)
    sp = Space(d)
    log = []
    heroes, crowd = Bus(n), Bus(n)
    hero_events(d, sp, heroes, log)
    crowd_events(d, sp, crowd, log)
    # one gain for both stems (keeps their balance and the distance cues), then a gentle soft clip
    peak = max(np.abs(b).max() for bb in (heroes, crowd) for b in (bb.L, bb.R))
    mixL, mixR = heroes.L + crowd.L, heroes.R + crowd.R
    pk_mix = max(np.abs(mixL).max(), np.abs(mixR).max(), 1e-9)
    g = 10 ** (-3 / 20) / pk_mix * 1.6                       # allow ~4 dB into the soft clip on the loudest hits
    os.makedirs(a.out, exist_ok=True)

    def write(name, L, R):
        y = np.tanh(np.c_[L, R] * g) * 0.95
        sf.write(os.path.join(a.out, name), y.astype(np.float32), SR, subtype="PCM_24")
        rms = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
        print(f"{name}: peak {20 * np.log10(np.abs(y).max() + 1e-12):.1f} dBFS, rms {rms:.1f} dBFS")
    write("SFX_heroes.wav", heroes.L, heroes.R)
    write("SFX_crowd.wav", crowd.L, crowd.R)
    write("SFX_mix.wav", mixL, mixR)
    log.sort()
    with open(os.path.join(a.out, "sfx_events.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "frame", "source", "kind", "distance_m", "level"])
        w.writerows(log)
    from collections import Counter
    print(len(log), "sounds:", dict(Counter(e[3] for e in log).most_common()))


if __name__ == "__main__":
    main()
