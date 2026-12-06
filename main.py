"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.

Method (fitted on the 12 public practice weeks):
- Platform drift: median across games of (mean last 7 days / mean first 7).
  Drift < 0.915 means a no-breakout week -> empty list (worth 5 pts each).
- Each eligible game (visits < 25,000) gets a projected final visit count:
  * new launch (<= 4 days of history): expected-value projection,
    last-day level times a multiplier that grows with platform drift;
  * steady grower (log-linear daily growth slope >= 0.02/day and the last
    day still near the 14-day max): exponential growth for T more days,
    where T (growth-continuation days) comes from a small ridge regression
    on favorites share, session length, slope, age, spike residual, drift
    and fitted level (fitted on the practice weeks' outcomes), then flat;
  * flat / fading game: level decays at its fitted (non-positive) slope;
  * one-day spike (last day far below the 14-day max): recent sustained
    level (median of last 7 days), no growth.
- List length follows the estimated week kind from drift: quiet 2,
  normal 5, viral 10 (in a viral week extra picks cost nothing, since
  there are more breakouts than picks; in a quiet week they dilute).
Only stdlib, deterministic, no network.
"""
import json
import math
import os
import sys
from statistics import median

# Growth-continuation regression, fitted (ridge, lambda 5) on the 426
# steady growers of the 12 public practice weeks. Features, in order:
# favorites share x10, session minutes /10, log-slope x10, log(days+1),
# spike residual, platform drift, log(fitted level). MU/SD standardise.
MU = [0.5511, 1.4322, 1.396, 2.868, 0.4055, 1.096, 5.5902]
SD = [0.2901, 0.8045, 0.8462, 1.0612, 0.5942, 0.1447, 1.0749]
W = [6.8068, 0.9791, 1.6637, -1.3948, 0.7574, -1.8096, 1.441, 0.0505]

GATE = 0.915      # drift below this -> no-breakout week -> empty list
FLOOR = 20000.0   # minimum projected final visits to be picked


def drift_of(games):
    rs = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) < 7:
            continue
        f = sum(d[:7]) / 7.0
        l = sum(d[-7:]) / 7.0
        if f > 0:
            rs.append(l / f)
    return median(rs) if rs else 1.0


def feats(g):
    d = g.get("daily_visits") or []
    v = g.get("visits") or 0
    n = len(d)
    nz = [(i, x) for i, x in enumerate(d) if x > 0]
    m = len(nz)
    xs = [i for i, _ in nz]
    ys = [math.log(x) for _, x in nz]
    if m >= 3:
        mx = sum(xs) / m
        my = sum(ys) / m
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = sxy / sxx if sxx > 0 else 0.0
        inter = my - slope * mx
    elif m == 2:
        slope = (ys[1] - ys[0]) / (xs[1] - xs[0]) if xs[1] > xs[0] else 0.0
        inter = ys[1] - slope * xs[1]
    elif m == 1:
        slope = 0.0
        inter = ys[0]
    else:
        slope = 0.0
        inter = 0.0
    lvl = math.exp(inter + slope * (n - 1)) if m else 0.0
    maxres = max((y - (inter + slope * x) for x, y in zip(xs, ys)), default=0.0)
    mxd = max(d) if d else 0
    lom = (d[-1] / mxd) if mxd else 0.0
    med7 = median(d[-7:]) if n >= 7 else (median(d) if d else 0.0)
    fav = (g.get("favorites") or 0) / v if v else 0.0
    return {"id": g["id"], "v": v, "dsr": g.get("days_since_release") or 1,
            "fav": fav, "sess": g.get("avg_session_min") or 0.0,
            "slope": slope, "lvl": lvl, "maxres": maxres, "lom": lom,
            "med7": med7, "m": m, "last": d[-1] if d else 0}


def t_hat(f, dr):
    x = [f["fav"] * 10, f["sess"] / 10, f["slope"] * 10,
         math.log(f["dsr"] + 1), f["maxres"], dr, math.log(max(f["lvl"], 1))]
    t = W[0]
    for w, a, b, c in zip(W[1:], x, MU, SD):
        t += w * (a - b) / c
    return min(max(t, 0.0), 30.0)


def predict(f, dr):
    v = f["v"]
    if f["m"] <= 4:
        # New launch: a lottery ticket. Expected value scales with drift.
        mult = 15.0 + 60.0 * max(0.0, dr - 0.95)
        return v + f["last"] * mult
    s = min(max(f["slope"], 0.0), 0.30)
    if s >= 0.02 and f["lom"] >= 0.5:
        # Steady grower: grow for T days, then flat.
        t = t_hat(f, dr)
        tot = 0.0
        lv = f["lvl"]
        for day in range(1, 31):
            tot += lv * math.exp(s * (day if day < t else t))
        return v + tot
    if f["lom"] >= 0.5:
        # Flat / fading: decay at the fitted (non-positive) slope.
        s2 = min(f["slope"], 0.0)
        tot = 0.0
        lv = f["lvl"]
        for day in range(1, 31):
            tot += lv * math.exp(s2 * day)
        return v + tot
    # One-day spike that faded: sustained recent level, no growth.
    return v + 30.0 * f["med7"]


def rank_games(snap):
    games = snap.get("games") or []
    dr = drift_of(games)
    if dr < GATE:
        return []
    n = 2 if dr < 1.0 else (5 if dr < 1.12 else 10)
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        f = feats(g)
        scored.append((predict(f, dr), f["id"]))
    scored.sort(key=lambda p: (-p[0], p[1]))
    return [gid for s, gid in scored if s >= FLOOR][:n]


def solve(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_games(snap)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        solve(argv[1], argv[2])
        return 0
    # The sandbox mounts the case at /input and /output; the process
    # driver (grade-local --driver process) instead hands the same
    # directories through these variables, as the harness itself does.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        solve(os.path.join(in_dir, fn), os.path.join(out_dir, fn[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
