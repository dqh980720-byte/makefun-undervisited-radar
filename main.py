#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out: at most 10 eligible games (visits < 25,000) predicted to
pass 100,000 visits within 30 days, likeliest first.

Method (fitted on the kit's 12 public practice snapshots, whose breakouts
and 30-day outcomes are known):
  * per game, a logistic model over 27 features of the 14-day daily-visits
    series: level (last day, 3/7-day means), log-linear growth slopes
    (14/7/3-day, shrunk by how many positive days support them), spike
    shape (peak vs last day, days since the peak, post-spike decay),
    noisiness around the trend, favorites share, session length, age,
    coverage of the visits still needed (last-day rate x 30 / need) and a
    persistence-discounted 30-day projection (growth rate x 0.6).
  * snapshot-level platform drift (total daily visits day 14 / day 1, and
    the same for established games) both shifts the model and sets the
    distribution over how many games broke out that week, which decides
    how many picks to make: in a dead week (drift clearly down) the
    answer is the empty list, which is the only way to score there.
  * the list length maximises the expected NDCG score under that
    breakout-count distribution: extra picks are free while the list is
    shorter than the expected breakout count, and cost once it is longer.

Pure standard library, no randomness, no network: the two graded runs
write identical bytes. Runs in well under a second on a 340-game snapshot.
"""

import json
import math
import os
import statistics
import sys

# --------------------------------------------------------------------------
# Fitted logistic model (trained on the 12 public practice snapshots,
# L2-regularised, standardised features). Intercept first, then one weight
# per feature in FEATS order; MU / SD are the training means / stds.
# --------------------------------------------------------------------------

FEATS = [
    "log_last", "log_m3", "log_m7", "slope", "slope7", "slope3",
    "log_spike", "log_last_spike", "favr", "log_sess", "log_age", "nz",
    "is_new", "log_need", "log_cov", "log_proj",
    "drift_big", "drift_tot", "drift_slope",
    "slope_shrunk", "peak_decay", "days_since_peak", "accel", "resid",
    "up_frac", "slope_x_drift", "slope_x_favr",
]

W = [
    -5.752601,
    0.4575, 0.2085, 0.1739, 0.1886, -0.3388, -0.2291,
    -0.3104, 0.1384, 0.2520, 0.4270, -0.1638, 0.1540,
    0.1175, -0.0563, 0.4408, 0.4385,
    0.3285, 0.3335, -0.0295,
    0.4254, -0.3669, -0.1247, -0.0684, -0.6168,
    0.1771, 0.0246, 0.1904,
]

MU = [
    4.7275, 4.7122, 4.6248, 0.0153, 0.0146, 0.0095,
    1.0352, 0.7199, 0.0525, 2.4599, 3.5728, 11.9316,
    0.0955, 11.4470, -3.3480, -2.9708,
    0.0795, 0.3128, 0.0080,
    0.0128, 0.5160, 5.4628, -0.0050, 0.2187,
    0.4346, 0.0061, 0.0070,
]

SD = [
    1.5710, 1.5461, 1.5022, 0.0869, 0.1431, 0.2952,
    0.7730, 0.5655, 0.0298, 0.6201, 1.5817, 4.0278,
    0.2939, 0.0715, 1.6433, 1.9535,
    0.2447, 0.3009, 0.0186,
    0.0657, 0.6263, 4.7122, 0.2802, 0.2122,
    0.1897, 0.0196, 0.0391,
]

# NDCG rank weights 1 / log2(i + 1), i = 1..10.
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]


def log_slope(d):
    """Slope of log daily visits against day index, over positive days."""
    xs = [i for i, v in enumerate(d) if v > 0]
    if len(xs) < 3:
        return 0.0
    ys = [math.log(d[i]) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def drift_stats(games):
    """Platform drift: day-14 / day-1 total daily visits, overall and for
    established games (>= 25,000 visits), plus the log-slope of the
    established games' aggregate series."""
    big = [g for g in games if g["visits"] >= 25000]

    def ratio(gs):
        tot0 = sum(g["daily_visits"][0] for g in gs)
        tot1 = sum(g["daily_visits"][-1] for g in gs)
        return tot1 / max(1, tot0)

    agg = [0] * 14
    for g in big:
        for i, v in enumerate(g["daily_visits"]):
            agg[i] += v
    return {
        "big_ratio": ratio(big) if big else 1.0,
        "tot_ratio": ratio(games) if games else 1.0,
        "big_slope": log_slope(agg),
    }


def game_features(g, drift):
    """The 27 features, in FEATS order."""
    d = g["daily_visits"]
    n = len(d)
    last = d[-1]
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    med = statistics.median(d)
    spike = max(d) / med if med > 0 else 0.0
    rest = d[:-1]
    med_rest = statistics.median(rest) if rest else 0
    last_spike = last / med_rest if med_rest > 0 else 0.0
    slope = log_slope(d)
    slope7 = log_slope(d[-7:])
    slope3 = log_slope(d[-3:])
    favr = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    nz = sum(1 for v in d if v > 0)
    need = 100000 - g["visits"]
    # 30-day projection with a persistence-discounted growth rate.
    r = min(max(slope, 0.0), 0.30) * 0.6
    if r > 0.005:
        proj = last * ((1 + r) ** 30 - 1) / r
    else:
        proj = last * 30.0
    slope_shrunk = slope * nz / (nz + 3.0)
    peak = max(d)
    peak_decay = math.log((peak + 1.0) / (last + 1.0))
    argpeak = max(range(n), key=lambda i: d[i])
    days_since_peak = (n - 1) - argpeak
    accel = slope3 - slope7
    # Residual scatter around the log-linear trend.
    xs = [i for i, v in enumerate(d) if v > 0]
    if len(xs) >= 3:
        ys = [math.log(d[i]) for i in xs]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
        ic = my - sl * mx
        resid = math.sqrt(sum((y - (ic + sl * x)) ** 2 for x, y in zip(xs, ys)) / len(xs))
    else:
        resid = 0.0
    start = max(1, n - 6)
    up = sum(1 for i in range(start, n) if d[i] > d[i - 1])
    up_frac = up / max(1, n - start)
    f = {
        "log_last": math.log1p(last),
        "log_m3": math.log1p(m3),
        "log_m7": math.log1p(m7),
        "slope": slope,
        "slope7": slope7,
        "slope3": slope3,
        "log_spike": math.log1p(spike),
        "log_last_spike": math.log1p(last_spike),
        "favr": favr,
        "log_sess": math.log(max(sess, 0.1)),
        "log_age": math.log(age),
        "nz": float(nz),
        "is_new": 1.0 if age <= 3 else 0.0,
        "log_need": math.log(need),
        "log_cov": math.log((last * 30.0 + 1) / need),
        "log_proj": math.log((proj + 1) / need),
        "drift_big": math.log(drift["big_ratio"]),
        "drift_tot": math.log(drift["tot_ratio"]),
        "drift_slope": drift["big_slope"],
        "slope_shrunk": slope_shrunk,
        "peak_decay": peak_decay,
        "days_since_peak": float(days_since_peak),
        "accel": accel,
        "resid": resid,
        "up_frac": up_frac,
        "slope_x_drift": slope_shrunk * math.log(drift["big_ratio"]),
        "slope_x_favr": slope_shrunk * favr * 10.0,
    }
    return [f[k] for k in FEATS]


def breakout_prob(feats):
    z = W[0]
    for w, mu, sd, x in zip(W[1:], MU, SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def breakout_count_dist(drift):
    """Plausible distribution over the week's breakout count, keyed on the
    total-platform drift (the cleanest week-type signal in the practice
    snapshots: <1.05 dead, 1.05-1.30 quiet, 1.30-1.70 normal, >1.70 viral).
    Spread wide on purpose: the practice set has only 12 weeks."""
    t = drift["tot_ratio"]
    if t < 1.05:
        return {0: 0.85, 2: 0.05, 3: 0.05, 4: 0.05}
    if t < 1.30:
        return {0: 0.03, 2: 0.30, 3: 0.35, 4: 0.22, 5: 0.10}
    if t < 1.70:
        return {0: 0.02, 4: 0.20, 5: 0.25, 6: 0.20, 7: 0.20, 8: 0.13}
    return {11: 0.2, 13: 0.2, 15: 0.3, 17: 0.3}


def best_length(probs_sorted, dist):
    """List length (0..10) maximising the expected NDCG score under the
    breakout-count distribution. An empty list scores 1 only when nothing
    broke out, so it wins only when the dead-week probability dominates."""
    best_score = -1.0
    best_len = 0
    max_len = min(10, len(probs_sorted))
    for length in range(0, max_len + 1):
        if length == 0:
            exp_score = dist.get(0, 0.0)
        else:
            gain = sum(probs_sorted[i] * RANK_W[i] for i in range(length))
            exp_score = 0.0
            for total, pt in dist.items():
                if total == 0:
                    continue  # any pick scores 0 in a dead week
                m = max(length, min(total, 10))
                exp_score += pt * gain / sum(RANK_W[:m])
        if exp_score > best_score:
            best_score = exp_score
            best_len = length
    return best_len


def rank(snapshot):
    games = snapshot.get("games", [])
    drift = drift_stats(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats = game_features(g, drift)
        scored.append((breakout_prob(feats), g["id"]))
    scored.sort(key=lambda t: -t[0])
    probs = [p for p, _ in scored]
    length = best_length(probs, breakout_count_dist(drift))
    return [gid for _, gid in scored[:length]]


def find_case(input_dir):
    """The one <id>.in file the grader mounts under /input."""
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    if not names:
        return None, None
    name = names[0]
    return name[:-3], os.path.join(input_dir, name)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
        case_id = os.path.basename(in_path)[:-3]
    else:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        case_id, in_path = find_case(input_dir)
        if in_path is None:
            # Nothing to read: still write a valid empty answer if possible.
            out_path = os.path.join(output_dir, "out")
            os.makedirs(output_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write('{"ranked": []}\n')
            return 0
        out_path = os.path.join(output_dir, case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
