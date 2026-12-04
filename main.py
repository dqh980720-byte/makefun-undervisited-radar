#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. Pure Python 3.13 stdlib, no network, no randomness.

Method: a 27-feature logistic model, fitted on the 12 public practice
snapshots plus the brief example. Each eligible game (visits < 25000) gets
a breakout probability from its daily-visits history (level, log-linear
growth slopes over 14/7/3 days shrunk by the share of positive days,
spike shape and post-peak decay, trend noise), its staying power
(favorites share, session length), its age and observed history length,
and two forward-looking quantities: need coverage (recent daily rate x 30
divided by the visits still needed to reach 100k) and a persistence-
discounted 30-day projection. A platform-drift estimate (total daily
visits on the last day over the first day, all games) maps to an expected
breakout count through a linear fit; the ranked list length (0..10) is
the one maximising expected NDCG under a Poisson count model, so a dead
week yields an empty list.
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

# --- fitted constants (logistic regression on the 12 practice snapshots
# --- + the brief example; L2 lambda 1.0, positive-class weight 2.0) ---
INTERCEPT = -5.464881205366016
WEIGHTS = [
    0.680489929523387, 0.6514750773035899, 0.5545301901031404,
    0.4596866424745402, 0.9608600493777251, -0.12682654167604124,
    -0.4137906494175878, 0.020783604340384093, -0.9475697004374412,
    -0.02139940777244451, 0.19040379133051866, -1.4866705833315752,
    0.1945679871123895, 0.5775311920269205, -0.7377307284064916,
    -1.1459763407991421, 1.0591202891013767, -0.6299852787870684,
    0.26280087327374274, -0.7105255830844376, 0.38367132243648305,
    0.2718993226796302, -0.3802925902868715, -0.48084678810846526,
    0.2737426992941534, -1.1827755860240046, -0.08705978763334739,
]
MEANS = [
    4.728566528395162, 4.7131449802513865, 4.446177373422271,
    8.06071011294921, 0.062328174252731204, 0.09113995847320314,
    0.09646211060992059, 0.8523215821152192, 0.5254581367988949,
    5.460447119518487, -0.1110510555110926, 0.5807469546954601,
    0.05247587373671905, 2.4597889991460953, 3.5723069349798773,
    0.08669637953169833, 0.2812654949378521, 0.028811784220471925,
    1.99770760542701, 0.7399990447116814, 0.3518955536812538,
    5.2443267202904424, 0.26827171109200343, 2.4666430844191427,
    0.00483204055614833, 0.9139540596978257, 1.0806390256394984,
]
STDS = [
    1.5714873336930184, 1.5464112446854064, 1.4297143055705526,
    1.314863123415847, 0.11336596678761983, 0.2359287186087186,
    0.4783678535641073, 0.2876515929674432, 0.6288145870409244,
    4.712538895747837, 0.17481741170318188, 0.6283004165067646,
    0.029843482273718643, 0.6199780992908392, 1.5815638562129704,
    0.12306261272313895, 0.5000476429661821, 0.22040332779814104,
    2.5020958947296754, 0.7914809564315467, 0.26647009793314885,
    1.6778828796619203, 0.443059815510019, 0.5107186941489501,
    0.014204387125242548, 0.21582885109225744, 1.9310455967948261,
]
# Linear map from platform drift to expected breakout count.
DRIFT_A = -10.492032343841224
DRIFT_B = 10.841161928054678

# Rank discounts 1 / log2(rank + 1) for ranks 1..10.
DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]


def slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(game):
    daily = [float(v) for v in game.get("daily_visits") or []]
    n = len(daily)
    total = float(game.get("visits", 0))
    favs = float(game.get("favorites", 0))
    session = float(game.get("avg_session_min", 0))
    age = float(game.get("days_since_release", 1))
    need = max(100000.0 - total, 1.0)

    if n == 0:
        daily = [0.0]
        n = 1
    positive = sum(1 for v in daily if v > 0)
    pos_frac = positive / n
    last = daily[-1]
    mean3 = sum(daily[-3:]) / min(3, n)
    mean7 = sum(daily[-7:]) / min(7, n)
    mean14 = sum(daily) / n
    peak = max(daily)
    peak_at = daily.index(peak)
    log_daily = [math.log1p(v) for v in daily]
    idx = list(range(n))

    def shrunk_slope(window):
        w = daily[-window:]
        m = len(w)
        pos_w = sum(1 for v in w if v > 0)
        if m < 2:
            return 0.0
        return slope(list(range(m)), [math.log1p(v) for v in w]) * (pos_w / m)

    s14 = shrunk_slope(n)
    s7 = shrunk_slope(min(7, n))
    s3 = shrunk_slope(min(3, n))

    if n >= 3:
        b = slope(idx, log_daily)
        a0 = sum(log_daily) / n - b * (sum(idx) / n)
        resid = [y - (a0 + b * x) for x, y in zip(idx, log_daily)]
        resid_std = math.sqrt(sum(r * r for r in resid) / n)
    else:
        resid_std = 0.0

    if n - peak_at >= 2:
        tail = daily[peak_at:]
        post_peak = slope(list(range(len(tail))),
                          [math.log1p(v) for v in tail])
    else:
        post_peak = 0.0

    growth = max(-0.05, min(0.15, s7))
    projected = 0.0
    rate = mean3
    for _ in range(30):
        rate *= (1.0 + growth) * 0.98
        projected += rate

    fav_share = favs / total if total > 0 else 0.0
    early7 = sum(daily[:7]) / min(7, n)
    first_seen = next((i for i, v in enumerate(daily) if v > 0), n)
    history_days = n - first_seen
    pos7 = sum(1 for v in daily[-7:] if v > 0) / min(7, n)

    return [
        math.log1p(last),
        math.log1p(mean3),
        math.log1p(mean14),
        math.log1p(total),
        s14,
        s7,
        s3,
        pos_frac,
        math.log(max(peak, 1.0) / max(last, 1.0)),
        float(n - 1 - peak_at),
        post_peak,
        resid_std,
        fav_share,
        math.log(max(session, 0.1)),
        math.log(max(age, 1.0)),
        math.log1p(mean3 * 30.0 / need),
        math.log1p(projected / need),
        s7 - s14,
        last / max(mean14, 1.0),
        (math.sqrt(sum((v - mean14) ** 2 for v in daily) / n)
         / max(mean14, 1.0)),
        sum(daily[-3:]) / max(sum(daily), 1.0),
        math.log1p(peak),
        1.0 if age <= 14 else 0.0,
        math.log1p(history_days),
        s7 * fav_share,
        pos7,
        math.log((mean7 + 1.0) / (early7 + 1.0)),
    ]


def breakout_probability(game):
    feats = features(game)
    z = INTERCEPT
    for w, f, m, s in zip(WEIGHTS, feats, MEANS, STDS):
        z += w * (f - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def expected_denominator(k, mu):
    """E[sum of discounts over max(k, |T|) ranks], |T| ~ Poisson(mu)."""
    pmf = [math.exp(-mu)]
    for t in range(1, 26):
        pmf.append(pmf[-1] * mu / t)
    total_p = sum(pmf)
    denom = 0.0
    for t, p in enumerate(pmf):
        m = max(k, min(t, 10))
        denom += (p / total_p) * sum(DISCOUNT[:m])
    return denom


def choose_ranked(scored, mu):
    """scored: [(id, prob)] sorted best first. Pick the list length
    0..10 maximising expected NDCG; k=0 scores P(no breakout)."""
    best_k = 0
    best_ev = math.exp(-mu)
    for k in range(1, 11):
        numer = sum(DISCOUNT[i] * scored[i][1]
                    for i in range(min(k, len(scored))))
        denom = expected_denominator(k, mu)
        ev = numer / denom if denom > 0 else 0.0
        if ev > best_ev:
            best_ev = ev
            best_k = k
    return [gid for gid, _ in scored[:best_k]]


def main():
    names = sorted(os.listdir(INPUT_DIR))
    in_files = [nm for nm in names if nm.endswith(".in")]
    if not in_files:
        return
    case_id = in_files[0][:-3]
    with open(os.path.join(INPUT_DIR, in_files[0]), "r",
              encoding="utf-8") as fh:
        snapshot = json.load(fh)

    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    if games:
        first_total = sum((g.get("daily_visits") or [0])[0] for g in games)
        last_total = sum((g.get("daily_visits") or [0])[-1] for g in games)
        drift = last_total / first_total if first_total > 0 else 1.0
    else:
        drift = 1.0
    mu = max(0.0, DRIFT_A + DRIFT_B * drift)

    scored = []
    for game in games:
        if game.get("visits", 25000) >= 25000:
            continue
        scored.append((game["id"], breakout_probability(game)))
    scored.sort(key=lambda item: (-item[1], item[0]))

    ranked = choose_ranked(scored, mu)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, case_id + ".out"), "w",
              encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))


if __name__ == "__main__":
    main()
